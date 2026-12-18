# SPDX-License-Identifier: MIT
"""CLI runner for Deliverable C11: ACT Policy Training Engine."""

from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import logging
import math
import os
import sys
import time
from collections.abc import Sequence
from contextlib import nullcontext, suppress
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from ..dataset_qa.strict_io import load_data
from .config import ACTConfig, load_config
from .dataset import (
    DatasetIndexCache,
    EpisodeWindowSampler,
    MultiCameraACTDataset,
    SeededEpochSampler,
    compute_channel_normalization_stats,
    find_episode_parquet_files,
    partition_episodes,
)
from .ema import ModelEMA
from .evidence import (
    build_model_card,
    execution_provenance,
    extract_excused_not_verified_checks,
    write_model_card,
    write_report,
)
from .gate import TrainingBlockedError, verify_training_gate
from .inputs import assert_unchanged, bound_snapshot, json_sha256
from .model import ACTPolicy, build_optimizer_param_groups

LOG = logging.getLogger("oa-c11-train")


def compute_file_sha256(filepath: Path) -> str:
    """Compute cryptographic SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _cleanup_tmp_files(directory: Path) -> None:
    """Remove stray *.tmp artifacts left by interrupted atomic writes."""
    if not directory.is_dir():
        return
    for tmp_file in directory.glob("*.tmp"):
        try:
            tmp_file.unlink()
        except OSError as exc:
            LOG.debug("Failed removing temp file %s: %s", tmp_file, exc)


def _atomic_write_text(text: str, path: Path) -> None:
    tmp_path = path.with_name(path.name + ".tmp")
    try:
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            with suppress(OSError):
                tmp_path.unlink()
        raise


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> str:
    """Atomically write checkpoint and SHA-256 sidecar, returning the hex digest."""
    tmp_path = path.with_name(path.name + ".tmp")
    sha_path = path.with_name(path.name + ".sha256")
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            with suppress(OSError):
                tmp_path.unlink()
        raise
    sha_hex = compute_file_sha256(path)
    _atomic_write_text(sha_hex, sha_path)
    return sha_hex


def _extract_c10_policy_provenance(
    gate_status: Any, policy_path: Path | None
) -> tuple[str | None, str | None, str | None]:
    policy_id: str | None = None
    policy_sha256: str | None = None
    policy_evidence: str | None = None

    qa_report = getattr(gate_status, "qa_report", None)
    if isinstance(qa_report, dict):
        pol_meta = qa_report.get("provenance", {}).get("policy")
        if isinstance(pol_meta, dict):
            policy_id = pol_meta.get("id")
            policy_sha256 = pol_meta.get("sha256")
            policy_evidence = pol_meta.get("evidence")

    manifest = getattr(gate_status, "input_manifest", None)
    if policy_sha256 is None and isinstance(manifest, dict):
        policy_sha256 = manifest.get("policy_sha256")

    if policy_path is not None and Path(policy_path).is_file():
        if policy_id is None or policy_evidence is None:
            try:
                pol_data = load_data(Path(policy_path))
                if isinstance(pol_data, dict):
                    if policy_id is None:
                        policy_id = pol_data.get("id")
                    if policy_evidence is None:
                        policy_evidence = pol_data.get("evidence")
            except (OSError, ValueError) as exc:
                LOG.debug(
                    "Could not read C10 policy provenance from %s: %s", policy_path, exc
                )
        if policy_sha256 is None:
            policy_sha256 = compute_file_sha256(Path(policy_path))

    return (
        str(policy_id) if policy_id is not None else None,
        str(policy_sha256) if policy_sha256 is not None else None,
        str(policy_evidence) if policy_evidence is not None else None,
    )


def train_act(
    dataset_path: Path,
    config: ACTConfig,
    qa_report_path: Path | None = None,
    output_dir: Path = Path("outputs/c11_training"),
    smoke_test: bool = False,
    allow_synthetic_eval: bool = False,
    overfit_single_episode: bool = False,
    *,
    input_manifest_path=None,
    policy_path=None,
    qa_workers: int = 1,
    qa_batch_size: int | None = 25,
    checkpoint_every_steps: int = 2500,
    resume_path: Path | None = None,
    retain_checkpoint_every_steps: int | None = None,
) -> dict[str, Any]:
    """Execute ACT baseline training pipeline with mandatory pre-flight gate.

    Returns:
        Summary dict containing training metadata, checkpoint path, and SHA-256.

    Raises:
        TrainingBlockedError: If pre-flight gate fails.
    """
    if (
        isinstance(checkpoint_every_steps, bool)
        or not isinstance(checkpoint_every_steps, int)
        or checkpoint_every_steps < 1
    ):
        raise ValueError("checkpoint_every_steps must be a positive integer")
    if retain_checkpoint_every_steps is not None and (
        isinstance(retain_checkpoint_every_steps, bool)
        or not isinstance(retain_checkpoint_every_steps, int)
        or retain_checkpoint_every_steps < 1
    ):
        raise ValueError(
            "retain_checkpoint_every_steps must be a positive integer or None"
        )
    if smoke_test:
        from dataclasses import replace

        config = replace(config, device="cpu")
    config.validate()
    dataset_path = Path(dataset_path).resolve()
    output_dir = Path(output_dir).resolve()
    if output_dir.is_relative_to(dataset_path):
        raise TrainingBlockedError("Training output must be outside the dataset")
    resolved_resume: Path | None = None
    if resume_path is not None:
        resolved_resume = Path(resume_path).resolve()
        if not resolved_resume.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {resolved_resume}")
        if resolved_resume.is_relative_to(dataset_path):
            raise TrainingBlockedError("Resume checkpoint must be outside the dataset")
        precheck_payload = torch.load(
            resolved_resume, map_location="cpu", weights_only=True
        )
        _validate_resume_config(precheck_payload, config)
    with bound_snapshot(dataset_path, input_manifest_path, policy_path) as (
        snapshot,
        policy_copy,
        manifest_copy,
    ):
        summary = _train_snapshot(
            snapshot,
            config,
            qa_report_path,
            output_dir,
            smoke_test,
            allow_synthetic_eval,
            overfit_single_episode,
            manifest_copy,
            policy_copy,
            dataset_path,
            policy_path,
            qa_workers,
            qa_batch_size,
            checkpoint_every_steps,
            resolved_resume,
            retain_checkpoint_every_steps=retain_checkpoint_every_steps,
        )
    write_report(output_dir / "c11_training_summary.json", summary)
    return summary


def _build_lr_scheduler(
    optimizer: torch.optim.Optimizer, config: ACTConfig, total_steps: int
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup_steps = int(config.warmup_steps)
    schedule = config.lr_schedule
    min_ratio = float(config.min_lr_ratio)
    total = max(1, int(total_steps))

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if schedule == "constant":
            return 1.0
        decay_steps = max(1, total - warmup_steps)
        progress = min(1.0, max(0.0, float(step - warmup_steps) / float(decay_steps)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return float(min_ratio + (1.0 - min_ratio) * cosine)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _compute_grad_norm(parameters) -> float:
    total_sq = 0.0
    for param in parameters:
        if param.grad is not None:
            param_norm = float(param.grad.detach().data.norm(2).item())
            total_sq += param_norm * param_norm
    return math.sqrt(total_sq)


def _validate_resume_config(
    resume_payload: dict[str, Any],
    config: ACTConfig,
) -> None:
    required_keys = {
        "model_state_dict",
        "optimizer_state_dict",
        "scheduler_state_dict",
        "epoch",
        "step_in_epoch",
        "global_step",
        "config",
    }
    if not isinstance(resume_payload, dict) or not required_keys.issubset(
        resume_payload.keys()
    ):
        raise ValueError("Resume checkpoint is missing required state fields")
    ckpt_cfg = resume_payload.get("config", {})
    if not isinstance(ckpt_cfg, dict):
        raise TypeError("Resume checkpoint has invalid config metadata")
    for field_name in (
        "profile",
        "state_dim",
        "action_dim",
        "chunk_size",
        "state_history_steps",
        "action_mode",
        "action_head",
        "camera_keys",
    ):
        if ckpt_cfg.get(field_name) != getattr(config, field_name):
            raise ValueError(
                f"Resume checkpoint {field_name}={ckpt_cfg.get(field_name)!r} "
                f"does not match current config {getattr(config, field_name)!r}"
            )


def _validate_resume_compatibility(
    resume_payload: dict[str, Any],
    config: ACTConfig,
    train_dataset: MultiCameraACTDataset,
) -> None:
    _validate_resume_config(resume_payload, config)
    if (
        resume_payload.get("state_unit") != train_dataset.state_unit
        or resume_payload.get("action_unit") != train_dataset.action_unit
    ):
        raise ValueError(
            "Resume checkpoint physical units do not match dataset physical units"
        )


def _memory_status_str() -> str:
    """Return a concise summary of process RSS and host physical RAM."""
    rss_gb: float | None = None
    avail_gb: float | None = None
    total_gb: float | None = None

    if os.name == "nt":
        try:

            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_uint32),
                    ("dwMemoryLoad", ctypes.c_uint32),
                    ("ullTotalPhys", ctypes.c_uint64),
                    ("ullAvailPhys", ctypes.c_uint64),
                    ("ullTotalPageFile", ctypes.c_uint64),
                    ("ullAvailPageFile", ctypes.c_uint64),
                    ("ullTotalVirtual", ctypes.c_uint64),
                    ("ullAvailVirtual", ctypes.c_uint64),
                    ("ullAvailExtendedVirtual", ctypes.c_uint64),
                ]

            class _ProcessMemoryCounters(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_uint32),
                    ("PageFaultCount", ctypes.c_uint32),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            mem = _MemoryStatusEx()
            mem.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
                avail_gb = mem.ullAvailPhys / (1024**3)
                total_gb = mem.ullTotalPhys / (1024**3)

            pmc = _ProcessMemoryCounters()
            pmc.cb = ctypes.sizeof(_ProcessMemoryCounters)
            kernel32 = ctypes.windll.kernel32
            get_proc = kernel32.GetCurrentProcess
            get_proc.restype = ctypes.c_void_p
            k32_pmi = kernel32.K32GetProcessMemoryInfo
            k32_pmi.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(_ProcessMemoryCounters),
                ctypes.c_uint32,
            ]
            k32_pmi.restype = ctypes.c_int
            if k32_pmi(get_proc(), ctypes.byref(pmc), pmc.cb):
                rss_gb = pmc.WorkingSetSize / (1024**3)
        except OSError:
            pass
    else:
        try:
            for line in (
                Path("/proc/self/status").read_text(encoding="utf-8").splitlines()
            ):
                if line.startswith("VmRSS:"):
                    rss_gb = float(line.split()[1]) / (1024**2)
                    break
            meminfo = {}
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) >= 2:
                    meminfo[parts[0].rstrip(":")] = float(parts[1]) / (1024**2)
            avail_gb = meminfo.get("MemAvailable")
            total_gb = meminfo.get("MemTotal")
        except OSError:
            pass

    parts_out: list[str] = []
    if rss_gb is not None:
        parts_out.append(f"rss={rss_gb:.2f}GB")
    if avail_gb is not None and total_gb is not None:
        parts_out.append(f"host_free={avail_gb:.2f}/{total_gb:.2f}GB")
    return ", ".join(parts_out) if parts_out else "ram=unknown"


def _cuda_memory_status_str(device: torch.device) -> str:
    if device.type != "cuda" or not torch.cuda.is_available():
        return "vram=cpu"
    free_b, total_b = torch.cuda.mem_get_info(device)
    return f"vram_free={free_b / (1024**3):.2f}/{total_b / (1024**3):.2f}GB"


def _cuda_allocation_precheck(device: torch.device) -> None:
    """Verify CUDA tensor allocation early so WDDM/VRAM issues fail in seconds."""
    if device.type != "cuda":
        return
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA device requested but torch.cuda.is_available() is False"
        )
    free_b, total_b = torch.cuda.mem_get_info(device)
    probe = torch.zeros((1024, 1024), dtype=torch.float32, device=device)
    probe.add_(1.0)
    torch.cuda.synchronize(device)
    del probe
    torch.cuda.empty_cache()
    LOG.info(
        "CUDA allocation pre-check OK on %s (free=%.2f/%.2f GB, %s)",
        torch.cuda.get_device_name(device),
        free_b / (1024**3),
        total_b / (1024**3),
        _memory_status_str(),
    )


def _train_snapshot(
    dataset_path,
    config,
    qa_report_path,
    output_dir,
    smoke_test,
    allow_synthetic_eval,
    overfit_single_episode,
    input_manifest_path,
    policy_path,
    original_dataset_path,
    original_policy_path,
    qa_workers=1,
    qa_batch_size=25,
    checkpoint_every_steps=2500,
    resume_path=None,
    retain_checkpoint_every_steps=None,
):
    device = torch.device(
        config.device if torch.cuda.is_available() or config.device == "cpu" else "cpu"
    )
    _cuda_allocation_precheck(device)

    # 1. Mandatory Pre-Flight Gate Verification (Fail-Closed)
    LOG.info("Executing mandatory C10 pre-flight gate...")
    gate_status = verify_training_gate(
        dataset_path=dataset_path,
        qa_report_path=qa_report_path,
        allow_synthetic_override=allow_synthetic_eval,
        input_manifest_path=input_manifest_path,
        policy_path=policy_path,
        workers=qa_workers,
        qa_batch_size=qa_batch_size,
    )
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    LOG.info(
        "Canonical C10 status=%s; synthetic_test=%s (%s, %s)",
        gate_status.quality_status,
        gate_status.is_synthetic_override,
        _memory_status_str(),
        _cuda_memory_status_str(device),
    )
    source_before = execution_provenance()

    # 2. Locate episodes and partition
    if gate_status.input_manifest["profile"] != config.profile:
        raise TrainingBlockedError("Input profile differs from configured profile")
    ep_files = [
        ep
        for ep in find_episode_parquet_files(dataset_path)
        if ep.episode_index in gate_status.input_manifest["episode_indices"]
    ]
    if sorted(e.episode_index for e in ep_files) != sorted(
        gate_status.input_manifest["episode_indices"]
    ):
        raise TrainingBlockedError(
            "Training selection differs from checked episode selection"
        )
    if not ep_files:
        raise FileNotFoundError(f"No episode parquet files found under {dataset_path}")

    if overfit_single_episode:
        train_eps = [ep_files[0]]
        val_eps = [ep_files[0]]
        train_indices = [ep_files[0].episode_index]
        val_indices = [ep_files[0].episode_index]
        LOG.warning(
            "Single-episode overfit sanity check active on episode %d; NOT_VERIFIED_PHYSICAL",
            ep_files[0].episode_index,
        )
    else:
        train_eps, val_eps, train_indices, val_indices = partition_episodes(
            ep_files, eval_split=config.eval_split, seed=config.seed
        )
        LOG.info(
            "Partitioned %d episodes -> %d train, %d val",
            len(ep_files),
            len(train_eps),
            len(val_eps),
        )

    output_dir.mkdir(parents=True, exist_ok=resume_path is not None)
    _cleanup_tmp_files(output_dir)
    use_bf16 = config.mixed_precision == "bf16" and device.type == "cuda"
    if use_bf16:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    autocast_ctx = (
        (lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16))
        if use_bf16
        else nullcontext
    )
    torch.manual_seed(config.seed)

    # 3. Build Datasets (fit normalization stats strictly on training split)
    index_cache = DatasetIndexCache()
    t_ds = time.perf_counter()
    train_dataset = MultiCameraACTDataset(
        dataset_path=dataset_path,
        episode_paths=train_eps,
        config=config,
        load_images=True,
        normalize_images=config.image_imagenet_norm,
        is_train=True,
        aug_seed=config.seed,
        index_cache=index_cache,
    )
    LOG.info(
        "Initialized train_dataset (%d episodes, %d samples) in %.2fs (%s)",
        len(train_eps),
        len(train_dataset),
        time.perf_counter() - t_ds,
        _memory_status_str(),
    )
    t_val_ds = time.perf_counter()
    val_dataset = MultiCameraACTDataset(
        dataset_path=dataset_path,
        episode_paths=val_eps,
        config=config,
        load_images=True,
        normalize_images=config.image_imagenet_norm,
        is_train=False,
        index_cache=index_cache,
    )
    LOG.info(
        "Initialized val_dataset (%d episodes, %d samples) in %.2fs (%s)",
        len(val_eps),
        len(val_dataset),
        time.perf_counter() - t_val_ds,
        _memory_status_str(),
    )
    try:
        if (
            train_dataset.state_unit != val_dataset.state_unit
            or train_dataset.action_unit != val_dataset.action_unit
        ):
            raise TrainingBlockedError(
                "Training and validation splits declare conflicting physical units"
            )
        t_norm = time.perf_counter()
        norm_stats_raw = compute_channel_normalization_stats(
            train_dataset,
            eps=config.norm_eps,
            action_mode=config.action_mode,
            chunk_size=config.chunk_size,
        )
        LOG.info(
            "Computed train normalization stats (%d frames) in %.2fs (%s)",
            int(norm_stats_raw["num_frames"]),
            time.perf_counter() - t_norm,
            _memory_status_str(),
        )
        index_cache.clear()
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        LOG.info(
            "Dataset setup cleanup complete before model load (%s, %s)",
            _memory_status_str(),
            _cuda_memory_status_str(device),
        )
        norm_stats_serializable = {
            "state_mean": [float(x) for x in norm_stats_raw["state_mean"].tolist()],
            "state_std": [float(x) for x in norm_stats_raw["state_std"].tolist()],
            "action_mean": [float(x) for x in norm_stats_raw["action_mean"].tolist()],
            "action_std": [float(x) for x in norm_stats_raw["action_std"].tolist()],
            "state_clamped_mask": list(norm_stats_raw["state_clamped_mask"]),
            "action_clamped_mask": list(norm_stats_raw["action_clamped_mask"]),
            "eps": float(norm_stats_raw["eps"]),
            "action_mode": str(norm_stats_raw["action_mode"]),
            "num_frames": int(norm_stats_raw["num_frames"]),
            "normalize_inputs": bool(config.normalize_inputs),
            "normalize_actions": bool(config.normalize_actions),
        }

        batch_size = 2 if smoke_test else config.batch_size
        if len(train_eps) > train_dataset.max_cached_episodes > 0:
            train_sampler: EpisodeWindowSampler | SeededEpochSampler = (
                EpisodeWindowSampler(
                    train_dataset,
                    window_size=max(1, train_dataset.max_cached_episodes // 2),
                    seed=config.seed,
                    prefetch_next_window=True,
                )
            )
        else:
            train_sampler = SeededEpochSampler(len(train_dataset), seed=config.seed)
        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, sampler=train_sampler
        )
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        # 4. Instantiate ACT Policy, differential-LR optimizer, LR scheduler & EMA
        policy = ACTPolicy(config).to(device)
        if train_dataset.action_unit in ("degree", "radian"):
            policy.set_angle_unit(train_dataset.action_unit)
        policy.set_normalization_stats(
            norm_stats_raw["state_mean"],
            norm_stats_raw["state_std"],
            norm_stats_raw["action_mean"],
            norm_stats_raw["action_std"],
        )
        optimizer = torch.optim.AdamW(
            build_optimizer_param_groups(policy, config),
            lr=config.lr,
            weight_decay=config.weight_decay,
        )

        epochs = 2 if smoke_test else config.epochs
        steps_per_epoch = min(2, len(train_loader)) if smoke_test else len(train_loader)
        scheduler = _build_lr_scheduler(
            optimizer, config, epochs * max(1, steps_per_epoch)
        )
        ema = (
            ModelEMA(policy, decay=config.ema_decay) if config.ema_decay > 0.0 else None
        )

        excused_not_verified = extract_excused_not_verified_checks(gate_status)
        c10_policy_id, c10_policy_sha256, c10_policy_evidence = (
            _extract_c10_policy_provenance(gate_status, policy_path)
        )
        gate_evidence = {
            "decision": gate_status.decision,
            "report_sha256": gate_status.report_sha256,
            "input_manifest": gate_status.input_manifest,
            "input_manifest_sha256": json_sha256(gate_status.input_manifest),
            "c10_policy_id": c10_policy_id,
            "c10_policy_sha256": c10_policy_sha256,
            "c10_policy_evidence": c10_policy_evidence,
            "excused_not_verified_checks": excused_not_verified,
        }

        def _make_ckpt_meta(prov_info: dict[str, Any]) -> dict[str, Any]:
            return {
                "config": config.to_dict(),
                "normalization_stats": norm_stats_serializable,
                "state_unit": train_dataset.state_unit,
                "action_unit": train_dataset.action_unit,
                "dataset_codebase_version": train_dataset.dataset_codebase_version,
                "provenance": prov_info,
                "gate_evidence": gate_evidence,
                "train_indices": train_indices,
                "val_indices": val_indices,
                "is_overfit_sanity_check": bool(overfit_single_episode),
                "gate_status": {
                    "source_profile": gate_status.source_profile,
                    "quality_status": gate_status.quality_status,
                    "is_synthetic_override": gate_status.is_synthetic_override,
                    "excused_not_verified_checks": excused_not_verified,
                },
            }

        ckpt_path = output_dir / "act_policy_last.pt"
        best_ckpt_path_target = output_dir / "act_policy_best.pt"
        ema_ckpt_path_target = output_dir / "act_policy_ema.pt"
        resume_ckpt_path = output_dir / "act_policy_resume_latest.pt"
        epoch_metrics_path = output_dir / "epoch_metrics.jsonl"

        ckpt_sha256: str | None = None
        best_ckpt_path: Path | None = None
        best_ckpt_sha256: str | None = None
        ema_ckpt_path: Path | None = None
        ema_ckpt_sha256: str | None = None
        resume_ckpt_sha256: str | None = None

        train_loss_val = 0.0
        train_l1_norm_val = 0.0
        train_l1_phys_val = 0.0
        val_loss_val = 0.0
        val_l1_phys_val = 0.0
        initial_train_l1_norm: float | None = None
        initial_train_l1_phys: float | None = None
        best_val_l1 = float("inf")
        best_epoch: int | None = None
        epoch_history: list[dict[str, Any]] = []
        start_epoch = 0
        resume_step_in_epoch = 0
        global_step = 0
        resume_epoch_accum: dict[str, float | int] | None = None

        if resume_path is not None:
            resume_payload = torch.load(
                resume_path, map_location=device, weights_only=True
            )
            _validate_resume_compatibility(resume_payload, config, train_dataset)
            policy.load_state_dict(resume_payload["model_state_dict"], strict=True)
            if ema is not None:
                if resume_payload.get("ema_state_dict") is None:
                    raise ValueError(
                        "Resume checkpoint is missing ema_state_dict required by ema_decay > 0"
                    )
                ema.load_state_dict(resume_payload["ema_state_dict"])
            optimizer.load_state_dict(resume_payload["optimizer_state_dict"])
            scheduler.load_state_dict(resume_payload["scheduler_state_dict"])
            start_epoch = int(resume_payload["epoch"])
            resume_step_in_epoch = int(resume_payload["step_in_epoch"])
            global_step = int(resume_payload["global_step"])
            best_val_l1 = float(resume_payload.get("best_val_l1", float("inf")))
            best_epoch = resume_payload.get("best_epoch")
            epoch_history = list(resume_payload.get("epoch_history", []))
            initial_train_l1_norm = resume_payload.get("initial_train_l1_norm")
            initial_train_l1_phys = resume_payload.get("initial_train_l1_phys")
            raw_accum = resume_payload.get("epoch_accum")
            if isinstance(raw_accum, dict):
                resume_epoch_accum = raw_accum
            if epoch_history:
                last_hist = epoch_history[-1]
                train_loss_val = float(last_hist["train_loss"])
                train_l1_norm_val = float(last_hist["train_l1_norm"])
                train_l1_phys_val = float(last_hist["train_l1_physical"])
                val_loss_val = float(last_hist["val_loss"])
                val_l1_phys_val = float(last_hist["val_l1_physical"])
            if best_ckpt_path_target.is_file():
                best_ckpt_path = best_ckpt_path_target
                best_ckpt_sha256 = compute_file_sha256(best_ckpt_path_target)
            LOG.info(
                "Resumed from %s (epoch=%d, step_in_epoch=%d, global_step=%d, best_val_l1=%.6f)",
                resume_path,
                start_epoch + 1,
                resume_step_in_epoch,
                global_step,
                best_val_l1,
            )

        LOG.info(
            "Starting training on %s (epochs=%d, start_epoch=%d, mixed_precision=%s, smoke_test=%s, overfit=%s)",
            device,
            epochs,
            start_epoch,
            "bf16" if use_bf16 else "fp32",
            smoke_test,
            overfit_single_episode,
        )

        def _save_resume_checkpoint(
            *,
            ckpt_epoch: int,
            ckpt_step_in_epoch: int,
            epoch_accum: dict[str, float | int] | None,
        ) -> str:
            payload = {
                "model_state_dict": {
                    k: v.detach().cpu() for k, v in policy.state_dict().items()
                },
                "ema_state_dict": (
                    {k: v.detach().cpu() for k, v in ema.state_dict().items()}
                    if ema is not None
                    else None
                ),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "epoch": int(ckpt_epoch),
                "step_in_epoch": int(ckpt_step_in_epoch),
                "global_step": int(global_step),
                "best_val_l1": float(best_val_l1),
                "best_epoch": best_epoch,
                "epoch_history": list(epoch_history),
                "initial_train_l1_norm": initial_train_l1_norm,
                "initial_train_l1_phys": initial_train_l1_phys,
                "epoch_accum": epoch_accum,
                **_make_ckpt_meta(source_before),
            }
            return _atomic_torch_save(payload, resume_ckpt_path)

        step_ckpt_dir = output_dir / "step_checkpoints"
        retained_step_checkpoints: list[dict[str, Any]] = []

        def _save_retained_step_checkpoint(
            *,
            ckpt_epoch: int,
            ckpt_step_in_epoch: int,
        ) -> dict[str, Any]:
            step_ckpt_dir.mkdir(parents=True, exist_ok=True)
            step_ckpt_path = step_ckpt_dir / f"act_policy_step_{global_step:06d}.pt"
            use_ema_weights = ema is not None and config.use_ema_for_best
            state_dict = (
                {k: v.detach().cpu() for k, v in ema.state_dict().items()}
                if use_ema_weights
                else {k: v.detach().cpu() for k, v in policy.state_dict().items()}
            )
            step_payload: dict[str, Any] = {
                "model_state_dict": state_dict,
                "epoch": int(ckpt_epoch + 1),
                "step_in_epoch": int(ckpt_step_in_epoch),
                "global_step": int(global_step),
                **_make_ckpt_meta(source_before),
            }
            if use_ema_weights:
                step_payload["ema_decay"] = float(config.ema_decay)
            step_sha256 = _atomic_torch_save(step_payload, step_ckpt_path)
            entry = {
                "global_step": int(global_step),
                "epoch": int(ckpt_epoch + 1),
                "step_in_epoch": int(ckpt_step_in_epoch),
                "path": str(step_ckpt_path),
                "sha256": step_sha256,
                "weights_source": "ema" if use_ema_weights else "model",
            }
            retained_step_checkpoints.append(entry)
            return entry

        for epoch in range(start_epoch, epochs):
            policy.train()
            train_sampler.set_epoch(epoch)
            if (
                epoch == start_epoch
                and resume_step_in_epoch > 0
                and resume_epoch_accum is not None
            ):
                train_sampler.set_skip_samples(resume_step_in_epoch * batch_size)
                epoch_loss = float(resume_epoch_accum["epoch_loss"])
                epoch_l1_norm = float(resume_epoch_accum["epoch_l1_norm"])
                epoch_l1_phys = float(resume_epoch_accum["epoch_l1_phys"])
                epoch_jerk = float(resume_epoch_accum["epoch_jerk"])
                epoch_fk = float(resume_epoch_accum["epoch_fk"])
                epoch_bimanual = float(resume_epoch_accum["epoch_bimanual"])
                epoch_grad_norm = float(resume_epoch_accum["epoch_grad_norm"])
                steps = int(resume_epoch_accum["steps"])
            else:
                epoch_loss = 0.0
                epoch_l1_norm = 0.0
                epoch_l1_phys = 0.0
                epoch_jerk = 0.0
                epoch_fk = 0.0
                epoch_bimanual = 0.0
                epoch_grad_norm = 0.0
                steps = 0

            effective_kl_weight = (
                config.kl_weight
                * min(1.0, float(epoch + 1) / float(config.kl_warmup_epochs))
                if config.kl_warmup_epochs > 0
                else float(config.kl_weight)
            )

            for batch in train_loader:
                states = batch["state"].to(device)
                images = batch["images"].to(device)
                actions = batch["actions"].to(device)
                masks = batch["action_mask"].to(device)
                sample_weights = batch["sample_weight"].to(device)

                optimizer.zero_grad()
                with autocast_ctx():
                    pred_actions_norm, mu, log_var = policy(
                        state=states, images=images, actions=actions, action_mask=masks
                    )
                    target_actions_norm = policy.encode_target_actions(actions, states)
                    loss_dict = policy.compute_loss(
                        pred_actions=pred_actions_norm,
                        target_actions=target_actions_norm,
                        mu=mu,
                        log_var=log_var,
                        action_mask=masks,
                        l1_weight=config.l1_weight,
                        kl_weight=effective_kl_weight,
                        sample_weights=sample_weights,
                        state=states,
                        raw_target_actions=actions,
                    )
                    loss = loss_dict["loss"]
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite training loss")
                loss.backward()
                if config.grad_clip_norm > 0.0:
                    grad_norm = float(
                        torch.nn.utils.clip_grad_norm_(
                            policy.parameters(), config.grad_clip_norm
                        ).item()
                    )
                else:
                    grad_norm = _compute_grad_norm(policy.parameters())
                optimizer.step()
                scheduler.step()
                if ema is not None:
                    ema.update(policy)

                with torch.no_grad():
                    pred_phys = policy.to_physical_actions(
                        pred_actions_norm.float(), states
                    )
                    mask_exp = masks.unsqueeze(-1).to(pred_phys.dtype)
                    phys_denom = mask_exp.sum() * actions.shape[-1]
                    phys_l1 = (
                        (torch.abs(pred_phys - actions) * mask_exp).sum() / phys_denom
                        if float(phys_denom) > 0.0
                        else torch.tensor(0.0, device=device)
                    ).item()

                epoch_loss += float(loss.item())
                epoch_l1_norm += float(loss_dict["l1_loss"].item())
                epoch_l1_phys += float(phys_l1)
                epoch_jerk += float(loss_dict["jerk_loss"].item())
                epoch_fk += float(loss_dict["fk_loss"].item())
                epoch_bimanual += float(loss_dict["bimanual_loss"].item())
                epoch_grad_norm += float(grad_norm)
                steps += 1
                global_step += 1

                if global_step % checkpoint_every_steps == 0:
                    resume_ckpt_sha256 = _save_resume_checkpoint(
                        ckpt_epoch=epoch,
                        ckpt_step_in_epoch=steps,
                        epoch_accum={
                            "epoch_loss": epoch_loss,
                            "epoch_l1_norm": epoch_l1_norm,
                            "epoch_l1_phys": epoch_l1_phys,
                            "epoch_jerk": epoch_jerk,
                            "epoch_fk": epoch_fk,
                            "epoch_bimanual": epoch_bimanual,
                            "epoch_grad_norm": epoch_grad_norm,
                            "steps": steps,
                        },
                    )
                    LOG.info(
                        "Saved periodic resume checkpoint at global_step=%d (epoch=%d, step_in_epoch=%d)",
                        global_step,
                        epoch + 1,
                        steps,
                    )

                if (
                    retain_checkpoint_every_steps is not None
                    and global_step % retain_checkpoint_every_steps == 0
                ):
                    retained_entry = _save_retained_step_checkpoint(
                        ckpt_epoch=epoch,
                        ckpt_step_in_epoch=steps,
                    )
                    LOG.info(
                        "Saved retained step checkpoint %s at global_step=%d (weights_source=%s, SHA-256: %s)",
                        retained_entry["path"],
                        global_step,
                        retained_entry["weights_source"],
                        retained_entry["sha256"],
                    )

                if smoke_test and steps >= 2:
                    break

            train_loss_val = epoch_loss / max(1, steps)
            train_l1_norm_val = epoch_l1_norm / max(1, steps)
            train_l1_phys_val = epoch_l1_phys / max(1, steps)
            train_jerk_val = epoch_jerk / max(1, steps)
            train_fk_val = epoch_fk / max(1, steps)
            train_bimanual_val = epoch_bimanual / max(1, steps)
            mean_grad_norm = epoch_grad_norm / max(1, steps)
            effective_lr = float(optimizer.param_groups[-1]["lr"])
            backbone_lr = float(optimizer.param_groups[0]["lr"])
            if initial_train_l1_norm is None:
                initial_train_l1_norm = train_l1_norm_val
                initial_train_l1_phys = train_l1_phys_val

            LOG.info(
                "Epoch %d/%d - Train Loss: %.4f (L1_norm=%.4f, L1_phys=%.4f, lr=%.2e, kl_w=%.2f, grad=%.3f)",
                epoch + 1,
                epochs,
                train_loss_val,
                train_l1_norm_val,
                train_l1_phys_val,
                effective_lr,
                effective_kl_weight,
                mean_grad_norm,
            )

            # Validation step (prior-only z = 0)
            val_ctx = (
                ema.applied_to(policy)
                if (ema is not None and config.use_ema_for_best)
                else nullcontext()
            )
            improved_best = False
            with val_ctx:
                policy.eval()
                val_epoch_loss = 0.0
                val_epoch_phys_l1 = 0.0
                val_steps = 0
                with torch.no_grad():
                    for batch in val_loader:
                        states = batch["state"].to(device)
                        images = batch["images"].to(device)
                        actions = batch["actions"].to(device)
                        masks = batch["action_mask"].to(device)

                        with autocast_ctx():
                            pred_actions_norm, mu, log_var = policy(
                                state=states, images=images
                            )
                            target_actions_norm = policy.encode_target_actions(
                                actions, states
                            )
                            loss_dict = policy.compute_loss(
                                pred_actions=pred_actions_norm,
                                target_actions=target_actions_norm,
                                mu=mu,
                                log_var=log_var,
                                action_mask=masks,
                                l1_weight=config.l1_weight,
                                kl_weight=effective_kl_weight,
                                state=states,
                                raw_target_actions=actions,
                            )
                        pred_phys = policy.to_physical_actions(
                            pred_actions_norm.float(), states
                        )
                        mask_exp = masks.unsqueeze(-1).to(pred_phys.dtype)
                        phys_denom = mask_exp.sum() * actions.shape[-1]
                        phys_l1 = (
                            (torch.abs(pred_phys - actions) * mask_exp).sum()
                            / phys_denom
                            if float(phys_denom) > 0.0
                            else torch.tensor(0.0, device=device)
                        ).item()
                        val_epoch_loss += float(loss_dict["loss"].item())
                        val_epoch_phys_l1 += float(phys_l1)
                        val_steps += 1
                        if smoke_test and val_steps >= 2:
                            break

                val_loss_val = val_epoch_loss / max(1, val_steps)
                val_l1_phys_val = val_epoch_phys_l1 / max(1, val_steps)
                if config.save_best_checkpoint and val_loss_val < best_val_l1:
                    best_val_l1 = val_loss_val
                    best_epoch = epoch + 1
                    improved_best = True
                    best_ckpt_path = best_ckpt_path_target
                    best_payload: dict[str, Any] = {
                        "model_state_dict": {
                            k: v.detach().cpu() for k, v in policy.state_dict().items()
                        },
                        "best_epoch": best_epoch,
                        "best_val_l1": best_val_l1,
                        **_make_ckpt_meta(source_before),
                    }
                    if ema is not None and config.use_ema_for_best:
                        best_payload["ema_decay"] = float(config.ema_decay)
                    best_ckpt_sha256 = _atomic_torch_save(
                        best_payload,
                        best_ckpt_path_target,
                    )

            LOG.info(
                "Epoch %d/%d - Val Prior L1 (norm): %.4f (phys: %.4f)%s",
                epoch + 1,
                epochs,
                val_loss_val,
                val_l1_phys_val,
                " [NEW BEST]" if improved_best else "",
            )
            epoch_history.append(
                {
                    "epoch": epoch + 1,
                    "global_step": global_step,
                    "train_loss": train_loss_val,
                    "train_l1_norm": train_l1_norm_val,
                    "train_l1_physical": train_l1_phys_val,
                    "train_jerk_loss": train_jerk_val,
                    "train_fk_loss": train_fk_val,
                    "train_bimanual_loss": train_bimanual_val,
                    "val_loss": val_loss_val,
                    "val_l1_physical": val_l1_phys_val,
                    "effective_lr": effective_lr,
                    "backbone_lr": backbone_lr,
                    "effective_kl_weight": effective_kl_weight,
                    "grad_norm": mean_grad_norm,
                }
            )
            _atomic_write_text(
                "\n".join(
                    json.dumps(item, sort_keys=True, allow_nan=False)
                    for item in epoch_history
                )
                + "\n",
                epoch_metrics_path,
            )

            # Rolling atomic checkpoints at epoch completion (no numbered epoch bloat)
            epoch_meta = _make_ckpt_meta(source_before)
            ckpt_sha256 = _atomic_torch_save(
                {
                    "model_state_dict": {
                        k: v.detach().cpu() for k, v in policy.state_dict().items()
                    },
                    **epoch_meta,
                },
                ckpt_path,
            )
            if ema is not None:
                ema_ckpt_path = ema_ckpt_path_target
                ema_ckpt_sha256 = _atomic_torch_save(
                    {
                        "model_state_dict": {
                            k: v.detach().cpu() for k, v in ema.state_dict().items()
                        },
                        "ema_decay": float(config.ema_decay),
                        **epoch_meta,
                    },
                    ema_ckpt_path_target,
                )
            resume_ckpt_sha256 = _save_resume_checkpoint(
                ckpt_epoch=epoch + 1,
                ckpt_step_in_epoch=0,
                epoch_accum=None,
            )

        # Do not publish success after any source/snapshot/policy mutation.
        try:
            assert_unchanged(dataset_path, gate_status.input_manifest, policy_path)
            assert_unchanged(
                original_dataset_path, gate_status.input_manifest, original_policy_path
            )
        except (OSError, ValueError) as error:
            raise TrainingBlockedError(str(error)) from error
        provenance = execution_provenance()
        if provenance["source_sha256"] != source_before["source_sha256"]:
            raise TrainingBlockedError("Package source changed during training")
        write_report(
            output_dir / "c10_gate_evidence.json",
            {
                "acceptance_status": "NOT_VERIFIED_PHYSICAL",
                "production_acceptance": "NOT_VERIFIED",
                **gate_evidence,
                "raw_c10_report": gate_status.qa_report,
            },
        )

        # Ensure final rolling checkpoints exist and carry verified post-run provenance.
        final_ckpt_meta = _make_ckpt_meta(provenance)
        ckpt_sha256 = _atomic_torch_save(
            {
                "model_state_dict": {
                    k: v.detach().cpu() for k, v in policy.state_dict().items()
                },
                **final_ckpt_meta,
            },
            ckpt_path,
        )
        LOG.info("Saved checkpoint to %s (SHA-256: %s)", ckpt_path, ckpt_sha256)
        if ema is not None:
            ema_ckpt_path = ema_ckpt_path_target
            ema_ckpt_sha256 = _atomic_torch_save(
                {
                    "model_state_dict": {
                        k: v.detach().cpu() for k, v in ema.state_dict().items()
                    },
                    "ema_decay": float(config.ema_decay),
                    **final_ckpt_meta,
                },
                ema_ckpt_path_target,
            )
        if not epoch_metrics_path.is_file() and epoch_history:
            _atomic_write_text(
                "\n".join(
                    json.dumps(item, sort_keys=True, allow_nan=False)
                    for item in epoch_history
                )
                + "\n",
                epoch_metrics_path,
            )
        if resume_ckpt_sha256 is None and resume_ckpt_path.is_file():
            resume_ckpt_sha256 = compute_file_sha256(resume_ckpt_path)

        robot_config_hash = (
            gate_status.qa_report.get("provenance", {}).get("robot_configuration_hash")
            if isinstance(gate_status.qa_report, dict)
            else None
        )
        if robot_config_hash is None:
            sidecars = sorted(
                (dataset_path / "meta/openamrobot/episodes").glob("episode-*")
            )
            if sidecars:
                from yaml import YAMLError

                try:
                    sc_data = load_data(sidecars[0])
                    robot_config_hash = (
                        sc_data.get("openamrobot", {})
                        .get("provenance", {})
                        .get("robot_configuration_hash")
                    )
                except (
                    OSError,
                    ValueError,
                    KeyError,
                    TypeError,
                    AttributeError,
                    YAMLError,
                ):
                    robot_config_hash = None

        offline_metrics_summary = {
            "train_loss": train_loss_val,
            "train_l1_norm": train_l1_norm_val,
            "train_l1_physical": train_l1_phys_val,
            "validation_prior_l1": val_loss_val,
            "validation_prior_l1_physical": val_l1_phys_val,
        }
        model_card = build_model_card(
            checkpoint_sha256=best_ckpt_sha256 or ckpt_sha256,
            config=config.to_dict(),
            gate_evidence=gate_evidence,
            provenance=provenance,
            train_episodes=train_indices,
            val_episodes=val_indices,
            normalization_stats=norm_stats_serializable,
            training_metrics=offline_metrics_summary,
            offline_metrics=None,
            robot_configuration_hash=robot_config_hash,
            state_unit=train_dataset.state_unit,
            action_unit=train_dataset.action_unit,
            dataset_codebase_version=train_dataset.dataset_codebase_version,
            excused_not_verified_checks=excused_not_verified,
            c10_policy_id=c10_policy_id,
            c10_policy_sha256=c10_policy_sha256,
            c10_policy_evidence=c10_policy_evidence,
        )
        model_card_json_path, _ = write_model_card(output_dir, model_card)

        # 6. Save Training Metadata Summary
        summary = {
            "status": "COMPLETED",
            "checkpoint_path": str(ckpt_path),
            "checkpoint_sha256": ckpt_sha256,
            "best_checkpoint_path": str(best_ckpt_path) if best_ckpt_path else None,
            "best_checkpoint_sha256": best_ckpt_sha256,
            "best_epoch": best_epoch,
            "best_val_l1": best_val_l1 if best_epoch is not None else None,
            "ema_checkpoint_path": str(ema_ckpt_path) if ema_ckpt_path else None,
            "ema_checkpoint_sha256": ema_ckpt_sha256,
            "resume_checkpoint_path": (
                str(resume_ckpt_path) if resume_ckpt_path.is_file() else None
            ),
            "resume_checkpoint_sha256": resume_ckpt_sha256,
            "retained_step_checkpoints": retained_step_checkpoints,
            "epoch_metrics_path": (
                str(epoch_metrics_path) if epoch_metrics_path.is_file() else None
            ),
            "c10_policy_id": c10_policy_id,
            "c10_policy_sha256": c10_policy_sha256,
            "c10_policy_evidence": c10_policy_evidence,
            "model_card_path": str(model_card_json_path),
            "dataset_path": str(original_dataset_path),
            "state_unit": train_dataset.state_unit,
            "action_unit": train_dataset.action_unit,
            "dataset_codebase_version": train_dataset.dataset_codebase_version,
            "train_episodes": train_indices,
            "val_episodes": val_indices,
            "train_loss": train_loss_val,
            "val_loss": val_loss_val,
            "smoke_test": smoke_test,
            "is_overfit_sanity_check": bool(overfit_single_episode),
            "overfit_metrics": (
                {
                    "initial_train_l1_norm": initial_train_l1_norm,
                    "final_train_l1_norm": train_l1_norm_val,
                    "initial_train_l1_physical": initial_train_l1_phys,
                    "final_train_l1_physical": train_l1_phys_val,
                }
                if overfit_single_episode
                else None
            ),
            "computed_chunk_duration_sec": config.computed_chunk_duration_sec,
            "normalization_stats": norm_stats_serializable,
            "epoch_history": epoch_history,
            "gate_status": gate_status.quality_status,
            "source_profile": gate_status.source_profile,
            "is_synthetic_override": gate_status.is_synthetic_override,
            "excused_not_verified_checks": excused_not_verified,
            "acceptance_status": "NOT_VERIFIED_PHYSICAL",
            "production_acceptance": "NOT_VERIFIED",
            "offline_metrics": offline_metrics_summary,
            "gate_evidence": gate_evidence,
            "provenance": provenance,
        }
        return summary
    finally:
        train_dataset.close()
        val_dataset.close()
        _cleanup_tmp_files(output_dir)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for oa-c11-train."""
    parser = argparse.ArgumentParser(
        description="Deliverable C11: ACT Baseline Trainer"
    )
    parser.add_argument(
        "--dataset-path",
        type=Path,
        required=True,
        help="Path to LeRobotDataset directory",
    )
    parser.add_argument(
        "--config", type=Path, default=None, help="Path to YAML config file"
    )
    parser.add_argument(
        "--input-manifest",
        type=Path,
        required=True,
        help="Owner-supplied immutable snapshot bindings",
    )
    parser.add_argument(
        "--policy", type=Path, required=True, help="Reviewed C10 policy"
    )
    parser.add_argument(
        "--qa-report", type=Path, default=None, help="Path to pre-flight QA report"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/c11_training"),
        help="Output directory",
    )
    parser.add_argument(
        "--smoke-test", action="store_true", help="Run rapid CPU smoke test"
    )
    parser.add_argument(
        "--allow-synthetic-eval",
        action="store_true",
        help="Allow synthetic/Gazebo data override",
    )
    parser.add_argument(
        "--overfit-single-episode",
        action="store_true",
        help="Overfit sanity check on a single episode (NOT_VERIFIED_PHYSICAL)",
    )
    parser.add_argument(
        "--epochs", type=int, default=None, help="Number of training epochs"
    )
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size")
    parser.add_argument("--device", type=str, default=None, help="Device (cpu or cuda)")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument(
        "--qa-workers",
        type=int,
        default=1,
        help="Parallel worker threads for the C10 pre-flight QA gate (default: 1)",
    )
    parser.add_argument(
        "--qa-batch-size",
        type=int,
        default=25,
        help="Max episodes per C10 pre-flight QA gate batch (default: 25)",
    )
    parser.add_argument(
        "--checkpoint-every-steps",
        type=int,
        default=2500,
        help="Save rolling resume checkpoint every N optimizer steps (default: 2500)",
    )
    parser.add_argument(
        "--retain-checkpoint-every-steps",
        type=int,
        default=None,
        help="Retain an inference-ready step checkpoint copy every N optimizer steps (default: disabled)",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Optional path to act_policy_resume_latest.pt to resume interrupted training",
    )

    args = parser.parse_args(argv)
    if args.qa_workers < 1:
        parser.error("--qa-workers must be a positive integer")
    if args.qa_batch_size < 1:
        parser.error("--qa-batch-size must be a positive integer")
    if args.checkpoint_every_steps < 1:
        parser.error("--checkpoint-every-steps must be a positive integer")
    if (
        args.retain_checkpoint_every_steps is not None
        and args.retain_checkpoint_every_steps < 1
    ):
        parser.error("--retain-checkpoint-every-steps must be a positive integer")

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )

    # Load configuration
    if args.config is not None:
        cfg = load_config(args.config)
    else:
        # Default config fallback
        repo_root = Path(__file__).resolve().parents[3]
        default_cfg_path = repo_root / "configs" / "c11_act_default.yaml"
        if default_cfg_path.is_file():
            cfg = load_config(default_cfg_path)
        else:
            from .config import get_profile_config

            cfg = get_profile_config("openamrobot-fixed-mast-19dof")

    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.device is not None:
        cfg.device = args.device
    if args.seed is not None:
        cfg.seed = args.seed

    try:
        train_act(
            dataset_path=args.dataset_path,
            config=cfg,
            qa_report_path=args.qa_report,
            output_dir=args.output_dir,
            smoke_test=args.smoke_test,
            allow_synthetic_eval=args.allow_synthetic_eval,
            overfit_single_episode=args.overfit_single_episode,
            input_manifest_path=args.input_manifest,
            policy_path=args.policy,
            qa_workers=args.qa_workers,
            qa_batch_size=args.qa_batch_size,
            checkpoint_every_steps=args.checkpoint_every_steps,
            resume_path=args.resume,
            retain_checkpoint_every_steps=args.retain_checkpoint_every_steps,
        )
        return 0
    except TrainingBlockedError as exc:
        LOG.error("TRAINING GATE ERROR (Exit 2): %s", exc.message)
        sys.exit(exc.exit_code)
    except Exception:
        LOG.exception("Training failed")
        sys.exit(1)


if __name__ == "__main__":
    sys.exit(main())
