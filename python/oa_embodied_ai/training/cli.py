# SPDX-License-Identifier: MIT
"""CLI runner for Deliverable C11: ACT Policy Training Engine."""

from __future__ import annotations

import argparse
import hashlib
import logging
import math
import sys
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from .config import ACTConfig, load_config
from .dataset import (
    EpisodeWindowSampler,
    MultiCameraACTDataset,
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
) -> dict[str, Any]:
    """Execute ACT baseline training pipeline with mandatory pre-flight gate.

    Returns:
        Summary dict containing training metadata, checkpoint path, and SHA-256.

    Raises:
        TrainingBlockedError: If pre-flight gate fails.
    """
    if smoke_test:
        from dataclasses import replace

        config = replace(config, device="cpu")
    config.validate()
    dataset_path = Path(dataset_path).resolve()
    output_dir = Path(output_dir).resolve()
    if output_dir.is_relative_to(dataset_path):
        raise TrainingBlockedError("Training output must be outside the dataset")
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
):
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
    LOG.info(
        "Canonical C10 status=%s; synthetic_test=%s",
        gate_status.quality_status,
        gate_status.is_synthetic_override,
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

    output_dir.mkdir(parents=True, exist_ok=False)
    device = torch.device(
        config.device if torch.cuda.is_available() or config.device == "cpu" else "cpu"
    )
    torch.manual_seed(config.seed)

    # 3. Build Datasets (fit normalization stats strictly on training split)
    train_dataset = MultiCameraACTDataset(
        dataset_path=dataset_path,
        episode_paths=train_eps,
        config=config,
        load_images=True,
        normalize_images=config.image_imagenet_norm,
        is_train=True,
        aug_seed=config.seed,
    )
    val_dataset = MultiCameraACTDataset(
        dataset_path=dataset_path,
        episode_paths=val_eps,
        config=config,
        load_images=True,
        normalize_images=config.image_imagenet_norm,
        is_train=False,
    )
    if (
        train_dataset.state_unit != val_dataset.state_unit
        or train_dataset.action_unit != val_dataset.action_unit
    ):
        raise TrainingBlockedError(
            "Training and validation splits declare conflicting physical units"
        )
    norm_stats_raw = compute_channel_normalization_stats(
        train_dataset,
        eps=config.norm_eps,
        action_mode=config.action_mode,
        chunk_size=config.chunk_size,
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
        train_sampler = EpisodeWindowSampler(
            train_dataset,
            window_size=train_dataset.max_cached_episodes,
            seed=config.seed,
        )
        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, sampler=train_sampler
        )
    else:
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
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
    scheduler = _build_lr_scheduler(optimizer, config, epochs * max(1, steps_per_epoch))
    ema = ModelEMA(policy, decay=config.ema_decay) if config.ema_decay > 0.0 else None

    LOG.info(
        "Starting training on %s (epochs=%d, smoke_test=%s, overfit=%s)",
        device,
        epochs,
        smoke_test,
        overfit_single_episode,
    )

    train_loss_val = 0.0
    train_l1_norm_val = 0.0
    train_l1_phys_val = 0.0
    val_loss_val = 0.0
    val_l1_phys_val = 0.0
    initial_train_l1_norm: float | None = None
    initial_train_l1_phys: float | None = None
    best_val_l1 = float("inf")
    best_epoch: int | None = None
    best_state_dict: dict[str, torch.Tensor] | None = None
    epoch_history: list[dict[str, Any]] = []

    for epoch in range(epochs):
        policy.train()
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
                pred_phys = policy.to_physical_actions(pred_actions_norm, states)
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

                    pred_actions_norm, mu, log_var = policy(state=states, images=images)
                    target_actions_norm = policy.encode_target_actions(actions, states)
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
                    pred_phys = policy.to_physical_actions(pred_actions_norm, states)
                    mask_exp = masks.unsqueeze(-1).to(pred_phys.dtype)
                    phys_denom = mask_exp.sum() * actions.shape[-1]
                    phys_l1 = (
                        (torch.abs(pred_phys - actions) * mask_exp).sum() / phys_denom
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
                best_state_dict = {
                    k: v.detach().cpu().clone() for k, v in policy.state_dict().items()
                }

        LOG.info(
            "Epoch %d/%d - Val Prior L1 (norm): %.4f (phys: %.4f)",
            epoch + 1,
            epochs,
            val_loss_val,
            val_l1_phys_val,
        )
        epoch_history.append(
            {
                "epoch": epoch + 1,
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
    excused_not_verified = extract_excused_not_verified_checks(gate_status)
    gate_evidence = {
        "decision": gate_status.decision,
        "report_sha256": gate_status.report_sha256,
        "input_manifest": gate_status.input_manifest,
        "input_manifest_sha256": json_sha256(gate_status.input_manifest),
        "excused_not_verified_checks": excused_not_verified,
    }
    write_report(
        output_dir / "c10_gate_evidence.json",
        {
            "acceptance_status": "NOT_VERIFIED_PHYSICAL",
            "production_acceptance": "NOT_VERIFIED",
            **gate_evidence,
            "raw_c10_report": gate_status.qa_report,
        },
    )

    # 5. Save checkpoints (last, best validation prior, and optional EMA)
    base_ckpt_meta = {
        "config": config.to_dict(),
        "normalization_stats": norm_stats_serializable,
        "state_unit": train_dataset.state_unit,
        "action_unit": train_dataset.action_unit,
        "dataset_codebase_version": train_dataset.dataset_codebase_version,
        "provenance": provenance,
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
    torch.save(
        {
            "model_state_dict": {
                k: v.detach().cpu() for k, v in policy.state_dict().items()
            },
            **base_ckpt_meta,
        },
        ckpt_path,
    )
    ckpt_sha256 = compute_file_sha256(ckpt_path)
    (output_dir / "act_policy_last.pt.sha256").write_text(ckpt_sha256, encoding="utf-8")
    LOG.info("Saved checkpoint to %s (SHA-256: %s)", ckpt_path, ckpt_sha256)

    best_ckpt_path: Path | None = None
    best_ckpt_sha256: str | None = None
    if config.save_best_checkpoint and best_state_dict is not None:
        best_ckpt_path = output_dir / "act_policy_best.pt"
        torch.save(
            {
                "model_state_dict": best_state_dict,
                "best_epoch": best_epoch,
                "best_val_l1": best_val_l1,
                **base_ckpt_meta,
            },
            best_ckpt_path,
        )
        best_ckpt_sha256 = compute_file_sha256(best_ckpt_path)
        (output_dir / "act_policy_best.pt.sha256").write_text(
            best_ckpt_sha256, encoding="utf-8"
        )

    ema_ckpt_path: Path | None = None
    ema_ckpt_sha256: str | None = None
    if ema is not None:
        ema_ckpt_path = output_dir / "act_policy_ema.pt"
        torch.save(
            {
                "model_state_dict": {
                    k: v.detach().cpu() for k, v in ema.state_dict().items()
                },
                "ema_decay": float(config.ema_decay),
                **base_ckpt_meta,
            },
            ema_ckpt_path,
        )
        ema_ckpt_sha256 = compute_file_sha256(ema_ckpt_path)
        (output_dir / "act_policy_ema.pt.sha256").write_text(
            ema_ckpt_sha256, encoding="utf-8"
        )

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

            from ..dataset_qa.strict_io import load_data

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

    args = parser.parse_args(argv)
    if args.qa_workers < 1:
        parser.error("--qa-workers must be a positive integer")
    if args.qa_batch_size < 1:
        parser.error("--qa-batch-size must be a positive integer")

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
