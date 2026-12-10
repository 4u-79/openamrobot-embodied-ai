#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Export a SHA-256-verified C11 ACT checkpoint to TorchScript/ONNX and profile latency.

All exported artifacts retain acceptance_status='NOT_VERIFIED_PHYSICAL' and
production_acceptance='NOT_VERIFIED'. Physical robot actuation remains disabled.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from oa_embodied_ai.training.config import ACTConfig
from oa_embodied_ai.training.evidence import execution_provenance
from oa_embodied_ai.training.inputs import file_sha256
from oa_embodied_ai.training.model import ACTPolicy, align_camera_state_dict
from torch import nn


class ACTExportWrapper(nn.Module):
    """Pure-tensor wrapper mapping (state_hist, images) -> physical action chunk."""

    def __init__(self, policy: ACTPolicy) -> None:
        super().__init__()
        self.policy = policy.eval()

    def forward(self, state_hist: torch.Tensor, images: torch.Tensor) -> torch.Tensor:
        return self.policy.predict_physical(state=state_hist, images=images)


def _verify_checkpoint_digest(
    checkpoint_path: Path, expected_sha256: str | None = None
) -> str:
    actual = file_sha256(checkpoint_path)
    if expected_sha256 is not None and actual != expected_sha256:
        raise ValueError(
            f"Checkpoint SHA-256 mismatch: expected {expected_sha256}, got {actual}"
        )
    sidecar = checkpoint_path.with_name(checkpoint_path.name + ".sha256")
    if sidecar.is_file():
        sidecar_digest = sidecar.read_text(encoding="utf-8").strip().split()[0]
        if actual != sidecar_digest:
            raise ValueError(
                f"Checkpoint SHA-256 mismatch against sidecar {sidecar.name}"
            )
    return actual


def export_policy_bundle(
    checkpoint_path: Path,
    output_dir: Path,
    *,
    export_format: str = "torchscript",
    device: str = "cpu",
    benchmark_iters: int = 20,
    warmup_iters: int = 5,
    expected_sha256: str | None = None,
    parity_atol: float = 1e-5,
) -> dict[str, Any]:
    """Verify checkpoint, export TorchScript/ONNX, check parity, and benchmark latency."""
    if export_format not in ("torchscript", "onnx", "both"):
        raise ValueError("export_format must be 'torchscript', 'onnx', or 'both'")
    if export_format in ("onnx", "both") and importlib.util.find_spec("onnx") is None:
        raise RuntimeError(
            "Optional dependency 'onnx' is not installed. "
            "ONNX is intentionally excluded from python/pyproject.toml; "
            "use '--format torchscript' or install 'onnx' in an export environment."
        )

    checkpoint_path = Path(checkpoint_path).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    ckpt_sha256 = _verify_checkpoint_digest(checkpoint_path, expected_sha256)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    raw_camera_keys = list(checkpoint["config"].get("camera_keys", []))
    cfg = ACTConfig(**checkpoint["config"])
    cfg.device = device
    cfg.validate()

    policy = ACTPolicy(cfg, load_pretrained_weights=False).to(device)
    aligned_sd = align_camera_state_dict(
        checkpoint["model_state_dict"], raw_camera_keys, cfg.camera_keys
    )
    policy.load_state_dict(aligned_sd, strict=True)
    ckpt_action_unit = checkpoint.get("action_unit")
    if ckpt_action_unit in ("degree", "radian") and policy.angle_unit is None:
        policy.set_angle_unit(ckpt_action_unit)
    policy.eval()

    wrapper = ACTExportWrapper(policy).to(device).eval()
    torch.manual_seed(cfg.seed)
    dummy_state = torch.randn(
        1, cfg.state_dim * cfg.state_history_steps, device=device, dtype=torch.float32
    )
    dummy_images = torch.randn(
        1, len(cfg.camera_keys), 3, *cfg.image_size, device=device, dtype=torch.float32
    )

    with torch.no_grad():
        eager_out = wrapper(dummy_state, dummy_images)

    ts_path: Path | None = None
    ts_sha256: str | None = None
    max_abs_diff: float | None = None
    timings_ms: list[float] = []

    if export_format in ("torchscript", "both"):
        with torch.no_grad():
            traced = torch.jit.trace(wrapper, (dummy_state, dummy_images))
        ts_path = output_dir / "act_policy_exported.pt"
        traced.save(str(ts_path))
        ts_sha256 = file_sha256(ts_path)
        (output_dir / "act_policy_exported.pt.sha256").write_text(
            ts_sha256, encoding="utf-8"
        )

        reloaded_ts = torch.jit.load(str(ts_path), map_location=device)
        reloaded_ts.eval()
        with torch.no_grad():
            ts_out = reloaded_ts(dummy_state, dummy_images)
        max_abs_diff = float(torch.max(torch.abs(eager_out - ts_out)).item())
        if not np.isfinite(max_abs_diff) or max_abs_diff > parity_atol:
            raise ValueError(
                f"TorchScript numerical parity check failed: max_abs_diff={max_abs_diff} > {parity_atol}"
            )

        with torch.no_grad():
            for _ in range(max(0, warmup_iters)):
                _ = reloaded_ts(dummy_state, dummy_images)
            for _ in range(max(1, benchmark_iters)):
                t0 = time.perf_counter()
                _ = reloaded_ts(dummy_state, dummy_images)
                if device.startswith("cuda") and torch.cuda.is_available():
                    torch.cuda.synchronize()
                timings_ms.append((time.perf_counter() - t0) * 1000.0)
    else:
        with torch.no_grad():
            for _ in range(max(0, warmup_iters)):
                _ = wrapper(dummy_state, dummy_images)
            for _ in range(max(1, benchmark_iters)):
                t0 = time.perf_counter()
                _ = wrapper(dummy_state, dummy_images)
                timings_ms.append((time.perf_counter() - t0) * 1000.0)

    onnx_path: Path | None = None
    onnx_sha256: str | None = None
    if export_format in ("onnx", "both"):
        onnx_path = output_dir / "act_policy_exported.onnx"
        torch.onnx.export(
            wrapper,
            (dummy_state, dummy_images),
            str(onnx_path),
            input_names=["state_hist", "images"],
            output_names=["action_chunk"],
            opset_version=17,
        )
        onnx_sha256 = file_sha256(onnx_path)
        (output_dir / "act_policy_exported.onnx.sha256").write_text(
            onnx_sha256, encoding="utf-8"
        )

    arr_ms = np.asarray(timings_ms, dtype=np.float64)
    p50_ms = float(np.percentile(arr_ms, 50))
    p95_ms = float(np.percentile(arr_ms, 95))
    p99_ms = float(np.percentile(arr_ms, 99))
    tick_budget_ms = 1000.0 / float(cfg.control_hz)

    manifest = {
        "export_version": 1,
        "acceptance_status": "NOT_VERIFIED_PHYSICAL",
        "production_acceptance": "NOT_VERIFIED",
        "software_only": True,
        "export_format": export_format,
        "device": device,
        "source_checkpoint_path": str(checkpoint_path),
        "source_checkpoint_sha256": ckpt_sha256,
        "state_unit": checkpoint.get("state_unit"),
        "action_unit": ckpt_action_unit,
        "dataset_codebase_version": checkpoint.get("dataset_codebase_version"),
        "torchscript_path": str(ts_path) if ts_path else None,
        "torchscript_sha256": ts_sha256,
        "onnx_path": str(onnx_path) if onnx_path else None,
        "onnx_sha256": onnx_sha256,
        "parity": {
            "max_abs_diff": max_abs_diff,
            "atol": parity_atol,
            "passed": max_abs_diff <= parity_atol if max_abs_diff is not None else None,
        },
        "latency_ms": {
            "warmup_iters": warmup_iters,
            "benchmark_iters": benchmark_iters,
            "p50_ms": p50_ms,
            "p95_ms": p95_ms,
            "p99_ms": p99_ms,
            "control_hz": float(cfg.control_hz),
            "tick_budget_ms": tick_budget_ms,
            "query_stride": int(cfg.query_stride),
            "execution_delay_steps": int(cfg.execution_delay_steps),
            "p50_amortized_ms_per_tick": p50_ms / float(cfg.query_stride),
            "p95_amortized_ms_per_tick": p95_ms / float(cfg.query_stride),
        },
        "config": cfg.to_dict(),
        "provenance": execution_provenance(),
    }

    (output_dir / "export_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    md_lines = [
        "# C11 Policy Export Manifest",
        "",
        f"- **Acceptance Status:** `{manifest['acceptance_status']}`",
        f"- **Production Acceptance:** `{manifest['production_acceptance']}`",
        f"- **Source Checkpoint SHA-256:** `{ckpt_sha256}`",
        f"- **Units (`state_unit` / `action_unit`):** `{checkpoint.get('state_unit')}` / `{ckpt_action_unit}`",
        f"- **Dataset Codebase Version:** `{checkpoint.get('dataset_codebase_version')}`",
        f"- **TorchScript SHA-256:** `{ts_sha256}`",
        f"- **Numerical Parity (`max_abs_diff`):** `{max_abs_diff}` (atol={parity_atol})",
        f"- **Latency (`p50 / p95 / p99` ms):** `{p50_ms:.3f} / {p95_ms:.3f} / {p99_ms:.3f}`",
        f"- **Tick Budget ({cfg.control_hz} Hz):** `{tick_budget_ms:.3f} ms` (query_stride={cfg.query_stride}, amortized p50={p50_ms / cfg.query_stride:.3f} ms/tick)",
        "",
    ]
    (output_dir / "export_manifest.md").write_text(
        "\n".join(md_lines), encoding="utf-8"
    )
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--format",
        dest="export_format",
        choices=["torchscript", "onnx", "both"],
        default="torchscript",
    )
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--benchmark-iters", type=int, default=20)
    parser.add_argument("--warmup-iters", type=int, default=5)
    parser.add_argument("--expected-sha256", type=str, default=None)
    args = parser.parse_args(argv)

    try:
        manifest = export_policy_bundle(
            args.checkpoint,
            args.output_dir,
            export_format=args.export_format,
            device=args.device,
            benchmark_iters=args.benchmark_iters,
            warmup_iters=args.warmup_iters,
            expected_sha256=args.expected_sha256,
        )
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 3
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Export failed: {exc}", file=sys.stderr)
        return 1

    print(
        f"Exported {args.export_format} bundle to {args.output_dir} "
        f"(max_abs_diff={manifest['parity']['max_abs_diff']}, NOT_VERIFIED_PHYSICAL)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
