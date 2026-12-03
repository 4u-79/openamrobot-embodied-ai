#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Optional decoupled upstream LeRobot ACT parity benchmark tool.

Enforces the exact same C10 pre-flight QA gate and train/val episode partition as
`oa-c11-train` while keeping `lerobot` strictly optional outside `pyproject.toml`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from oa_embodied_ai.training.config import ACTConfig, get_profile_config, load_config
from oa_embodied_ai.training.dataset import (
    find_episode_parquet_files,
    partition_episodes,
)
from oa_embodied_ai.training.evidence import execution_provenance
from oa_embodied_ai.training.gate import TrainingBlockedError, verify_training_gate
from oa_embodied_ai.training.inputs import bound_snapshot, json_sha256


def run_benchmark_scaffold(
    dataset_path: Path,
    *,
    input_manifest_path: Path,
    policy_path: Path,
    config: ACTConfig,
    output_dir: Path,
    allow_synthetic_eval: bool = False,
    dry_run_split: bool = False,
) -> dict[str, Any]:
    """Run C10 gate + identical episode split and check optional LeRobot availability."""
    config.validate()
    dataset_path = Path(dataset_path).resolve()
    output_dir = Path(output_dir).resolve()
    if output_dir.is_relative_to(dataset_path):
        raise TrainingBlockedError("Benchmark output must be outside the dataset")

    with bound_snapshot(dataset_path, input_manifest_path, policy_path) as (
        snapshot,
        policy_copy,
        manifest_copy,
    ):
        gate_status = verify_training_gate(
            dataset_path=snapshot,
            allow_synthetic_override=allow_synthetic_eval,
            input_manifest_path=manifest_copy,
            policy_path=policy_copy,
        )
        if gate_status.input_manifest["profile"] != config.profile:
            raise TrainingBlockedError("Input profile differs from configured profile")
        ep_files = [
            ep
            for ep in find_episode_parquet_files(snapshot)
            if ep.episode_index in gate_status.input_manifest["episode_indices"]
        ]
        _, _, train_indices, val_indices = partition_episodes(
            ep_files, eval_split=config.eval_split, seed=config.seed
        )

    lerobot_spec = importlib.util.find_spec("lerobot")
    lerobot_installed = lerobot_spec is not None
    provenance = execution_provenance()

    report: dict[str, Any] = {
        "benchmark_version": 1,
        "status": "DRY_RUN_SPLIT"
        if dry_run_split
        else ("READY" if lerobot_installed else "LEROBOT_NOT_INSTALLED"),
        "acceptance_status": "NOT_VERIFIED_PHYSICAL",
        "production_acceptance": "NOT_VERIFIED",
        "dry_run_split": bool(dry_run_split),
        "lerobot_installed": lerobot_installed,
        "profile": config.profile,
        "seed": config.seed,
        "eval_split": config.eval_split,
        "train_episodes": train_indices,
        "val_episodes": val_indices,
        "input_manifest_sha256": json_sha256(gate_status.input_manifest),
        "c10_report_sha256": gate_status.report_sha256,
        "comparison": [
            {
                "implementation": "openamrobot_c11_act",
                "installed": True,
                "train_episodes": train_indices,
                "val_episodes": val_indices,
                "val_mae": None,
                "status": "SPLIT_VERIFIED",
            },
            {
                "implementation": "upstream_lerobot_act",
                "installed": lerobot_installed,
                "train_episodes": train_indices,
                "val_episodes": val_indices,
                "val_mae": None,
                "status": "AVAILABLE" if lerobot_installed else "OPTIONAL_UNINSTALLED",
            },
        ],
        "provenance": provenance,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "lerobot_parity_report.json"
    md_path = output_dir / "lerobot_parity_report.md"
    json_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    md_lines = [
        "# C11 vs Upstream LeRobot Parity Benchmark",
        "",
        f"- **Acceptance Status:** `{report['acceptance_status']}`",
        f"- **Production Acceptance:** `{report['production_acceptance']}`",
        f"- **Status:** `{report['status']}`",
        f"- **Profile:** `{report['profile']}` (seed={report['seed']}, eval_split={report['eval_split']})",
        f"- **Train Episodes:** `{train_indices}`",
        f"- **Val Episodes:** `{val_indices}`",
        "",
        "| Implementation | Installed | Status | Val MAE |",
        "| --- | --- | --- | --- |",
        *[
            f"| `{row['implementation']}` | `{row['installed']}` | `{row['status']}` | `{row['val_mae']}` |"
            for row in report["comparison"]
        ],
        "",
    ]
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--eval-split", type=float, default=None)
    parser.add_argument("--allow-synthetic-eval", action="store_true")
    parser.add_argument(
        "--dry-run-split",
        action="store_true",
        help="Verify C10 gate and emit identical train/val split scaffold without requiring lerobot.",
    )
    args = parser.parse_args(argv)

    cfg = (
        load_config(args.config)
        if args.config is not None
        else get_profile_config("lerobot-v0.6.1-bi-openarm-position")
    )
    if args.seed is not None:
        cfg.seed = args.seed
    if args.eval_split is not None:
        cfg.eval_split = args.eval_split

    try:
        report = run_benchmark_scaffold(
            args.dataset_path,
            input_manifest_path=args.input_manifest,
            policy_path=args.policy,
            config=cfg,
            output_dir=args.output_dir,
            allow_synthetic_eval=args.allow_synthetic_eval,
            dry_run_split=args.dry_run_split,
        )
    except TrainingBlockedError as exc:
        print(f"BLOCKED (exit {exc.exit_code}): {exc.message}", file=sys.stderr)
        return exc.exit_code

    if args.dry_run_split:
        print(f"Dry-run split benchmark scaffold written to {args.output_dir}")
        return 0

    if not report["lerobot_installed"]:
        print(
            "Optional dependency 'lerobot' is not installed. "
            "Upstream lerobot is intentionally excluded from python/pyproject.toml "
            "pending an approved release pin. Install an approved lerobot pin in a "
            "separate environment to run full parity benchmarking, or pass --dry-run-split.",
            file=sys.stderr,
        )
        return 3

    print(f"Parity benchmark scaffold completed at {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
