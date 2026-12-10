# SPDX-License-Identifier: MIT
"""Execution evidence from actual bytes/environment; no acceptance promotion."""

import importlib.metadata
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from .inputs import file_sha256, json_sha256


def execution_provenance():
    root = Path(__file__).resolve().parents[3]

    def git(*args):
        process = subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, check=False
        )
        return process.stdout.strip() if process.returncode == 0 else "unknown"

    packages = {}
    for name in (
        "torch",
        "torchvision",
        "pyarrow",
        "opencv-python-headless",
        "lerobot",
    ):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    sources = {
        str(p.relative_to(root)): file_sha256(p)
        for p in sorted((root / "python/oa_embodied_ai").rglob("*.py"))
    }
    return {
        "git_commit": git("rev-parse", "HEAD"),
        "source_tree_clean": not bool(
            git("status", "--porcelain", "--untracked-files=all")
        ),
        "source_files_sha256": sources,
        "source_sha256": json_sha256(sources),
        "python_version": sys.version.split()[0],
        "dependencies": packages,
        "model_implementation": "custom ACT-like CVAE/ResNet18; upstream LeRobot compatibility NOT_VERIFIED",
    }


def write_report(path, report):
    """JSON and Markdown share one status source."""
    path = Path(path)
    path.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    path.with_suffix(".md").write_text(
        "# C11 software execution evidence\n\n"
        f"Acceptance: **{report['acceptance_status']}**\n\n"
        f"Production acceptance: **{report['production_acceptance']}**\n\n"
        "Offline metrics are prediction errors. Physical operation is NOT_VERIFIED.\n\n"
        "```json\n"
        + json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
        + "\n```\n",
        encoding="utf-8",
    )


def build_model_card(
    *,
    checkpoint_sha256: str,
    config: dict[str, Any],
    gate_evidence: dict[str, Any],
    provenance: dict[str, Any],
    train_episodes: list[int],
    val_episodes: list[int],
    normalization_stats: dict[str, Any] | None = None,
    training_metrics: dict[str, Any] | None = None,
    offline_metrics: dict[str, Any] | None = None,
    robot_configuration_hash: str | None = None,
    state_unit: str | None = None,
    action_unit: str | None = None,
    dataset_codebase_version: str | None = None,
) -> dict[str, Any]:
    """Assemble an auditable C11 model card with explicit NOT_VERIFIED boundaries."""
    manifest = gate_evidence.get("input_manifest", {})
    return {
        "card_version": 1,
        "provenance": {
            "git_commit": provenance.get("git_commit", "unknown"),
            "checkpoint_sha256": checkpoint_sha256,
            "input_manifest_sha256": gate_evidence.get("input_manifest_sha256"),
            "dataset_id": manifest.get("dataset_id"),
            "dataset_revision": manifest.get("dataset_revision"),
            "dataset_codebase_version": dataset_codebase_version,
            "robot_configuration_hash": robot_configuration_hash,
            "profile": config.get("profile"),
            "schema_revision": config.get("schema_revision"),
            "state_unit": state_unit,
            "action_unit": action_unit,
            "expected_camera_keys": config.get("expected_camera_keys"),
            "control_hz": config.get("control_hz"),
            "action_mode": config.get("action_mode"),
            "action_head": config.get("action_head"),
        },
        "splits": {
            "train_episodes": list(train_episodes),
            "val_episodes": list(val_episodes),
            "num_train_episodes": len(train_episodes),
            "num_val_episodes": len(val_episodes),
        },
        "normalization": normalization_stats,
        "training_metrics": training_metrics,
        "offline_metrics": offline_metrics,
        "governance": {
            "acceptance_status": "NOT_VERIFIED_PHYSICAL",
            "production_acceptance": "NOT_VERIFIED",
            "closed_loop_rollouts": 0,
            "not_verified": [
                "Physical robot actuation and hardware safety acceptance",
                "Closed-loop MuJoCo/Gazebo rollout task success (0 rollouts executed)",
                "Upstream LeRobot runtime parity (unpinned experimental custom ACT)",
                "Real-time Jetson Orin NX 8 GB on-device inference latency",
            ],
        },
    }


def write_model_card(output_dir: Path, card: dict[str, Any]) -> tuple[Path, Path]:
    """Write model_card.json and model_card.md into output_dir."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "model_card.json"
    md_path = output_dir / "model_card.md"
    json_path.write_text(
        json.dumps(card, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    prov = card["provenance"]
    gov = card["governance"]
    splits = card["splits"]
    md_lines = [
        "# C11 Model Card",
        "",
        f"- **Acceptance Status:** `{gov['acceptance_status']}`",
        f"- **Production Acceptance:** `{gov['production_acceptance']}`",
        f"- **Closed-Loop Rollouts:** `{gov['closed_loop_rollouts']}`",
        f"- **Profile:** `{prov['profile']}` (`{prov['schema_revision']}`)",
        f"- **Units (`state_unit` / `action_unit`):** `{prov.get('state_unit')}` / `{prov.get('action_unit')}`",
        f"- **Dataset Codebase Version:** `{prov.get('dataset_codebase_version')}`",
        f"- **Checkpoint SHA-256:** `{prov['checkpoint_sha256']}`",
        f"- **Input Manifest SHA-256:** `{prov['input_manifest_sha256']}`",
        f"- **Robot Configuration Hash:** `{prov['robot_configuration_hash']}`",
        f"- **Git Commit:** `{prov['git_commit']}`",
        f"- **Control Hz / Action Mode / Head:** `{prov['control_hz']}` / `{prov['action_mode']}` / `{prov['action_head']}`",
        f"- **Train Episodes ({splits['num_train_episodes']}):** `{splits['train_episodes']}`",
        f"- **Val Episodes ({splits['num_val_episodes']}):** `{splits['val_episodes']}`",
        "",
        "## Not Verified",
        "",
        *[f"- {item}" for item in gov["not_verified"]],
        "",
        "## Full Structured Card",
        "",
        "```json",
        json.dumps(card, indent=2, sort_keys=True, allow_nan=False),
        "```",
        "",
    ]
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    return json_path, md_path
