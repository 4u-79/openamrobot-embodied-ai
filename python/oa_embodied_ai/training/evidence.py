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


def _normalize_excused_entry(item: Any) -> dict[str, str]:
    """Normalize a single excused NOT_VERIFIED entry to check_id/observed/label."""
    if isinstance(item, dict):
        check_id = str(item.get("check_id", "")).strip()
        observed = str(item.get("observed", "not_verified")).strip() or "not_verified"
        if not check_id:
            raise ValueError("Excused check dict must include non-empty check_id")
        return {
            "check_id": check_id,
            "observed": observed,
            "label": f"{check_id} ({observed})",
        }
    if isinstance(item, str):
        text = item.strip()
        if ":" in text:
            cid, obs = (part.strip() for part in text.split(":", 1))
        elif "(" in text and text.endswith(")"):
            cid, obs = text.split("(", 1)
            cid, obs = cid.strip(), obs[:-1].strip()
        else:
            cid, obs = text, "not_verified"
        if not cid:
            raise ValueError("Excused check string must include non-empty check_id")
        return {"check_id": cid, "observed": obs, "label": f"{cid} ({obs})"}
    raise TypeError(f"Unsupported excused check entry type: {type(item).__name__}")


def extract_excused_not_verified_checks(
    gate_status: Any = None,
    *,
    qa_report: dict[str, Any] | None = None,
    is_synthetic_override: bool | None = None,
) -> list[dict[str, str]]:
    """Return unique sorted C10 NOT_VERIFIED checks excused under synthetic override."""
    explicit = None
    if gate_status is not None:
        explicit = (
            gate_status.get("excused_not_verified_checks")
            if isinstance(gate_status, dict)
            else getattr(gate_status, "excused_not_verified_checks", None)
        )
    if explicit:
        deduped: dict[tuple[str, str], dict[str, str]] = {}
        for entry in explicit:
            norm = _normalize_excused_entry(entry)
            deduped[(norm["check_id"], norm["observed"])] = norm
        return [deduped[k] for k in sorted(deduped)]

    if is_synthetic_override is None and gate_status is not None:
        is_synthetic_override = bool(
            gate_status.get("is_synthetic_override", False)
            if isinstance(gate_status, dict)
            else getattr(gate_status, "is_synthetic_override", False)
        )
    if not is_synthetic_override:
        return []

    report = qa_report
    if report is None and gate_status is not None:
        report = (
            gate_status.get("qa_report")
            if isinstance(gate_status, dict)
            else getattr(gate_status, "qa_report", None)
        )
    if not isinstance(report, dict):
        return []

    deduped = {}
    for finding in report.get("findings", []):
        if not isinstance(finding, dict) or finding.get("status") != "NOT_VERIFIED":
            continue
        check_id = finding.get("check_id")
        if not isinstance(check_id, str) or not check_id.strip():
            continue
        obs = finding.get("observed")
        if isinstance(obs, dict) and "status" in obs:
            obs_str = str(obs["status"]).strip() or "not_verified"
        elif isinstance(obs, (str, int, float, bool)):
            obs_str = str(obs).strip() or "not_verified"
        else:
            obs_str = "not_verified"
        key = (check_id, obs_str)
        deduped[key] = {
            "check_id": check_id,
            "observed": obs_str,
            "label": f"{check_id} ({obs_str})",
        }
    return [deduped[k] for k in sorted(deduped)]


DEFAULT_EVALUATION_INFERENCE: dict[str, Any] = {
    "query_stride": 1,
    "temporal_agg": True,
    "temporal_agg_k": 0.01,
    "step_time_limit_note": (
        "Temporal ensembling runs the model at every step (56 ms median / 60 ms p95 "
        "per step on reference Mac CPU vs. 33 ms budget at 30 Hz); simulation waits "
        "for the policy, and step time must be measured on the target robot computer "
        "before any physical deployment."
    ),
}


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
    excused_not_verified_checks: list[dict[str, Any]] | None = None,
    c10_policy_id: str | None = None,
    c10_policy_sha256: str | None = None,
    c10_policy_evidence: str | None = None,
    evaluation_inference: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble an auditable C11 model card with explicit NOT_VERIFIED boundaries."""
    manifest = gate_evidence.get("input_manifest", {})
    excused = (
        list(excused_not_verified_checks)
        if excused_not_verified_checks is not None
        else list(gate_evidence.get("excused_not_verified_checks", []))
    )
    return {
        "card_version": 1,
        "provenance": {
            "git_commit": provenance.get("git_commit", "unknown"),
            "checkpoint_sha256": checkpoint_sha256,
            "input_manifest_sha256": gate_evidence.get("input_manifest_sha256"),
            "c10_policy_id": c10_policy_id,
            "c10_policy_sha256": c10_policy_sha256,
            "c10_policy_evidence": c10_policy_evidence,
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
        "evaluation_inference": (
            dict(evaluation_inference)
            if evaluation_inference is not None
            else dict(DEFAULT_EVALUATION_INFERENCE)
        ),
        "governance": {
            "acceptance_status": "NOT_VERIFIED_PHYSICAL",
            "production_acceptance": "NOT_VERIFIED",
            "closed_loop_rollouts": 0,
            "excused_not_verified_checks": excused,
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
    excused_list = gov.get("excused_not_verified_checks", [])
    excused_md = (
        ", ".join(
            f"`{item.get('label', item.get('check_id', ''))}`" for item in excused_list
        )
        if excused_list
        else "`none`"
    )
    md_lines = [
        "# C11 Model Card",
        "",
        f"- **Acceptance Status:** `{gov['acceptance_status']}`",
        f"- **Production Acceptance:** `{gov['production_acceptance']}`",
        f"- **Closed-Loop Rollouts:** `{gov['closed_loop_rollouts']}`",
        f"- **Excused C10 NOT_VERIFIED Checks:** {excused_md}",
        f"- **Profile:** `{prov['profile']}` (`{prov['schema_revision']}`)",
        f"- **Units (`state_unit` / `action_unit`):** `{prov.get('state_unit')}` / `{prov.get('action_unit')}`",
        f"- **Dataset Codebase Version:** `{prov.get('dataset_codebase_version')}`",
        f"- **Checkpoint SHA-256:** `{prov['checkpoint_sha256']}`",
        f"- **Input Manifest SHA-256:** `{prov['input_manifest_sha256']}`",
        f"- **C10 Policy ID:** `{prov.get('c10_policy_id')}`",
        f"- **C10 Policy SHA-256:** `{prov.get('c10_policy_sha256')}`",
        f"- **C10 Policy Evidence:** {prov.get('c10_policy_evidence') or '`none`'}",
        f"- **Robot Configuration Hash:** `{prov['robot_configuration_hash']}`",
        f"- **Git Commit:** `{prov['git_commit']}`",
        f"- **Control Hz / Action Mode / Head:** `{prov['control_hz']}` / `{prov['action_mode']}` / `{prov['action_head']}`",
        f"- **Train Episodes ({splits['num_train_episodes']}):** `{splits['train_episodes']}`",
        f"- **Val Episodes ({splits['num_val_episodes']}):** `{splits['val_episodes']}`",
        "",
        *(
            [
                "## Evaluation Inference",
                "",
                f"- **Query Stride:** `{card['evaluation_inference']['query_stride']}`",
                f"- **Temporal Ensembling (`temporal_agg`):** `{str(bool(card['evaluation_inference']['temporal_agg'])).lower()}` (`temporal_agg_k={card['evaluation_inference']['temporal_agg_k']}`)",
                "- **Step-Time Limit:** "
                + str(card["evaluation_inference"]["step_time_limit_note"]),
                "",
            ]
            if card.get("evaluation_inference")
            else []
        ),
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
