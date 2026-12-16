# SPDX-License-Identifier: MIT
"""Fresh native C10 QA followed by the canonical fail-closed decision API."""

import gc
import logging
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from ..dataset_qa import episode as c10
from ..dataset_qa import training_readiness
from ..dataset_qa.contract import C9_SCHEMA_SHA256
from ..dataset_qa.handoff import REQUIRED_CHECKS
from ..dataset_qa.strict_io import load_data
from .config import get_profile_config
from .inputs import assert_unchanged, file_sha256, json_sha256, load_input_manifest

LOG = logging.getLogger("oa-c11-gate")


class TrainingBlockedError(Exception):
    """No training authorization; CLI exit code 2."""

    def __init__(
        self,
        message="Training gate is CLOSED: dataset failed quality verification.",
        exit_code=2,
    ):
        super().__init__(message)
        self.message = message
        self.exit_code = self.code = exit_code


class _BatchedQAReportConflict(ValueError):
    """Direct ValueError raised when monolithic qa_report_path conflicts with batching."""


@dataclass
class GateStatus:
    training_ready: bool
    quality_status: str
    source_profile: str
    qa_report: dict
    reasons: list = field(default_factory=list)
    is_synthetic_override: bool = False
    input_manifest: dict = field(default_factory=dict)
    decision: dict = field(default_factory=dict)
    report_sha256: str = ""

    def __getitem__(self, key):
        return getattr(self, key)


def _synthetic_testing_ready(report, manifest):
    """Permit ONLY the real-episode and unmeasured-calibration exceptions; never
    manufacture a C10 PASS.

    This is software-test execution permission, separate from canonical training
    readiness. Every other diagnostic must be present and PASS. A C10_CALIBRATION
    finding may be NOT_VERIFIED only when its residual says `not_measured`
    (simulated cameras); a missing calibration artifact, or a measured residual
    without reviewed criteria, still blocks.
    """
    findings, episodes = report.get("findings"), report.get("episodes")
    if (
        report.get("report_version") != 1
        or type(report.get("report_version")) is not int
        or report.get("status") != "NOT_VERIFIED"
        or type(report.get("exit_code")) is not int
        or report["exit_code"] != 2
        or report.get("training_ready") is not False
        or not isinstance(findings, list)
        or not findings
        or not isinstance(episodes, list)
        or not episodes
    ):
        return False
    provenance = report.get("provenance", {})
    policy = provenance.get("policy", {})
    if (
        provenance.get("c9_contract", {}).get("sha256") != C9_SCHEMA_SHA256
        or policy.get("approved") is not True
        or not all(
            isinstance(policy.get(k), str) and policy[k].strip()
            for k in ("id", "evidence", "sha256")
        )
    ):
        return False
    global_checks: set[str] = set()
    episode_checks: dict[int, set[str]] = {}
    real_episode_seen: set[int] = set()
    for finding in findings:
        if (
            not isinstance(finding, dict)
            or not isinstance(finding.get("check_id"), str)
            or (
                finding.get("episode") is not None
                and type(finding["episode"]) is not int
            )
        ):
            return False
        check_id = finding["check_id"]
        if check_id == "C10_REAL_EPISODE":
            if (
                finding.get("status") != "NOT_VERIFIED"
                or finding.get("observed") != "synthetic"
            ):
                return False
        elif check_id == "C10_CALIBRATION":
            # Simulated cameras: residual not measured. Stays NOT_VERIFIED in C10, never PASS
            if finding.get("status") != "PASS" and (
                finding.get("status") != "NOT_VERIFIED"
                or not isinstance(finding.get("observed"), dict)
                or finding["observed"].get("status") != "not_measured"
            ):
                return False
        elif finding.get("status") != "PASS":
            return False
        ep_id = finding.get("episode")
        if ep_id is None:
            global_checks.add(check_id)
        else:
            episode_checks.setdefault(ep_id, set()).add(check_id)
            if check_id == "C10_REAL_EPISODE":
                real_episode_seen.add(ep_id)
    actual = [e.get("episode_index") if isinstance(e, dict) else None for e in episodes]
    if any(type(i) is not int for i in actual) or sorted(actual) != sorted(
        manifest["episode_indices"]
    ):
        return False
    for episode in episodes:
        binding = episode.get("binding", {})
        ep_idx = episode["episode_index"]
        if (
            episode.get("status") != "NOT_VERIFIED"
            or episode.get("data_origin") != "synthetic"
            or binding.get("dataset_id") != manifest["dataset_id"]
            or binding.get("dataset_revision") != manifest["dataset_revision"]
            or binding.get("episode_index") != ep_idx
        ):
            return False
        if REQUIRED_CHECKS - (global_checks | episode_checks.get(ep_idx, set())):
            return False
        if ep_idx not in real_episode_seen:
            return False
    return True


def _expected_checker_sha256() -> dict[str, str]:
    return {
        name: file_sha256(Path(c10.__file__).parent / name)
        for name in (
            "episode.py",
            "semantics.py",
            "strict_io.py",
            "contract.py",
            "handoff.py",
            "video.py",
            "cache.py",
        )
    }


def _manifest_sidecar_sha(manifest: dict, sidecar_path: str) -> str | None:
    sidecar_posix = Path(sidecar_path).as_posix()
    return manifest["files_sha256"].get(
        sidecar_posix, manifest["files_sha256"].get(sidecar_path)
    )


def _validate_report_and_episodes(
    report: dict,
    manifest: dict,
    expected_checker: dict[str, str],
    source_profile: str,
) -> None:
    provenance = report["provenance"]
    if provenance["policy"]["sha256"] != manifest["policy_sha256"]:
        raise ValueError("C10 policy provenance mismatch")
    if provenance.get("checker_files_sha256") != expected_checker:
        raise ValueError("C10 checker provenance mismatch")
    for episode in report["episodes"]:
        sidecar = episode["sidecar"]
        if sidecar["sha256"] != _manifest_sidecar_sha(manifest, sidecar["path"]):
            raise ValueError("C10 sidecar provenance mismatch")
        if episode["data_origin"] != manifest["data_origin"]:
            raise ValueError("C10 origin contradicts trusted input origin")
    if report.get("quality_status", report["status"]) != report["status"]:
        raise ValueError("Contradictory report status")
    if report.get("production_acceptance") != "NOT_VERIFIED":
        raise ValueError("Unexpected C10 production acceptance status")
    if report.get("source_profile", source_profile) != source_profile:
        raise ValueError("Report label contradicts input origin")
    if any(
        f.get("status") == "PASS" and f.get("severity", "INFO") != "INFO"
        for f in report["findings"]
    ):
        raise ValueError("Contradictory finding severity")


def _verify_training_gate_batched(
    root: Path,
    manifest: dict,
    policy_path,
    *,
    allow_synthetic_override: bool,
    check_kwargs: dict,
    qa_batch_size: int,
) -> GateStatus:
    expected_indices = list(manifest["episode_indices"])
    if (
        not expected_indices
        or any(type(i) is not int or i < 0 for i in expected_indices)
        or len(set(expected_indices)) != len(expected_indices)
    ):
        raise ValueError("expected episode selection is empty or invalid")
    ordered_indices = sorted(expected_indices)
    batches = [
        ordered_indices[i : i + qa_batch_size]
        for i in range(0, len(ordered_indices), qa_batch_size)
    ]

    expected_checker = _expected_checker_sha256()
    synthetic = manifest["data_origin"] == "synthetic"
    source_profile = "SYNTHETIC" if synthetic else "ROBOT"

    first_provenance = None
    first_global_findings = None
    all_episodes: list[dict] = []
    non_pass_findings: list[dict] = []
    status_counts: Counter[str] = Counter()
    batch_digests: list[dict] = []
    all_reasons: set[str] = set()
    any_rejected = False
    any_not_verified = False
    all_training_ready = True

    for batch_idx, batch_indices in enumerate(batches):
        batch_report = c10.check_dataset(
            root, Path(policy_path), batch_indices, **check_kwargs
        )
        assert_unchanged(root, manifest, policy_path)
        batch_decision = training_readiness(
            batch_report,
            dataset_id=manifest["dataset_id"],
            dataset_revision=manifest["dataset_revision"],
            episode_indices=batch_indices,
        )
        _validate_report_and_episodes(
            batch_report, manifest, expected_checker, source_profile
        )
        provenance = batch_report["provenance"]
        if batch_idx == 0:
            first_provenance = provenance
        elif provenance != first_provenance:
            raise ValueError("C10 provenance drifted across QA batches")

        batch_manifest = {**manifest, "episode_indices": list(batch_indices)}
        if synthetic:
            if not allow_synthetic_override or not _synthetic_testing_ready(
                batch_report, batch_manifest
            ):
                raise ValueError(
                    "Synthetic testing requires complete QA except real-episode evidence"
                    " and unmeasured simulated-camera calibration"
                )
        elif not batch_decision["training_ready"]:
            raise ValueError("; ".join(batch_decision["reasons"]))

        batch_digests.append(
            {
                "episode_indices": list(batch_indices),
                "sha256": json_sha256(batch_report),
            }
        )
        batch_global = [f for f in batch_report["findings"] if f.get("episode") is None]
        batch_ep = [f for f in batch_report["findings"] if f.get("episode") is not None]
        if batch_idx == 0:
            first_global_findings = batch_global
            for finding in batch_global:
                status_counts[finding["status"]] += 1
                if finding.get("status") != "PASS":
                    non_pass_findings.append(finding)
        elif batch_global != first_global_findings:
            raise ValueError("Global C10 metadata findings drifted across QA batches")

        for finding in batch_ep:
            status_counts[finding["status"]] += 1
            if finding.get("status") != "PASS":
                non_pass_findings.append(finding)

        all_episodes.extend(batch_report["episodes"])
        all_reasons.update(batch_decision["reasons"])
        all_training_ready = all_training_ready and bool(
            batch_decision["training_ready"]
        )
        if batch_decision["status"] == "REJECT":
            any_rejected = True
        elif batch_decision["status"] == "NOT_VERIFIED":
            any_not_verified = True

        del batch_report
        gc.collect()

    if synthetic:
        LOG.warning("Synthetic software test only; canonical C10 remains NOT_VERIFIED")

    agg_status = (
        "REJECT" if any_rejected else "NOT_VERIFIED" if any_not_verified else "PASS"
    )
    decision = {
        "training_ready": all_training_ready,
        "status": agg_status,
        "reasons": sorted(all_reasons),
    }
    metrics: dict = {
        "episodes_checked": len(all_episodes),
        "findings_by_status": dict(sorted(status_counts.items())),
    }
    skews = [
        value["value"]
        for episode in all_episodes
        for value in episode.get("metrics", {}).get("inter_observation_skew_ns", [])
    ]
    if skews:
        metrics["inter_observation_skew_ns"] = {
            "measured_frames": len(skews),
            "min": min(skews),
            "max": max(skews),
        }
    coverage = [
        episode["metrics"]["native_frame_coverage"]
        for episode in all_episodes
        if "native_frame_coverage" in episode.get("metrics", {})
    ]
    if coverage:
        metrics["native_frame_coverage"] = {
            "episodes_measured": len(coverage),
            "native_frames_loaded": sum(c["native_frames_loaded"] for c in coverage),
            "covered_native_frames": sum(c["covered_native_frames"] for c in coverage),
        }

    report_sha256 = json_sha256(
        {
            "batched_qa": True,
            "qa_batch_size": qa_batch_size,
            "batches": batch_digests,
        }
    )
    compact_report = {
        "report_version": 1,
        "status": agg_status,
        "exit_code": {"PASS": 0, "REJECT": 1, "NOT_VERIFIED": 2}[agg_status],
        "training_ready": all_training_ready,
        "production_acceptance": "NOT_VERIFIED",
        "findings": non_pass_findings,
        "episodes": all_episodes,
        "provenance": first_provenance,
        "metrics": metrics,
        "batch_summary": {
            "qa_batch_size": qa_batch_size,
            "num_batches": len(batch_digests),
            "batch_digests": batch_digests,
        },
    }
    return GateStatus(
        training_ready=decision["training_ready"],
        quality_status=decision["status"],
        source_profile=source_profile,
        qa_report=compact_report,
        reasons=decision["reasons"],
        is_synthetic_override=synthetic,
        input_manifest=manifest,
        decision=decision,
        report_sha256=report_sha256,
    )


def verify_training_gate(
    dataset_path,
    qa_report_path=None,
    allow_synthetic_override=False,
    *,
    input_manifest_path=None,
    policy_path=None,
    workers: int = 1,
    qa_batch_size: int | None = 25,
):
    """Rerun C10 on the independently bound snapshot and exact selection.

    An optional old report is only a strict comparison artifact, never a gate
    substitute. No automatic discovery in the dataset or working directory.
    """
    if not isinstance(workers, int) or isinstance(workers, bool) or workers < 1:
        raise ValueError("workers must be a positive integer")
    if qa_batch_size is not None and (
        not isinstance(qa_batch_size, int)
        or isinstance(qa_batch_size, bool)
        or qa_batch_size < 1
    ):
        raise ValueError("qa_batch_size must be a positive integer or None")
    try:
        if input_manifest_path is None or policy_path is None:
            raise ValueError("Explicit input manifest and reviewed policy are required")
        root = Path(dataset_path).resolve(strict=True)
        manifest = load_input_manifest(input_manifest_path)
        get_profile_config(manifest["profile"]).validate()
        assert_unchanged(root, manifest, policy_path)
        check_kwargs = {"workers": workers} if workers != 1 else {}
        if (
            qa_batch_size is not None
            and len(manifest["episode_indices"]) > qa_batch_size
        ):
            if qa_report_path is not None:
                raise _BatchedQAReportConflict(
                    "Monolithic --qa-report cannot match batched gate execution; "
                    "omit --qa-report or pass qa_batch_size=None"
                )
            return _verify_training_gate_batched(
                root,
                manifest,
                policy_path,
                allow_synthetic_override=allow_synthetic_override,
                check_kwargs=check_kwargs,
                qa_batch_size=qa_batch_size,
            )
        report = c10.check_dataset(
            root, Path(policy_path), manifest["episode_indices"], **check_kwargs
        )
        assert_unchanged(root, manifest, policy_path)
        decision = training_readiness(
            report,
            dataset_id=manifest["dataset_id"],
            dataset_revision=manifest["dataset_revision"],
            episode_indices=manifest["episode_indices"],
        )
        provenance = report["provenance"]
        if provenance["policy"]["sha256"] != manifest["policy_sha256"]:
            raise ValueError("C10 policy provenance mismatch")
        expected_checker = _expected_checker_sha256()
        if provenance.get("checker_files_sha256") != expected_checker:
            raise ValueError("C10 checker provenance mismatch")
        for episode in report["episodes"]:
            sidecar = episode["sidecar"]
            if sidecar["sha256"] != _manifest_sidecar_sha(manifest, sidecar["path"]):
                raise ValueError("C10 sidecar provenance mismatch")
            if episode["data_origin"] != manifest["data_origin"]:
                raise ValueError("C10 origin contradicts trusted input origin")
        if report.get("quality_status", report["status"]) != report["status"]:
            raise ValueError("Contradictory report status")
        if report.get("production_acceptance") != "NOT_VERIFIED":
            raise ValueError("Unexpected C10 production acceptance status")
        if any(
            f.get("status") == "PASS" and f.get("severity", "INFO") != "INFO"
            for f in report["findings"]
        ):
            raise ValueError("Contradictory finding severity")
        report_sha256 = json_sha256(report)
        if (
            qa_report_path is not None
            and json_sha256(load_data(Path(qa_report_path))) != report_sha256
        ):
            raise ValueError("Supplied QA report differs from fresh native QA")
        synthetic = manifest["data_origin"] == "synthetic"
        source_profile = "SYNTHETIC" if synthetic else "ROBOT"
        if report.get("source_profile", source_profile) != source_profile:
            raise ValueError("Report label contradicts input origin")
        if synthetic:
            if not allow_synthetic_override or not _synthetic_testing_ready(
                report, manifest
            ):
                raise ValueError(
                    "Synthetic testing requires complete QA except real-episode evidence"
                    " and unmeasured simulated-camera calibration"
                )
            LOG.warning(
                "Synthetic software test only; canonical C10 remains NOT_VERIFIED"
            )
        elif not decision["training_ready"]:
            raise ValueError("; ".join(decision["reasons"]))
        return GateStatus(
            training_ready=decision["training_ready"],
            quality_status=decision["status"],
            source_profile=source_profile,
            qa_report=report,
            reasons=decision["reasons"],
            is_synthetic_override=synthetic,
            input_manifest=manifest,
            decision=decision,
            report_sha256=report_sha256,
        )
    except _BatchedQAReportConflict as error:
        raise ValueError(str(error)) from None
    except TrainingBlockedError:
        raise
    except Exception as error:
        raise TrainingBlockedError(f"Training gate is CLOSED: {error}") from error
