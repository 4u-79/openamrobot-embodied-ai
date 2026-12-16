# SPDX-License-Identifier: MIT
"""Equivalence, fail-closed, linear-scaling, and CLI tests for C11 QA gate batching."""

from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path

import pytest
from oa_embodied_ai.dataset_qa import episode as c10_episode
from oa_embodied_ai.dataset_qa.contract import C9_SCHEMA_SHA256
from oa_embodied_ai.dataset_qa.handoff import REQUIRED_CHECKS
from oa_embodied_ai.evaluation import cli as eval_cli
from oa_embodied_ai.training import cli as training_cli
from oa_embodied_ai.training.config import get_profile_config
from oa_embodied_ai.training.evidence import extract_excused_not_verified_checks
from oa_embodied_ai.training.gate import (
    TrainingBlockedError,
    _synthetic_testing_ready,
    verify_training_gate,
)
from test_c10_perf_equivalence import _build_packed_v3_dataset, _write_manifest

NOT_MEASURED = {
    "status": "not_measured",
    "reason": "camera values from the simulation model; nothing to measure",
}


def _set_unmeasured_calibration(root: Path) -> None:
    for path in sorted((root / "meta/openamrobot/episodes").glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        for stream in data["openamrobot"]["streams"].values():
            if "calibration" in stream:
                stream["calibration"]["residual"] = dict(NOT_MEASURED)
        path.write_text(json.dumps(data), encoding="utf-8")


def _wrap_posix_sidecars(monkeypatch: pytest.MonkeyPatch) -> list[list[int]]:
    seen_batches: list[list[int]] = []
    orig_check_dataset = c10_episode.check_dataset

    def tracked_check_dataset(
        dataset_path, policy_path=None, episode_indices=None, **kwargs
    ):
        seen_batches.append(
            list(episode_indices) if episode_indices is not None else []
        )
        report = orig_check_dataset(
            dataset_path, policy_path, episode_indices, **kwargs
        )
        if os.sep != "/":
            for ep in report.get("episodes", []):
                ep["sidecar"]["path"] = Path(ep["sidecar"]["path"]).as_posix()
        return report

    monkeypatch.setattr(c10_episode, "check_dataset", tracked_check_dataset)
    return seen_batches


def test_batched_vs_single_shot_synthetic_equivalence(tmp_path, monkeypatch):
    root, policy_path = _build_packed_v3_dataset(tmp_path / "ds", num_episodes=5)
    _set_unmeasured_calibration(root)
    manifest_path = _write_manifest(root, policy_path, num_episodes=5)

    seen_batches = _wrap_posix_sidecars(monkeypatch)
    single = verify_training_gate(
        root,
        allow_synthetic_override=True,
        input_manifest_path=manifest_path,
        policy_path=policy_path,
        qa_batch_size=None,
    )
    seen_batches.clear()
    batched = verify_training_gate(
        root,
        allow_synthetic_override=True,
        input_manifest_path=manifest_path,
        policy_path=policy_path,
        qa_batch_size=2,
    )

    assert seen_batches == [[0, 1], [2, 3], [4]]
    assert single.training_ready is batched.training_ready is False
    assert single.quality_status == batched.quality_status == "NOT_VERIFIED"
    assert single.source_profile == batched.source_profile == "SYNTHETIC"
    assert single.is_synthetic_override is batched.is_synthetic_override is True
    assert single.reasons == batched.reasons
    assert single.decision == batched.decision
    assert single.qa_report["episodes"] == batched.qa_report["episodes"]
    assert single.qa_report["metrics"] == batched.qa_report["metrics"]

    expected_non_pass = [
        f for f in single.qa_report["findings"] if f.get("status") != "PASS"
    ]
    assert batched.qa_report["findings"] == expected_non_pass
    assert all(f["status"] != "PASS" for f in batched.qa_report["findings"])
    excused_ids = {f["check_id"] for f in batched.qa_report["findings"]}
    assert {"C10_REAL_EPISODE", "C10_CALIBRATION"} <= excused_ids
    assert batched.qa_report["batch_summary"]["num_batches"] == 3
    assert [
        b["episode_indices"]
        for b in batched.qa_report["batch_summary"]["batch_digests"]
    ] == [[0, 1], [2, 3], [4]]
    assert len(batched.report_sha256) == 64

    single_excused = extract_excused_not_verified_checks(single)
    batched_excused = extract_excused_not_verified_checks(batched)
    assert (
        batched_excused
        == single_excused
        == [
            {
                "check_id": "C10_CALIBRATION",
                "observed": "not_measured",
                "label": "C10_CALIBRATION (not_measured)",
            },
            {
                "check_id": "C10_REAL_EPISODE",
                "observed": "synthetic",
                "label": "C10_REAL_EPISODE (synthetic)",
            },
        ]
    )


@pytest.mark.parametrize("fault", ["calibration_without_criteria", "sidecar_abort"])
def test_tampered_last_batch_fails_closed_equivalently(tmp_path, monkeypatch, fault):
    root, policy_path = _build_packed_v3_dataset(tmp_path / "ds", num_episodes=5)
    ep4_path = root / "meta/openamrobot/episodes/episode-000004.json"
    ep4_orig = json.loads(ep4_path.read_text(encoding="utf-8"))
    _set_unmeasured_calibration(root)

    if fault == "calibration_without_criteria":
        # Keep episodes 0..3 unmeasured; restore measured residual only on episode 4
        # (the last batch) while removing calibration criteria from policy.
        ep4_path.write_text(json.dumps(ep4_orig), encoding="utf-8")
        policy_data = json.loads(policy_path.read_text(encoding="utf-8"))
        policy_data["calibration"] = {}
        policy_path.write_text(json.dumps(policy_data), encoding="utf-8")
    else:
        ep4 = json.loads(ep4_path.read_text(encoding="utf-8"))
        ep4["openamrobot"]["outcome"]["status"] = "success"
        ep4["openamrobot"]["events"][0]["type"] = "abort"
        ep4_path.write_text(json.dumps(ep4), encoding="utf-8")

    manifest_path = _write_manifest(root, policy_path, num_episodes=5)
    _wrap_posix_sidecars(monkeypatch)

    for batch_size in (None, 2):
        with pytest.raises(TrainingBlockedError):
            verify_training_gate(
                root,
                allow_synthetic_override=True,
                input_manifest_path=manifest_path,
                policy_path=policy_path,
                qa_batch_size=batch_size,
            )


def test_batched_provenance_drift_fails_closed(tmp_path, monkeypatch):
    root, policy_path = _build_packed_v3_dataset(tmp_path / "ds", num_episodes=5)
    _set_unmeasured_calibration(root)
    manifest_path = _write_manifest(root, policy_path, num_episodes=5)

    orig_check_dataset = c10_episode.check_dataset
    call_count = 0

    def drifting_check_dataset(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        report = orig_check_dataset(*args, **kwargs)
        if os.sep != "/":
            for ep in report.get("episodes", []):
                ep["sidecar"]["path"] = Path(ep["sidecar"]["path"]).as_posix()
        if call_count == 2:
            report = deepcopy(report)
            report["provenance"]["policy"]["id"] = "drifted-policy-id"
        return report

    monkeypatch.setattr(c10_episode, "check_dataset", drifting_check_dataset)
    with pytest.raises(TrainingBlockedError, match="provenance drifted"):
        verify_training_gate(
            root,
            allow_synthetic_override=True,
            input_manifest_path=manifest_path,
            policy_path=policy_path,
            qa_batch_size=2,
        )


def test_monolithic_qa_report_fails_closed_in_batched_mode(tmp_path, monkeypatch):
    root, policy_path = _build_packed_v3_dataset(tmp_path / "ds", num_episodes=5)
    _set_unmeasured_calibration(root)
    manifest_path = _write_manifest(root, policy_path, num_episodes=5)

    _wrap_posix_sidecars(monkeypatch)
    single = verify_training_gate(
        root,
        allow_synthetic_override=True,
        input_manifest_path=manifest_path,
        policy_path=policy_path,
        qa_batch_size=None,
    )
    qa_report_path = tmp_path / "monolithic_c10_report.json"
    qa_report_path.write_text(json.dumps(single.qa_report), encoding="utf-8")

    # Fast paths (qa_batch_size=None or qa_batch_size >= num_episodes) accept matching report
    for fast_batch_size in (None, 10):
        status = verify_training_gate(
            root,
            qa_report_path=qa_report_path,
            allow_synthetic_override=True,
            input_manifest_path=manifest_path,
            policy_path=policy_path,
            qa_batch_size=fast_batch_size,
        )
        assert status.report_sha256 == single.report_sha256

    # Batched execution refuses monolithic --qa-report with ValueError
    with pytest.raises(ValueError, match="Monolithic --qa-report"):
        verify_training_gate(
            root,
            qa_report_path=qa_report_path,
            allow_synthetic_override=True,
            input_manifest_path=manifest_path,
            policy_path=policy_path,
            qa_batch_size=2,
        )


@pytest.mark.parametrize("bad_batch_size", [0, -1, True, False, "25", 2.5])
def test_invalid_qa_batch_size_fails_closed(tmp_path, bad_batch_size):
    root, policy_path = _build_packed_v3_dataset(tmp_path / "ds", num_episodes=2)
    manifest_path = _write_manifest(root, policy_path, num_episodes=2)

    with pytest.raises(ValueError, match="qa_batch_size"):
        verify_training_gate(
            root,
            allow_synthetic_override=True,
            input_manifest_path=manifest_path,
            policy_path=policy_path,
            qa_batch_size=bad_batch_size,
        )


def _synthetic_report_template(num_episodes: int) -> tuple[dict, dict]:
    manifest = {
        "dataset_id": "scale-ds",
        "dataset_revision": "v1",
        "episode_indices": list(range(num_episodes)),
    }
    findings = [
        {"check_id": "C10_NATIVE_METADATA", "status": "PASS", "episode": None},
    ]
    episodes = []
    other_checks = sorted(REQUIRED_CHECKS - {"C10_REAL_EPISODE", "C10_CALIBRATION"})
    for ep_idx in range(num_episodes):
        episodes.append(
            {
                "episode_index": ep_idx,
                "status": "NOT_VERIFIED",
                "data_origin": "synthetic",
                "binding": {
                    "dataset_id": "scale-ds",
                    "dataset_revision": "v1",
                    "episode_index": ep_idx,
                },
            }
        )
        findings.append(
            {
                "check_id": "C10_REAL_EPISODE",
                "status": "NOT_VERIFIED",
                "observed": "synthetic",
                "episode": ep_idx,
            }
        )
        findings.append(
            {
                "check_id": "C10_CALIBRATION",
                "status": "NOT_VERIFIED",
                "observed": {"status": "not_measured"},
                "episode": ep_idx,
            }
        )
        for cid in other_checks:
            findings.append({"check_id": cid, "status": "PASS", "episode": ep_idx})
    report = {
        "report_version": 1,
        "status": "NOT_VERIFIED",
        "exit_code": 2,
        "training_ready": False,
        "provenance": {
            "c9_contract": {"sha256": C9_SCHEMA_SHA256},
            "policy": {
                "approved": True,
                "id": "p1",
                "evidence": "test",
                "sha256": "abc",
            },
        },
        "findings": findings,
        "episodes": episodes,
    }
    return report, manifest


def test_synthetic_testing_ready_linear_and_fail_closed():
    report, manifest = _synthetic_report_template(300)
    # Add extra PASS findings so total findings exceed 15,000
    for ep_idx in range(300):
        for _ in range(40):
            report["findings"].append(
                {"check_id": "C10_VIDEO", "status": "PASS", "episode": ep_idx}
            )
    assert len(report["findings"]) > 15000

    t0 = time.perf_counter()
    assert _synthetic_testing_ready(report, manifest) is True
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0

    # Fail-closed edge cases
    small_report, small_manifest = _synthetic_report_template(2)

    missing_real = deepcopy(small_report)
    missing_real["findings"] = [
        f
        for f in missing_real["findings"]
        if not (f["check_id"] == "C10_REAL_EPISODE" and f["episode"] == 1)
    ]
    assert _synthetic_testing_ready(missing_real, small_manifest) is False

    missing_diag = deepcopy(small_report)
    missing_diag["findings"] = [
        f
        for f in missing_diag["findings"]
        if not (f["check_id"] == "C10_VIDEO" and f["episode"] == 0)
    ]
    assert _synthetic_testing_ready(missing_diag, small_manifest) is False

    measured_cal = deepcopy(small_report)
    for f in measured_cal["findings"]:
        if f["check_id"] == "C10_CALIBRATION" and f["episode"] == 0:
            f["observed"] = {"status": "measured", "value": 0.25}
    assert _synthetic_testing_ready(measured_cal, small_manifest) is False

    bad_ep_type = deepcopy(small_report)
    bad_ep_type["episodes"][0]["episode_index"] = True
    assert _synthetic_testing_ready(bad_ep_type, small_manifest) is False


def test_cli_qa_batch_size_parsing_forwarding_and_rejection(tmp_path, monkeypatch):
    ds = tmp_path / "ds"
    ds.mkdir()
    manifest = tmp_path / "manifest.json"
    policy = tmp_path / "policy.json"
    ckpt = tmp_path / "ckpt.pt"
    report_out = tmp_path / "report.json"
    manifest.write_text("{}", encoding="utf-8")
    policy.write_text("{}", encoding="utf-8")
    ckpt.write_text("x", encoding="utf-8")

    # oa-c11-train CLI parsing and forwarding
    captured_train: list[int] = []

    def fake_train_act(*args, **kwargs):
        captured_train.append(kwargs["qa_batch_size"])
        return {"status": "COMPLETED"}

    monkeypatch.setattr(training_cli, "train_act", fake_train_act)
    base_train_argv = [
        "--dataset-path",
        str(ds),
        "--input-manifest",
        str(manifest),
        "--policy",
        str(policy),
        "--output-dir",
        str(tmp_path / "out"),
    ]
    assert training_cli.main(base_train_argv) == 0
    assert training_cli.main([*base_train_argv, "--qa-batch-size", "10"]) == 0
    assert captured_train == [25, 10]

    for bad in ("0", "-1"):
        with pytest.raises(SystemExit) as exc_train:
            training_cli.main([*base_train_argv, "--qa-batch-size", bad])
        assert exc_train.value.code == 2

    # oa-c11-eval CLI parsing and forwarding
    captured_eval: list[int] = []

    def fake_evaluate_c11(*args, **kwargs):
        captured_eval.append(kwargs["qa_batch_size"])
        return {"status": "COMPLETED"}

    monkeypatch.setattr(eval_cli, "evaluate_c11", fake_evaluate_c11)
    base_eval_argv = [
        "--checkpoint",
        str(ckpt),
        "--dataset-path",
        str(ds),
        "--input-manifest",
        str(manifest),
        "--policy",
        str(policy),
        "--output-report",
        str(report_out),
    ]
    assert eval_cli.main(base_eval_argv) == 0
    assert eval_cli.main([*base_eval_argv, "--qa-batch-size", "10"]) == 0
    assert captured_eval == [25, 10]

    for bad in ("0", "-1"):
        with pytest.raises(SystemExit) as exc_eval:
            eval_cli.main([*base_eval_argv, "--qa-batch-size", bad])
        assert exc_eval.value.code == 2

    # Direct forwarding to verify_training_gate
    monkeypatch.undo()
    gate_calls: list[tuple[str, int]] = []

    class _StopAfterGate(Exception):
        pass

    @contextmanager
    def fake_snapshot(*_args):
        yield ds, policy, manifest

    def spy_train_gate(*_args, **kwargs):
        gate_calls.append(("train", kwargs["qa_batch_size"]))
        raise _StopAfterGate

    def spy_eval_gate(*_args, **kwargs):
        gate_calls.append(("eval", kwargs["qa_batch_size"]))
        raise _StopAfterGate

    monkeypatch.setattr(training_cli, "bound_snapshot", fake_snapshot)
    monkeypatch.setattr(training_cli, "verify_training_gate", spy_train_gate)
    with pytest.raises(_StopAfterGate):
        training_cli.train_act(
            ds,
            get_profile_config("lerobot-v0.6.1-bi-openarm-position"),
            output_dir=tmp_path / "train_out",
            input_manifest_path=manifest,
            policy_path=policy,
            qa_batch_size=10,
        )

    monkeypatch.setattr(eval_cli, "bound_snapshot", fake_snapshot)
    monkeypatch.setattr(eval_cli, "verify_training_gate", spy_eval_gate)
    with pytest.raises(_StopAfterGate):
        eval_cli.evaluate_c11(
            ckpt,
            ds,
            output_report=tmp_path / "eval_out.json",
            input_manifest_path=manifest,
            policy_path=policy,
            qa_batch_size=10,
        )

    assert gate_calls == [("train", 10), ("eval", 10)]


def test_episode_indices_skips_schema_validation_for_unselected_and_fails_on_malformed(
    tmp_path, monkeypatch
):
    root, policy_path = _build_packed_v3_dataset(tmp_path / "ds", num_episodes=4)
    orig_validator = c10_episode.Draft202012Validator
    validated_calls = 0

    class CountingValidator:
        def __init__(self, schema):
            self._inner = orig_validator(schema)

        def iter_errors(self, instance):
            nonlocal validated_calls
            validated_calls += 1
            return self._inner.iter_errors(instance)

    monkeypatch.setattr(c10_episode, "Draft202012Validator", CountingValidator)
    report = c10_episode.check_dataset(root, policy_path, episode_indices=[0])
    assert report["status"] == "NOT_VERIFIED"
    assert [ep["episode_index"] for ep in report["episodes"]] == [0]
    assert validated_calls == 1

    # Malformed sidecar with non-int episode_index must still fall through and fail closed
    ep1_path = root / "meta/openamrobot/episodes/episode-000001.json"
    ep1 = json.loads(ep1_path.read_text(encoding="utf-8"))
    ep1["native_lerobot"]["episode_index"] = "not-an-int"
    ep1_path.write_text(json.dumps(ep1), encoding="utf-8")

    bad_report = c10_episode.check_dataset(root, policy_path, episode_indices=[0])
    assert bad_report["status"] == "REJECT"
    assert any(
        f["check_id"] == "C10_SCHEMA" and f["status"] == "REJECT"
        for f in bad_report["findings"]
    )


def test_c10_video_subprocess_timeout_is_300s(tmp_path, monkeypatch):
    root, policy_path = _build_packed_v3_dataset(tmp_path / "ds", num_episodes=2)
    timeouts: list[tuple[str, object]] = []
    orig_run = c10_episode.subprocess.run

    def tracked_run(cmd, *args, **kwargs):
        exe = Path(cmd[0]).name if cmd else ""
        timeouts.append((exe, kwargs.get("timeout")))
        return orig_run(cmd, *args, **kwargs)

    monkeypatch.setattr(c10_episode.subprocess, "run", tracked_run)
    report = c10_episode.check_dataset(root, policy_path, episode_indices=[0])
    assert report["status"] == "NOT_VERIFIED"
    assert timeouts
    assert all(t == 300 for _, t in timeouts)
    assert {"ffprobe", "ffmpeg"} <= {exe for exe, _ in timeouts}
