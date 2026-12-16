# SPDX-License-Identifier: MIT
"""Equivalence, shard-deduplication, gate, and CLI tests for C10 S10 speedup."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from copy import deepcopy
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from c10_fixture import CAMERAS, fixture, write_dataset
from oa_embodied_ai.dataset_qa import episode as c10_episode
from oa_embodied_ai.evaluation import cli as eval_cli
from oa_embodied_ai.training import cli as training_cli
from oa_embodied_ai.training.config import get_profile_config
from oa_embodied_ai.training.gate import TrainingBlockedError, verify_training_gate
from oa_embodied_ai.training.inputs import file_sha256, inventory


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _build_packed_v3_dataset(
    root: Path, *, num_episodes: int = 4, ep_len: int = 2
) -> tuple[Path, Path]:
    sidecar, native, policy = fixture()
    info = native["info"]
    info["codebase_version"] = "v3.0"
    info["video_path"] = (
        "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
    )
    info["total_episodes"] = num_episodes
    info["total_frames"] = num_episodes * ep_len

    policy["native_identity"] = {
        "dataset_id": info["dataset_id"],
        "dataset_revision": info["dataset_revision"],
        "episode_ids": {},
        "evidence": "SYNTHETIC v3.0 perf equivalence fixture",
    }
    policy["video_content"] = {name: {"max_identical_run": 1} for name in CAMERAS}
    pin = {
        "release": "synthetic-test-only",
        "commit": "1" * 40,
        "evidence": "SYNTHETIC FIXTURE ONLY",
    }
    sidecar["openamrobot"]["provenance"]["lerobot_compatibility"][
        "validated_release_pin"
    ] = pin
    sidecar["openamrobot"]["provenance"]["software"].append(
        {
            "name": "lerobot",
            "version": pin["release"],
            "commit": pin["commit"],
            "repository": "https://github.com/huggingface/lerobot",
        }
    )
    policy["release"] = {"pin": pin, "version": pin["release"], "commit": pin["commit"]}
    policy["calibration"] = {}

    def artifact(name: str) -> dict:
        path = root / "synthetic-artifacts" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("SYNTHETIC TEST ONLY: " + name, encoding="utf-8")
        return {
            "path": path.relative_to(root).as_posix(),
            "sha256": "sha256:" + _file_sha256(path),
        }

    artifacts = []
    robot = artifact("robot.txt")
    sidecar["openamrobot"]["provenance"]["robot_configuration_hash"] = robot["sha256"]
    artifacts.append({"kind": "robot_configuration", **robot})
    source = artifact("source.txt")
    policy["source_profile"] = {
        "id": sidecar["openamrobot"]["provenance"]["source_profile"],
        "artifact": source,
    }
    for name, stream in sidecar["openamrobot"]["streams"].items():
        config = artifact(name + "-config.txt")
        stream["configuration_hash"] = config["sha256"]
        artifacts.append({"kind": "stream_configuration", "stream": name, **config})
        if name in CAMERAS:
            cal = stream["calibration"]
            artifacts.append(
                {
                    "kind": "calibration",
                    "stream": name,
                    "id": cal["id"],
                    "version": cal["version"],
                    **artifact(name + "-calibration.txt"),
                }
            )
            policy["calibration"][name] = {
                k: cal["residual"][k] for k in ("name", "unit", "statistic", "method")
            }
            policy["calibration"][name]["max_value"] = 0.3
    policy["artifacts"] = artifacts

    write_dataset(root, sidecar, native)

    episodes = []
    rows = []
    for index in range(num_episodes):
        ep = deepcopy(native["episode"])
        ep.pop("episode_id", None)
        ep_id = f"synthetic-perf-e{index}"
        ep.update(
            episode_index=index,
            length=ep_len,
            dataset_from_index=ep_len * index,
            dataset_to_index=ep_len * (index + 1),
        )
        policy["native_identity"]["episode_ids"][str(index)] = ep_id
        for key in (k for k in info["features"] if k.startswith("observation.images.")):
            ep.update(
                {
                    f"videos/{key}/chunk_index": 0,
                    f"videos/{key}/file_index": 0,
                    f"videos/{key}/from_timestamp": ep_len * index / 30,
                    f"videos/{key}/to_timestamp": ep_len * (index + 1) / 30,
                }
            )
        episodes.append(ep)

        sc = deepcopy(sidecar)
        sc["native_lerobot"].update(episode_index=index, episode_id=ep_id)
        for sample in sc["openamrobot"]["samples"]:
            sample["episode_index"] = index
        (root / f"meta/openamrobot/episodes/episode-{index:06d}.json").write_text(
            json.dumps(sc), encoding="utf-8"
        )

        for row in native["rows"]:
            row = deepcopy(row)
            row.update(episode_index=index, index=ep_len * index + row["frame_index"])
            rows.append(row)

    pq.write_table(
        pa.Table.from_pylist(episodes),
        root / "meta/episodes/chunk-000/file-000.parquet",
    )
    table = pa.Table.from_pylist(rows)
    for key in ("observation.state", "action"):
        table = table.set_column(
            table.column_names.index(key),
            key,
            pa.array([r[key] for r in rows], type=pa.list_(pa.float32())),
        )
    pq.write_table(table, root / "data/chunk-000/file-000.parquet")

    total_frames = num_episodes * ep_len
    for camera_index, name in enumerate(CAMERAS):
        key = sidecar["openamrobot"]["streams"][name]["native_feature_key"]
        vpath = root / f"videos/{key}/chunk-000/file-000.mp4"
        vpath.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc=size=64x48:rate=30",
                "-vf",
                f"hue=h={camera_index * 60}",
                "-frames:v",
                str(total_frames),
                "-pix_fmt",
                "yuv420p",
                "-c:v",
                "mpeg4",
                str(vpath),
            ],
            check=True,
            capture_output=True,
        )

    policy_path = root.parent / "perf-policy.json"
    policy_path.write_text(json.dumps(policy), encoding="utf-8")
    return root, policy_path


def _write_manifest(root: Path, policy_path: Path, num_episodes: int) -> Path:
    info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
    manifest = {
        "manifest_version": 1,
        "dataset_id": info["dataset_id"],
        "dataset_revision": info["dataset_revision"],
        "episode_indices": list(range(num_episodes)),
        "profile": "lerobot-v0.6.1-bi-openarm-position",
        "data_origin": "synthetic",
        "evidence": "SYNTHETIC GATE EQUIVALENCE TEST ONLY",
        "policy_sha256": file_sha256(policy_path),
        "files_sha256": inventory(root),
    }
    manifest_path = root.parent / "perf-manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest_path


def _check_uncached(
    monkeypatch: pytest.MonkeyPatch, dataset_root: Path, policy_path: Path
) -> dict:
    monkeypatch.setattr(c10_episode, "_RunCache", lambda: None)
    try:
        return c10_episode.check_dataset(dataset_root, policy_path, workers=1)
    finally:
        monkeypatch.undo()


def test_c10_uncached_cached_and_workers_produce_identical_reports(
    tmp_path, monkeypatch
):
    root, policy_path = _build_packed_v3_dataset(tmp_path / "ds", num_episodes=4)

    uncached = _check_uncached(monkeypatch, root, policy_path)
    w1 = c10_episode.check_dataset(root, policy_path, workers=1)
    w4 = c10_episode.check_dataset(root, policy_path, workers=4)

    assert uncached["status"] == w1["status"] == w4["status"] == "NOT_VERIFIED"
    assert json.dumps(uncached, sort_keys=True) == json.dumps(w1, sort_keys=True)
    assert json.dumps(w1, sort_keys=True) == json.dumps(w4, sort_keys=True)

    rep_w1 = tmp_path / "report_w1.json"
    rep_w4 = tmp_path / "report_w4.json"
    rc1 = c10_episode.main(
        [
            "--dataset-path",
            str(root),
            "--policy",
            str(policy_path),
            "--report",
            str(rep_w1),
            "--workers",
            "1",
        ]
    )
    rc4 = c10_episode.main(
        [
            "--dataset-path",
            str(root),
            "--policy",
            str(policy_path),
            "--report",
            str(rep_w4),
            "--workers",
            "4",
        ]
    )
    assert rc1 == rc4 == 2
    assert rep_w1.read_text(encoding="utf-8") == rep_w4.read_text(encoding="utf-8")


@pytest.mark.parametrize("tamper_kind", ["sidecar", "parquet", "artifact"])
def test_c10_tampered_data_fails_closed_identically_across_workers(
    tmp_path, monkeypatch, tamper_kind
):
    root, policy_path = _build_packed_v3_dataset(tmp_path / "ds", num_episodes=4)

    if tamper_kind == "sidecar":
        ep2_path = root / "meta/openamrobot/episodes/episode-000002.json"
        ep2 = json.loads(ep2_path.read_text(encoding="utf-8"))
        ep2["openamrobot"]["outcome"]["status"] = "success"
        ep2["openamrobot"]["events"][0]["type"] = "abort"
        ep2_path.write_text(json.dumps(ep2), encoding="utf-8")
        expected_check = "C10_COMPLETENESS"
    elif tamper_kind == "parquet":
        pq_path = root / "data/chunk-000/file-000.parquet"
        table = pq.read_table(pq_path)
        rows = table.to_pylist()
        for row in rows:
            if row["episode_index"] == 1 and row["frame_index"] == 0:
                row["action"] = [999.0] * 16
        updated = pa.Table.from_pylist(rows)
        for key in ("observation.state", "action"):
            updated = updated.set_column(
                updated.column_names.index(key),
                key,
                pa.array([r[key] for r in rows], type=pa.list_(pa.float32())),
            )
        pq.write_table(updated, pq_path)
        expected_check = "C10_ACTION_BOUNDS"
    else:
        (root / "synthetic-artifacts/robot.txt").write_text(
            "TAMPERED BYTES", encoding="utf-8"
        )
        expected_check = "C10_ARTIFACT"

    uncached = _check_uncached(monkeypatch, root, policy_path)
    rej_w1 = c10_episode.check_dataset(root, policy_path, workers=1)
    rej_w4 = c10_episode.check_dataset(root, policy_path, workers=4)

    assert uncached["status"] == rej_w1["status"] == rej_w4["status"] == "REJECT"
    assert any(
        f["check_id"] == expected_check and f["status"] == "REJECT"
        for f in rej_w4["findings"]
    )
    assert json.dumps(uncached, sort_keys=True) == json.dumps(rej_w1, sort_keys=True)
    assert json.dumps(rej_w1, sort_keys=True) == json.dumps(rej_w4, sort_keys=True)


def test_c10_shared_shard_probed_once_and_no_stale_cache(tmp_path, monkeypatch):
    root, policy_path = _build_packed_v3_dataset(tmp_path / "ds", num_episodes=4)

    for workers in (1, 4):
        calls = {"ffprobe": 0, "ffmpeg": 0, "data_parquet": 0}
        orig_run = c10_episode.subprocess.run
        orig_parquet = c10_episode.parquet

        def tracked_run(cmd, *args, _calls=calls, _orig_run=orig_run, **kwargs):
            exe = cmd[0] if cmd else ""
            if exe == "ffprobe":
                _calls["ffprobe"] += 1
            elif exe == "ffmpeg":
                _calls["ffmpeg"] += 1
            return _orig_run(cmd, *args, **kwargs)

        def tracked_parquet(path, _calls=calls, _orig_parquet=orig_parquet):
            if "data" in Path(path).parts:
                _calls["data_parquet"] += 1
            return _orig_parquet(path)

        monkeypatch.setattr(c10_episode.subprocess, "run", tracked_run)
        monkeypatch.setattr(c10_episode, "parquet", tracked_parquet)

        report = c10_episode.check_dataset(root, policy_path, workers=workers)
        assert report["status"] == "NOT_VERIFIED"
        assert calls["ffprobe"] == len(CAMERAS)
        assert calls["ffmpeg"] == len(CAMERAS)
        assert calls["data_parquet"] == 1

        monkeypatch.undo()

    # Cache isolation across runs: mutating an artifact after a run must be caught immediately
    (root / "synthetic-artifacts/robot.txt").write_text("TAMPERED", encoding="utf-8")
    tampered_report = c10_episode.check_dataset(root, policy_path, workers=4)
    assert tampered_report["status"] == "REJECT"
    assert any(
        f["check_id"] == "C10_ARTIFACT" and f["status"] == "REJECT"
        for f in tampered_report["findings"]
    )


def test_verify_training_gate_workers_equivalence(tmp_path, monkeypatch):
    root, policy_path = _build_packed_v3_dataset(tmp_path / "ds", num_episodes=4)
    manifest_path = _write_manifest(root, policy_path, num_episodes=4)

    seen_workers: list[int] = []
    orig_check_dataset = c10_episode.check_dataset

    def tracked_check_dataset(*args, workers=1, **kwargs):
        seen_workers.append(workers)
        report = orig_check_dataset(*args, workers=workers, **kwargs)
        # Keep PR #5's gate.py untouched on Windows while exercising real check_dataset
        if os.sep != "/":
            for ep in report["episodes"]:
                ep["sidecar"]["path"] = Path(ep["sidecar"]["path"]).as_posix()
        return report

    monkeypatch.setattr(c10_episode, "check_dataset", tracked_check_dataset)

    gate_w1 = verify_training_gate(
        root,
        allow_synthetic_override=True,
        input_manifest_path=manifest_path,
        policy_path=policy_path,
        workers=1,
    )
    gate_w4 = verify_training_gate(
        root,
        allow_synthetic_override=True,
        input_manifest_path=manifest_path,
        policy_path=policy_path,
        workers=4,
    )
    assert seen_workers == [1, 4]
    assert gate_w1.training_ready is gate_w4.training_ready is False
    assert gate_w1.quality_status == gate_w4.quality_status == "NOT_VERIFIED"
    assert gate_w1.source_profile == gate_w4.source_profile == "SYNTHETIC"
    assert gate_w1.is_synthetic_override is gate_w4.is_synthetic_override is True
    assert gate_w1.reasons == gate_w4.reasons
    assert gate_w1.decision == gate_w4.decision
    assert gate_w1.report_sha256 == gate_w4.report_sha256
    assert gate_w1.qa_report["provenance"]["checker_files_sha256"][
        "cache.py"
    ] == file_sha256(Path(c10_episode.__file__).parent / "cache.py")
    assert json.dumps(gate_w1.qa_report, sort_keys=True) == json.dumps(
        gate_w4.qa_report, sort_keys=True
    )

    def tampered_cache_check(*args, workers=1, **kwargs):
        report = tracked_check_dataset(*args, workers=workers, **kwargs)
        report["provenance"]["checker_files_sha256"]["cache.py"] = "0" * 64
        return report

    monkeypatch.setattr(c10_episode, "check_dataset", tampered_cache_check)
    with pytest.raises(TrainingBlockedError, match="checker provenance mismatch"):
        verify_training_gate(
            root,
            allow_synthetic_override=True,
            input_manifest_path=manifest_path,
            policy_path=policy_path,
            workers=4,
        )


@pytest.mark.parametrize("bad_workers", [0, -1, True, False, 1.5, "4"])
def test_invalid_workers_fails_closed_in_check_and_gate(tmp_path, bad_workers):
    root, policy_path = _build_packed_v3_dataset(tmp_path / "ds", num_episodes=2)
    manifest_path = _write_manifest(root, policy_path, num_episodes=2)

    with pytest.raises(ValueError, match="workers must be a positive integer"):
        c10_episode.check_dataset(root, policy_path, workers=bad_workers)
    with pytest.raises(ValueError, match="workers must be a positive integer"):
        verify_training_gate(
            root,
            allow_synthetic_override=True,
            input_manifest_path=manifest_path,
            policy_path=policy_path,
            workers=bad_workers,
        )


def test_cli_qa_workers_parsing_forwarding_and_rejection(tmp_path, monkeypatch):
    ds = tmp_path / "ds"
    ds.mkdir()
    manifest = tmp_path / "manifest.json"
    policy = tmp_path / "policy.json"
    ckpt = tmp_path / "ckpt.pt"
    report_out = tmp_path / "report.json"
    manifest.write_text("{}", encoding="utf-8")
    policy.write_text("{}", encoding="utf-8")
    ckpt.write_text("x", encoding="utf-8")

    # oa-c10-check invalid --workers
    with pytest.raises(SystemExit) as exc_c10:
        c10_episode.main(
            [
                "--dataset-path",
                str(ds),
                "--report",
                str(report_out),
                "--workers",
                "0",
            ]
        )
    assert exc_c10.value.code == 2

    # oa-c11-train CLI parsing and forwarding
    captured_train: list[int] = []

    def fake_train_act(*args, **kwargs):
        captured_train.append(kwargs["qa_workers"])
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
    assert training_cli.main([*base_train_argv, "--qa-workers", "4"]) == 0
    assert captured_train == [1, 4]

    for bad in ("0", "-1"):
        with pytest.raises(SystemExit) as exc_train:
            training_cli.main([*base_train_argv, "--qa-workers", bad])
        assert exc_train.value.code == 2

    # oa-c11-eval CLI parsing and forwarding
    captured_eval: list[int] = []

    def fake_evaluate_c11(*args, **kwargs):
        captured_eval.append(kwargs["qa_workers"])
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
    assert eval_cli.main([*base_eval_argv, "--qa-workers", "4"]) == 0
    assert captured_eval == [1, 4]

    for bad in ("0", "-1"):
        with pytest.raises(SystemExit) as exc_eval:
            eval_cli.main([*base_eval_argv, "--qa-workers", bad])
        assert exc_eval.value.code == 2

    # Direct train_act(..., qa_workers=4) / evaluate_c11(..., qa_workers=4) forwarding to verify_training_gate
    monkeypatch.undo()
    gate_calls: list[tuple[str, int]] = []

    class _StopAfterGate(Exception):
        pass

    from contextlib import contextmanager

    @contextmanager
    def fake_snapshot(*_args):
        yield ds, policy, manifest

    def spy_train_gate(*_args, **kwargs):
        gate_calls.append(("train", kwargs["workers"]))
        raise _StopAfterGate

    def spy_eval_gate(*_args, **kwargs):
        gate_calls.append(("eval", kwargs["workers"]))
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
            qa_workers=4,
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
            qa_workers=4,
        )

    assert gate_calls == [("train", 4), ("eval", 4)]
