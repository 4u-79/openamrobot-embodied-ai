# SPDX-License-Identifier: MIT
"""Equivalence, shard-deduplication, and cache-isolation tests for C10 QA."""

from __future__ import annotations

import hashlib
import json
import subprocess
from copy import deepcopy
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from c10_fixture import CAMERAS, fixture, write_dataset
from oa_embodied_ai.dataset_qa import episode as c10_episode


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


def test_c10_workers_and_cache_produce_identical_reports(tmp_path):
    root, policy_path = _build_packed_v3_dataset(tmp_path / "ds", num_episodes=4)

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

    # Tamper episode 2 sidecar -> REJECT verdict and findings must match byte-for-byte
    ep2_path = root / "meta/openamrobot/episodes/episode-000002.json"
    ep2 = json.loads(ep2_path.read_text(encoding="utf-8"))
    ep2["openamrobot"]["outcome"]["status"] = "success"
    ep2["openamrobot"]["events"][0]["type"] = "abort"
    ep2_path.write_text(json.dumps(ep2), encoding="utf-8")

    rej_w1 = c10_episode.check_dataset(root, policy_path, workers=1)
    rej_w4 = c10_episode.check_dataset(root, policy_path, workers=4)
    assert rej_w1["status"] == rej_w4["status"] == "REJECT"
    assert json.dumps(rej_w1, sort_keys=True) == json.dumps(rej_w4, sort_keys=True)

    # Invalid workers count fails closed
    bad = c10_episode.check_dataset(root, policy_path, workers=0)
    assert bad["status"] == "REJECT"
    assert bad["findings"][0]["check_id"] == "C10_INPUT"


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
    artifact_file = root / "synthetic-artifacts/robot.txt"
    artifact_file.write_text("TAMPERED", encoding="utf-8")
    tampered_report = c10_episode.check_dataset(root, policy_path, workers=4)
    assert tampered_report["status"] == "REJECT"
    assert any(
        f["check_id"] == "C10_ARTIFACT" and f["status"] == "REJECT"
        for f in tampered_report["findings"]
    )


@pytest.mark.parametrize("bad_workers", [0, -1, True])
def test_c10_invalid_workers_rejected(tmp_path, bad_workers):
    root, policy_path = _build_packed_v3_dataset(tmp_path / "ds", num_episodes=2)
    report = c10_episode.check_dataset(root, policy_path, workers=bad_workers)
    assert report["status"] == "REJECT"
    assert report["findings"][0]["check_id"] == "C10_INPUT"
