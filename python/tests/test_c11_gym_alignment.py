# SPDX-License-Identifier: MIT
"""Phase 2 Gym alignment tests: data-driven units, v3.0 multi-episode isolation, offline backbone."""

from __future__ import annotations

import importlib.util
import json
import subprocess
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torchvision.models as tv_models
from c10_fixture import CAMERAS, fixture, write_dataset
from oa_embodied_ai.evaluation.cli import evaluate_c11
from oa_embodied_ai.evaluation.offline_eval import run_offline_eval
from oa_embodied_ai.training.cli import train_act
from oa_embodied_ai.training.config import (
    ACCEPTED_C9_16DOF_UNITS,
    CANONICAL_CAMERA_KEYS,
    ACTConfig,
    canonicalize_camera_keys,
    get_profile_config,
    load_config,
    save_config,
)
from oa_embodied_ai.training.dataset import (
    MultiCameraACTDataset,
    compute_channel_normalization_stats,
    find_episode_parquet_files,
    release_capture_cache,
)
from oa_embodied_ai.training.evidence import (
    build_model_card,
    extract_excused_not_verified_checks,
    write_model_card,
)
from oa_embodied_ai.training.gate import (
    TrainingBlockedError,
)
from oa_embodied_ai.training.gate import (
    verify_training_gate as real_verify_training_gate,
)
from oa_embodied_ai.training.inputs import file_sha256, inventory
from oa_embodied_ai.training.model import ACTPolicy, align_camera_state_dict
from oa_embodied_ai.training.runtime import ACTInferenceSession


def _load_export_policy_bundle():
    script_path = (
        Path(__file__).resolve().parents[2]
        / "python"
        / "tools"
        / "export_c11_policy.py"
    )
    spec = importlib.util.spec_from_file_location("export_c11_policy", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.export_policy_bundle


def _set_fixture_units(
    root: Path, policy_path: Path, state_unit: str, action_unit: str, *, episodes=None
):
    for ep_path in sorted((root / "meta/openamrobot/episodes").glob("episode-*.json")):
        sc = json.loads(ep_path.read_text(encoding="utf-8"))
        ep_idx = sc["native_lerobot"]["episode_index"]
        if episodes is not None and ep_idx not in episodes:
            continue
        for d in sc["native_lerobot"]["features"]["observation.state"]["dimensions"]:
            d["unit"] = state_unit
        for d in sc["native_lerobot"]["features"]["action"]["dimensions"]:
            d["unit"] = action_unit
        ep_path.write_text(json.dumps(sc), encoding="utf-8")

    pol = json.loads(policy_path.read_text(encoding="utf-8"))
    for d in pol["profiles"]["observation.state"]["dimensions"]:
        d["unit"] = state_unit
    for d in pol["profiles"]["action"]["dimensions"]:
        d["unit"] = action_unit
    for b in pol["action_bounds"].values():
        b["unit"] = action_unit
    policy_path.write_text(json.dumps(pol), encoding="utf-8")


def _build_v3_multi_episode_dataset(
    root: Path, *, num_episodes: int = 3, ep_len: int = 4, unit: str = "degree"
):
    sidecar, native, policy = fixture()
    info = native["info"]
    info["codebase_version"] = "v3.0"
    info["video_path"] = (
        "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
    )
    info["total_episodes"] = num_episodes
    info["total_frames"] = num_episodes * ep_len

    for feat_key, feat_unit in (("observation.state", unit), ("action", unit)):
        for dim in sidecar["native_lerobot"]["features"][feat_key]["dimensions"]:
            dim["unit"] = feat_unit
    for feat_key, feat_unit in (("observation.state", unit), ("action", unit)):
        for dim in policy["profiles"][feat_key]["dimensions"]:
            dim["unit"] = feat_unit
    for b in policy["action_bounds"].values():
        b["unit"] = unit

    policy["native_identity"] = {
        "dataset_id": info.pop("dataset_id"),
        "dataset_revision": info.pop("dataset_revision"),
        "episode_ids": {},
        "evidence": "SYNTHETIC v3.0 multi-episode fixture",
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

    def artifact(name: str):
        path = root / "synthetic-artifacts" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("SYNTHETIC TEST ONLY: " + name, encoding="utf-8")
        return {
            "path": path.relative_to(root).as_posix(),
            "sha256": "sha256:" + file_sha256(path),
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
        ep_id = f"synthetic-v3-e{index}"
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
        sc["openamrobot"]["samples"] = [
            {
                **deepcopy(sc["openamrobot"]["samples"][0]),
                "episode_index": index,
                "frame_index": f,
            }
            for f in range(ep_len)
        ]
        # Adjust sample timestamps to match frame_index / 30 in ns
        for f, s_item in enumerate(sc["openamrobot"]["samples"]):
            s_item["timestamp_ns"] = round(f * (1e9 / 30))
        sc["openamrobot"]["events"][0]["end_timestamp_ns"] = round(ep_len * (1e9 / 30))
        (root / f"meta/openamrobot/episodes/episode-{index:06d}.json").write_text(
            json.dumps(sc), encoding="utf-8"
        )

        # Distinct per-episode scale (ep 0 -> 0..3, ep 1 -> 10..13, ep 2 -> 100..103)
        base_val = float(10**index) if index > 0 else 0.0
        for f in range(ep_len):
            rows.append(
                {
                    "episode_index": index,
                    "frame_index": f,
                    "task_index": 0,
                    "timestamp": f / 30.0,
                    "index": ep_len * index + f,
                    "observation.state": [base_val + float(f)] * 16,
                    "action": [base_val + float(f) + 0.5] * 16,
                }
            )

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
        path = root / f"videos/{key}/chunk-000/file-000.mp4"
        path.parent.mkdir(parents=True, exist_ok=True)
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
                str(path),
            ],
            check=True,
            capture_output=True,
        )

    policy_path = root.parent / "v3-policy.json"
    policy_path.write_text(json.dumps(policy), encoding="utf-8")
    manifest = {
        "manifest_version": 1,
        "dataset_id": policy["native_identity"]["dataset_id"],
        "dataset_revision": policy["native_identity"]["dataset_revision"],
        "episode_indices": list(range(num_episodes)),
        "profile": "lerobot-v0.6.1-bi-openarm-position",
        "data_origin": "synthetic",
        "evidence": "SYNTHETIC v3.0 MULTI-EPISODE TEST ONLY",
        "policy_sha256": file_sha256(policy_path),
        "files_sha256": inventory(root),
    }
    manifest_path = root.parent / "v3-manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return root, policy_path, manifest_path


def test_16dof_dataset_gates_radians_on_interfaces42_and_accepts_degree(
    synthetic_inputs, tiny_config
):
    root, policy, _ = synthetic_inputs
    episodes = find_episode_parquet_files(root)

    # 1. Default synthetic fixture uses degree and passes ACCEPTED_C9_16DOF_UNITS
    assert ACCEPTED_C9_16DOF_UNITS == ("degree",)
    ds_deg = MultiCameraACTDataset(root, episodes, tiny_config)
    try:
        assert ds_deg.state_unit == "degree"
        assert ds_deg.action_unit == "degree"
        assert ds_deg.metadata["state_unit"] == "degree"
        assert ds_deg.dataset_codebase_version == "v3.0"
    finally:
        release_capture_cache()

    # 2. Switch sidecar + policy to radian -> fails closed while interfaces#42 is Proposed
    _set_fixture_units(root, policy, "radian", "radian")
    with pytest.raises(ValueError, match="openamrobot-interfaces#42"):
        MultiCameraACTDataset(root, episodes, tiny_config)

    # 3. 16-DOF ACTConfig rejects angle_unit='radian', accepts 'degree'/None;
    #    19-DOF historical profile still permits 'radian'.
    tiny_config.angle_unit = "degree"
    assert ACTConfig(**tiny_config.to_dict()).validate().angle_unit == "degree"
    tiny_config.angle_unit = "radian"
    with pytest.raises(ValueError, match="openamrobot-interfaces#42"):
        tiny_config.validate()
    tiny_config.angle_unit = None

    cfg_19 = get_profile_config("openamrobot-fixed-mast-19dof")
    cfg_19.angle_unit = "radian"
    assert cfg_19.validate().angle_unit == "radian"

    # 4. Mismatched state_unit vs action_unit fails closed
    _set_fixture_units(root, policy, "degree", "radian")
    with pytest.raises(ValueError, match="openamrobot-interfaces#42"):
        MultiCameraACTDataset(root, episodes, tiny_config)

    # 5. Unknown unit fails closed
    _set_fixture_units(root, policy, "meter", "meter")
    with pytest.raises(ValueError, match="requires one of"):
        MultiCameraACTDataset(root, episodes, tiny_config)


def test_fk_loss_uses_data_driven_angle_unit_and_fails_without_unit(tiny_config):
    tiny_config.fk_loss_weight = 0.5
    tiny_config.left_arm_joint_indices = list(range(7))
    tiny_config.right_arm_joint_indices = list(range(8, 15))
    tiny_config.angle_unit = None

    model = ACTPolicy(tiny_config).eval()
    pred = torch.ones((1, tiny_config.chunk_size, tiny_config.action_dim)) * 0.5
    target = torch.zeros_like(pred)

    # Without a declared angle_unit, FK loss fails closed instead of guessing
    with pytest.raises(ValueError, match="requires an explicit angle_unit"):
        model.compute_loss(pred, target, None, None)

    model.set_angle_unit("radian")
    loss_rad = model.compute_loss(pred, target, None, None)["fk_loss"]
    model_deg = ACTPolicy(tiny_config).eval()
    model_deg.set_angle_unit("degree")
    loss_deg = model_deg.compute_loss(pred, target, None, None)["fk_loss"]
    # 0.5 rad != 0.5 deg -> FK positions differ substantially
    assert not torch.allclose(loss_rad, loss_deg)

    # Round-trip valid angle_unit='degree' on 16-DOF; reject 'radian' until interfaces#42
    tiny_config.angle_unit = "degree"
    cfg_rt = ACTConfig(**tiny_config.to_dict()).validate()
    assert cfg_rt.angle_unit == "degree"
    tiny_config.angle_unit = "radian"
    with pytest.raises(ValueError, match="openamrobot-interfaces#42"):
        ACTConfig(**tiny_config.to_dict()).validate()


def test_checkpoint_unit_metadata_roundtrip_and_eval_unit_mismatch_block(
    synthetic_inputs, tiny_config, rebind, tmp_path
):
    root, policy, manifest = synthetic_inputs
    _set_fixture_units(root, policy, "degree", "degree")
    rebind((root, policy, manifest))

    cfg_path = tmp_path / "cfg.yaml"
    tiny_config.angle_unit = "degree"
    save_config(tiny_config, cfg_path)
    assert load_config(cfg_path).to_dict() == tiny_config.to_dict()

    run_dir = tmp_path / "train_deg"
    summary = train_act(
        root,
        tiny_config,
        output_dir=run_dir,
        smoke_test=True,
        allow_synthetic_eval=True,
        input_manifest_path=manifest,
        policy_path=policy,
    )
    assert summary["state_unit"] == "degree"
    assert summary["action_unit"] == "degree"
    assert summary["dataset_codebase_version"] == "v3.0"

    ckpt = torch.load(summary["checkpoint_path"], map_location="cpu", weights_only=True)
    assert ckpt["state_unit"] == "degree"
    assert ckpt["action_unit"] == "degree"
    assert ckpt["dataset_codebase_version"] == "v3.0"

    card = json.loads((run_dir / "model_card.json").read_text(encoding="utf-8"))
    assert card["provenance"]["state_unit"] == "degree"
    assert card["provenance"]["action_unit"] == "degree"
    assert card["provenance"]["dataset_codebase_version"] == "v3.0"
    assert "degree" in (run_dir / "model_card.md").read_text(encoding="utf-8")

    session = ACTInferenceSession.from_checkpoint(summary["checkpoint_path"])
    assert session.state_unit == "degree"
    assert session.action_unit == "degree"
    assert session.dataset_codebase_version == "v3.0"

    export_bundle = _load_export_policy_bundle()
    export_manifest = export_bundle(
        Path(summary["checkpoint_path"]), tmp_path / "export"
    )
    assert export_manifest["state_unit"] == "degree"
    assert export_manifest["action_unit"] == "degree"
    assert export_manifest["dataset_codebase_version"] == "v3.0"

    # Tamper checkpoint metadata to declare radian while evaluating against degree dataset -> fail closed
    bad_ckpt = dict(ckpt)
    bad_ckpt["state_unit"] = "radian"
    bad_ckpt["action_unit"] = "radian"
    bad_ckpt["config"] = {**ckpt["config"], "angle_unit": None}
    bad_ckpt["gate_evidence"]["input_manifest"] = json.loads(
        manifest.read_text(encoding="utf-8")
    )
    bad_ckpt_path = tmp_path / "rad_ckpt_against_deg.pt"
    torch.save(bad_ckpt, bad_ckpt_path)

    with pytest.raises(TrainingBlockedError, match="differs from checkpoint"):
        evaluate_c11(
            bad_ckpt_path,
            root,
            output_report=tmp_path / "eval_fail.json",
            allow_synthetic_eval=True,
            input_manifest_path=manifest,
            policy_path=policy,
        )


def test_v3_multi_episode_shared_parquet_isolation_normalization_and_eval(
    tiny_config, tmp_path
):
    root, _, _ = _build_v3_multi_episode_dataset(
        tmp_path / "v3_ds", num_episodes=3, ep_len=4, unit="degree"
    )
    tiny_config.chunk_size = 3
    tiny_config.state_history_steps = 2

    episodes = find_episode_parquet_files(root)
    assert len(episodes) == 3
    assert len({ep.path for ep in episodes}) == 1  # single shared file-000.parquet

    # Load only episodes 0 and 1 as train, episode 2 as val
    train_ds = MultiCameraACTDataset(root, episodes[:2], tiny_config)
    val_ds = MultiCameraACTDataset(root, episodes[2:], tiny_config)
    try:
        assert train_ds.dataset_codebase_version == "v3.0"
        assert len(train_ds) == 8
        assert len(val_ds) == 4

        # Check tail of episode 0 (index 3): chunk must have count=1 valid action and pad=0 after, NEVER episode 1's ~10.0!
        ep0_tail = train_ds[3]
        assert ep0_tail["action_mask"].tolist() == [True, False, False]
        assert ep0_tail["actions"][0, 0].item() == pytest.approx(3.5)
        assert ep0_tail["actions"][1:, :].eq(0.0).all()

        # Check start of episode 1 (index 4): 2-step state history must clamp to ep1[0]=10.0, NEVER ep0[3]=3.0!
        ep1_head = train_ds[4]
        assert torch.allclose(ep1_head["state"][:16], torch.full((16,), 10.0))
        assert torch.allclose(ep1_head["state"][16:], torch.full((16,), 10.0))

        # Normalization stats over train episodes 0..1 must exclude episode 2's 100..103 values
        stats = compute_channel_normalization_stats(train_ds, eps=1e-6)
        assert stats["num_frames"] == 8
        assert stats["state_mean"][0] < 10.0

        model = ACTPolicy(tiny_config).eval()
        model.set_angle_unit(train_ds.action_unit)
        model.set_normalization_stats(
            stats["state_mean"],
            stats["state_std"],
            stats["action_mean"],
            stats["action_std"],
        )
        eval_res = run_offline_eval(
            model,
            root,
            episodes[2:],
            tiny_config,
            expected_state_unit="degree",
            expected_action_unit="degree",
        )
        assert eval_res["dataset_metadata"]["dataset_codebase_version"] == "v3.0"
        assert eval_res["dataset_metadata"]["action_unit"] == "degree"
    finally:
        release_capture_cache()


def test_v3_codebase_version_and_sharding_fail_closed(synthetic_inputs, tiny_config):
    root, _, _ = synthetic_inputs
    info_path = root / "meta/info.json"
    info_orig = json.loads(info_path.read_text(encoding="utf-8"))

    # 1. Reject v2.1 codebase_version (prohibit mixing v2.1 and v3.0)
    info_v21 = {**info_orig, "codebase_version": "v2.1"}
    info_path.write_text(json.dumps(info_v21), encoding="utf-8")
    with pytest.raises(ValueError, match="only 'v3.0' is supported"):
        find_episode_parquet_files(root)

    # 2. Reject v3.0 combined with per-episode {episode_index} data_path template
    info_mixed = {
        **info_orig,
        "codebase_version": "v3.0",
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
    }
    info_path.write_text(json.dumps(info_mixed), encoding="utf-8")
    with pytest.raises(ValueError, match="Conflicting v3.0 codebase_version"):
        find_episode_parquet_files(root)

    # Restore valid info.json and test non-monotonic per-episode timestamps
    info_path.write_text(json.dumps(info_orig), encoding="utf-8")
    pq_path = root / "data/chunk-000/file-000.parquet"
    table = pq.read_table(pq_path)
    rows = table.to_pylist()
    for r in rows:
        if r["episode_index"] == 0 and r["frame_index"] == 1:
            r["timestamp"] = 0.0  # equal to frame 0 -> non-monotonic!
    bad_table = pa.Table.from_pylist(rows)
    for key in ("observation.state", "action"):
        bad_table = bad_table.set_column(
            bad_table.column_names.index(key),
            key,
            pa.array([r[key] for r in rows], type=pa.list_(pa.float32())),
        )
    pq.write_table(bad_table, pq_path)
    episodes = find_episode_parquet_files(root)
    with pytest.raises(ValueError, match="Non-monotonic per-episode timestamps"):
        MultiCameraACTDataset(root, episodes, tiny_config)


def test_offline_backbone_guard_and_zero_downloads_on_reload_session_export(
    synthetic_inputs, tiny_config, tmp_path
):
    repo_root = Path(__file__).resolve().parents[2]
    gym_cfg = load_config(repo_root / "configs" / "c11_act_mujoco_gym.yaml")
    assert gym_cfg.pretrained_backbone is True
    gym_yaml_text = (repo_root / "configs" / "c11_act_mujoco_gym.yaml").read_text(
        encoding="utf-8"
    )
    assert "TORCH_HOME" in gym_yaml_text
    assert "ResNet18_Weights.DEFAULT" in gym_yaml_text

    # 1. Training with pretrained_backbone=True and missing cache fails with TORCH_HOME guidance
    tiny_config.pretrained_backbone = True
    with (
        patch(
            "oa_embodied_ai.training.model.models.resnet18",
            side_effect=RuntimeError("offline cache miss"),
        ),
        pytest.raises(RuntimeError, match="TORCH_HOME"),
    ):
        ACTPolicy(tiny_config)

    # 2. Train with mocked ResNet18, then prove reload/eval/session/export pass weights=None (0 downloads)
    root, policy, manifest = synthetic_inputs
    run_dir = tmp_path / "pretrained_run"
    with patch(
        "oa_embodied_ai.training.model.models.resnet18",
        return_value=tv_models.resnet18(weights=None),
    ):
        summary = train_act(
            root,
            tiny_config,
            output_dir=run_dir,
            smoke_test=True,
            allow_synthetic_eval=True,
            input_manifest_path=manifest,
            policy_path=policy,
        )

    seen_weights = []
    orig_resnet18 = tv_models.resnet18

    def no_download_resnet18(*, weights=None, **kwargs):
        seen_weights.append(weights)
        if weights is not None:
            raise AssertionError("Runtime reload attempted pretrained weight download!")
        return orig_resnet18(weights=None)

    with patch(
        "oa_embodied_ai.training.model.models.resnet18",
        side_effect=no_download_resnet18,
    ):
        eval_report = evaluate_c11(
            summary["checkpoint_path"],
            root,
            output_report=tmp_path / "eval_no_dl.json",
            allow_synthetic_eval=True,
            input_manifest_path=manifest,
            policy_path=policy,
        )
        assert eval_report["status"] == "COMPLETED"
        session = ACTInferenceSession.from_checkpoint(summary["checkpoint_path"])
        assert session.config.pretrained_backbone is True
        export_bundle = _load_export_policy_bundle()
        export_manifest = export_bundle(
            Path(summary["checkpoint_path"]), tmp_path / "export_no_dl"
        )
        assert export_manifest["parity"]["passed"] is True

    assert seen_weights == [None, None, None]


def test_c9_camera_order_canonicalization_and_view_alignment(
    synthetic_inputs, tiny_config, tmp_path
):
    assert CANONICAL_CAMERA_KEYS == [
        "observation.images.camera_wrist_left",
        "observation.images.camera_wrist_right",
        "observation.images.head",
        "observation.images.base",
    ]

    repo_root = Path(__file__).resolve().parents[2]
    gym_yaml = repo_root / "configs" / "c11_act_mujoco_gym.yaml"
    gym_cfg = load_config(gym_yaml)
    assert gym_cfg.camera_keys == CANONICAL_CAMERA_KEYS
    gym_text = gym_yaml.read_text(encoding="utf-8")
    assert "--allow-synthetic-eval" in gym_text
    assert "NOT_VERIFIED_PHYSICAL" in gym_text

    legacy_order = [
        "observation.images.head",
        "observation.images.base",
        "observation.images.camera_wrist_left",
        "observation.images.camera_wrist_right",
    ]
    assert canonicalize_camera_keys(legacy_order) == CANONICAL_CAMERA_KEYS

    # Valid non-empty subset in reverse order canonicalizes deterministically
    subset_rev = ["observation.images.base", "observation.images.camera_wrist_left"]
    assert canonicalize_camera_keys(subset_rev) == [
        "observation.images.camera_wrist_left",
        "observation.images.base",
    ]

    # Fail-closed invalid camera lists
    with pytest.raises(ValueError, match="non-empty"):
        canonicalize_camera_keys([])
    with pytest.raises(ValueError, match="non-empty"):
        canonicalize_camera_keys("observation.images.head")
    with pytest.raises(ValueError, match="Duplicate"):
        canonicalize_camera_keys(["observation.images.head", "observation.images.head"])
    with pytest.raises(ValueError, match="Unknown camera keys"):
        canonicalize_camera_keys(["observation.images.camera_scene"])

    # Two configs initialized with C9 order vs legacy order produce identical
    # canonicalized keys and identical policy predictions under identical seeds
    cfg_c9 = ACTConfig(
        **{
            **tiny_config.to_dict(),
            "camera_keys": list(CANONICAL_CAMERA_KEYS),
            "expected_camera_keys": list(CANONICAL_CAMERA_KEYS),
        }
    ).validate()
    cfg_legacy = ACTConfig(
        **{
            **tiny_config.to_dict(),
            "camera_keys": list(legacy_order),
            "expected_camera_keys": list(legacy_order),
        }
    ).validate()
    assert cfg_c9.camera_keys == cfg_legacy.camera_keys == CANONICAL_CAMERA_KEYS

    # Missing required camera vs expected_camera_keys fails closed
    cfg_missing = ACTConfig(
        **{
            **tiny_config.to_dict(),
            "camera_keys": list(CANONICAL_CAMERA_KEYS[:2]),
            "expected_camera_keys": list(CANONICAL_CAMERA_KEYS),
        }
    )
    with pytest.raises(ValueError, match="differ from"):
        cfg_missing.validate()

    torch.manual_seed(123)
    model_c9 = ACTPolicy(cfg_c9).eval()
    torch.manual_seed(123)
    model_legacy = ACTPolicy(cfg_legacy).eval()

    root, _, _ = synthetic_inputs
    episodes = find_episode_parquet_files(root)
    ds_c9 = MultiCameraACTDataset(root, episodes, cfg_c9)
    ds_legacy = MultiCameraACTDataset(root, episodes, cfg_legacy)
    try:
        sample_c9 = ds_c9[0]
        sample_legacy = ds_legacy[0]
        with torch.no_grad():
            pred_c9 = model_c9.predict(
                sample_c9["state"].unsqueeze(0), sample_c9["images"].unsqueeze(0)
            )
            pred_legacy = model_legacy.predict(
                sample_legacy["state"].unsqueeze(0),
                sample_legacy["images"].unsqueeze(0),
            )
        assert torch.equal(pred_c9, pred_legacy)
    finally:
        release_capture_cache()

    # ACTInferenceSession.step accepts camera dicts in any key order and fails closed on missing/extra keys
    session = ACTInferenceSession(model_c9, cfg_c9)
    cam_tensors = {
        key: sample_c9["images"][i] for i, key in enumerate(CANONICAL_CAMERA_KEYS)
    }
    legacy_dict = {key: cam_tensors[key] for key in legacy_order}
    out_tensor = session.step(sample_c9["state"].numpy(), sample_c9["images"])
    session.reset()
    out_dict = session.step(sample_c9["state"].numpy(), legacy_dict)
    assert torch.allclose(torch.from_numpy(out_tensor), torch.from_numpy(out_dict))

    with pytest.raises(ValueError, match="Expected camera dict keys"):
        session.step(
            sample_c9["state"].numpy(),
            {"observation.images.head": cam_tensors["observation.images.head"]},
        )
    with pytest.raises(ValueError, match="Expected camera dict keys"):
        session.step(
            sample_c9["state"].numpy(),
            {
                **legacy_dict,
                "observation.images.extra": cam_tensors["observation.images.head"],
            },
        )

    # Checkpoint with legacy-ordered camera_identity aligns to C9 order on reload
    legacy_cam_id = model_c9.camera_identity.detach().clone()
    perm_to_legacy = [CANONICAL_CAMERA_KEYS.index(k) for k in legacy_order]
    reordered_sd = dict(model_c9.state_dict())
    reordered_sd["camera_identity"] = legacy_cam_id[:, perm_to_legacy, :].clone()
    aligned_sd = align_camera_state_dict(
        reordered_sd, legacy_order, CANONICAL_CAMERA_KEYS
    )
    assert torch.equal(aligned_sd["camera_identity"], legacy_cam_id)


def test_single_and_dual_excused_not_verified_provenance(
    synthetic_inputs, tiny_config, tmp_path
):
    root, policy, manifest = synthetic_inputs

    # 1. Single-excused: synthetic fixture produces C10_REAL_EPISODE (synthetic)
    run_single = tmp_path / "single_excused"
    summary_single = train_act(
        root,
        tiny_config,
        output_dir=run_single,
        smoke_test=True,
        allow_synthetic_eval=True,
        input_manifest_path=manifest,
        policy_path=policy,
    )
    expected_single = [
        {
            "check_id": "C10_REAL_EPISODE",
            "observed": "synthetic",
            "label": "C10_REAL_EPISODE (synthetic)",
        }
    ]
    assert summary_single["excused_not_verified_checks"] == expected_single
    ckpt_single = torch.load(
        summary_single["checkpoint_path"], map_location="cpu", weights_only=True
    )
    assert ckpt_single["gate_status"]["excused_not_verified_checks"] == expected_single
    assert (
        ckpt_single["gate_evidence"]["excused_not_verified_checks"] == expected_single
    )
    card_single = json.loads(
        (run_single / "model_card.json").read_text(encoding="utf-8")
    )
    assert card_single["governance"]["acceptance_status"] == "NOT_VERIFIED_PHYSICAL"
    assert card_single["governance"]["production_acceptance"] == "NOT_VERIFIED"
    assert card_single["governance"]["excused_not_verified_checks"] == expected_single
    assert "C10_REAL_EPISODE (synthetic)" in (run_single / "model_card.md").read_text(
        encoding="utf-8"
    )

    # 2. Dual-excused helper extraction: raw qa_report findings vs explicit GateStatus field
    dual_findings = [
        {
            "check_id": "C10_REAL_EPISODE",
            "status": "NOT_VERIFIED",
            "observed": "synthetic",
        },
        {
            "check_id": "C10_CALIBRATION",
            "status": "NOT_VERIFIED",
            "observed": {"status": "not_measured"},
        },
        {"check_id": "C10_VIDEO", "status": "PASS", "observed": {"frames": 2}},
    ]
    extracted_from_report = extract_excused_not_verified_checks(
        qa_report={"findings": dual_findings}, is_synthetic_override=True
    )
    expected_dual = [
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
    assert extracted_from_report == expected_dual

    class _MockGateStatus:
        excused_not_verified_checks = (
            "C10_REAL_EPISODE: synthetic",
            "C10_CALIBRATION: not_measured",
        )

    assert extract_excused_not_verified_checks(_MockGateStatus()) == expected_dual

    manual_card = build_model_card(
        checkpoint_sha256="abc",
        config=tiny_config.to_dict(),
        gate_evidence={
            "decision": {},
            "report_sha256": "def",
            "input_manifest": {},
            "input_manifest_sha256": "ghi",
        },
        provenance={"git_commit": "0" * 40},
        train_episodes=[0],
        val_episodes=[1],
        excused_not_verified_checks=expected_dual,
    )
    _, manual_md = write_model_card(tmp_path / "manual_card", manual_card)
    manual_md_text = manual_md.read_text(encoding="utf-8")
    assert "C10_CALIBRATION (not_measured)" in manual_md_text
    assert "C10_REAL_EPISODE (synthetic)" in manual_md_text

    # 3. End-to-end dual-excused training provenance (without modifying gate.py)
    def wrapped_gate(*args, **kwargs):
        gs = real_verify_training_gate(*args, **kwargs)
        gs.qa_report = {
            **gs.qa_report,
            "findings": [
                *gs.qa_report["findings"],
                {
                    "check_id": "C10_CALIBRATION",
                    "status": "NOT_VERIFIED",
                    "observed": {"status": "not_measured"},
                },
            ],
        }
        return gs

    run_dual = tmp_path / "dual_excused"
    with patch(
        "oa_embodied_ai.training.cli.verify_training_gate", side_effect=wrapped_gate
    ):
        summary_dual = train_act(
            root,
            tiny_config,
            output_dir=run_dual,
            smoke_test=True,
            allow_synthetic_eval=True,
            input_manifest_path=manifest,
            policy_path=policy,
        )
    assert summary_dual["excused_not_verified_checks"] == expected_dual
    ckpt_dual = torch.load(
        summary_dual["checkpoint_path"], map_location="cpu", weights_only=True
    )
    assert ckpt_dual["gate_status"]["excused_not_verified_checks"] == expected_dual
    card_dual = json.loads((run_dual / "model_card.json").read_text(encoding="utf-8"))
    assert card_dual["governance"]["acceptance_status"] == "NOT_VERIFIED_PHYSICAL"
    assert card_dual["governance"]["production_acceptance"] == "NOT_VERIFIED"
    assert card_dual["governance"]["excused_not_verified_checks"] == expected_dual
    md_dual = (run_dual / "model_card.md").read_text(encoding="utf-8")
    assert "C10_CALIBRATION (not_measured)" in md_dual
    assert "C10_REAL_EPISODE (synthetic)" in md_dual
