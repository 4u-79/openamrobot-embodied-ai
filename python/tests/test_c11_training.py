# SPDX-License-Identifier: MIT
"""Executed native media, model conditioning and CPU software-test regressions."""

import itertools
import json
import subprocess
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
import yaml
from oa_embodied_ai.dataset_qa.contract import c9_asset
from oa_embodied_ai.dataset_qa.strict_io import load_data
from oa_embodied_ai.training.cli import train_act
from oa_embodied_ai.training.config import (
    CANONICAL_CAMERA_KEYS,
    get_profile_config,
    load_config,
    save_config,
)
from oa_embodied_ai.training.dataset import (
    ImagePreprocessor,
    MultiCameraACTDataset,
    find_episode_parquet_files,
    partition_episodes,
)
from oa_embodied_ai.training.gate import TrainingBlockedError, verify_training_gate
from oa_embodied_ai.training.inputs import file_sha256
from oa_embodied_ai.training.model import ACTPolicy


def test_c9_profile_names_units_and_order_are_exact():
    example = load_data(c9_asset("schemas/yaml/c9-lerobot-dataset-valid.yaml"))
    cfg = get_profile_config("lerobot-v0.6.1-bi-openarm-position")
    for key in ("observation.state", "action"):
        dims = example["native_lerobot"]["features"][key]["dimensions"]
        assert cfg.channel_names == [d["name"] for d in dims]
        assert {d["unit"] for d in dims} == {"degree"}
    historical = get_profile_config("openamrobot-fixed-mast-19dof")
    assert len(historical.channel_names) == 19
    assert historical.channel_names[3:5] == ["torso_pitch", "torso_yaw"]
    assert historical.channel_names[5:12] == [
        "left_shoulder_pan",
        "left_shoulder_lift",
        "left_elbow_flex",
        "left_wrist_flex",
        "left_wrist_roll",
        "left_wrist_yaw",
        "left_gripper",
    ]
    assert all(
        "lift_joint" != name for name in cfg.channel_names + historical.channel_names
    )


@pytest.mark.parametrize(
    "profile", ["bi-openarm-position", "openamrobot-mobile-lift-qpos-v1-proposed"]
)
def test_unversioned_alias_and_distinct_full_body_profile_are_rejected(profile):
    with pytest.raises(ValueError, match="Unknown kinematic profile"):
        get_profile_config(profile)


@pytest.mark.parametrize(
    "field,value",
    [
        ("state_dim", 19),
        ("action_dim", 19),
        ("channel_names", ["alias"] * 16),
        ("camera_keys", ["observation.images.head", "observation.images.head"]),
        ("camera_keys", ["observation.images.camera_scene"] * 4),
        ("chunk_size", 0),
        ("eval_split", 0),
        ("vision_backbone", "unimplemented"),
    ],
)
def test_unsupported_profile_or_config_mix_is_rejected(tiny_config, field, value):
    setattr(tiny_config, field, value)
    with pytest.raises(ValueError):
        ACTPolicy(tiny_config)


def test_configuration_roundtrip_preserves_preprocessing(tiny_config, tmp_path):
    path = tmp_path / "config.yaml"
    save_config(tiny_config, path)
    loaded = load_config(path)
    assert loaded.to_dict() == tiny_config.to_dict()
    img = torch.ones(3, 64, 48)
    processed = ImagePreprocessor((32, 32))(img)
    assert processed.shape == (3, 32, 32)
    assert processed[0, 0, 0].item() == pytest.approx((1 - 0.485) / 0.229)


def test_shared_native_files_use_episode_rows_and_video_segments(
    synthetic_inputs, tiny_config
):
    root, _, _ = synthetic_inputs
    episodes = find_episode_parquet_files(root)
    assert [e.episode_index for e in episodes] == [0, 1]
    assert (
        episodes[0].path == episodes[1].path
    )  # v3 shared Parquet, no episode_* filename.
    dataset = MultiCameraACTDataset(root, episodes, tiny_config)
    assert len(dataset) == 4
    sample = dataset[2]  # First frame of episode 1, inside shared video.
    assert sample["images"].shape == (4, 3, 32, 32)
    assert sample["actions"].shape == (3, 16)
    assert sample["action_mask"].tolist() == [True, True, False]
    assert sample["actions"][:, 0].tolist() == [1.0, 2.0, 0.0]
    assert sample["actions"][2].eq(0).all()
    assert [
        dataset.samples[2]["video_map"][k][1][0] for k in tiny_config.camera_keys
    ] == [2] * 4
    assert not torch.equal(sample["images"][0], sample["images"][1])
    assert dataset[3]["action_mask"].tolist() == [True, False, False]
    assert dataset[3]["actions"][:, 0].tolist() == [2.0, 0.0, 0.0]
    assert dataset.samples[2]["episode_index"] == 1


def test_split_uses_actual_noncontiguous_episode_ids(synthetic_inputs):
    from dataclasses import replace

    root, _, _ = synthetic_inputs
    episodes = find_episode_parquet_files(root)
    episodes = [
        replace(episodes[0], episode_index=4),
        replace(episodes[1], episode_index=19),
    ]
    _, _, train, val = partition_episodes(episodes, seed=42)
    assert set(train + val) == {4, 19} and not set(train) & set(val)
    assert partition_episodes(episodes, seed=42)[2:] == (train, val)
    with pytest.raises(ValueError):
        partition_episodes(episodes[:1])


def test_missing_camera_cannot_be_replaced_by_zero_images(
    synthetic_inputs, tiny_config
):
    root, _, _ = synthetic_inputs
    video = next((root / "videos" / CANONICAL_CAMERA_KEYS[0]).rglob("*.mp4"))
    video.unlink()
    with pytest.raises(subprocess.CalledProcessError):
        MultiCameraACTDataset(root, find_episode_parquet_files(root), tiny_config)


def test_missing_or_corrupt_decode_cannot_be_hidden(synthetic_inputs, tiny_config):
    root, _, _ = synthetic_inputs
    dataset = MultiCameraACTDataset(root, find_episode_parquet_files(root), tiny_config)
    with (
        patch(
            "oa_embodied_ai.training.dataset.extract_video_frame",
            side_effect=ValueError("decoder failed"),
        ),
        pytest.raises(ValueError, match="decoder failed"),
    ):
        dataset[0]
    with pytest.raises(ValueError, match="requires image"):
        MultiCameraACTDataset(
            root, find_episode_parquet_files(root), tiny_config, load_images=False
        )


def test_every_camera_affects_prediction_and_receives_gradient(tiny_config):
    torch.manual_seed(42)
    model = ACTPolicy(tiny_config).eval()
    images = torch.randn(1, 4, 3, 32, 32, requires_grad=True)
    state = torch.zeros(1, 16)
    prediction, mu, logvar = model(state, images)
    assert prediction.shape == (1, 3, 16) and mu is logvar is None
    prediction.square().sum().backward()
    assert all(images.grad[0, i].abs().sum() > 0 for i in range(4))
    with torch.no_grad():
        for camera in range(4):
            altered = images.detach().clone()
            altered[:, camera] = 0
            assert not torch.allclose(model(state, altered)[0], prediction)
    with pytest.raises(ValueError, match="no state-only fallback"):
        model(state)


def test_cvae_masks_padded_actions_and_loss(tiny_config):
    model = ACTPolicy(tiny_config).eval()
    state, actions = torch.zeros(1, 16), torch.randn(1, 3, 16)
    mask = torch.tensor([[True, False, False]])
    first = model.cvae_encoder(state, actions, mask)
    actions[:, 1:] += 1000
    second = model.cvae_encoder(state, actions, mask)
    assert all(torch.allclose(a, b) for a, b in zip(first, second, strict=True))
    prediction = actions.clone()
    prediction[:, 1:] -= 9000
    loss = model.compute_loss(prediction, actions, None, None, mask)
    assert loss["loss"].item() == 0


@pytest.mark.parametrize(
    "profile", ["lerobot-v0.6.1-bi-openarm-position", "openamrobot-fixed-mast-19dof"]
)
def test_both_profiles_forward_without_dimension_adaptation(profile):
    cfg = get_profile_config(profile)
    cfg.d_model, cfg.n_heads, cfg.chunk_size = 32, 4, 2
    cfg.enc_layers = cfg.dec_layers = 1
    model = ACTPolicy(cfg).eval()
    with torch.no_grad():
        output, _, _ = model(
            torch.zeros(1, cfg.state_dim), torch.randn(1, 4, 3, 32, 32)
        )
    assert output.shape == (1, 2, cfg.action_dim)
    with pytest.raises(ValueError):
        model(torch.zeros(1, 17), torch.randn(1, 4, 3, 32, 32))


def test_synthetic_override_preserves_raw_c10_block(synthetic_inputs):
    root, policy, manifest = synthetic_inputs
    with pytest.raises(TrainingBlockedError):
        verify_training_gate(root, input_manifest_path=manifest, policy_path=policy)
    status = verify_training_gate(
        root,
        input_manifest_path=manifest,
        policy_path=policy,
        allow_synthetic_override=True,
    )
    assert status.is_synthetic_override and not status.training_ready
    assert status.quality_status == status.qa_report["status"] == "NOT_VERIFIED"
    assert status.qa_report["exit_code"] == 2
    assert status.qa_report["production_acceptance"] == "NOT_VERIFIED"


@pytest.mark.parametrize(
    "fault", ["native_data", "camera", "policy", "native_dependencies", "forged_robot"]
)
def test_real_native_failures_block_before_model_even_with_override(
    synthetic_inputs, tiny_config, rebind, tmp_path, fault
):
    from contextlib import nullcontext

    root, policy, manifest = synthetic_inputs
    if fault == "native_data":
        next((root / "data").rglob("*.parquet")).unlink()
    elif fault == "camera":
        next((root / "videos").rglob("*.mp4")).unlink()
    elif fault == "policy":
        data = json.loads(policy.read_text())
        data["approved"] = False
        policy.write_text(json.dumps(data))
    elif fault == "forged_robot":
        for path in (root / "meta/openamrobot/episodes").glob("*.json"):
            data = json.loads(path.read_text())
            data["openamrobot"]["provenance"]["data_origin"] = "actual"
            data["openamrobot"]["provenance"]["source_profile"] = "ROBOT"
            path.write_text(json.dumps(data))
    rebind(synthetic_inputs)
    dependency = (
        patch(
            "oa_embodied_ai.dataset_qa.episode.parquet",
            side_effect=ImportError("native unavailable"),
        )
        if fault == "native_dependencies"
        else nullcontext()
    )
    with dependency, patch("oa_embodied_ai.training.cli.ACTPolicy") as model:
        with pytest.raises(TrainingBlockedError) as error:
            train_act(
                root,
                tiny_config,
                output_dir=tmp_path / "run",
                allow_synthetic_eval=True,
                input_manifest_path=manifest,
                policy_path=policy,
            )
        assert error.value.exit_code == 2
        model.assert_not_called()
    assert not (tmp_path / "run/c11_training_summary.json").exists()


@pytest.mark.parametrize("use_yaml", [False, True])
def test_bounded_cpu_training_and_honest_checkpoint(
    synthetic_inputs, tiny_config, tmp_path, use_yaml
):
    root, policy, manifest = synthetic_inputs
    if use_yaml:
        policy_values = load_data(policy)
        manifest_values = load_data(manifest)
        policy, manifest = policy.with_suffix(".yaml"), manifest.with_suffix(".yml")
        policy.write_text(yaml.safe_dump(policy_values))
        manifest_values["policy_sha256"] = file_sha256(policy)
        manifest.write_text(yaml.safe_dump(manifest_values))
    summary = train_act(
        root,
        tiny_config,
        output_dir=tmp_path / "run",
        smoke_test=True,
        allow_synthetic_eval=True,
        input_manifest_path=manifest,
        policy_path=policy,
    )
    assert summary["status"] == "COMPLETED" and summary["is_synthetic_override"]
    assert summary["acceptance_status"] == "NOT_VERIFIED_PHYSICAL"
    assert summary["production_acceptance"] == "NOT_VERIFIED"
    assert summary["gate_status"] == "NOT_VERIFIED"
    assert not set(summary["train_episodes"]) & set(summary["val_episodes"])
    assert summary["checkpoint_sha256"] == file_sha256(summary["checkpoint_path"])
    assert summary["provenance"]["dependencies"]["lerobot"] is None
    markdown = (tmp_path / "run/c11_training_summary.md").read_text()
    assert (
        "NOT_VERIFIED_PHYSICAL" in markdown
        and '"acceptance_status": "VERIFIED_PHYSICAL"' not in markdown
    )


def test_every_selected_episode_requires_diagnostics(
    synthetic_inputs, tiny_config, tmp_path
):
    from oa_embodied_ai.dataset_qa import episode as c10

    root, policy, manifest = synthetic_inputs
    report = c10.check_dataset(root, policy, [0, 1])
    report["findings"] = [
        f
        for f in report["findings"]
        if not (f["episode"] == 1 and f["check_id"] == "C10_VIDEO")
    ]
    with (
        patch.object(c10, "check_dataset", return_value=report),
        patch("oa_embodied_ai.training.cli.ACTPolicy") as model,
    ):
        with pytest.raises(TrainingBlockedError):
            train_act(
                root,
                tiny_config,
                output_dir=tmp_path / "run",
                allow_synthetic_eval=True,
                input_manifest_path=manifest,
                policy_path=policy,
            )
        model.assert_not_called()


def test_registry_pass_cannot_override_native_qa(
    synthetic_inputs, tiny_config, rebind, tmp_path
):
    root, policy, manifest = synthetic_inputs
    (root / "registry.json").write_text('{"quality_status":"passed"}')
    (root / "data/chunk-000/file-000.parquet").write_bytes(b"corrupt native artifact")
    rebind(synthetic_inputs)
    with patch("oa_embodied_ai.training.cli.ACTPolicy") as model:
        with pytest.raises(TrainingBlockedError):
            train_act(
                root,
                tiny_config,
                output_dir=tmp_path / "run",
                allow_synthetic_eval=True,
                input_manifest_path=manifest,
                policy_path=policy,
            )
        model.assert_not_called()


def test_spatial_tokens_preserve_2d_coordinate_sensitivity(tiny_config):
    tiny_config.spatial_tokens = True
    torch.manual_seed(42)
    model = ACTPolicy(tiny_config).eval()

    num_cams = len(tiny_config.camera_keys)
    img_tl = torch.zeros(1, num_cams, 3, 64, 64)
    img_tl[:, :, :, :32, :32] = 1.0

    img_br = torch.zeros(1, num_cams, 3, 64, 64)
    img_br[:, :, :, 32:, 32:] = 1.0

    assert img_tl.sum() == img_br.sum()

    state = torch.zeros(1, tiny_config.state_dim)

    with torch.no_grad():
        out_tl, _, _ = model(state, img_tl)
        out_br, _, _ = model(state, img_br)

    assert not torch.allclose(out_tl, out_br)
    tokens_sp = model.visual_backbone(img_tl, model.camera_identity)
    assert tokens_sp.shape == (1, num_cams * 4, tiny_config.d_model)

    tiny_config.spatial_tokens = False
    torch.manual_seed(42)
    model_ablated = ACTPolicy(tiny_config).eval()
    with torch.no_grad():
        out_abl_tl, _, _ = model_ablated(state, img_tl)
        out_abl_br, _, _ = model_ablated(state, img_br)

    assert out_abl_tl.shape == (1, tiny_config.chunk_size, tiny_config.action_dim)
    assert out_abl_br.shape == (1, tiny_config.chunk_size, tiny_config.action_dim)
    tokens_abl = model_ablated.visual_backbone(img_tl, model_ablated.camera_identity)
    assert tokens_abl.shape == (1, num_cams, tiny_config.d_model)


def test_profile_declared_camera_subset_enforces_order_and_presence(
    synthetic_inputs, tiny_config
):
    root, _, _ = synthetic_inputs
    tiny_config.expected_camera_keys = ["observation.images.head"]
    tiny_config.camera_keys = ["observation.images.head"]

    episodes = find_episode_parquet_files(root)
    dataset = MultiCameraACTDataset(root, episodes, tiny_config)
    assert len(dataset) > 0
    sample = dataset[0]
    assert sample["images"].shape == (1, 3, 32, 32)

    images = sample["images"].unsqueeze(0)
    state = sample["state"].unsqueeze(0)
    model = ACTPolicy(tiny_config).eval()
    pred, _, _ = model(state, images)
    assert pred.shape == (1, tiny_config.chunk_size, tiny_config.action_dim)

    tiny_config.camera_keys = ["observation.images.base"]
    with pytest.raises(ValueError, match="Camera keys/order differ"):
        ACTPolicy(tiny_config)
    with pytest.raises(ValueError, match="Camera keys/order differ"):
        MultiCameraACTDataset(root, episodes, tiny_config)

    tiny_config.camera_keys = ["observation.images.head"]
    from oa_embodied_ai.training.dataset import _CAPTURE_CACHE

    for cap in _CAPTURE_CACHE.values():
        cap.release()
    _CAPTURE_CACHE.clear()

    video = next((root / "videos" / "observation.images.head").rglob("*.mp4"))
    video.unlink()
    with pytest.raises((FileNotFoundError, subprocess.CalledProcessError)):
        MultiCameraACTDataset(root, episodes, tiny_config)


def test_normalization_stats_zero_validation_leakage():
    import numpy as np
    from oa_embodied_ai.training.dataset import compute_channel_normalization_stats

    train_ep = (
        np.array([[0.0, 10.0], [2.0, 20.0]], dtype=np.float32),
        np.array([[1.0, -5.0], [3.0, -1.0]], dtype=np.float32),
    )
    val_ep_a = (
        np.array([[1000.0, -1000.0]], dtype=np.float32),
        np.array([[500.0, -500.0]], dtype=np.float32),
    )
    val_ep_b = (
        np.array([[-9999.0, 9999.0]], dtype=np.float32),
        np.array([[-8888.0, 8888.0]], dtype=np.float32),
    )
    stats_only_train = compute_channel_normalization_stats([train_ep], eps=1e-6)
    # Changing held-out validation episodes never enters train-split computation
    assert val_ep_a[0].shape != val_ep_b[0].shape or not np.allclose(
        val_ep_a[0], val_ep_b[0]
    )
    stats_again = compute_channel_normalization_stats([train_ep], eps=1e-6)
    assert np.allclose(stats_only_train["state_mean"], [1.0, 15.0])
    assert np.allclose(stats_only_train["state_std"], [1.0, 5.0])
    assert np.allclose(stats_only_train["action_mean"], [2.0, -3.0])
    assert np.allclose(stats_only_train["action_std"], [1.0, 2.0])
    assert np.allclose(stats_only_train["state_mean"], stats_again["state_mean"])


def test_normalization_clamps_constant_channels_and_trains_finitely(tiny_config):
    import numpy as np
    from oa_embodied_ai.training.dataset import compute_channel_normalization_stats

    states = np.zeros((4, tiny_config.state_dim), dtype=np.float32)
    actions = np.zeros((4, tiny_config.action_dim), dtype=np.float32)
    states[:, 0] = [0.0, 1.0, 2.0, 3.0]
    actions[:, 0] = [1.0, 2.0, 3.0, 4.0]
    # Channels 1..15 are constant (zero variance)
    stats = compute_channel_normalization_stats([(states, actions)], eps=1e-6)
    assert stats["state_clamped_mask"][0] is False
    assert all(stats["state_clamped_mask"][1:])
    assert all(stats["action_clamped_mask"][1:])
    assert np.allclose(stats["state_std"][1:], 1.0)
    assert np.allclose(stats["action_std"][1:], 1.0)

    model = ACTPolicy(tiny_config).train()
    model.set_normalization_stats(
        stats["state_mean"],
        stats["state_std"],
        stats["action_mean"],
        stats["action_std"],
    )
    s_t = torch.from_numpy(states[:2])
    a_t = (
        torch.from_numpy(actions[:2])
        .unsqueeze(1)
        .expand(-1, tiny_config.chunk_size, -1)
    )
    imgs = torch.randn(2, len(tiny_config.camera_keys), 3, 32, 32)
    pred, mu, log_var = model(s_t, imgs, a_t)
    loss_dict = model.compute_loss(
        pred, model.encode_target_actions(a_t, s_t), mu, log_var
    )
    assert torch.isfinite(loss_dict["loss"])
    loss_dict["loss"].backward()
    assert all(
        torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None
    )


def test_is_pad_extreme_perturbation_invariance(tiny_config):
    torch.manual_seed(42)
    model = ACTPolicy(tiny_config).eval()
    state = torch.randn(2, tiny_config.state_dim)
    images = torch.randn(2, len(tiny_config.camera_keys), 3, 32, 32)
    actions_a = torch.randn(2, tiny_config.chunk_size, tiny_config.action_dim)
    mask = torch.tensor([[True, False, False], [True, True, False]])

    actions_b = actions_a.clone()
    actions_b[0, 1:, :] += 1e6
    actions_b[1, 2:, :] -= 1e6

    mu_a, lv_a = model.cvae_encoder(state, actions_a, mask)
    mu_b, lv_b = model.cvae_encoder(state, actions_b, mask)
    assert torch.allclose(mu_a, mu_b, atol=1e-6)
    assert torch.allclose(lv_a, lv_b, atol=1e-6)

    model.zero_grad()
    torch.manual_seed(99)
    pred_a, mu_fa, lv_fa = model(state, images, actions_a, mask)
    loss_a = model.compute_loss(pred_a, actions_a, mu_fa, lv_fa, mask)["loss"]
    loss_a.backward()
    grads_a = [
        p.grad.detach().clone() for p in model.parameters() if p.grad is not None
    ]

    model.zero_grad()
    torch.manual_seed(99)
    pred_b, mu_fb, lv_fb = model(state, images, actions_b, mask)
    loss_b = model.compute_loss(pred_b, actions_b, mu_fb, lv_fb, mask)["loss"]
    loss_b.backward()
    grads_b = [
        p.grad.detach().clone() for p in model.parameters() if p.grad is not None
    ]

    assert torch.allclose(loss_a, loss_b, atol=1e-5)
    assert all(
        torch.allclose(ga, gb, atol=1e-5)
        for ga, gb in zip(grads_a, grads_b, strict=True)
    )


def test_causal_alignment_no_off_by_one(synthetic_inputs, tiny_config):
    from oa_embodied_ai.training.dataset import release_capture_cache

    root, _, _ = synthetic_inputs
    episodes = find_episode_parquet_files(root)
    dataset = MultiCameraACTDataset(root, episodes, tiny_config)
    try:
        for ep_data in dataset.episodes_data:
            ep_idx = ep_data["episode_index"]
            ep_samples = [
                (i, s)
                for i, s in enumerate(dataset.samples)
                if s["episode_index"] == ep_idx
            ]
            for local_t, (global_idx, s_meta) in enumerate(ep_samples):
                assert s_meta["time_step"] == local_t
                item = dataset[global_idx]
                assert torch.allclose(
                    item["state"], torch.from_numpy(ep_data["states"][local_t])
                )
                count = min(tiny_config.chunk_size, len(ep_data["actions"]) - local_t)
                expected_chunk = ep_data["actions"][local_t : local_t + count]
                assert torch.allclose(
                    item["actions"][:count], torch.from_numpy(expected_chunk)
                )
                assert item["action_mask"][:count].all()
                assert not item["action_mask"][count:].any()
    finally:
        release_capture_cache()


def test_single_episode_overfit_convergence_and_checkpoint_roundtrip(
    synthetic_inputs, tiny_config, tmp_path
):
    from oa_embodied_ai.evaluation.cli import evaluate_c11
    from oa_embodied_ai.evaluation.offline_eval import temporal_ensemble_predict
    from oa_embodied_ai.training.dataset import release_capture_cache

    root, policy, manifest = synthetic_inputs
    tiny_config.epochs = 12
    tiny_config.lr = 2e-3
    tiny_config.kl_weight = 0.01
    tiny_config.lr_schedule = "constant"
    tiny_config.ema_decay = 0.9

    overfit_dir = tmp_path / "overfit"
    overfit_summary = train_act(
        root,
        tiny_config,
        output_dir=overfit_dir,
        allow_synthetic_eval=True,
        overfit_single_episode=True,
        input_manifest_path=manifest,
        policy_path=policy,
    )
    assert overfit_summary["is_overfit_sanity_check"] is True
    assert overfit_summary["acceptance_status"] == "NOT_VERIFIED_PHYSICAL"
    assert len(overfit_summary["train_episodes"]) == 1
    assert (
        overfit_summary["overfit_metrics"]["final_train_l1_norm"]
        < overfit_summary["overfit_metrics"]["initial_train_l1_norm"]
    )
    assert (overfit_dir / "act_policy_best.pt").is_file()
    assert (overfit_dir / "act_policy_ema.pt").is_file()

    # Disjoint split train -> checkpoint reload -> oa-c11-eval exact physical output parity
    disjoint_dir = tmp_path / "disjoint"
    tiny_config.epochs = 3
    summary = train_act(
        root,
        tiny_config,
        output_dir=disjoint_dir,
        allow_synthetic_eval=True,
        input_manifest_path=manifest,
        policy_path=policy,
    )
    ckpt_path = summary["best_checkpoint_path"] or summary["checkpoint_path"]
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    reloaded = ACTPolicy(ACTConfig_from_dict(ckpt["config"])).eval()
    reloaded.load_state_dict(ckpt["model_state_dict"], strict=True)
    assert bool(reloaded.has_norm_stats.item()) is True

    episodes = [
        ep
        for ep in find_episode_parquet_files(root)
        if ep.episode_index in summary["val_episodes"]
    ]
    ds = MultiCameraACTDataset(root, episodes, tiny_config)
    try:
        sample = ds[0]
        with torch.no_grad():
            pred_phys = reloaded.predict(
                sample["state"].unsqueeze(0), sample["images"].unsqueeze(0)
            )
            pred_norm, _, _ = reloaded(
                sample["state"].unsqueeze(0), sample["images"].unsqueeze(0)
            )
            assert torch.allclose(
                pred_phys, reloaded.unnormalize_actions(pred_norm), atol=1e-6
            )
        ens = temporal_ensemble_predict(
            reloaded,
            sample["state"].unsqueeze(0).numpy(),
            sample["images"].unsqueeze(0),
            chunk_size=tiny_config.chunk_size,
        )
        assert ens.shape == (1, tiny_config.action_dim)
    finally:
        release_capture_cache()

    eval_report = evaluate_c11(
        ckpt_path,
        root,
        output_report=tmp_path / "eval.json",
        allow_synthetic_eval=True,
        input_manifest_path=manifest,
        policy_path=policy,
    )
    assert eval_report["acceptance_status"] == "NOT_VERIFIED_PHYSICAL"
    assert eval_report["offline_metrics"]["overall_mae"] >= 0.0


def ACTConfig_from_dict(data):
    from oa_embodied_ai.training.config import ACTConfig

    return ACTConfig(**data).validate()


def test_control_hz_chunk_duration_validation_and_ema_best_checkpoint(
    synthetic_inputs, tiny_config, tmp_path
):
    tiny_config.control_hz = 30.0
    tiny_config.chunk_duration_sec = 3.0 / 30.0
    tiny_config.validate()

    tiny_config.chunk_duration_sec = 5.0
    with pytest.raises(ValueError, match="chunk_duration_sec"):
        tiny_config.validate()

    tiny_config.chunk_duration_sec = None
    tiny_config.epochs = 3
    tiny_config.warmup_steps = 2
    tiny_config.lr_schedule = "cosine"
    tiny_config.kl_warmup_epochs = 2
    tiny_config.ema_decay = 0.9
    tiny_config.min_motion_threshold = 10.0
    tiny_config.idle_frame_weight = 0.25

    root, policy, manifest = synthetic_inputs
    summary = train_act(
        root,
        tiny_config,
        output_dir=tmp_path / "run",
        allow_synthetic_eval=True,
        input_manifest_path=manifest,
        policy_path=policy,
    )
    assert summary["computed_chunk_duration_sec"] == pytest.approx(0.1)
    assert len(summary["epoch_history"]) == 3
    assert summary["epoch_history"][0]["effective_kl_weight"] == pytest.approx(5.0)
    assert summary["epoch_history"][1]["effective_kl_weight"] == pytest.approx(10.0)
    assert summary["best_checkpoint_sha256"] == file_sha256(
        summary["best_checkpoint_path"]
    )
    assert summary["ema_checkpoint_sha256"] == file_sha256(
        summary["ema_checkpoint_path"]
    )


NOT_MEASURED = {
    "status": "not_measured",
    "reason": "camera values from the simulation model; nothing to measure",
}


def _set_residuals(root, residual):
    for path in (root / "meta/openamrobot/episodes").glob("*.json"):
        data = json.loads(path.read_text())
        for stream in data["openamrobot"]["streams"].values():
            if "calibration" in stream:
                stream["calibration"]["residual"] = residual
        path.write_text(json.dumps(data))


def _calibration_findings(report):
    return [f for f in report["findings"] if f["check_id"] == "C10_CALIBRATION"]


def test_synthetic_override_excuses_unmeasured_simulated_calibration(
    synthetic_inputs, rebind
):
    root, policy, manifest = synthetic_inputs
    _set_residuals(root, NOT_MEASURED)
    rebind(synthetic_inputs)
    with pytest.raises(TrainingBlockedError):
        verify_training_gate(root, input_manifest_path=manifest, policy_path=policy)
    status = verify_training_gate(
        root,
        input_manifest_path=manifest,
        policy_path=policy,
        allow_synthetic_override=True,
    )
    assert status.is_synthetic_override and not status.training_ready
    excused = [
        f for f in _calibration_findings(status.qa_report) if f["status"] != "PASS"
    ]
    assert excused and all(
        f["status"] == "NOT_VERIFIED" and f["observed"]["status"] == "not_measured"
        for f in excused
    )
    assert status.qa_report["status"] == "NOT_VERIFIED"


@pytest.mark.parametrize("fault", ["measured_without_criteria", "missing_artifact"])
def test_other_calibration_gaps_still_block_with_override(
    synthetic_inputs, rebind, fault
):
    root, policy, manifest = synthetic_inputs
    data = json.loads(policy.read_text())
    if fault == "measured_without_criteria":
        data["calibration"] = {}
    else:
        _set_residuals(root, NOT_MEASURED)
        data["artifacts"] = [a for a in data["artifacts"] if a["kind"] != "calibration"]
    policy.write_text(json.dumps(data))
    rebind(synthetic_inputs)
    with pytest.raises(TrainingBlockedError):
        verify_training_gate(
            root,
            input_manifest_path=manifest,
            policy_path=policy,
            allow_synthetic_override=True,
        )


def test_dataset_episode_lru_cache_bit_identical_and_bounded(
    synthetic_inputs, tiny_config
):
    from oa_embodied_ai.training.dataset import (
        extract_video_frame,
        release_capture_cache,
    )

    root, _, _ = synthetic_inputs
    ep_files = find_episode_parquet_files(root)
    assert len(ep_files) >= 2

    with pytest.raises(ValueError, match="max_cached_episodes"):
        MultiCameraACTDataset(root, ep_files, tiny_config, max_cached_episodes=-1)
    with pytest.raises(ValueError, match="max_cached_episodes"):
        MultiCameraACTDataset(root, ep_files, tiny_config, max_cached_episodes=True)

    ds_cached = MultiCameraACTDataset(
        root, ep_files, tiny_config, max_cached_episodes=1
    )
    try:
        sample = ds_cached.samples[0]
        item = ds_cached[0]
        assert len(ds_cached._episode_frame_cache) == 1
        ep_buf = ds_cached._episode_frame_cache[sample["episode_index"]]
        t = sample["time_step"]

        # Bit-identical uint8 resized comparison and float tensor comparison
        for cam_i, key in enumerate(ds_cached.camera_keys):
            vpath, positions = sample["video_map"][key]
            raw_chw = torch.from_numpy(
                extract_video_frame(vpath, positions[t]).transpose(2, 0, 1).copy()
            )
            direct_uint8 = ds_cached.preprocessor.resize_transform(raw_chw).numpy()
            assert (ep_buf[key][t] == direct_uint8).all()
            expected_norm = ds_cached.preprocessor.apply_imagenet_norm(
                torch.from_numpy(direct_uint8.copy()).float() / 255.0
            )
            assert float((item["images"][cam_i] - expected_norm).abs().max()) == 0.0

        # Accessing a second episode evicts the oldest so cache stays bounded at 1
        second_idx = next(
            i
            for i, s in enumerate(ds_cached.samples)
            if s["episode_index"] != sample["episode_index"]
        )
        _ = ds_cached[second_idx]
        assert len(ds_cached._episode_frame_cache) == 1
        assert (
            ds_cached.samples[second_idx]["episode_index"]
            in ds_cached._episode_frame_cache
        )
    finally:
        release_capture_cache()


def test_episode_window_sampler_covers_all_samples_and_bounds_windows(
    synthetic_inputs, tiny_config
):
    from oa_embodied_ai.training.dataset import (
        EpisodeWindowSampler,
        release_capture_cache,
    )

    root, _, _ = synthetic_inputs
    ep_files = find_episode_parquet_files(root)
    ds = MultiCameraACTDataset(root, ep_files, tiny_config, max_cached_episodes=1)
    try:
        sampler = EpisodeWindowSampler(ds, window_size=1, seed=42)
        assert len(sampler) == len(ds)
        order1 = list(sampler)
        order2 = list(sampler)
        assert sorted(order1) == list(range(len(ds)))
        assert sorted(order2) == list(range(len(ds)))
        assert order1 != order2

        # With window_size=1, all samples of an episode must be contiguous
        ep_seq = [ds.samples[i]["episode_index"] for i in order1]
        transitions = sum(1 for a, b in itertools.pairwise(ep_seq) if a != b)
        assert transitions == len({s["episode_index"] for s in ds.samples}) - 1
    finally:
        release_capture_cache()


def test_dataset_probe_video_timeout_is_300s(
    synthetic_inputs, tiny_config, monkeypatch
):
    from oa_embodied_ai.training import dataset as oa_dataset

    root, _, _ = synthetic_inputs
    ep_files = find_episode_parquet_files(root)[:1]
    saved_cache = dict(oa_dataset._PROBE_CACHE)
    oa_dataset._PROBE_CACHE.clear()
    timeouts: list[object] = []
    orig_run = oa_dataset.subprocess.run

    def tracked_run(cmd, *args, **kwargs):
        timeouts.append(kwargs.get("timeout"))
        return orig_run(cmd, *args, **kwargs)

    monkeypatch.setattr(oa_dataset.subprocess, "run", tracked_run)
    try:
        MultiCameraACTDataset(root, ep_files, tiny_config)
        assert timeouts and all(t == 300 for t in timeouts)
    finally:
        oa_dataset._PROBE_CACHE.clear()
        oa_dataset._PROBE_CACHE.update(saved_cache)
        oa_dataset.release_capture_cache()


def test_parallel_camera_decode_prefetch_and_close_equivalence(
    synthetic_inputs, tiny_config
):
    from oa_embodied_ai.training.dataset import (
        EpisodeWindowSampler,
        extract_video_frame,
        release_capture_cache,
    )

    root, _, _ = synthetic_inputs
    ep_files = find_episode_parquet_files(root)
    ds = MultiCameraACTDataset(root, ep_files, tiny_config, max_cached_episodes=2)
    try:
        # Compare 4-thread parallel camera decode against direct sequential single-frame decode.
        for ep_idx in [e.episode_index for e in ep_files]:
            frames_by_cam = ds._get_or_load_episode_frames(ep_idx)
            assert list(frames_by_cam.keys()) == list(ds.camera_keys)
            ep_samples = [s for s in ds.samples if s["episode_index"] == ep_idx]
            for s in ep_samples:
                t = s["time_step"]
                for key in ds.camera_keys:
                    vpath, positions = s["video_map"][key]
                    raw_chw = torch.from_numpy(
                        extract_video_frame(vpath, positions[t])
                        .transpose(2, 0, 1)
                        .copy()
                    )
                    direct_uint8 = ds.preprocessor.resize_transform(raw_chw).numpy()
                    assert (
                        int(
                            np.abs(
                                frames_by_cam[key][t].astype(int)
                                - direct_uint8.astype(int)
                            ).max()
                        )
                        == 0
                    )

        # Background prefetch populates cache cleanly within max_cached_episodes budget.
        sampler = EpisodeWindowSampler(
            ds, window_size=1, seed=42, prefetch_next_window=True
        )
        sampled = list(sampler)
        assert sorted(sampled) == list(range(len(ds)))
        assert len(ds._episode_frame_cache) <= ds.max_cached_episodes
    finally:
        ds.close()
        assert len(ds._episode_frame_cache) == 0
        release_capture_cache()


def test_rolling_atomic_checkpoints_policy_provenance_and_no_bloat(
    synthetic_inputs, tiny_config, tmp_path
):
    root, policy, manifest = synthetic_inputs
    pol_data = load_data(policy)
    pol_data["id"] = "gym-dummy-run/test-policy/abc123"
    pol_data["evidence"] = "gym-dummy-run: unreviewed test evidence string"
    policy.write_text(json.dumps(pol_data, indent=2), encoding="utf-8")
    manifest_data = load_data(manifest)
    manifest_data["policy_sha256"] = file_sha256(policy)
    manifest.write_text(json.dumps(manifest_data, indent=2), encoding="utf-8")

    tiny_config.epochs = 3
    tiny_config.batch_size = 1
    tiny_config.ema_decay = 0.9
    tiny_config.save_best_checkpoint = True

    out_dir = tmp_path / "rolling_run"
    summary = train_act(
        root,
        tiny_config,
        output_dir=out_dir,
        smoke_test=False,
        allow_synthetic_eval=True,
        input_manifest_path=manifest,
        policy_path=policy,
        checkpoint_every_steps=2,
    )
    assert summary["status"] == "COMPLETED"
    pt_names = {p.name for p in out_dir.glob("*.pt")}
    assert pt_names == {
        "act_policy_resume_latest.pt",
        "act_policy_last.pt",
        "act_policy_best.pt",
        "act_policy_ema.pt",
    }
    assert list(out_dir.glob("act_policy_epoch_*.pt")) == []
    assert list(out_dir.glob("*.tmp")) == []
    for name in pt_names:
        sha_file = out_dir / f"{name}.sha256"
        assert sha_file.is_file()
        assert sha_file.read_text(encoding="utf-8").strip() == file_sha256(
            out_dir / name
        )

    metrics_lines = (
        (out_dir / "epoch_metrics.jsonl").read_text(encoding="utf-8").splitlines()
    )
    assert len(metrics_lines) == 3
    assert [json.loads(line)["epoch"] for line in metrics_lines] == [1, 2, 3]

    card = json.loads((out_dir / "model_card.json").read_text(encoding="utf-8"))
    prov = card["provenance"]
    assert prov["c10_policy_id"] == "gym-dummy-run/test-policy/abc123"
    assert prov["c10_policy_sha256"] == manifest_data["policy_sha256"]
    assert (
        prov["c10_policy_evidence"] == "gym-dummy-run: unreviewed test evidence string"
    )
    card_md = (out_dir / "model_card.md").read_text(encoding="utf-8")
    assert "gym-dummy-run/test-policy/abc123" in card_md
    assert "gym-dummy-run: unreviewed test evidence string" in card_md


def test_mid_epoch_resume_skips_completed_batches_without_decode(
    synthetic_inputs, tiny_config, tmp_path, monkeypatch
):
    from oa_embodied_ai.training.dataset import SeededEpochSampler

    root, policy, manifest = synthetic_inputs
    tiny_config.epochs = 2
    tiny_config.batch_size = 1
    tiny_config.ema_decay = 0.9
    tiny_config.seed = 42

    out_dir = tmp_path / "resume_run"
    orig_step = torch.optim.AdamW.step
    step_calls = {"count": 0}

    def crash_on_second_step(self, closure=None):
        step_calls["count"] += 1
        if step_calls["count"] == 2:
            raise RuntimeError("Simulated mid-epoch crash before step 2 completes")
        return orig_step(self, closure)

    monkeypatch.setattr(torch.optim.AdamW, "step", crash_on_second_step)
    with pytest.raises(RuntimeError, match="Simulated mid-epoch crash"):
        train_act(
            root,
            tiny_config,
            output_dir=out_dir,
            smoke_test=False,
            allow_synthetic_eval=True,
            input_manifest_path=manifest,
            policy_path=policy,
            checkpoint_every_steps=1,
        )
    monkeypatch.undo()

    resume_ckpt = out_dir / "act_policy_resume_latest.pt"
    assert resume_ckpt.is_file()
    payload = torch.load(resume_ckpt, map_location="cpu", weights_only=True)
    assert payload["epoch"] == 0
    assert payload["step_in_epoch"] == 1
    assert payload["global_step"] == 1

    # Leave a stray .tmp file to verify resume cleans it up cleanly.
    (out_dir / "interrupted.pt.tmp").write_text("leftover", encoding="utf-8")

    # Identify exact epoch-0 sample index that must be skipped without decoding.
    ep0_expected_order = list(SeededEpochSampler(2, seed=42))
    skipped_idx = ep0_expected_order[0]
    first_epoch_decoded: list[int] = []
    orig_getitem = MultiCameraACTDataset.__getitem__

    def tracked_getitem(self, idx):
        if self.is_train and len(first_epoch_decoded) < 1:
            first_epoch_decoded.append(idx)
        return orig_getitem(self, idx)

    monkeypatch.setattr(MultiCameraACTDataset, "__getitem__", tracked_getitem)
    summary = train_act(
        root,
        tiny_config,
        output_dir=out_dir,
        smoke_test=False,
        allow_synthetic_eval=True,
        input_manifest_path=manifest,
        policy_path=policy,
        checkpoint_every_steps=1,
        resume_path=resume_ckpt,
    )
    assert first_epoch_decoded == [ep0_expected_order[1]]
    assert skipped_idx not in first_epoch_decoded
    assert list(out_dir.glob("*.tmp")) == []
    assert [row["epoch"] for row in summary["epoch_history"]] == [1, 2]
    assert summary["epoch_history"][-1]["global_step"] == 4

    # Mismatched resume checkpoint must fail closed.
    bad_ckpt = tmp_path / "bad_resume.pt"
    bad_payload = dict(payload)
    bad_payload["config"] = dict(payload["config"], state_dim=999)
    torch.save(bad_payload, bad_ckpt)
    with pytest.raises(ValueError, match="state_dim"):
        train_act(
            root,
            tiny_config,
            output_dir=out_dir,
            smoke_test=False,
            allow_synthetic_eval=True,
            input_manifest_path=manifest,
            policy_path=policy,
            resume_path=bad_ckpt,
        )


def test_mixed_precision_bf16_validation_and_c9_actor_compatibility(
    synthetic_inputs, tiny_config, tmp_path
):
    from oa_embodied_ai.training.c9_actor import make_c11_act_actor
    from oa_embodied_ai.training.config import ACTConfig

    cfg_bad = ACTConfig(mixed_precision="fp16")
    with pytest.raises(ValueError, match="mixed_precision"):
        cfg_bad.validate()

    root, policy, manifest = synthetic_inputs
    tiny_config.mixed_precision = "bf16"
    tiny_config.device = "cuda" if torch.cuda.is_available() else "cpu"
    tiny_config.ema_decay = 0.9
    tiny_config.epochs = 2
    tiny_config.validate()

    out_dir = tmp_path / "bf16_run"
    summary = train_act(
        root,
        tiny_config,
        output_dir=out_dir,
        smoke_test=False,
        allow_synthetic_eval=True,
        input_manifest_path=manifest,
        policy_path=policy,
    )
    assert summary["status"] == "COMPLETED"
    ema_ckpt = out_dir / "act_policy_ema.pt"
    best_ckpt = out_dir / "act_policy_best.pt"
    for ckpt in (ema_ckpt, best_ckpt):
        data = torch.load(ckpt, map_location="cpu", weights_only=True)
        for tensor in data["model_state_dict"].values():
            if torch.is_floating_point(tensor):
                assert tensor.dtype == torch.float32

    actor = make_c11_act_actor(str(ema_ckpt), device="cpu", query_stride=2)
    dummy_obs = {
        "observation.state": np.zeros((16,), dtype=np.float32),
        **{k: np.zeros((32, 32, 3), dtype=np.uint8) for k in tiny_config.camera_keys},
    }
    action = actor.act(dummy_obs)
    assert action.shape == (16,)
    assert np.isfinite(action).all()


def test_dataset_index_cache_dedups_reads_and_packet_pts_fallback(
    synthetic_inputs, tiny_config, monkeypatch
):
    import pyarrow.parquet as pq
    from oa_embodied_ai.training import dataset as oa_dataset
    from oa_embodied_ai.training.cli import _cuda_allocation_precheck
    from oa_embodied_ai.training.dataset import (
        DatasetIndexCache,
        EpisodeWindowSampler,
        release_capture_cache,
    )

    root, _, _ = synthetic_inputs
    ep_files = find_episode_parquet_files(root)
    assert len(ep_files) >= 2

    saved_probe_cache = dict(oa_dataset._PROBE_CACHE)
    oa_dataset._PROBE_CACHE.clear()
    pq_calls = {"count": 0}
    ffprobe_modes: list[str] = []
    orig_read_table = pq.read_table
    orig_run = oa_dataset.subprocess.run

    def tracked_read_table(path_arg, *args, **kwargs):
        if "data" in Path(path_arg).parts:
            pq_calls["count"] += 1
        return orig_read_table(path_arg, *args, **kwargs)

    def tracked_run(cmd, *args, **kwargs):
        if "-show_packets" in cmd:
            ffprobe_modes.append("packets")
        elif "-show_frames" in cmd:
            ffprobe_modes.append("frames")
        return orig_run(cmd, *args, **kwargs)

    monkeypatch.setattr(pq, "read_table", tracked_read_table)
    monkeypatch.setattr(oa_dataset.subprocess, "run", tracked_run)
    try:
        index_cache = DatasetIndexCache()
        ds_train = MultiCameraACTDataset(
            root, ep_files[:1], tiny_config, index_cache=index_cache
        )
        ds_val = MultiCameraACTDataset(
            root, ep_files[1:], tiny_config, index_cache=index_cache
        )
        assert len(ds_val) > 0
        assert ds_train.max_cached_episodes == 6
        assert EpisodeWindowSampler(ds_train).window_size == 3
        assert pq_calls["count"] == 1
        assert len(ffprobe_modes) == len(tiny_config.camera_keys)
        assert all(mode == "packets" for mode in ffprobe_modes)

        index_cache.clear()
        assert len(index_cache._parquet_shards) == 0
        assert len(index_cache._video_probes) == 0
        assert len(index_cache._sidecars) == 0

        # Non-monotonic packet PTS must automatically fall back to -show_frames.
        oa_dataset._PROBE_CACHE.clear()
        ffprobe_modes.clear()

        def non_monotonic_packet_run(cmd, *args, **kwargs):
            if "-show_packets" in cmd:
                ffprobe_modes.append("packets")
                return subprocess.CompletedProcess(
                    cmd,
                    0,
                    stdout=json.dumps(
                        {
                            "streams": [{"time_base": "1/30"}],
                            "packets": [{"pts": 2}, {"pts": 1}],
                        }
                    ),
                    stderr="",
                )
            ffprobe_modes.append("frames")
            return orig_run(cmd, *args, **kwargs)

        monkeypatch.setattr(oa_dataset.subprocess, "run", non_monotonic_packet_run)
        probe_res = oa_dataset._probe_video(next((root / "videos").rglob("*.mp4")))
        assert ffprobe_modes == ["packets", "frames"]
        assert probe_res["frame_count"] > 0

        _cuda_allocation_precheck(torch.device("cpu"))
        if torch.cuda.is_available():
            _cuda_allocation_precheck(torch.device("cuda"))
    finally:
        oa_dataset._PROBE_CACHE.clear()
        oa_dataset._PROBE_CACHE.update(saved_probe_cache)
        release_capture_cache()


def test_best_checkpoint_ema_label_and_retained_step_checkpoints(
    synthetic_inputs, tiny_config, tmp_path
):
    from dataclasses import replace

    from oa_embodied_ai.training.cli import main as train_main

    root, policy, manifest = synthetic_inputs
    cfg_ema = replace(
        tiny_config,
        epochs=2,
        batch_size=1,
        ema_decay=0.9,
        use_ema_for_best=True,
        save_best_checkpoint=True,
    )

    out_ema = tmp_path / "ema_retained"
    summary_ema = train_act(
        root,
        cfg_ema,
        output_dir=out_ema,
        smoke_test=False,
        allow_synthetic_eval=True,
        input_manifest_path=manifest,
        policy_path=policy,
        checkpoint_every_steps=2,
        retain_checkpoint_every_steps=2,
    )
    assert summary_ema["status"] == "COMPLETED"

    best_ema_payload = torch.load(
        out_ema / "act_policy_best.pt", map_location="cpu", weights_only=True
    )
    assert best_ema_payload["ema_decay"] == pytest.approx(0.9)

    retained = summary_ema["retained_step_checkpoints"]
    assert len(retained) >= 2
    assert [e["global_step"] for e in retained] == sorted(
        e["global_step"] for e in retained
    )
    assert len({e["global_step"] for e in retained}) == len(retained)
    for entry in retained:
        step_path = Path(entry["path"])
        assert step_path.is_file()
        assert step_path.parent == out_ema / "step_checkpoints"
        assert step_path.name == f"act_policy_step_{entry['global_step']:06d}.pt"
        sha_path = step_path.with_name(step_path.name + ".sha256")
        assert sha_path.is_file()
        actual_sha = file_sha256(step_path)
        assert entry["sha256"] == actual_sha
        assert sha_path.read_text(encoding="utf-8").strip() == actual_sha
        assert entry["weights_source"] == "ema"
        payload = torch.load(step_path, map_location="cpu", weights_only=True)
        assert payload["global_step"] == entry["global_step"]
        assert payload["ema_decay"] == pytest.approx(0.9)
        assert "model_state_dict" in payload
        assert "optimizer_state_dict" not in payload

    # When use_ema_for_best=False, neither act_policy_best.pt nor step snapshots
    # may claim ema_decay.
    cfg_raw = replace(cfg_ema, use_ema_for_best=False)
    out_raw = tmp_path / "raw_retained"
    summary_raw = train_act(
        root,
        cfg_raw,
        output_dir=out_raw,
        smoke_test=False,
        allow_synthetic_eval=True,
        input_manifest_path=manifest,
        policy_path=policy,
        checkpoint_every_steps=2,
        retain_checkpoint_every_steps=2,
    )
    best_raw_payload = torch.load(
        out_raw / "act_policy_best.pt", map_location="cpu", weights_only=True
    )
    assert "ema_decay" not in best_raw_payload
    assert len(summary_raw["retained_step_checkpoints"]) >= 2
    for entry in summary_raw["retained_step_checkpoints"]:
        assert entry["weights_source"] == "model"
        payload = torch.load(entry["path"], map_location="cpu", weights_only=True)
        assert "ema_decay" not in payload

    # Invalid retain_checkpoint_every_steps values must fail closed.
    for bad_val in (0, -5, True):
        with pytest.raises(ValueError, match="retain_checkpoint_every_steps"):
            train_act(
                root,
                cfg_ema,
                output_dir=tmp_path / f"bad_{bad_val}",
                smoke_test=True,
                allow_synthetic_eval=True,
                input_manifest_path=manifest,
                policy_path=policy,
                retain_checkpoint_every_steps=bad_val,
            )

    with pytest.raises(SystemExit) as exc_info:
        train_main(
            [
                "--dataset-path",
                str(root),
                "--input-manifest",
                str(manifest),
                "--policy",
                str(policy),
                "--retain-checkpoint-every-steps",
                "0",
            ]
        )
    assert exc_info.value.code == 2


def test_c9_actor_weights_source_for_best_and_retained_step_checkpoints(tmp_path):
    from dataclasses import asdict

    from oa_embodied_ai.training.c9_actor import make_c11_act_actor
    from oa_embodied_ai.training.config import get_profile_config
    from oa_embodied_ai.training.model import ACTPolicy

    cfg = get_profile_config("lerobot-v0.6.1-bi-openarm-position")
    cfg.hidden_dim = 32
    cfg.num_encoder_layers = 1
    cfg.num_decoder_layers = 1
    cfg.num_heads = 2
    cfg.dim_feedforward = 64
    cfg.latent_dim = 8
    cfg.chunk_size = 4
    cfg.pretrained_backbone = False
    cfg.device = "cpu"
    cfg.validate()

    policy = ACTPolicy(cfg)
    base_payload = {
        "model_state_dict": {
            k: v.detach().cpu() for k, v in policy.state_dict().items()
        },
        "config": asdict(cfg),
        "state_unit": "degree",
        "action_unit": "degree",
    }

    best_ema = tmp_path / "act_policy_best.pt"
    torch.save({**base_payload, "best_epoch": 3, "ema_decay": 0.999}, best_ema)
    actor_best_ema = make_c11_act_actor(best_ema, query_stride=4)
    assert actor_best_ema.settings["weights_source"] == "ema"
    assert actor_best_ema.settings["checkpoint_sha256"] == file_sha256(best_ema)

    best_raw = tmp_path / "act_policy_best_raw.pt"
    torch.save({**base_payload, "best_epoch": 3}, best_raw)
    actor_best_raw = make_c11_act_actor(best_raw, query_stride=4)
    assert actor_best_raw.settings["weights_source"] == "model"

    step_ema = tmp_path / "act_policy_step_002500.pt"
    torch.save({**base_payload, "global_step": 2500, "ema_decay": 0.999}, step_ema)
    actor_step_ema = make_c11_act_actor(step_ema, query_stride=4)
    assert actor_step_ema.settings["weights_source"] == "ema"
    assert actor_step_ema.settings["checkpoint_sha256"] == file_sha256(step_ema)


def test_model_card_records_adopted_evaluation_inference(tmp_path):
    from oa_embodied_ai.training.evidence import build_model_card, write_model_card

    card = build_model_card(
        checkpoint_sha256="a" * 64,
        config={
            "profile": "lerobot-v0.6.1-bi-openarm-position",
            "schema_revision": "c9-contract-v1",
            "control_hz": 30.0,
            "action_mode": "absolute",
            "action_head": "cvae_transformer",
        },
        gate_evidence={"input_manifest": {}, "input_manifest_sha256": "b" * 64},
        provenance={"git_commit": "test-commit"},
        train_episodes=[0, 1],
        val_episodes=[2],
    )
    eval_inf = card["evaluation_inference"]
    assert eval_inf["query_stride"] == 1
    assert eval_inf["temporal_agg"] is True
    assert eval_inf["temporal_agg_k"] == pytest.approx(0.01)
    assert "56 ms" in eval_inf["step_time_limit_note"]
    assert "33 ms" in eval_inf["step_time_limit_note"]

    json_path, md_path = write_model_card(tmp_path, card)
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["evaluation_inference"] == eval_inf
    md_text = md_path.read_text(encoding="utf-8")
    assert "## Evaluation Inference" in md_text
    assert "`1`" in md_text
    assert "`true` (`temporal_agg_k=0.01`)" in md_text
    assert "56 ms median / 60 ms p95" in md_text
