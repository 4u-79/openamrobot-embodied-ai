# SPDX-License-Identifier: MIT
"""Unit and integration tests for C11 v0.3 robotics perception, kinematics, and losses."""

from __future__ import annotations

import inspect
from unittest.mock import patch

import pytest
import torch
import torchvision.models as tv_models
from oa_embodied_ai.evaluation.cli import evaluate_c11
from oa_embodied_ai.evaluation.offline_eval import temporal_ensemble_predict
from oa_embodied_ai.training.augment import AsymmetrySafeAugmenter
from oa_embodied_ai.training.cli import train_act
from oa_embodied_ai.training.config import ACTConfig, load_config, save_config
from oa_embodied_ai.training.dataset import (
    MultiCameraACTDataset,
    build_state_history_sequence,
    find_episode_parquet_files,
    release_capture_cache,
)
from oa_embodied_ai.training.kinematics import (
    compute_arm_tcp_positions,
    compute_fk_and_bimanual_loss,
)
from oa_embodied_ai.training.model import ACTPolicy, build_optimizer_param_groups


def test_analytical_fk_zero_and_90deg_plus_gradcheck():
    simple_chain = {
        "left": {
            "base_offset": [0.0, 0.25, 0.0],
            "joints": [
                {"axis": [0.0, 0.0, 1.0], "offset": [0.0, 0.0, 0.0]},
                {"axis": [0.0, 1.0, 0.0], "offset": [1.0, 0.0, 0.0]},
            ],
            "tcp_offset": [0.0, 0.0, 1.0],
        }
    }
    q_zero = torch.zeros((1, 2), dtype=torch.float64)
    p_zero = compute_arm_tcp_positions(
        q_zero, simple_chain, side="left", angle_unit="radian"
    )
    assert torch.allclose(
        p_zero, torch.tensor([[1.0, 0.25, 1.0]], dtype=torch.float64), atol=1e-6
    )

    # Rotate +90 deg around Z at joint 0 -> +X link goes to +Y; +90 deg around Y -> +Z goes to +X
    # With local frame: rot_z(90) maps local [1, 0, 0] to [0, 1, 0], then rot_y(90) maps local [0, 0, 1] to [1, 0, 0] -> world [0, 1, 0]
    q_90 = torch.tensor(
        [[torch.pi / 2.0, torch.pi / 2.0]], dtype=torch.float64, requires_grad=True
    )
    p_90 = compute_arm_tcp_positions(
        q_90, simple_chain, side="left", angle_unit="radian"
    )
    assert torch.allclose(
        p_90, torch.tensor([[0.0, 2.25, 0.0]], dtype=torch.float64), atol=1e-6
    )
    assert torch.autograd.gradcheck(
        lambda q: compute_arm_tcp_positions(
            q, simple_chain, side="left", angle_unit="radian"
        ),
        (q_90,),
        eps=1e-6,
        atol=1e-4,
    )


def test_fk_and_bimanual_coupling_losses_are_differentiable():
    pred = torch.zeros((2, 3, 16), dtype=torch.float32, requires_grad=True)
    target = torch.ones((2, 3, 16), dtype=torch.float32) * 0.25
    mask = torch.tensor([[True, True, False], [True, False, False]])
    fk_loss, bi_loss = compute_fk_and_bimanual_loss(
        pred,
        target,
        mask,
        left_indices=list(range(7)),
        right_indices=list(range(8, 15)),
        angle_unit="radian",
    )
    assert fk_loss.item() > 0.0 and bi_loss.item() > 0.0
    (fk_loss + bi_loss).backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()
    assert torch.allclose(pred.grad[:, 2, :], torch.zeros_like(pred.grad[:, 2, :]))


def test_asymmetry_safe_augmenter_no_horizontal_flip_and_deterministic(tiny_config):
    assert AsymmetrySafeAugmenter.ALLOW_HORIZONTAL_FLIP is False
    src = inspect.getsource(AsymmetrySafeAugmenter)
    assert "hflip" not in src.lower() and "flip(" not in src.lower()

    tiny_config.aug_photometric = True
    tiny_config.aug_crop_ratio = 0.05
    tiny_config.aug_random_erasing_prob = 0.5
    tiny_config.view_dropout_prob = 0.5

    # Distinct left-side bright marker (x < 16) so any horizontal flip would move mass to x >= 16
    imgs = torch.zeros(4, 3, 32, 32)
    imgs[:, :, :, :10] = 0.8

    aug1 = AsymmetrySafeAugmenter(tiny_config, seed=123)
    aug2 = AsymmetrySafeAugmenter(tiny_config, seed=123)
    out1 = aug1(imgs)
    out2 = aug2(imgs)
    assert torch.allclose(out1, out2)

    # Primary view 0 is never dropped; left half remains brighter than right half
    assert out1[0].abs().sum() > 0.0
    assert out1[0, :, :, :16].sum() > out1[0, :, :, 16:].sum()


def test_view_dropout_never_blanks_all_views_and_respects_single_camera(tiny_config):
    tiny_config.view_dropout_prob = 0.999999
    imgs = torch.ones(4, 3, 32, 32) * 0.5
    aug = AsymmetrySafeAugmenter(tiny_config, seed=7)
    for _ in range(20):
        out = aug(imgs)
        non_zero_cams = sum(1 for c in range(4) if out[c].abs().sum() > 0.0)
        assert non_zero_cams >= 3
        assert out[0].abs().sum() > 0.0

    # Single-camera config never drops its only view
    tiny_config.expected_camera_keys = ["observation.images.head"]
    tiny_config.camera_keys = ["observation.images.head"]
    single_img = torch.ones(1, 3, 32, 32) * 0.5
    out_single = AsymmetrySafeAugmenter(tiny_config, seed=7)(single_img)
    assert out_single[0].abs().sum() > 0.0


def test_pretrained_backbone_differential_lr_and_frozen_bn(tiny_config):
    tiny_config.pretrained_backbone = True
    tiny_config.backbone_lr_scale = 0.1
    tiny_config.freeze_backbone_bn = True
    tiny_config.lr = 1e-3

    with patch(
        "oa_embodied_ai.training.model.models.resnet18",
        return_value=tv_models.resnet18(weights=None),
    ):
        policy = ACTPolicy(tiny_config)

    policy.train()
    bn_modules = [
        m
        for m in policy.visual_backbone.stem.modules()
        if isinstance(m, torch.nn.BatchNorm2d)
    ]
    assert len(bn_modules) > 0
    assert all(not m.training for m in bn_modules)
    assert all(not p.requires_grad for m in bn_modules for p in m.parameters())

    groups = build_optimizer_param_groups(policy, tiny_config)
    by_name = {g["name"]: g for g in groups}
    assert by_name["backbone"]["lr"] == pytest.approx(1e-4)
    assert by_name["policy"]["lr"] == pytest.approx(1e-3)

    bn0_mean_before = bn_modules[0].running_mean.clone()
    bn0_var_before = bn_modules[0].running_var.clone()

    optimizer = torch.optim.AdamW(groups, weight_decay=0.0)
    state = torch.randn(2, tiny_config.state_dim)
    imgs = torch.randn(2, len(tiny_config.camera_keys), 3, 32, 32) * 5.0 + 3.0
    actions = torch.randn(2, tiny_config.chunk_size, tiny_config.action_dim)
    pred, mu, lv = policy(state, imgs, actions)
    loss = policy.compute_loss(pred, actions, mu, lv)["loss"]
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    assert torch.allclose(bn_modules[0].running_mean, bn0_mean_before)
    assert torch.allclose(bn_modules[0].running_var, bn0_var_before)


def test_delta_action_mode_roundtrip_and_eval(synthetic_inputs, tiny_config, tmp_path):
    root, policy, manifest = synthetic_inputs
    tiny_config.action_mode = "delta"
    tiny_config.state_history_steps = 2
    tiny_config.state_noise_std = 0.05
    tiny_config.state_dropout_prob = 0.2
    tiny_config.gripper_channel_indices = [7, 15]
    tiny_config.gripper_loss_weight = 3.0
    tiny_config.jerk_loss_weight = 0.05
    tiny_config.fk_loss_weight = 0.1
    tiny_config.bimanual_coupling_weight = 0.1
    tiny_config.left_arm_joint_indices = list(range(7))
    tiny_config.right_arm_joint_indices = list(range(8, 15))
    tiny_config.epochs = 2

    cfg_path = tmp_path / "cfg.yaml"
    save_config(tiny_config, cfg_path)
    assert load_config(cfg_path).to_dict() == tiny_config.to_dict()

    run_dir = tmp_path / "run"
    summary = train_act(
        root,
        tiny_config,
        output_dir=run_dir,
        allow_synthetic_eval=True,
        input_manifest_path=manifest,
        policy_path=policy,
    )
    assert summary["normalization_stats"]["action_mode"] == "delta"
    assert summary["acceptance_status"] == "NOT_VERIFIED_PHYSICAL"

    ckpt_path = summary["best_checkpoint_path"] or summary["checkpoint_path"]
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    reloaded = ACTPolicy(ACTConfig(**ckpt["config"]).validate()).eval()
    reloaded.load_state_dict(ckpt["model_state_dict"], strict=True)

    episodes = [
        ep
        for ep in find_episode_parquet_files(root)
        if ep.episode_index in summary["val_episodes"]
    ]
    ds = MultiCameraACTDataset(root, episodes, tiny_config)
    try:
        sample = ds[0]
        assert sample["state"].shape == (2 * tiny_config.state_dim,)
        with torch.no_grad():
            s_in = sample["state"].unsqueeze(0)
            img_in = sample["images"].unsqueeze(0)
            pred_norm, _, _ = reloaded(s_in, img_in)
            pred_phys = reloaded.predict(s_in, img_in)
            expected = reloaded.unnormalize_actions(pred_norm) + s_in[
                :, -tiny_config.state_dim :
            ].unsqueeze(1)
            assert torch.allclose(pred_phys, expected, atol=1e-6)

        seq = build_state_history_sequence(ds.episodes_data[0]["states"], 2)
        ens = temporal_ensemble_predict(
            reloaded,
            seq,
            torch.stack([ds[i]["images"] for i in range(len(ds))]),
            chunk_size=tiny_config.chunk_size,
        )
        assert ens.shape == (len(ds), tiny_config.action_dim)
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


def test_jerk_loss_respects_is_pad_mask_and_mirrored_grippers(tiny_config):
    tiny_config.chunk_size = 5
    tiny_config.jerk_loss_weight = 0.5
    tiny_config.gripper_channel_indices = [7, 15]
    tiny_config.gripper_loss_weight = 3.0

    model = ACTPolicy(tiny_config).train()
    pred_a = torch.zeros((1, 5, 16), requires_grad=True)
    target = torch.zeros((1, 5, 16))
    # Mirrored gripper sign convention: +0.7854 left, -0.7854 right
    target[:, :, 7] = 0.7854
    target[:, :, 15] = -0.7854
    mask = torch.tensor([[True, True, True, False, False]])

    # Perturb padded region of pred -> jerk must remain 0 because only steps 0..2 are valid
    pred_b = torch.zeros((1, 5, 16), requires_grad=True)
    with torch.no_grad():
        pred_b_data = pred_b.clone()
        pred_b_data[:, 3:, :] = 500.0
    pred_b = pred_b_data.detach().requires_grad_(True)

    loss_a = model.compute_loss(pred_a, target, None, None, mask)
    loss_b = model.compute_loss(pred_b, target, None, None, mask)
    assert loss_a["jerk_loss"].item() == 0.0
    assert loss_b["jerk_loss"].item() == 0.0
    assert torch.allclose(loss_a["l1_loss"], loss_b["l1_loss"])
    loss_b["loss"].backward()
    assert torch.isfinite(pred_b.grad).all()
    assert torch.allclose(
        pred_b.grad[:, 3:, :], torch.zeros_like(pred_b.grad[:, 3:, :])
    )
