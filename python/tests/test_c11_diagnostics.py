# SPDX-License-Identifier: MIT
"""Unit and integration tests for C11 v0.4 diagnostics, model cards, and LeRobot benchmark."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from oa_embodied_ai.evaluation.cli import evaluate_c11
from oa_embodied_ai.evaluation.offline_eval import (
    compute_visual_sensitivity,
    run_offline_eval,
    segment_manipulation_phases,
)
from oa_embodied_ai.training.cli import train_act
from oa_embodied_ai.training.config import ACTConfig, load_config, save_config
from oa_embodied_ai.training.dataset import find_episode_parquet_files
from oa_embodied_ai.training.model import ACTPolicy, CVAETransformerActionHead


def test_modular_action_head_and_legacy_remap(tiny_config):
    model = ACTPolicy(tiny_config).eval()
    assert isinstance(model.action_head, CVAETransformerActionHead)

    # Simulate pre-v0.4 flat state_dict keys (cvae_encoder.*, decoder.*, latent_proj.*)
    legacy_sd = {}
    for k, v in model.state_dict().items():
        if k.startswith("action_head."):
            legacy_sd[k[len("action_head.") :]] = v.clone()
        else:
            legacy_sd[k] = v.clone()

    reloaded = ACTPolicy(tiny_config).eval()
    reloaded.load_state_dict(legacy_sd, strict=True)
    state = torch.randn(1, tiny_config.state_dim)
    imgs = torch.randn(1, len(tiny_config.camera_keys), 3, 32, 32)
    with torch.no_grad():
        assert torch.allclose(
            model.predict_physical(state, imgs),
            reloaded.predict_physical(state, imgs),
        )

    tiny_config.action_head = "flow_matching"
    with pytest.raises(NotImplementedError, match="post-RC.2"):
        ACTPolicy(tiny_config)


def test_phase_segmented_offline_mae_and_no_gripper_none(synthetic_inputs, tiny_config):
    # Synthetic episode trajectory with mirrored L/R grippers (+0.7854 / -0.7854 open, 0.0 closed)
    T = 20
    gt = np.zeros((T, 16), dtype=np.float32)
    gt[:6, 7] = 0.7854
    gt[:6, 15] = -0.7854
    # 6..13 closed (0.0), 14..19 open again
    gt[14:, 7] = 0.7854
    gt[14:, 15] = -0.7854

    phases = segment_manipulation_phases(gt, gripper_indices=[7, 15], window=1)
    assert phases is not None and len(phases) == T
    assert set(phases) == {"approach", "grasp", "transport", "release"}
    assert phases[0] == "approach"
    assert phases[6] == "grasp"
    assert phases[10] == "transport"
    assert phases[14] == "release"

    assert segment_manipulation_phases(gt, gripper_indices=[]) is None

    root, _, _ = synthetic_inputs
    episodes = find_episode_parquet_files(root)
    tiny_config.gripper_channel_indices = []
    model = ACTPolicy(tiny_config).eval()
    res_no_grip = run_offline_eval(model, root, episodes, tiny_config)
    assert res_no_grip["phases"] is None

    tiny_config.gripper_channel_indices = [7, 15]
    res_with_grip = run_offline_eval(model, root, episodes, tiny_config)
    assert res_with_grip["phases"] is not None
    assert set(res_with_grip["phases"].keys()) == {
        "approach",
        "grasp",
        "transport",
        "release",
    }
    total_phase_frames = sum(
        v["frame_count"] for v in res_with_grip["phases"].values()
    )
    assert total_phase_frames == 4


def test_visual_sensitivity_ratio_detects_image_blind_copycat(tiny_config):
    model = ACTPolicy(tiny_config).eval()
    samples = [
        {
            "state": torch.randn(tiny_config.state_dim),
            "images": torch.randn(len(tiny_config.camera_keys), 3, 32, 32),
        }
        for _ in range(4)
    ]
    real_sens = compute_visual_sensitivity(model, samples, tiny_config.camera_keys)
    assert real_sens["visual_sensitivity_ratio"] > 0.0
    assert set(real_sens["per_camera_sensitivity"].keys()) == set(
        tiny_config.camera_keys
    )

    class ImageBlindStub(nn.Module):
        def __init__(self, chunk_size: int, action_dim: int) -> None:
            super().__init__()
            self.chunk_size = chunk_size
            self.action_dim = action_dim

        def forward(self, state: torch.Tensor, images: torch.Tensor):
            assert images is not None
            B = state.shape[0]
            out = state.unsqueeze(1).expand(B, self.chunk_size, self.action_dim) + 1.0
            return out, None, None

    blind = ImageBlindStub(tiny_config.chunk_size, tiny_config.action_dim)
    blind_sens = compute_visual_sensitivity(blind, samples, tiny_config.camera_keys)
    assert blind_sens["visual_sensitivity_ratio"] == pytest.approx(0.0, abs=1e-7)
    assert blind_sens["copycat_warning"] is True


def test_offline_safety_margin_diagnostics(synthetic_inputs, tiny_config):
    root, _, _ = synthetic_inputs
    episodes = find_episode_parquet_files(root)

    # Set tight joint limits [-1e-4, 1e-4] and step delta 1e-6 to force violations
    tiny_config.joint_lower_limits = [-1e-4] * tiny_config.action_dim
    tiny_config.joint_upper_limits = [1e-4] * tiny_config.action_dim
    tiny_config.max_action_step_delta = 1e-6

    torch.manual_seed(42)
    model = ACTPolicy(tiny_config).eval()
    # Bias decoder output head so all predictions exceed tight limits cleanly
    with torch.no_grad():
        model.decoder.action_head.bias.fill_(2.0)

    metrics = run_offline_eval(model, root, episodes, tiny_config)
    margins = metrics["safety_margins"]
    assert margins["joint_limit_violation_count"] > 0
    assert margins["max_joint_limit_overshoot"] > 1.0
    assert margins["max_predicted_step_delta"] is not None
    assert margins["step_delta_exceedance_count"] is not None


def test_auto_generated_model_card_and_mujoco_gym_config(
    synthetic_inputs, tiny_config, tmp_path
):
    repo_root = Path(__file__).resolve().parents[2]
    gym_cfg_path = repo_root / "configs" / "c11_act_mujoco_gym.yaml"
    gym_cfg = load_config(gym_cfg_path)
    assert gym_cfg.profile == "lerobot-v0.6.1-bi-openarm-position"
    assert gym_cfg.pretrained_backbone is True
    assert gym_cfg.backbone_lr_scale == pytest.approx(0.1)
    assert gym_cfg.freeze_backbone_bn is True
    assert gym_cfg.ema_decay == pytest.approx(0.999)
    assert gym_cfg.gripper_channel_indices == [7, 15]
    assert gym_cfg.gripper_loss_weight == pytest.approx(3.0)

    rt_path = tmp_path / "gym_rt.yaml"
    save_config(gym_cfg, rt_path)
    assert load_config(rt_path).to_dict() == gym_cfg.to_dict()

    root, policy, manifest = synthetic_inputs
    tiny_config.gripper_channel_indices = [7, 15]
    run_dir = tmp_path / "train_run"
    summary = train_act(
        root,
        tiny_config,
        output_dir=run_dir,
        smoke_test=True,
        allow_synthetic_eval=True,
        input_manifest_path=manifest,
        policy_path=policy,
    )
    train_card = json.loads((run_dir / "model_card.json").read_text(encoding="utf-8"))
    assert train_card["governance"]["acceptance_status"] == "NOT_VERIFIED_PHYSICAL"
    assert train_card["governance"]["production_acceptance"] == "NOT_VERIFIED"
    assert train_card["governance"]["closed_loop_rollouts"] == 0
    assert train_card["provenance"]["robot_configuration_hash"].startswith("sha256:")
    assert (run_dir / "model_card.md").is_file()

    eval_dir = tmp_path / "eval_run"
    evaluate_c11(
        summary["checkpoint_path"],
        root,
        output_report=eval_dir / "eval.json",
        allow_synthetic_eval=True,
        input_manifest_path=manifest,
        policy_path=policy,
    )
    eval_card = json.loads((eval_dir / "model_card.json").read_text(encoding="utf-8"))
    assert eval_card["governance"]["acceptance_status"] == "NOT_VERIFIED_PHYSICAL"
    assert eval_card["governance"]["closed_loop_rollouts"] == 0
    assert eval_card["offline_metrics"]["visual_sensitivity"] is not None
    assert eval_card["offline_metrics"]["safety_margins"] is not None


def test_benchmark_upstream_lerobot_dry_run_and_missing_pkg(
    synthetic_inputs, tmp_path
):
    repo_root = Path(__file__).resolve().parents[2]
    script = repo_root / "python" / "tools" / "benchmark_upstream_lerobot.py"
    root, policy, manifest = synthetic_inputs

    dry_out = tmp_path / "dry_bench"
    proc_dry = subprocess.run(
        [
            sys.executable,
            str(script),
            "--dataset-path",
            str(root),
            "--input-manifest",
            str(manifest),
            "--policy",
            str(policy),
            "--output-dir",
            str(dry_out),
            "--allow-synthetic-eval",
            "--dry-run-split",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_dry.returncode == 0, proc_dry.stderr
    report = json.loads(
        (dry_out / "lerobot_parity_report.json").read_text(encoding="utf-8")
    )
    assert report["status"] == "DRY_RUN_SPLIT"
    assert report["acceptance_status"] == "NOT_VERIFIED_PHYSICAL"
    assert set(report["train_episodes"] + report["val_episodes"]) == {0, 1}
    assert (dry_out / "lerobot_parity_report.md").is_file()

    # Without --dry-run-split and with lerobot uninstalled -> clean non-zero exit 3
    miss_out = tmp_path / "miss_bench"
    proc_miss = subprocess.run(
        [
            sys.executable,
            str(script),
            "--dataset-path",
            str(root),
            "--input-manifest",
            str(manifest),
            "--policy",
            str(policy),
            "--output-dir",
            str(miss_out),
            "--allow-synthetic-eval",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_miss.returncode == 3
    assert "lerobot" in proc_miss.stderr.lower()
