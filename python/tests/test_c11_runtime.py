# SPDX-License-Identifier: MIT
"""Unit and integration tests for C11 v0.5 runtime session, action guard, and export."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from oa_embodied_ai.evaluation.offline_eval import temporal_ensemble_predict
from oa_embodied_ai.training.action_guard import (
    ACCEPTANCE_STATUS,
    SAFETY_CERTIFIED,
    SOFTWARE_GUARD_ONLY,
    ActionGuardConfig,
    BoundedActionFilter,
)
from oa_embodied_ai.training.cli import train_act
from oa_embodied_ai.training.dataset import (
    MultiCameraACTDataset,
    build_state_history_sequence,
    find_episode_parquet_files,
    release_capture_cache,
)
from oa_embodied_ai.training.inputs import file_sha256
from oa_embodied_ai.training.model import ACTPolicy
from oa_embodied_ai.training.runtime import ACTInferenceSession


@pytest.mark.parametrize(
    "query_stride,history_steps,action_mode,delay_steps",
    [
        (1, 1, "absolute", 0),
        (2, 1, "absolute", 0),
        (2, 2, "delta", 1),
        (4, 2, "delta", 2),
    ],
)
def test_inference_session_matches_temporal_ensemble_predict(
    tiny_config, query_stride, history_steps, action_mode, delay_steps
):
    tiny_config.chunk_size = 8
    tiny_config.state_history_steps = history_steps
    tiny_config.action_mode = action_mode
    tiny_config.query_stride = query_stride
    tiny_config.execution_delay_steps = delay_steps

    torch.manual_seed(42)
    model = ACTPolicy(tiny_config).eval()
    model.set_normalization_stats(
        np.linspace(-1.0, 1.0, tiny_config.state_dim, dtype=np.float32),
        np.full(tiny_config.state_dim, 2.0, dtype=np.float32),
        np.linspace(-0.5, 0.5, tiny_config.action_dim, dtype=np.float32),
        np.full(tiny_config.action_dim, 0.5, dtype=np.float32),
    )

    T = 10
    rng = np.random.RandomState(123)
    raw_states = rng.randn(T, tiny_config.state_dim).astype(np.float32)
    state_seq = build_state_history_sequence(raw_states, history_steps)
    images_seq = torch.randn(T, len(tiny_config.camera_keys), 3, 32, 32)

    batch_pred = temporal_ensemble_predict(
        model=model,
        state_sequence=state_seq,
        images_sequence=images_seq,
        chunk_size=tiny_config.chunk_size,
        device="cpu",
        ensemble_lambda=0.01,
        query_stride=query_stride,
        execution_delay_steps=delay_steps,
    )

    session = ACTInferenceSession(
        model,
        tiny_config,
        device="cpu",
        ensemble_lambda=0.01,
        query_stride=query_stride,
        execution_delay_steps=delay_steps,
    )
    streamed = np.stack(
        [session.step(raw_states[t], images_seq[t]) for t in range(T)],
        axis=0,
    )
    assert np.allclose(streamed, batch_pred, atol=1e-5)


def test_backbone_feature_caching_skips_redundant_forward(tiny_config):
    tiny_config.cache_backbone_features = True
    torch.manual_seed(7)
    model = ACTPolicy(tiny_config).eval()
    calls = 0
    orig_encode = model.encode_visual

    def counted_encode(images):
        nonlocal calls
        calls += 1
        return orig_encode(images)

    model.encode_visual = counted_encode
    session = ACTInferenceSession(model, tiny_config, cache_backbone_features=True)

    s0 = np.zeros(tiny_config.state_dim, dtype=np.float32)
    img0 = torch.randn(len(tiny_config.camera_keys), 3, 32, 32)
    img1 = torch.randn(len(tiny_config.camera_keys), 3, 32, 32)

    out0 = session.step(s0, img0, image_token_key="frame-0")
    out1 = session.step(s0 + 0.1, img0, image_token_key="frame-0")
    assert calls == 1
    out2 = session.step(s0 + 0.2, img1, image_token_key="frame-1")
    assert calls == 2
    assert out0.shape == out1.shape == out2.shape == (tiny_config.action_dim,)


def test_inference_session_from_checkpoint_sha256_verification(
    synthetic_inputs, tiny_config, tmp_path
):
    root, policy, manifest = synthetic_inputs
    summary = train_act(
        root,
        tiny_config,
        output_dir=tmp_path / "run",
        smoke_test=True,
        allow_synthetic_eval=True,
        input_manifest_path=manifest,
        policy_path=policy,
    )
    ckpt_path = Path(summary["checkpoint_path"])
    expected_sha = summary["checkpoint_sha256"]

    session = ACTInferenceSession.from_checkpoint(
        ckpt_path, expected_sha256=expected_sha
    )
    assert session.checkpoint_sha256 == expected_sha

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        ACTInferenceSession.from_checkpoint(ckpt_path, expected_sha256="0" * 64)

    # Sidecar tampering detection
    sidecar = ckpt_path.with_name(ckpt_path.name + ".sha256")
    sidecar.write_text("f" * 64, encoding="utf-8")
    with pytest.raises(ValueError, match="sidecar"):
        ACTInferenceSession.from_checkpoint(ckpt_path)


def test_bounded_action_filter_governance_and_envelopes():
    assert SOFTWARE_GUARD_ONLY is True
    assert SAFETY_CERTIFIED is False
    assert ACCEPTANCE_STATUS == "NOT_VERIFIED_PHYSICAL"

    # Default config has policy_output_enabled=False (must refuse actuation)
    default_guard = BoundedActionFilter(action_dim=4)
    cur = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
    res_off = default_guard.apply(
        np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32),
        current_state=cur,
        arm_status="READY",
        permit_motion=True,
    )
    assert res_off.command_emitted is False
    assert res_off.held_last_safe is True
    assert "POLICY_OUTPUT_DISABLED" in res_off.reason_codes
    assert np.allclose(res_off.action, cur)
    assert res_off.acceptance_status == "NOT_VERIFIED_PHYSICAL"

    cfg = ActionGuardConfig(
        policy_output_enabled=True,
        joint_lower_limits=[-1.0, -1.0, -1.0, -1.0],
        joint_upper_limits=[1.0, 1.0, 1.0, 1.0],
        max_step_delta=0.25,
        max_observation_age_sec=0.2,
    )
    guard = BoundedActionFilter(action_dim=4, config=cfg)

    # Clamps limits & rate-limits relative to current_state on step 0
    res_ok = guard.apply(
        np.array([2.0, 0.2, 0.3, -2.0], dtype=np.float32),
        current_state=cur,
        observation_age_sec=0.05,
        arm_status="READY",
        permit_motion=True,
    )
    assert res_ok.command_emitted is True
    assert res_ok.clamped_limits is True
    assert res_ok.rate_limited is True
    assert np.allclose(
        res_ok.action, np.array([0.35, 0.2, 0.3, 0.15], dtype=np.float32)
    )

    # Rejects NaN, stale obs, FAULT/UNKNOWN/STOWED, and permit_motion=False -> holds last safe
    for kwargs, expected_code in [
        (
            {"action": np.array([np.nan, 0.0, 0.0, 0.0]), "arm_status": "READY"},
            "NONFINITE_OR_INVALID_ACTION",
        ),
        (
            {
                "action": res_ok.action,
                "observation_age_sec": 0.5,
                "arm_status": "READY",
            },
            "OBSERVATION_STALE_OR_INVALID",
        ),
        (
            {"action": res_ok.action, "arm_status": "FAULT"},
            "ARM_STATUS_NOT_ALLOWED:FAULT",
        ),
        (
            {"action": res_ok.action, "arm_status": "UNKNOWN"},
            "ARM_STATUS_NOT_ALLOWED:UNKNOWN",
        ),
        (
            {"action": res_ok.action, "arm_status": "STOWED"},
            "ARM_STATUS_NOT_ALLOWED:STOWED",
        ),
        (
            {"action": res_ok.action, "arm_status": "READY", "permit_motion": False},
            "POLICY_MOTION_PERMIT_DENIED",
        ),
    ]:
        blocked = guard.apply(**kwargs)
        assert blocked.command_emitted is False
        assert blocked.held_last_safe is True
        assert expected_code in blocked.reason_codes
        assert np.allclose(blocked.action, res_ok.action)


def test_export_c11_policy_torchscript_parity_and_missing_onnx(
    synthetic_inputs, tiny_config, tmp_path
):
    repo_root = Path(__file__).resolve().parents[2]
    export_script = repo_root / "python" / "tools" / "export_c11_policy.py"

    root, policy, manifest = synthetic_inputs
    tiny_config.chunk_size = 6
    tiny_config.query_stride = 2
    tiny_config.execution_delay_steps = 1
    tiny_config.state_history_steps = 2
    tiny_config.action_mode = "delta"

    run_dir = tmp_path / "run"
    summary = train_act(
        root,
        tiny_config,
        output_dir=run_dir,
        smoke_test=True,
        allow_synthetic_eval=True,
        input_manifest_path=manifest,
        policy_path=policy,
    )
    ckpt_path = Path(summary["checkpoint_path"])

    export_dir = tmp_path / "export_ts"
    proc = subprocess.run(
        [
            sys.executable,
            str(export_script),
            "--checkpoint",
            str(ckpt_path),
            "--output-dir",
            str(export_dir),
            "--format",
            "torchscript",
            "--benchmark-iters",
            "5",
            "--warmup-iters",
            "2",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    manifest_json = json.loads(
        (export_dir / "export_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest_json["acceptance_status"] == "NOT_VERIFIED_PHYSICAL"
    assert manifest_json["production_acceptance"] == "NOT_VERIFIED"
    assert manifest_json["parity"]["passed"] is True
    assert manifest_json["parity"]["max_abs_diff"] <= 1e-5
    assert manifest_json["torchscript_sha256"] == file_sha256(
        export_dir / "act_policy_exported.pt"
    )
    assert manifest_json["latency_ms"]["p50_ms"] > 0.0
    assert manifest_json["latency_ms"]["p50_amortized_ms_per_tick"] == pytest.approx(
        manifest_json["latency_ms"]["p50_ms"] / 2.0
    )
    assert (export_dir / "export_manifest.md").is_file()

    # Check TorchScript output matches session on real dataset sample
    session = ACTInferenceSession.from_checkpoint(ckpt_path)
    ts_model = torch.jit.load(
        str(export_dir / "act_policy_exported.pt"), map_location="cpu"
    )
    ds = MultiCameraACTDataset(root, find_episode_parquet_files(root)[:1], tiny_config)
    try:
        sample = ds[0]
        with torch.no_grad():
            eager_chunk = session.model.predict_physical(
                sample["state"].unsqueeze(0), sample["images"].unsqueeze(0)
            )
            ts_chunk = ts_model(
                sample["state"].unsqueeze(0), sample["images"].unsqueeze(0)
            )
        assert torch.allclose(eager_chunk, ts_chunk, atol=1e-5)
    finally:
        release_capture_cache()

    # Missing onnx package exits cleanly with non-zero code 3
    import importlib.util

    if importlib.util.find_spec("onnx") is None:
        proc_onnx = subprocess.run(
            [
                sys.executable,
                str(export_script),
                "--checkpoint",
                str(ckpt_path),
                "--output-dir",
                str(tmp_path / "export_onnx"),
                "--format",
                "onnx",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_onnx.returncode == 3
        assert "onnx" in proc_onnx.stderr.lower()
