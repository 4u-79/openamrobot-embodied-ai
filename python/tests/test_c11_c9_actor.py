# SPDX-License-Identifier: MIT
"""Unit tests for Issue #24 D8 offline C9Actor loader."""

from __future__ import annotations

import ast
import json
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from oa_embodied_ai.training.c9_actor import C11ACTActor, make_c11_act_actor
from oa_embodied_ai.training.config import CANONICAL_CAMERA_KEYS, get_profile_config
from oa_embodied_ai.training.dataset import (
    MultiCameraACTDataset,
    find_episode_parquet_files,
    release_capture_cache,
)
from oa_embodied_ai.training.inputs import file_sha256
from oa_embodied_ai.training.model import ACTPolicy


def _save_test_checkpoint(
    path: Path,
    *,
    pretrained_backbone: bool = True,
    state_unit: str = "degree",
    action_unit: str = "degree",
    include_ema_state_dict: bool = False,
    include_ema_decay: bool = False,
    chunk_size: int = 8,
    image_size: tuple[int, int] = (32, 32),
) -> Path:
    cfg = get_profile_config("lerobot-v0.6.1-bi-openarm-position")
    cfg.chunk_size = chunk_size
    cfg.d_model = 32
    cfg.n_heads = 4
    cfg.enc_layers = 1
    cfg.dec_layers = 1
    cfg.dim_feedforward = 64
    cfg.latent_dim = 8
    cfg.image_size = image_size
    cfg.pretrained_backbone = pretrained_backbone
    cfg.spatial_tokens = True
    cfg.camera_keys = list(CANONICAL_CAMERA_KEYS)
    cfg.validate()

    torch.manual_seed(7)
    policy = ACTPolicy(cfg, load_pretrained_weights=False).eval()
    policy.set_angle_unit(action_unit)
    base_sd = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
    payload: dict[str, object] = {
        "model_state_dict": base_sd,
        "config": cfg.to_dict(),
        "state_unit": state_unit,
        "action_unit": action_unit,
        "dataset_codebase_version": "v3.0",
    }
    if include_ema_state_dict:
        ema_sd = deepcopy(base_sd)
        for key, tensor in ema_sd.items():
            if tensor.is_floating_point():
                ema_sd[key] = torch.zeros_like(tensor)
        payload["ema_state_dict"] = ema_sd
    if include_ema_decay:
        payload["ema_decay"] = 0.999
    torch.save(payload, path)
    path.with_name(path.name + ".sha256").write_text(
        file_sha256(path), encoding="utf-8"
    )
    return path


def _make_frame(
    camera_keys: list[str] | tuple[str, ...] = CANONICAL_CAMERA_KEYS,
    *,
    height: int = 48,
    width: int = 64,
    seed: int = 11,
) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    frame: dict[str, object] = {
        "observation.state": np.linspace(-10.0, 10.0, 16, dtype=np.float32)
    }
    for key in camera_keys:
        frame[key] = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    return frame


def test_c9_actor_module_has_zero_gym_imports():
    actor_path = (
        Path(__file__).resolve().parents[1]
        / "oa_embodied_ai"
        / "training"
        / "c9_actor.py"
    )
    tree = ast.parse(actor_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "gym" not in alias.name.split(".")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert "gym" not in mod.split(".")


def test_c9_actor_offline_load_no_download_and_settings_json(tmp_path):
    import torchvision.models as tv_models

    ckpt = _save_test_checkpoint(
        tmp_path / "act_policy_last.pt", pretrained_backbone=True
    )
    orig_resnet18 = tv_models.resnet18
    seen_weights: list[object] = []

    def spy_resnet18(*args, **kwargs):
        weights = kwargs.get("weights")
        seen_weights.append(weights)
        assert weights is None, "offline loader must never request pretrained weights"
        return orig_resnet18(*args, **kwargs)

    with patch("torchvision.models.resnet18", side_effect=spy_resnet18):
        actor = make_c11_act_actor(ckpt, device="cpu", query_stride=8)
    assert seen_weights == [None]
    assert isinstance(actor, C11ACTActor)
    assert actor.settings["load_pretrained_weights"] is False
    assert actor.settings["weights_source"] == "model"
    assert actor.settings["checkpoint_sha256"] == file_sha256(ckpt)
    assert actor.settings["acceptance_status"] == "NOT_VERIFIED_PHYSICAL"
    assert actor.settings["production_acceptance"] == "NOT_VERIFIED"
    assert json.loads(json.dumps(actor.settings)) == actor.settings


def test_c9_actor_ema_selection_and_cli_string_args(tmp_path):
    ckpt_ema_sd = _save_test_checkpoint(
        tmp_path / "with_ema_sd.pt", include_ema_state_dict=True
    )
    actor_sd = make_c11_act_actor(
        ckpt_ema_sd,
        device="cpu",
        query_stride="8",
        temporal_agg="false",
        temporal_agg_k="0.05",
    )
    assert actor_sd.settings["weights_source"] == "ema"
    assert actor_sd.query_stride == 8
    assert actor_sd.temporal_agg is False
    assert actor_sd.temporal_agg_k == pytest.approx(0.05)

    ckpt_ema_file = _save_test_checkpoint(
        tmp_path / "act_policy_ema.pt", include_ema_decay=True
    )
    actor_ema = make_c11_act_actor(ckpt_ema_file, query_stride="4", temporal_agg="true")
    assert actor_ema.settings["weights_source"] == "ema"
    assert actor_ema.query_stride == 4
    assert actor_ema.temporal_agg is True


def test_c9_actor_reset_determinism_and_chunk_stepping(tmp_path):
    ckpt = _save_test_checkpoint(tmp_path / "chunk_test.pt", chunk_size=6)
    actor_stride = make_c11_act_actor(
        ckpt, device="cpu", query_stride=6, temporal_agg=False
    )
    frames = [_make_frame(seed=20 + t) for t in range(8)]

    call_count = 0
    orig_predict = actor_stride._session.model.predict_physical

    def counted_predict(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return orig_predict(*args, **kwargs)

    actor_stride._session.model.predict_physical = counted_predict

    actor_stride.reset(seed=123)
    out_a = [actor_stride.act(f) for f in frames]
    assert call_count == 2  # ticks 0 and 6

    actor_stride.reset(seed=123)
    out_b = [actor_stride.act(f) for f in frames]
    assert call_count == 4
    for a, b in zip(out_a, out_b, strict=True):
        assert a.shape == (16,) and a.dtype == np.float64 and np.isfinite(a).all()
        np.testing.assert_array_equal(a, b)

    # temporal_agg=True with query_stride=1 queries on every step and ensembles cleanly
    actor_agg = make_c11_act_actor(
        ckpt, device="cpu", query_stride=1, temporal_agg=True, temporal_agg_k=0.01
    )
    agg_calls = 0
    orig_agg_predict = actor_agg._session.model.predict_physical

    def counted_agg_predict(*args, **kwargs):
        nonlocal agg_calls
        agg_calls += 1
        return orig_agg_predict(*args, **kwargs)

    actor_agg._session.model.predict_physical = counted_agg_predict
    actor_agg.reset(seed=0)
    out_agg = [actor_agg.act(f) for f in frames[:3]]
    assert agg_calls == 3
    assert all(x.shape == (16,) and np.isfinite(x).all() for x in out_agg)


def test_c9_actor_preprocessing_matches_dataset_exactly(
    synthetic_inputs, tiny_config, tmp_path
):
    root, _, _ = synthetic_inputs
    ep_files = find_episode_parquet_files(root)
    tiny_config.image_size = (32, 32)
    tiny_config.camera_keys = list(CANONICAL_CAMERA_KEYS)
    ds = MultiCameraACTDataset(
        root, ep_files, tiny_config, is_train=False, max_cached_episodes=1
    )
    ckpt = _save_test_checkpoint(tmp_path / "parity.pt", image_size=(32, 32))
    actor = make_c11_act_actor(ckpt, device="cpu", query_stride=8)
    try:
        item = ds[0]
        ep_buf = ds._episode_frame_cache[ds.samples[0]["episode_index"]]
        frame: dict[str, object] = {
            "observation.state": item["state"].numpy(),
        }
        for key in actor.camera_keys:
            frame[key] = np.ascontiguousarray(ep_buf[key][0].transpose(1, 2, 0))
        cam_tensors = actor._preprocess_cameras(frame)
        stacked = torch.stack([cam_tensors[k] for k in actor.camera_keys], dim=0)
        assert float((stacked - item["images"]).abs().max()) == 0.0
    finally:
        release_capture_cache()


def test_c9_actor_fail_closed_validation(tmp_path):
    bad_unit_ckpt = _save_test_checkpoint(
        tmp_path / "radian_ckpt.pt", state_unit="radian", action_unit="radian"
    )
    with pytest.raises(ValueError, match="degree"):
        make_c11_act_actor(bad_unit_ckpt)

    ckpt = _save_test_checkpoint(tmp_path / "valid.pt")
    actor = make_c11_act_actor(ckpt, query_stride=8)

    # Missing camera key
    missing_cam = _make_frame()
    del missing_cam[CANONICAL_CAMERA_KEYS[0]]
    with pytest.raises(ValueError, match="Missing required C9 camera key"):
        actor.act(missing_cam)

    # Wrong camera dtype
    bad_dtype = _make_frame()
    bad_dtype[CANONICAL_CAMERA_KEYS[0]] = bad_dtype[CANONICAL_CAMERA_KEYS[0]].astype(
        np.float32
    )
    with pytest.raises(ValueError, match="dtype must be uint8"):
        actor.act(bad_dtype)

    # Wrong camera channels
    bad_channels = _make_frame()
    bad_channels[CANONICAL_CAMERA_KEYS[0]] = np.zeros((32, 32, 4), dtype=np.uint8)
    with pytest.raises(ValueError, match=r"\(H, W, 3\)"):
        actor.act(bad_channels)

    # Wrong state shape
    bad_state_shape = _make_frame()
    bad_state_shape["observation.state"] = np.zeros(15, dtype=np.float32)
    with pytest.raises(ValueError, match=r"shape \(16,\)"):
        actor.act(bad_state_shape)

    # Non-finite state
    nan_state = _make_frame()
    state = np.zeros(16, dtype=np.float32)
    state[3] = np.nan
    nan_state["observation.state"] = state
    with pytest.raises(ValueError, match="finite observation.state"):
        actor.act(nan_state)
