# SPDX-License-Identifier: MIT
"""Issue #24 D8 C9Actor loader wrapping C11 ACT checkpoints for AG07/eval harnesses."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import ACTConfig
from .dataset import ImagePreprocessor
from .inputs import file_sha256
from .model import ACTPolicy, align_camera_state_dict
from .runtime import ACTInferenceSession


def _parse_bool(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in ("true", "1", "yes", "on"):
            return True
        if norm in ("false", "0", "no", "off"):
            return False
    raise ValueError(f"{name} must be a boolean, got {value!r}")


def _parse_int(value: Any, name: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, str):
        text = value.strip()
        try:
            parsed = int(text)
        except ValueError as exc:
            raise ValueError(f"{name} must be an integer, got {value!r}") from exc
    else:
        raise TypeError(f"{name} must be an integer, got {value!r}")
    if min_value is not None and parsed < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {parsed}")
    return parsed


def _parse_float(value: Any, name: str, *, min_value: float | None = None) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a finite float, got {value!r}")
    if isinstance(value, (int, float)):
        parsed = float(value)
    elif isinstance(value, str):
        try:
            parsed = float(value.strip())
        except ValueError as exc:
            raise ValueError(f"{name} must be a finite float, got {value!r}") from exc
    else:
        raise TypeError(f"{name} must be a finite float, got {value!r}")
    if not np.isfinite(parsed):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_value is not None and parsed < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {parsed}")
    return parsed


class C11ACTActor:
    """Offline C9-boundary ACT actor with deterministic reset and preprocessing.

    Consumes C9-boundary frames (``observation.state`` in degrees + uint8 HWC
    C9 camera images) and returns 16-DOF target joint actions in degrees.
    """

    def __init__(
        self,
        session: ACTInferenceSession,
        preprocessor: ImagePreprocessor,
        *,
        temporal_agg: bool,
        settings: dict[str, Any],
    ) -> None:
        self._session = session
        self._preprocessor = preprocessor
        self.camera_keys: tuple[str, ...] = tuple(session.config.camera_keys)
        self.state_dim: int = int(session.config.state_dim)
        self.action_dim: int = int(session.config.action_dim)
        self.image_size: tuple[int, int] = (
            int(preprocessor.image_size[0]),
            int(preprocessor.image_size[1]),
        )
        self.query_stride: int = int(session.query_stride)
        self.temporal_agg: bool = bool(temporal_agg)
        self.temporal_agg_k: float = float(session.ensemble_lambda)
        self.settings: dict[str, Any] = dict(settings)

    def reset(self, seed: int = 0) -> None:
        """Reset episode chunk buffers, state history, and visual cache."""
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise TypeError(f"seed must be an int, got {seed!r}")
        self._session.reset()

    def _extract_state(self, frame: Mapping[str, Any]) -> np.ndarray:
        if "observation.state" not in frame:
            raise ValueError("Missing required C9 state key: 'observation.state'")
        raw = frame["observation.state"]
        if isinstance(raw, np.ndarray) and raw.dtype == bool:
            raise ValueError("observation.state must be numeric, not bool")
        if isinstance(raw, (list, tuple)) and any(isinstance(x, bool) for x in raw):
            raise ValueError("observation.state must be numeric, not bool")
        try:
            arr = np.asarray(raw, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise ValueError("observation.state must be numeric") from exc
        if arr.shape != (self.state_dim,) or not np.isfinite(arr).all():
            raise ValueError(
                f"Expected finite observation.state of shape ({self.state_dim},), got {arr.shape}"
            )
        return arr

    def _preprocess_cameras(self, frame: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        cam_tensors: dict[str, torch.Tensor] = {}
        for key in self.camera_keys:
            if key not in frame:
                raise ValueError(f"Missing required C9 camera key: {key!r}")
            img = frame[key]
            if not isinstance(img, np.ndarray):
                raise TypeError(
                    f"Camera {key!r} must be a uint8 HWC numpy.ndarray, got {type(img).__name__}"
                )
            if img.dtype != np.uint8:
                raise ValueError(f"Camera {key!r} dtype must be uint8, got {img.dtype}")
            if (
                img.ndim != 3
                or img.shape[2] != 3
                or img.shape[0] <= 0
                or img.shape[1] <= 0
            ):
                raise ValueError(
                    f"Camera {key!r} must have shape (H, W, 3) with H,W > 0, got {img.shape}"
                )
            raw_chw = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))
            if raw_chw.shape[-2:] != self.image_size:
                raw_chw = self._preprocessor.resize_transform(raw_chw)
            float_chw = self._preprocessor.to_float_resized(raw_chw)
            cam_tensors[key] = self._preprocessor.apply_imagenet_norm(float_chw)
        return cam_tensors

    def act(self, frame: Mapping[str, Any]) -> np.ndarray:
        """Compute one finite 16-DOF C9 action vector (degrees, float64)."""
        if not isinstance(frame, Mapping):
            raise TypeError(f"frame must be a Mapping, got {type(frame).__name__}")
        state_arr = self._extract_state(frame)
        cam_tensors = self._preprocess_cameras(frame)
        if not self.temporal_agg and self._session._step_index % self.query_stride == 0:
            self._session._accum.clear()
            self._session._weight_sum.clear()
        raw_action = self._session.step(state_arr, cam_tensors, apply_guard=False)
        action = np.asarray(raw_action, dtype=np.float64)
        if action.shape != (self.action_dim,) or not np.isfinite(action).all():
            raise ValueError(
                f"Expected finite ({self.action_dim},) action, got shape={action.shape}"
            )
        return action


def make_c11_act_actor(
    checkpoint_path: str | Path,
    *,
    device: str = "cpu",
    query_stride: int | str = 100,
    temporal_agg: bool | str = False,
    temporal_agg_k: float | str = 0.01,
) -> C11ACTActor:
    """Instantiate an offline C11ACTActor from a SHA-256-verified C11 checkpoint."""
    if not isinstance(checkpoint_path, (str, Path)) or not str(checkpoint_path).strip():
        raise ValueError("checkpoint_path must be a non-empty path")
    ckpt_path = Path(checkpoint_path).resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    if not isinstance(device, str) or not device.strip():
        raise ValueError(f"device must be a non-empty string, got {device!r}")
    device_str = device.strip()
    stride_val = _parse_int(query_stride, "query_stride", min_value=1)
    agg_val = _parse_bool(temporal_agg, "temporal_agg")
    agg_k_val = _parse_float(temporal_agg_k, "temporal_agg_k", min_value=0.0)

    actual_sha256 = file_sha256(ckpt_path)
    sidecar = ckpt_path.with_name(ckpt_path.name + ".sha256")
    if sidecar.is_file():
        sidecar_hash = sidecar.read_text(encoding="utf-8").strip().split()[0]
        if actual_sha256 != sidecar_hash:
            raise ValueError(
                f"Checkpoint SHA-256 mismatch against sidecar {sidecar.name}"
            )

    checkpoint = torch.load(ckpt_path, map_location=device_str, weights_only=True)
    if not isinstance(checkpoint, dict) or "config" not in checkpoint:
        raise ValueError("Invalid C11 checkpoint payload: missing 'config'")

    state_unit = checkpoint.get("state_unit")
    action_unit = checkpoint.get("action_unit")
    if state_unit != "degree" or action_unit != "degree":
        raise ValueError(
            "C9Actor requires checkpoint state_unit='degree' and action_unit='degree'; "
            f"got state_unit={state_unit!r}, action_unit={action_unit!r}"
        )

    if checkpoint.get("ema_state_dict") is not None:
        selected_state_dict = checkpoint["ema_state_dict"]
        weights_source = "ema"
    elif checkpoint.get("model_state_dict") is not None:
        selected_state_dict = checkpoint["model_state_dict"]
        weights_source = "ema" if "ema_decay" in checkpoint else "model"
    else:
        raise ValueError(
            "Invalid C11 checkpoint payload: missing 'ema_state_dict' / 'model_state_dict'"
        )

    raw_camera_keys = list(checkpoint["config"].get("camera_keys", []))
    cfg = ACTConfig(**checkpoint["config"])
    cfg.device = device_str
    cfg.validate()
    if stride_val > cfg.chunk_size:
        raise ValueError(
            f"query_stride ({stride_val}) must be <= chunk_size ({cfg.chunk_size})"
        )

    policy = ACTPolicy(cfg, load_pretrained_weights=False).to(device_str)
    aligned_sd = align_camera_state_dict(
        selected_state_dict, raw_camera_keys, cfg.camera_keys
    )
    policy.load_state_dict(aligned_sd, strict=True)
    if policy.angle_unit is None:
        policy.set_angle_unit(action_unit)
    policy.eval()

    session = ACTInferenceSession(
        policy,
        cfg,
        device=device_str,
        ensemble_lambda=agg_k_val,
        query_stride=stride_val,
        execution_delay_steps=0,
        cache_backbone_features=False,
        checkpoint_sha256=actual_sha256,
        state_unit=state_unit,
        action_unit=action_unit,
        dataset_codebase_version=checkpoint.get("dataset_codebase_version"),
    )
    preprocessor = ImagePreprocessor(
        image_size=tuple(cfg.image_size),
        normalize=bool(cfg.image_imagenet_norm),
    )
    settings = {
        "loader": "oa_embodied_ai.training.c9_actor:make_c11_act_actor",
        "checkpoint_path": str(ckpt_path),
        "checkpoint_filename": ckpt_path.name,
        "checkpoint_sha256": actual_sha256,
        "weights_source": weights_source,
        "device": device_str,
        "image_size": [int(cfg.image_size[0]), int(cfg.image_size[1])],
        "image_normalization": "imagenet" if cfg.image_imagenet_norm else "unit_scale",
        "camera_keys": list(cfg.camera_keys),
        "chunk_size": int(cfg.chunk_size),
        "query_stride": int(stride_val),
        "temporal_agg": bool(agg_val),
        "temporal_agg_k": float(agg_k_val),
        "state_unit": state_unit,
        "action_unit": action_unit,
        "load_pretrained_weights": False,
        "acceptance_status": "NOT_VERIFIED_PHYSICAL",
        "production_acceptance": "NOT_VERIFIED",
    }
    return C11ACTActor(
        session,
        preprocessor,
        temporal_agg=agg_val,
        settings=settings,
    )
