# SPDX-License-Identifier: MIT
"""Self-contained edge inference session for C11 ACT checkpoints (NOT_VERIFIED_PHYSICAL)."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .action_guard import ActionGuardConfig, BoundedActionFilter, FilteredActionResult
from .config import ACTConfig
from .inputs import file_sha256
from .model import ACTPolicy, align_camera_state_dict


class ACTInferenceSession:
    """Stateful receding-horizon ACT inference session with latency compensation & guard."""

    def __init__(
        self,
        model: ACTPolicy,
        config: ACTConfig,
        *,
        device: str = "cpu",
        ensemble_lambda: float = 0.01,
        query_stride: int | None = None,
        execution_delay_steps: int | None = None,
        cache_backbone_features: bool | None = None,
        guard_config: ActionGuardConfig | None = None,
        checkpoint_sha256: str | None = None,
        state_unit: str | None = None,
        action_unit: str | None = None,
        dataset_codebase_version: str | None = None,
    ) -> None:
        config.validate()
        self.model = model.to(device).eval()
        self.config = config
        self.device = device
        self.ensemble_lambda = float(ensemble_lambda)
        self.query_stride = (
            int(query_stride) if query_stride is not None else int(config.query_stride)
        )
        self.execution_delay_steps = (
            int(execution_delay_steps)
            if execution_delay_steps is not None
            else int(config.execution_delay_steps)
        )
        self.cache_backbone_features = (
            bool(cache_backbone_features)
            if cache_backbone_features is not None
            else bool(config.cache_backbone_features)
        )
        if self.query_stride < 1:
            raise ValueError("query_stride must be >= 1")
        if not 0 <= self.execution_delay_steps < config.chunk_size:
            raise ValueError("execution_delay_steps must be in [0, chunk_size)")
        if self.query_stride > config.chunk_size - self.execution_delay_steps:
            raise ValueError(
                "query_stride must be <= chunk_size - execution_delay_steps"
            )
        if not np.isfinite(self.ensemble_lambda) or self.ensemble_lambda < 0.0:
            raise ValueError("ensemble_lambda must be finite and non-negative")

        self.checkpoint_sha256 = checkpoint_sha256
        self.state_unit = state_unit
        self.action_unit = action_unit
        self.dataset_codebase_version = dataset_codebase_version
        effective_guard_cfg = guard_config or ActionGuardConfig(
            policy_output_enabled=False,
            joint_lower_limits=config.joint_lower_limits,
            joint_upper_limits=config.joint_upper_limits,
            max_step_delta=config.max_action_step_delta,
        )
        self.guard = BoundedActionFilter(config.action_dim, effective_guard_cfg)

        self._step_index = 0
        self._state_buffer: deque[np.ndarray] = deque(maxlen=config.state_history_steps)
        self._accum: dict[int, np.ndarray] = {}
        self._weight_sum: dict[int, float] = {}
        self._cached_image_key: Any = None
        self._cached_camera_tokens: torch.Tensor | None = None

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        *,
        expected_sha256: str | None = None,
        verify_sidecar_sha256: bool = True,
        device: str = "cpu",
        ensemble_lambda: float = 0.01,
        query_stride: int | None = None,
        execution_delay_steps: int | None = None,
        cache_backbone_features: bool | None = None,
        guard_config: ActionGuardConfig | None = None,
    ) -> ACTInferenceSession:
        """Load a SHA-256-verified C11 checkpoint into a ready inference session."""
        ckpt_path = Path(checkpoint_path)
        actual_sha256 = file_sha256(ckpt_path)
        if expected_sha256 is not None and actual_sha256 != expected_sha256:
            raise ValueError(
                f"Checkpoint SHA-256 mismatch: expected {expected_sha256}, got {actual_sha256}"
            )
        sidecar = ckpt_path.with_name(ckpt_path.name + ".sha256")
        if verify_sidecar_sha256 and sidecar.is_file():
            sidecar_hash = sidecar.read_text(encoding="utf-8").strip().split()[0]
            if actual_sha256 != sidecar_hash:
                raise ValueError(
                    f"Checkpoint SHA-256 mismatch against sidecar {sidecar.name}"
                )

        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
        raw_camera_keys = list(checkpoint["config"].get("camera_keys", []))
        cfg = ACTConfig(**checkpoint["config"])
        cfg.device = device
        cfg.validate()
        policy = ACTPolicy(cfg, load_pretrained_weights=False).to(device)
        aligned_sd = align_camera_state_dict(
            checkpoint["model_state_dict"], raw_camera_keys, cfg.camera_keys
        )
        policy.load_state_dict(aligned_sd, strict=True)
        ckpt_action_unit = checkpoint.get("action_unit")
        if ckpt_action_unit in ("degree", "radian") and policy.angle_unit is None:
            policy.set_angle_unit(ckpt_action_unit)
        policy.eval()
        return cls(
            policy,
            cfg,
            device=device,
            ensemble_lambda=ensemble_lambda,
            query_stride=query_stride,
            execution_delay_steps=execution_delay_steps,
            cache_backbone_features=cache_backbone_features,
            guard_config=guard_config,
            checkpoint_sha256=actual_sha256,
            state_unit=checkpoint.get("state_unit"),
            action_unit=ckpt_action_unit,
            dataset_codebase_version=checkpoint.get("dataset_codebase_version"),
        )

    def reset(self) -> None:
        """Reset episode ring buffers, ensemble accumulators, and visual cache."""
        self._step_index = 0
        self._state_buffer.clear()
        self._accum.clear()
        self._weight_sum.clear()
        self._cached_image_key = None
        self._cached_camera_tokens = None
        self.guard.reset()

    def _prepare_state_tensor(
        self, state: np.ndarray | torch.Tensor
    ) -> tuple[torch.Tensor, np.ndarray]:
        arr = (
            state.detach().cpu().numpy().astype(np.float32)
            if isinstance(state, torch.Tensor)
            else np.asarray(state, dtype=np.float32)
        )
        if arr.ndim != 1:
            raise ValueError("Expected 1D state vector for single-step session.step()")
        H = self.config.state_history_steps
        D = self.config.state_dim
        if arr.shape == (D,):
            if not self._state_buffer:
                for _ in range(H):
                    self._state_buffer.append(arr.copy())
            else:
                self._state_buffer.append(arr.copy())
            hist = np.concatenate(list(self._state_buffer), axis=0)
            current_state = arr
        elif arr.shape == (H * D,):
            hist = arr
            current_state = arr[-D:]
        else:
            raise ValueError(
                f"Expected state shape ({D},) or ({H * D},), got {arr.shape}"
            )
        tensor = torch.from_numpy(hist).unsqueeze(0).to(self.device)
        return tensor, current_state

    def step(
        self,
        state: np.ndarray | torch.Tensor,
        images: torch.Tensor | dict[str, torch.Tensor],
        *,
        image_token_key: Any = None,
        observation_age_sec: float = 0.0,
        arm_status: str = "UNKNOWN",
        permit_motion: bool = True,
        apply_guard: bool = False,
    ) -> np.ndarray | FilteredActionResult:
        """Advance one control tick, querying the policy every query_stride steps."""
        state_tensor, current_state = self._prepare_state_tensor(state)
        t = self._step_index

        if isinstance(images, dict):
            expected_keys = list(self.config.camera_keys)
            if set(images.keys()) != set(expected_keys):
                raise ValueError(
                    f"Expected camera dict keys {expected_keys}, got {sorted(images.keys())}"
                )
            per_cam: list[torch.Tensor] = []
            for key in expected_keys:
                frame = images[key]
                if not isinstance(frame, torch.Tensor):
                    raise TypeError(f"Camera {key!r} image must be a torch.Tensor")
                if frame.ndim == 3:
                    per_cam.append(frame)
                elif frame.ndim == 4 and frame.shape[0] == 1:
                    per_cam.append(frame.squeeze(0))
                else:
                    raise ValueError(
                        f"Expected camera {key!r} tensor of shape (3, H, W) or (1, 3, H, W), got {tuple(frame.shape)}"
                    )
            images = torch.stack(per_cam, dim=0)

        if t % self.query_stride == 0:
            if images.ndim == 4:
                img_batch = images.unsqueeze(0).to(self.device)
            elif images.ndim == 5 and images.shape[0] == 1:
                img_batch = images.to(self.device)
            else:
                raise ValueError(
                    "Expected images of shape (num_cameras, 3, H, W) or (1, num_cameras, 3, H, W)"
                )
            with torch.no_grad():
                cached_tokens = None
                if (
                    self.cache_backbone_features
                    and image_token_key is not None
                    and image_token_key == self._cached_image_key
                    and self._cached_camera_tokens is not None
                ):
                    cached_tokens = self._cached_camera_tokens
                elif self.cache_backbone_features and image_token_key is not None:
                    cached_tokens = self.model.encode_visual(img_batch)
                    self._cached_image_key = image_token_key
                    self._cached_camera_tokens = cached_tokens

                pred_chunk = self.model.predict_physical(
                    state=state_tensor,
                    images=img_batch if cached_tokens is None else None,
                    cached_camera_tokens=cached_tokens,
                )
            pred_np = pred_chunk[0].detach().cpu().numpy().astype(np.float64)
            if (
                pred_np.shape != (self.config.chunk_size, self.config.action_dim)
                or not np.isfinite(pred_np).all()
            ):
                raise ValueError("Invalid predicted action chunk")

            d = self.execution_delay_steps
            effective_len = self.config.chunk_size - d
            for m in range(effective_len):
                w = float(np.exp(-self.ensemble_lambda * (d + m)))
                target_tick = t + m
                if target_tick in self._accum:
                    self._accum[target_tick] += w * pred_np[d + m]
                    self._weight_sum[target_tick] += w
                else:
                    self._accum[target_tick] = w * pred_np[d + m]
                    self._weight_sum[target_tick] = w

        acc = self._accum.pop(t, None)
        w_sum = self._weight_sum.pop(t, 0.0)
        if acc is None or w_sum <= 0.0:
            raise RuntimeError(f"No ensembled action available at tick {t}")
        action_t = (acc / w_sum).astype(np.float32)
        self._step_index += 1

        if apply_guard:
            return self.guard.apply(
                action_t,
                current_state=current_state,
                observation_age_sec=observation_age_sec,
                arm_status=arm_status,
                permit_motion=permit_motion,
            )
        return action_t
