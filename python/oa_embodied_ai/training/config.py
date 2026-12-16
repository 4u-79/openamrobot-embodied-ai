# SPDX-License-Identifier: MIT
"""Kinematic profile configurations for Deliverable C11 ACT Baseline.

Supports:
  - openamrobot-fixed-mast-19dof (19 channels: 3 base + 2 fixed mast + 12 arm + 2 grippers)
  - lerobot-v0.6.1-bi-openarm-position (16 channels: 14 arm + 2 grippers)
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

OPENAMROBOT_19DOF_CHANNELS: list[str] = [
    "base_linear_x",
    "base_linear_y",
    "base_angular_z",
    "torso_pitch",
    "torso_yaw",
    "left_shoulder_pan",
    "left_shoulder_lift",
    "left_elbow_flex",
    "left_wrist_flex",
    "left_wrist_roll",
    "left_wrist_yaw",
    "left_gripper",
    "right_shoulder_pan",
    "right_shoulder_lift",
    "right_elbow_flex",
    "right_wrist_flex",
    "right_wrist_roll",
    "right_wrist_yaw",
    "right_gripper",
]

LEROBOT_16DOF_CHANNELS: list[str] = [
    *[f"left_joint_{i}.pos" for i in range(1, 8)],
    "left_gripper.pos",
    *[f"right_joint_{i}.pos" for i in range(1, 8)],
    "right_gripper.pos",
]

CANONICAL_CAMERA_KEYS: list[str] = [
    "observation.images.camera_wrist_left",
    "observation.images.camera_wrist_right",
    "observation.images.head",
    "observation.images.base",
]

# openamrobot-interfaces#42 (canonical radians) is still Proposed; keep the
# 16-DOF C9 profile gated to degrees until #42 is accepted.
ACCEPTED_C9_16DOF_UNITS: tuple[str, ...] = ("degree",)


def canonicalize_camera_keys(
    keys: Sequence[str], *, allowed_keys: Sequence[str] = CANONICAL_CAMERA_KEYS
) -> list[str]:
    """Validate camera keys as a non-empty unique subset of allowed_keys in canonical order."""
    if isinstance(keys, (str, bytes)) or not isinstance(keys, Sequence) or not keys:
        raise ValueError(
            "camera_keys must be a non-empty sequence of canonical camera key strings"
        )
    if any(not isinstance(k, str) for k in keys):
        raise ValueError("camera_keys entries must be strings")
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate camera keys are not allowed")
    key_set = set(keys)
    allowed_set = set(allowed_keys)
    if not key_set <= allowed_set:
        unknown = sorted(key_set - allowed_set)
        raise ValueError(f"Unknown camera keys: {unknown}")
    return [k for k in allowed_keys if k in key_set]


@dataclass
class ACTConfig:
    """Configuration for ACT policy training and evaluation."""

    profile: str = "openamrobot-fixed-mast-19dof"
    schema_revision: str = "schema-v1.0-frozen"
    state_dim: int = 19
    action_dim: int = 19
    chunk_size: int = 100
    fps: int = 30
    channel_names: list[str] = field(
        default_factory=lambda: list(OPENAMROBOT_19DOF_CHANNELS)
    )
    camera_keys: list[str] = field(default_factory=lambda: list(CANONICAL_CAMERA_KEYS))
    expected_camera_keys: list[str] = field(
        default_factory=lambda: list(CANONICAL_CAMERA_KEYS)
    )
    vision_backbone: str = "resnet18"
    spatial_tokens: bool = True
    image_size: tuple[int, int] = (224, 224)
    d_model: int = 256
    n_heads: int = 8
    enc_layers: int = 4
    dec_layers: int = 4
    dim_feedforward: int = 512
    latent_dim: int = 32
    dropout: float = 0.1
    batch_size: int = 8
    lr: float = 1e-4
    weight_decay: float = 1e-4
    kl_weight: float = 10.0
    l1_weight: float = 1.0
    epochs: int = 50
    eval_split: float = 0.2
    seed: int = 42
    device: str = "cpu"
    mixed_precision: str = "fp32"

    # v0.2: Normalization, optimization hygiene, EMA & control-rate binding
    normalize_inputs: bool = True
    normalize_actions: bool = True
    norm_eps: float = 1e-6
    grad_clip_norm: float = 1.0
    warmup_steps: int = 0
    lr_schedule: str = "cosine"
    min_lr_ratio: float = 0.05
    kl_warmup_epochs: int = 0
    ema_decay: float = 0.0
    save_best_checkpoint: bool = True
    use_ema_for_best: bool = True
    control_hz: float = 30.0
    chunk_duration_sec: float | None = None
    min_motion_threshold: float = 0.0
    idle_frame_weight: float = 1.0

    # v0.3: Robotics-specific perception, kinematics & anti-overfitting
    pretrained_backbone: bool = False
    backbone_lr_scale: float = 0.1
    freeze_backbone_bn: bool = True
    image_imagenet_norm: bool = True
    aug_photometric: bool = False
    aug_brightness: float = 0.2
    aug_contrast: float = 0.2
    aug_saturation: float = 0.2
    aug_crop_ratio: float = 0.0
    aug_random_erasing_prob: float = 0.0
    view_dropout_prob: float = 0.0
    state_history_steps: int = 1
    state_noise_std: float = 0.0
    state_dropout_prob: float = 0.0
    gripper_channel_indices: list[int] = field(default_factory=list)
    gripper_loss_weight: float = 1.0
    action_mode: str = "absolute"
    jerk_loss_weight: float = 0.0
    fk_loss_weight: float = 0.0
    bimanual_coupling_weight: float = 0.0
    left_arm_joint_indices: list[int] = field(default_factory=list)
    right_arm_joint_indices: list[int] = field(default_factory=list)
    kinematic_chain_spec: dict[str, Any] | None = None
    angle_unit: str | None = None

    # v0.4: Modular action head & offline safety-margin diagnostics
    action_head: str = "cvae_transformer"
    joint_lower_limits: list[float] | None = None
    joint_upper_limits: list[float] | None = None
    max_action_step_delta: float | None = None

    # v0.5: Edge runtime receding horizon, caching & latency compensation
    query_stride: int = 1
    cache_backbone_features: bool = False
    execution_delay_steps: int = 0

    def __post_init__(self) -> None:
        self.image_size = tuple(self.image_size)

    @property
    def computed_chunk_duration_sec(self) -> float:
        """Physical duration covered by one predicted action chunk in seconds."""
        return float(self.chunk_size) / float(self.control_hz)

    def validate(self):
        expected = {
            "openamrobot-fixed-mast-19dof": OPENAMROBOT_19DOF_CHANNELS,
            "lerobot-v0.6.1-bi-openarm-position": LEROBOT_16DOF_CHANNELS,
        }.get(self.profile)
        if (
            expected is None
            or self.state_dim != len(expected)
            or self.action_dim != len(expected)
        ):
            raise ValueError("Unsupported profile/dimension mix; no padding or slicing")
        if self.channel_names != expected:
            raise ValueError("Channel names/order differ from the selected profile")
        try:
            canonical_expected = canonicalize_camera_keys(self.expected_camera_keys)
        except ValueError as exc:
            raise ValueError(
                f"Invalid expected_camera_keys declaration: {exc}"
            ) from exc
        try:
            canonical_cameras = canonicalize_camera_keys(self.camera_keys)
        except ValueError as exc:
            raise ValueError(f"Invalid camera_keys declaration: {exc}") from exc
        if canonical_cameras != canonical_expected:
            raise ValueError(
                "Camera keys/order differ from the selected profile declaration"
            )
        self.expected_camera_keys = canonical_expected
        self.camera_keys = canonical_cameras
        if type(self.spatial_tokens) is not bool:
            raise ValueError("spatial_tokens must be a boolean")
        if self.vision_backbone != "resnet18":
            raise ValueError("Only the custom resnet18 backbone is implemented")
        for key in (
            "state_dim",
            "action_dim",
            "chunk_size",
            "fps",
            "d_model",
            "n_heads",
            "enc_layers",
            "dec_layers",
            "latent_dim",
            "dim_feedforward",
            "batch_size",
            "epochs",
        ):
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError(f"{key} must be a positive integer")
        if self.chunk_size > 498 or self.d_model % 2 or self.d_model % self.n_heads:
            raise ValueError(
                "Invalid transformer dimensions/positional encoding length"
            )
        if not 0 < self.eval_split < 1:
            raise ValueError("Held-out episode split must be between zero and one")
        if len(self.image_size) != 2 or any(
            type(i) is not int or i < 32 for i in self.image_size
        ):
            raise ValueError("image_size must contain two integers >= 32")

        for bkey in (
            "normalize_inputs",
            "normalize_actions",
            "save_best_checkpoint",
            "use_ema_for_best",
        ):
            if type(getattr(self, bkey)) is not bool:
                raise ValueError(f"{bkey} must be a boolean")

        if (
            isinstance(self.norm_eps, bool)
            or not isinstance(self.norm_eps, (int, float))
            or not math.isfinite(self.norm_eps)
            or self.norm_eps <= 0
        ):
            raise ValueError("norm_eps must be a finite positive number")
        if (
            isinstance(self.grad_clip_norm, bool)
            or not isinstance(self.grad_clip_norm, (int, float))
            or not math.isfinite(self.grad_clip_norm)
            or self.grad_clip_norm < 0
        ):
            raise ValueError("grad_clip_norm must be a finite non-negative number")
        if type(self.warmup_steps) is not int or self.warmup_steps < 0:
            raise ValueError("warmup_steps must be a non-negative integer")
        if self.lr_schedule not in ("constant", "cosine"):
            raise ValueError("lr_schedule must be 'constant' or 'cosine'")
        if self.mixed_precision not in ("fp32", "bf16"):
            raise ValueError("mixed_precision must be 'fp32' or 'bf16'")
        if (
            isinstance(self.min_lr_ratio, bool)
            or not isinstance(self.min_lr_ratio, (int, float))
            or not math.isfinite(self.min_lr_ratio)
            or not 0.0 <= self.min_lr_ratio <= 1.0
        ):
            raise ValueError("min_lr_ratio must be in [0.0, 1.0]")
        if type(self.kl_warmup_epochs) is not int or self.kl_warmup_epochs < 0:
            raise ValueError("kl_warmup_epochs must be a non-negative integer")
        if (
            isinstance(self.ema_decay, bool)
            or not isinstance(self.ema_decay, (int, float))
            or not math.isfinite(self.ema_decay)
            or not 0.0 <= self.ema_decay < 1.0
        ):
            raise ValueError("ema_decay must be in [0.0, 1.0)")
        if (
            isinstance(self.control_hz, bool)
            or not isinstance(self.control_hz, (int, float))
            or not math.isfinite(self.control_hz)
            or self.control_hz <= 0
        ):
            raise ValueError("control_hz must be a finite positive number")
        if self.chunk_duration_sec is not None:
            if (
                isinstance(self.chunk_duration_sec, bool)
                or not isinstance(self.chunk_duration_sec, (int, float))
                or not math.isfinite(self.chunk_duration_sec)
                or self.chunk_duration_sec <= 0
            ):
                raise ValueError("chunk_duration_sec must be a finite positive number")
            expected_dur = float(self.chunk_size) / float(self.control_hz)
            if (
                abs(expected_dur - float(self.chunk_duration_sec))
                > (1.0 / float(self.control_hz)) + 1e-9
            ):
                raise ValueError(
                    "chunk_size / control_hz differs from chunk_duration_sec by more than one control tick"
                )
        if (
            isinstance(self.min_motion_threshold, bool)
            or not isinstance(self.min_motion_threshold, (int, float))
            or not math.isfinite(self.min_motion_threshold)
            or self.min_motion_threshold < 0.0
        ):
            raise ValueError(
                "min_motion_threshold must be a finite non-negative number"
            )
        if (
            isinstance(self.idle_frame_weight, bool)
            or not isinstance(self.idle_frame_weight, (int, float))
            or not math.isfinite(self.idle_frame_weight)
            or not 0.0 < self.idle_frame_weight <= 1.0
        ):
            raise ValueError("idle_frame_weight must be in (0.0, 1.0]")

        for bkey in (
            "pretrained_backbone",
            "freeze_backbone_bn",
            "image_imagenet_norm",
            "aug_photometric",
        ):
            if type(getattr(self, bkey)) is not bool:
                raise ValueError(f"{bkey} must be a boolean")

        for pkey in ("backbone_lr_scale", "gripper_loss_weight"):
            val = getattr(self, pkey)
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(val)
                or val <= 0.0
            ):
                raise ValueError(f"{pkey} must be a finite positive number")

        for nnkey in (
            "aug_brightness",
            "aug_contrast",
            "aug_saturation",
            "state_noise_std",
            "jerk_loss_weight",
            "fk_loss_weight",
            "bimanual_coupling_weight",
        ):
            val = getattr(self, nnkey)
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(val)
                or val < 0.0
            ):
                raise ValueError(f"{nnkey} must be a finite non-negative number")

        if (
            isinstance(self.aug_crop_ratio, bool)
            or not isinstance(self.aug_crop_ratio, (int, float))
            or not math.isfinite(self.aug_crop_ratio)
            or not 0.0 <= self.aug_crop_ratio < 0.5
        ):
            raise ValueError("aug_crop_ratio must be in [0.0, 0.5)")

        for prob_key in (
            "aug_random_erasing_prob",
            "view_dropout_prob",
            "state_dropout_prob",
        ):
            val = getattr(self, prob_key)
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(val)
                or not 0.0 <= val < 1.0
            ):
                raise ValueError(f"{prob_key} must be in [0.0, 1.0)")

        if type(self.state_history_steps) is not int or self.state_history_steps < 1:
            raise ValueError("state_history_steps must be a positive integer")

        if self.action_mode not in ("absolute", "delta"):
            raise ValueError("action_mode must be 'absolute' or 'delta'")
        if self.action_mode == "delta" and self.state_dim != self.action_dim:
            raise ValueError("action_mode='delta' requires state_dim == action_dim")

        for idx_key in (
            "gripper_channel_indices",
            "left_arm_joint_indices",
            "right_arm_joint_indices",
        ):
            indices = getattr(self, idx_key)
            if (
                not isinstance(indices, list)
                or any(
                    type(i) is not int or not 0 <= i < self.action_dim for i in indices
                )
                or len(set(indices)) != len(indices)
            ):
                raise ValueError(
                    f"{idx_key} must contain unique integers in [0, {self.action_dim})"
                )
        if self.kinematic_chain_spec is not None and not isinstance(
            self.kinematic_chain_spec, dict
        ):
            raise ValueError("kinematic_chain_spec must be a dict or None")
        if self.angle_unit is not None and self.angle_unit not in ("degree", "radian"):
            raise ValueError("angle_unit must be 'degree', 'radian', or None")
        if (
            self.profile == "lerobot-v0.6.1-bi-openarm-position"
            and self.angle_unit is not None
            and self.angle_unit not in ACCEPTED_C9_16DOF_UNITS
        ):
            raise ValueError(
                f"16-channel C9 profile currently accepts only {ACCEPTED_C9_16DOF_UNITS} "
                f"(got {self.angle_unit!r}); canonical radians remain gated on "
                "openamrobot-interfaces#42 (still Proposed)"
            )

        if self.action_head not in ("cvae_transformer", "flow_matching"):
            raise ValueError(
                "action_head must be 'cvae_transformer' or 'flow_matching'"
            )

        for lim_key in ("joint_lower_limits", "joint_upper_limits"):
            lim = getattr(self, lim_key)
            if lim is not None and (
                not isinstance(lim, list)
                or len(lim) != self.action_dim
                or any(
                    isinstance(v, bool)
                    or not isinstance(v, (int, float))
                    or not math.isfinite(v)
                    for v in lim
                )
            ):
                raise ValueError(
                    f"{lim_key} must be None or a list of {self.action_dim} finite numbers"
                )
        if (
            self.joint_lower_limits is not None
            and self.joint_upper_limits is not None
            and any(
                lo > hi
                for lo, hi in zip(
                    self.joint_lower_limits, self.joint_upper_limits, strict=True
                )
            )
        ):
            raise ValueError(
                "joint_lower_limits must be <= joint_upper_limits elementwise"
            )

        if self.max_action_step_delta is not None and (
            isinstance(self.max_action_step_delta, bool)
            or not isinstance(self.max_action_step_delta, (int, float))
            or not math.isfinite(self.max_action_step_delta)
            or self.max_action_step_delta <= 0.0
        ):
            raise ValueError("max_action_step_delta must be a finite positive number")

        if type(self.query_stride) is not int or self.query_stride < 1:
            raise ValueError("query_stride must be a positive integer")
        if type(self.cache_backbone_features) is not bool:
            raise ValueError("cache_backbone_features must be a boolean")
        if (
            type(self.execution_delay_steps) is not int
            or not 0 <= self.execution_delay_steps < self.chunk_size
        ):
            raise ValueError(
                "execution_delay_steps must be an integer in [0, chunk_size)"
            )
        if self.query_stride > self.chunk_size - self.execution_delay_steps:
            raise ValueError(
                "query_stride must be <= chunk_size - execution_delay_steps"
            )
        return self

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def get_profile_config(profile_name: str) -> ACTConfig:
    """Return default ACTConfig for a given kinematic profile name."""
    if profile_name == "openamrobot-fixed-mast-19dof":
        return ACTConfig(
            profile="openamrobot-fixed-mast-19dof",
            schema_revision="schema-v1.0-frozen",
            state_dim=19,
            action_dim=19,
            channel_names=list(OPENAMROBOT_19DOF_CHANNELS),
        )
    elif profile_name == "lerobot-v0.6.1-bi-openarm-position":
        return ACTConfig(
            profile="lerobot-v0.6.1-bi-openarm-position",
            schema_revision="c9-contract-fixture",
            state_dim=16,
            action_dim=16,
            channel_names=list(LEROBOT_16DOF_CHANNELS),
        )
    else:
        raise ValueError(
            f"Unknown kinematic profile: '{profile_name}'. Supported: 'openamrobot-fixed-mast-19dof', 'lerobot-v0.6.1-bi-openarm-position'"
        )


def load_config(path: str | Path) -> ACTConfig:
    """Load ACT configuration from a YAML file."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")

    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML config at {path}: expected mapping")  # noqa: TRY004

    # If nested under 'model', 'training', etc.
    if "model" in data:
        m = data["model"]
        t = data.get("training", {})
        l = data.get("loss", {})
        profile = m.get("profile", "openamrobot-fixed-mast-19dof")
        cfg = get_profile_config(profile)
        cfg.schema_revision = m.get("schema_revision", cfg.schema_revision)
        cfg.state_dim = m.get("state_dim", cfg.state_dim)
        cfg.action_dim = m.get("action_dim", cfg.action_dim)
        cfg.chunk_size = m.get("chunk_size", cfg.chunk_size)
        cfg.fps = m.get("fps", cfg.fps)
        cfg.control_hz = m.get("control_hz", float(cfg.fps))
        cfg.chunk_duration_sec = m.get("chunk_duration_sec", cfg.chunk_duration_sec)
        cfg.d_model = m.get("d_model", cfg.d_model)
        cfg.n_heads = m.get("n_heads", cfg.n_heads)
        cfg.enc_layers = m.get("enc_layers", cfg.enc_layers)
        cfg.dec_layers = m.get("dec_layers", cfg.dec_layers)
        cfg.dim_feedforward = m.get("dim_feedforward", cfg.dim_feedforward)
        cfg.latent_dim = m.get("latent_dim", cfg.latent_dim)
        cfg.dropout = m.get("dropout", cfg.dropout)
        cfg.vision_backbone = m.get("vision_backbone", cfg.vision_backbone)
        cfg.pretrained_backbone = m.get("pretrained_backbone", cfg.pretrained_backbone)
        cfg.freeze_backbone_bn = m.get("freeze_backbone_bn", cfg.freeze_backbone_bn)
        cfg.image_imagenet_norm = m.get("image_imagenet_norm", cfg.image_imagenet_norm)
        cfg.spatial_tokens = m.get("spatial_tokens", cfg.spatial_tokens)
        cfg.state_history_steps = m.get("state_history_steps", cfg.state_history_steps)
        cfg.action_mode = m.get("action_mode", cfg.action_mode)
        cfg.action_head = m.get("action_head", cfg.action_head)
        cfg.image_size = tuple(m.get("image_size", cfg.image_size))
        if "joint_lower_limits" in m and m["joint_lower_limits"] is not None:
            cfg.joint_lower_limits = list(m["joint_lower_limits"])
        elif "joint_lower_limits" in m:
            cfg.joint_lower_limits = None
        if "joint_upper_limits" in m and m["joint_upper_limits"] is not None:
            cfg.joint_upper_limits = list(m["joint_upper_limits"])
        elif "joint_upper_limits" in m:
            cfg.joint_upper_limits = None
        cfg.max_action_step_delta = m.get(
            "max_action_step_delta", cfg.max_action_step_delta
        )
        cfg.query_stride = m.get("query_stride", cfg.query_stride)
        cfg.cache_backbone_features = m.get(
            "cache_backbone_features", cfg.cache_backbone_features
        )
        cfg.execution_delay_steps = m.get(
            "execution_delay_steps", cfg.execution_delay_steps
        )
        if "camera_keys" in m:
            cfg.camera_keys = list(m["camera_keys"])
            cfg.expected_camera_keys = list(m["camera_keys"])
        if "expected_camera_keys" in m:
            cfg.expected_camera_keys = list(m["expected_camera_keys"])
        if "channel_names" in m:
            cfg.channel_names = list(m["channel_names"])
        if "gripper_channel_indices" in m:
            cfg.gripper_channel_indices = list(m["gripper_channel_indices"])
        if "left_arm_joint_indices" in m:
            cfg.left_arm_joint_indices = list(m["left_arm_joint_indices"])
        if "right_arm_joint_indices" in m:
            cfg.right_arm_joint_indices = list(m["right_arm_joint_indices"])
        if "kinematic_chain_spec" in m:
            cfg.kinematic_chain_spec = m["kinematic_chain_spec"]
        cfg.angle_unit = m.get("angle_unit", cfg.angle_unit)
        cfg.batch_size = t.get("batch_size", cfg.batch_size)
        cfg.lr = t.get("lr", cfg.lr)
        cfg.backbone_lr_scale = t.get("backbone_lr_scale", cfg.backbone_lr_scale)
        cfg.weight_decay = t.get("weight_decay", cfg.weight_decay)
        cfg.kl_weight = t.get("kl_weight", l.get("kl_weight", cfg.kl_weight))
        cfg.l1_weight = l.get("l1_weight", cfg.l1_weight)
        cfg.gripper_loss_weight = l.get("gripper_loss_weight", cfg.gripper_loss_weight)
        cfg.jerk_loss_weight = l.get("jerk_loss_weight", cfg.jerk_loss_weight)
        cfg.fk_loss_weight = l.get("fk_loss_weight", cfg.fk_loss_weight)
        cfg.bimanual_coupling_weight = l.get(
            "bimanual_coupling_weight", cfg.bimanual_coupling_weight
        )
        cfg.epochs = t.get("epochs", cfg.epochs)
        cfg.eval_split = t.get("eval_split", cfg.eval_split)
        cfg.seed = t.get("seed", cfg.seed)
        cfg.device = t.get("device", cfg.device)
        cfg.mixed_precision = t.get("mixed_precision", cfg.mixed_precision)
        cfg.normalize_inputs = t.get("normalize_inputs", cfg.normalize_inputs)
        cfg.normalize_actions = t.get("normalize_actions", cfg.normalize_actions)
        cfg.norm_eps = t.get("norm_eps", cfg.norm_eps)
        cfg.grad_clip_norm = t.get("grad_clip_norm", cfg.grad_clip_norm)
        cfg.warmup_steps = t.get("warmup_steps", cfg.warmup_steps)
        cfg.lr_schedule = t.get("lr_schedule", cfg.lr_schedule)
        cfg.min_lr_ratio = t.get("min_lr_ratio", cfg.min_lr_ratio)
        cfg.kl_warmup_epochs = t.get("kl_warmup_epochs", cfg.kl_warmup_epochs)
        cfg.ema_decay = t.get("ema_decay", cfg.ema_decay)
        cfg.save_best_checkpoint = t.get(
            "save_best_checkpoint", cfg.save_best_checkpoint
        )
        cfg.use_ema_for_best = t.get("use_ema_for_best", cfg.use_ema_for_best)
        cfg.min_motion_threshold = t.get(
            "min_motion_threshold", cfg.min_motion_threshold
        )
        cfg.idle_frame_weight = t.get("idle_frame_weight", cfg.idle_frame_weight)
        cfg.aug_photometric = t.get("aug_photometric", cfg.aug_photometric)
        cfg.aug_brightness = t.get("aug_brightness", cfg.aug_brightness)
        cfg.aug_contrast = t.get("aug_contrast", cfg.aug_contrast)
        cfg.aug_saturation = t.get("aug_saturation", cfg.aug_saturation)
        cfg.aug_crop_ratio = t.get("aug_crop_ratio", cfg.aug_crop_ratio)
        cfg.aug_random_erasing_prob = t.get(
            "aug_random_erasing_prob", cfg.aug_random_erasing_prob
        )
        cfg.view_dropout_prob = t.get("view_dropout_prob", cfg.view_dropout_prob)
        cfg.state_noise_std = t.get("state_noise_std", cfg.state_noise_std)
        cfg.state_dropout_prob = t.get("state_dropout_prob", cfg.state_dropout_prob)
        return cfg.validate()

    # Flat dict format
    profile = data.get("profile", "openamrobot-fixed-mast-19dof")
    cfg = get_profile_config(profile)
    if "camera_keys" in data and "expected_camera_keys" not in data:
        cfg.expected_camera_keys = list(data["camera_keys"])
    for k, v in data.items():
        if hasattr(cfg, k):
            setattr(cfg, k, tuple(v) if k == "image_size" else v)
    return cfg.validate()


def save_config(config: ACTConfig, path: str | Path) -> None:
    """Save ACT configuration to a YAML file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    d = {
        "model": {
            "name": "act",
            "profile": config.profile,
            "schema_revision": config.schema_revision,
            "state_dim": config.state_dim,
            "action_dim": config.action_dim,
            "chunk_size": config.chunk_size,
            "fps": config.fps,
            "control_hz": config.control_hz,
            "chunk_duration_sec": config.chunk_duration_sec,
            "computed_chunk_duration_sec": round(config.computed_chunk_duration_sec, 6),
            "d_model": config.d_model,
            "n_heads": config.n_heads,
            "enc_layers": config.enc_layers,
            "dec_layers": config.dec_layers,
            "dim_feedforward": config.dim_feedforward,
            "latent_dim": config.latent_dim,
            "dropout": config.dropout,
            "vision_backbone": config.vision_backbone,
            "pretrained_backbone": config.pretrained_backbone,
            "freeze_backbone_bn": config.freeze_backbone_bn,
            "image_imagenet_norm": config.image_imagenet_norm,
            "spatial_tokens": config.spatial_tokens,
            "state_history_steps": config.state_history_steps,
            "action_mode": config.action_mode,
            "action_head": config.action_head,
            "image_size": list(config.image_size),
            "joint_lower_limits": config.joint_lower_limits,
            "joint_upper_limits": config.joint_upper_limits,
            "max_action_step_delta": config.max_action_step_delta,
            "query_stride": config.query_stride,
            "cache_backbone_features": config.cache_backbone_features,
            "execution_delay_steps": config.execution_delay_steps,
            "camera_keys": config.camera_keys,
            "expected_camera_keys": config.expected_camera_keys,
            "channel_names": config.channel_names,
            "gripper_channel_indices": config.gripper_channel_indices,
            "left_arm_joint_indices": config.left_arm_joint_indices,
            "right_arm_joint_indices": config.right_arm_joint_indices,
            "kinematic_chain_spec": config.kinematic_chain_spec,
            "angle_unit": config.angle_unit,
        },
        "training": {
            "batch_size": config.batch_size,
            "lr": config.lr,
            "backbone_lr_scale": config.backbone_lr_scale,
            "weight_decay": config.weight_decay,
            "kl_weight": config.kl_weight,
            "epochs": config.epochs,
            "eval_split": config.eval_split,
            "seed": config.seed,
            "device": config.device,
            "mixed_precision": config.mixed_precision,
            "normalize_inputs": config.normalize_inputs,
            "normalize_actions": config.normalize_actions,
            "norm_eps": config.norm_eps,
            "grad_clip_norm": config.grad_clip_norm,
            "warmup_steps": config.warmup_steps,
            "lr_schedule": config.lr_schedule,
            "min_lr_ratio": config.min_lr_ratio,
            "kl_warmup_epochs": config.kl_warmup_epochs,
            "ema_decay": config.ema_decay,
            "save_best_checkpoint": config.save_best_checkpoint,
            "use_ema_for_best": config.use_ema_for_best,
            "min_motion_threshold": config.min_motion_threshold,
            "idle_frame_weight": config.idle_frame_weight,
            "aug_photometric": config.aug_photometric,
            "aug_brightness": config.aug_brightness,
            "aug_contrast": config.aug_contrast,
            "aug_saturation": config.aug_saturation,
            "aug_crop_ratio": config.aug_crop_ratio,
            "aug_random_erasing_prob": config.aug_random_erasing_prob,
            "view_dropout_prob": config.view_dropout_prob,
            "state_noise_std": config.state_noise_std,
            "state_dropout_prob": config.state_dropout_prob,
        },
        "loss": {
            "type": "l1_plus_kl",
            "l1_weight": config.l1_weight,
            "kl_weight": config.kl_weight,
            "gripper_loss_weight": config.gripper_loss_weight,
            "jerk_loss_weight": config.jerk_loss_weight,
            "fk_loss_weight": config.fk_loss_weight,
            "bimanual_coupling_weight": config.bimanual_coupling_weight,
        },
    }
    path.write_text(yaml.dump(d, sort_keys=False), encoding="utf-8")
