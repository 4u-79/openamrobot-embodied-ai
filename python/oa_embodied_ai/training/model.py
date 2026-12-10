# SPDX-License-Identifier: MIT
"""Vision-based Action Chunking with Transformers (ACT) model architecture.

Deliverable C11: ACT Imitation Learning Baseline.
Resolves C10->C11 handoff findings:
2. Vision-Based Architecture: Implement true multi-view visual ACT policy
   using the 4 canonical camera streams alongside the proprioceptive state.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
from torch import nn
from torchvision import models

from .config import ACTConfig
from .kinematics import compute_fk_and_bimanual_loss


class SinusoidalPositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding for sequence tokens."""

    def __init__(self, d_model: int, max_len: int = 500) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to input tensor of shape (B, T, d_model)."""
        return x + self.pe[:, : x.size(1)]


def _build_2d_sinusoidal_pos_embed(
    d_model: int, height: int, width: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Return (1, 1, d_model, height, width) 2D sinusoidal positional embeddings."""
    if d_model % 4 != 0:
        raise ValueError(
            "2D spatial positional encoding requires d_model divisible by 4"
        )
    half = d_model // 2
    y_pos = torch.arange(height, device=device, dtype=torch.float32).unsqueeze(1)
    x_pos = torch.arange(width, device=device, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(
        torch.arange(0, half, 2, device=device, dtype=torch.float32)
        * (-math.log(10000.0) / half)
    )
    pe_y = torch.zeros(height, half, device=device, dtype=torch.float32)
    pe_y[:, 0::2] = torch.sin(y_pos * div)
    pe_y[:, 1::2] = torch.cos(y_pos * div)
    pe_x = torch.zeros(width, half, device=device, dtype=torch.float32)
    pe_x[:, 0::2] = torch.sin(x_pos * div)
    pe_x[:, 1::2] = torch.cos(x_pos * div)
    grid_y = pe_y.unsqueeze(1).expand(height, width, half)
    grid_x = pe_x.unsqueeze(0).expand(height, width, half)
    grid = torch.cat([grid_y, grid_x], dim=-1).permute(2, 0, 1)  # (d_model, H, W)
    return grid.unsqueeze(0).unsqueeze(0).to(dtype=dtype)


class MultiCameraVisualBackbone(nn.Module):
    """Visual feature extraction backbone preserving 2D spatial patch tokens."""

    def __init__(
        self,
        d_model: int = 256,
        num_cameras: int = 4,
        spatial_tokens: bool = True,
        pretrained: bool = False,
        freeze_bn: bool = True,
        load_pretrained_weights: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_cameras = num_cameras
        self.spatial_tokens = spatial_tokens
        self.pretrained = bool(pretrained)
        self.freeze_bn = bool(freeze_bn)
        if self.pretrained and load_pretrained_weights:
            try:
                base_resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
            except Exception as exc:
                raise RuntimeError(
                    "Failed to load pretrained ResNet-18 weights; pre-cache "
                    "ResNet18_Weights.DEFAULT under TORCH_HOME before offline "
                    "training (or set pretrained_backbone=False). Evaluation and "
                    "inference never download weights at runtime."
                ) from exc
        else:
            base_resnet = models.resnet18(weights=None)
        self.stem = nn.Sequential(
            base_resnet.conv1,
            base_resnet.bn1,
            base_resnet.relu,
            base_resnet.maxpool,
            base_resnet.layer1,
            base_resnet.layer2,
            base_resnet.layer3,
            base_resnet.layer4,
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.spatial_proj = nn.Conv2d(512, d_model, kernel_size=1)
        if self.pretrained and self.freeze_bn:
            self.freeze_batchnorm()

    def freeze_batchnorm(self) -> None:
        """Keep backbone BatchNorm layers in eval mode with frozen affine params."""
        for module in self.stem.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
                module.track_running_stats = True
                for param in module.parameters():
                    param.requires_grad_(False)

    def forward(
        self, images: torch.Tensor, camera_identity: torch.Tensor
    ) -> torch.Tensor:
        """Extract camera tokens of shape (B, num_cameras * patches, d_model)."""
        B, num_cams, C, H, W = images.shape
        feat_map = self.stem(images.view(B * num_cams, C, H, W))  # (B*N, 512, Hf, Wf)
        if not self.spatial_tokens:
            feat_map = self.avgpool(feat_map)  # (B*N, 512, 1, 1)
        projected = self.spatial_proj(feat_map)  # (B*N, d_model, Hf, Wf)
        _, _, Hf, Wf = projected.shape
        tokens = projected.view(B, num_cams, self.d_model, Hf, Wf)
        if self.spatial_tokens:
            pos_2d = _build_2d_sinusoidal_pos_embed(
                self.d_model, Hf, Wf, tokens.device, tokens.dtype
            )
            tokens = tokens + pos_2d
        tokens = tokens + camera_identity.unsqueeze(-1).unsqueeze(-1)
        # (B, num_cams, Hf, Wf, d_model) -> (B, num_cams * Hf * Wf, d_model)
        return tokens.permute(0, 1, 3, 4, 2).reshape(
            B, num_cams * Hf * Wf, self.d_model
        )


class CVAEEncoder(nn.Module):
    """CVAE Encoder mapping (state, action_chunk) -> latent distribution (mu, log_var)."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        d_model: int = 256,
        latent_dim: int = 32,
        n_heads: int = 8,
        enc_layers: int = 4,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.latent_dim = latent_dim

        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))
        self.state_proj = nn.Linear(state_dim, d_model)
        self.action_proj = nn.Linear(action_dim, d_model)
        self.pos_enc = SinusoidalPositionalEncoding(d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=enc_layers, enable_nested_tensor=False
        )

        self.to_mu = nn.Linear(d_model, latent_dim)
        self.to_log_var = nn.Linear(d_model, latent_dim)

    def forward(
        self, state: torch.Tensor, actions: torch.Tensor, action_mask=None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode state and target actions into latent distribution parameters.

        Args:
            state: (B, state_dim)
            actions: (B, K, action_dim)

        Returns:
            (mu, log_var): both of shape (B, latent_dim)
        """
        B = state.shape[0]
        if action_mask is not None:
            actions = actions * action_mask.unsqueeze(-1).to(actions.dtype)
        cls_tokens = self.cls_token.expand(B, -1, -1)  # (B, 1, d_model)
        state_tokens = self.state_proj(state).unsqueeze(1)  # (B, 1, d_model)
        action_tokens = self.action_proj(actions)  # (B, K, d_model)

        seq = torch.cat(
            [cls_tokens, state_tokens, action_tokens], dim=1
        )  # (B, K+2, d_model)
        seq = self.pos_enc(seq)
        padding = None
        if action_mask is not None:
            padding = torch.cat(
                [
                    torch.zeros((B, 2), dtype=torch.bool, device=state.device),
                    ~action_mask.bool(),
                ],
                dim=1,
            )
        encoded = self.transformer_encoder(seq, src_key_padding_mask=padding)

        cls_out = encoded[:, 0]  # (B, d_model)
        mu = self.to_mu(cls_out)
        log_var = self.to_log_var(cls_out)
        return mu, log_var


class TransformerDecoder(nn.Module):
    """Transformer Decoder outputting multi-step action chunks (K x action_dim)."""

    def __init__(
        self,
        action_dim: int,
        chunk_size: int = 100,
        d_model: int = 256,
        n_heads: int = 8,
        dec_layers: int = 4,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.chunk_size = chunk_size
        self.action_dim = action_dim
        self.d_model = d_model

        # Fixed learned action queries for K steps
        self.query_embed = nn.Parameter(torch.randn(1, chunk_size, d_model))

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer, num_layers=dec_layers
        )
        self.action_head = nn.Linear(d_model, action_dim)

    def forward(self, memory: torch.Tensor) -> torch.Tensor:
        """Decode action sequence conditioned on memory tokens.

        Args:
            memory: Condition tokens (B, seq_len, d_model).

        Returns:
            actions: Predicted action sequence (B, chunk_size, action_dim).
        """
        B = memory.shape[0]
        queries = self.query_embed.expand(B, -1, -1)  # (B, K, d_model)
        decoded = self.transformer_decoder(tgt=queries, memory=memory)
        pred_actions = self.action_head(decoded)  # (B, K, action_dim)
        return pred_actions


class ActionHead(nn.Module):
    """Abstract base interface for modular ACT action decoders."""

    def forward_train(
        self,
        obs_memory: torch.Tensor,
        state_cond: torch.Tensor,
        actions_norm: torch.Tensor,
        action_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        raise NotImplementedError

    def decode_prior(self, obs_memory: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class CVAETransformerActionHead(ActionHead):
    """Default CVAE encoder + Transformer decoder action head."""

    def __init__(self, config: ACTConfig, state_input_dim: int) -> None:
        super().__init__()
        self.latent_dim = config.latent_dim
        self.latent_proj = nn.Linear(config.latent_dim, config.d_model)
        self.cvae_encoder = CVAEEncoder(
            state_dim=state_input_dim,
            action_dim=config.action_dim,
            d_model=config.d_model,
            latent_dim=config.latent_dim,
            n_heads=config.n_heads,
            enc_layers=config.enc_layers,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
        )
        self.decoder = TransformerDecoder(
            action_dim=config.action_dim,
            chunk_size=config.chunk_size,
            d_model=config.d_model,
            n_heads=config.n_heads,
            dec_layers=config.dec_layers,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
        )

    def reparameterize(self, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        """Sample latent z using reparameterization trick."""
        log_var = torch.clamp(log_var, -20.0, 20.0)
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward_train(
        self,
        obs_memory: torch.Tensor,
        state_cond: torch.Tensor,
        actions_norm: torch.Tensor,
        action_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        if action_mask is not None:
            actions_norm = actions_norm * action_mask.unsqueeze(-1).to(
                actions_norm.dtype
            )
        mu, log_var = self.cvae_encoder(state_cond, actions_norm, action_mask)
        z = self.reparameterize(mu, log_var)
        z_token = self.latent_proj(z).unsqueeze(1)
        memory = torch.cat([z_token, obs_memory], dim=1)
        return self.decoder(memory), mu, log_var

    def decode_prior(self, obs_memory: torch.Tensor) -> torch.Tensor:
        batch_size = obs_memory.shape[0]
        z = torch.zeros(
            (batch_size, self.latent_dim),
            device=obs_memory.device,
            dtype=obs_memory.dtype,
        )
        z_token = self.latent_proj(z).unsqueeze(1)
        memory = torch.cat([z_token, obs_memory], dim=1)
        return self.decoder(memory)


def build_action_head(config: ACTConfig, state_input_dim: int) -> ActionHead:
    """Factory creating the configured modular action decoder head."""
    if config.action_head == "cvae_transformer":
        return CVAETransformerActionHead(config, state_input_dim)
    if config.action_head == "flow_matching":
        raise NotImplementedError(
            "flow_matching action head is reserved for post-RC.2; use action_head='cvae_transformer'"
        )
    raise ValueError(f"Unknown action_head: {config.action_head}")


def align_camera_state_dict(
    state_dict: dict[str, Any],
    source_camera_keys: Sequence[str] | None,
    target_camera_keys: Sequence[str],
) -> dict[str, Any]:
    """Permute camera_identity when checkpoint camera_keys are in a different valid order."""
    if not source_camera_keys:
        return state_dict
    src = list(source_camera_keys)
    dst = list(target_camera_keys)
    if src == dst or len(src) != len(dst) or set(src) != set(dst):
        return state_dict
    if "camera_identity" not in state_dict:
        return state_dict
    perm = [src.index(k) for k in dst]
    remapped = dict(state_dict)
    remapped["camera_identity"] = state_dict["camera_identity"][:, perm, :].clone()
    return remapped


class ACTPolicy(nn.Module):
    """Custom visual ACT-like policy; upstream LeRobot compatibility unverified."""

    def __init__(
        self, config: ACTConfig, *, load_pretrained_weights: bool = True
    ) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.chunk_size = config.chunk_size
        self.state_dim = config.state_dim
        self.state_history_steps = config.state_history_steps
        self.state_input_dim = config.state_dim * config.state_history_steps
        self.action_dim = config.action_dim
        self.latent_dim = config.latent_dim
        self.d_model = config.d_model
        self.camera_keys: tuple[str, ...] = tuple(config.camera_keys)
        self.num_cameras = len(config.camera_keys)
        self.angle_unit: str | None = config.angle_unit

        # Multi-camera visual backbone
        self.visual_backbone = MultiCameraVisualBackbone(
            d_model=config.d_model,
            num_cameras=self.num_cameras,
            spatial_tokens=config.spatial_tokens,
            pretrained=config.pretrained_backbone,
            freeze_bn=config.freeze_backbone_bn,
            load_pretrained_weights=load_pretrained_weights,
        )

        self.camera_identity = nn.Parameter(
            torch.randn(1, self.num_cameras, config.d_model)
        )

        # Proprioceptive state projection & modular action head
        self.state_proj = nn.Linear(self.state_input_dim, config.d_model)
        self.action_head = build_action_head(config, self.state_input_dim)

        # Registered per-channel normalization buffers (identity until stats are set)
        self.register_buffer(
            "state_mean", torch.zeros(config.state_dim, dtype=torch.float32)
        )
        self.register_buffer(
            "state_std", torch.ones(config.state_dim, dtype=torch.float32)
        )
        self.register_buffer(
            "action_mean", torch.zeros(config.action_dim, dtype=torch.float32)
        )
        self.register_buffer(
            "action_std", torch.ones(config.action_dim, dtype=torch.float32)
        )
        self.register_buffer("has_norm_stats", torch.tensor(False, dtype=torch.bool))

    @property
    def cvae_encoder(self) -> CVAEEncoder:
        return self.action_head.cvae_encoder

    @property
    def decoder(self) -> TransformerDecoder:
        return self.action_head.decoder

    @property
    def latent_proj(self) -> nn.Linear:
        return self.action_head.latent_proj

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        """Load state dict, transparently remapping pre-v0.4 flat action-head keys."""
        remapped = dict(state_dict)
        for prefix in ("cvae_encoder.", "decoder.", "latent_proj."):
            for key in list(remapped.keys()):
                if key.startswith(prefix):
                    remapped[f"action_head.{key}"] = remapped.pop(key)
        return super().load_state_dict(remapped, strict=strict, assign=assign)

    def set_normalization_stats(
        self,
        state_mean: torch.Tensor | Any,
        state_std: torch.Tensor | Any,
        action_mean: torch.Tensor | Any,
        action_std: torch.Tensor | Any,
    ) -> None:
        """Store per-channel normalization statistics inside registered buffers."""
        s_mean = torch.as_tensor(
            state_mean, dtype=torch.float32, device=self.state_mean.device
        )
        s_std = torch.as_tensor(
            state_std, dtype=torch.float32, device=self.state_std.device
        )
        a_mean = torch.as_tensor(
            action_mean, dtype=torch.float32, device=self.action_mean.device
        )
        a_std = torch.as_tensor(
            action_std, dtype=torch.float32, device=self.action_std.device
        )

        if s_mean.shape != (self.state_dim,) or s_std.shape != (self.state_dim,):
            raise ValueError("State normalization stats shape mismatch")
        if a_mean.shape != (self.action_dim,) or a_std.shape != (self.action_dim,):
            raise ValueError("Action normalization stats shape mismatch")
        if not (
            torch.isfinite(s_mean).all()
            and torch.isfinite(s_std).all()
            and torch.isfinite(a_mean).all()
            and torch.isfinite(a_std).all()
        ):
            raise ValueError("Normalization stats must be finite")
        if (s_std <= 0).any() or (a_std <= 0).any():
            raise ValueError("Normalization standard deviations must be positive")

        if self.config.normalize_inputs:
            self.state_mean.copy_(s_mean)
            self.state_std.copy_(s_std)
        else:
            self.state_mean.zero_()
            self.state_std.fill_(1.0)

        if self.config.normalize_actions:
            self.action_mean.copy_(a_mean)
            self.action_std.copy_(a_std)
        else:
            self.action_mean.zero_()
            self.action_std.fill_(1.0)

        self.has_norm_stats.fill_(True)

    def normalize_state(self, state: torch.Tensor) -> torch.Tensor:
        """Z-score normalize proprioceptive state (supports history concatenation)."""
        if not self.config.normalize_inputs:
            return state
        if state.shape[-1] == self.state_dim:
            return (state - self.state_mean.to(state.dtype)) / self.state_std.to(
                state.dtype
            )
        steps = state.shape[-1] // self.state_dim
        reshaped = state.view(*state.shape[:-1], steps, self.state_dim)
        normed = (reshaped - self.state_mean.to(state.dtype)) / self.state_std.to(
            state.dtype
        )
        return normed.reshape(*state.shape[:-1], steps * self.state_dim)

    def normalize_actions(self, actions: torch.Tensor) -> torch.Tensor:
        """Z-score normalize action chunks."""
        if not self.config.normalize_actions:
            return actions
        return (actions - self.action_mean.to(actions.dtype)) / self.action_std.to(
            actions.dtype
        )

    def unnormalize_actions(self, actions: torch.Tensor) -> torch.Tensor:
        """Invert Z-score normalization back to model target space."""
        if not self.config.normalize_actions:
            return actions
        return actions * self.action_std.to(actions.dtype) + self.action_mean.to(
            actions.dtype
        )

    def train(self, mode: bool = True) -> ACTPolicy:
        """Preserve frozen backbone BatchNorm stats in eval mode during training."""
        super().train(mode)
        if mode and self.config.pretrained_backbone and self.config.freeze_backbone_bn:
            self.visual_backbone.freeze_batchnorm()
        return self

    def extract_current_state(self, state: torch.Tensor) -> torch.Tensor:
        """Return the most recent timestep slice (B, state_dim) from state input."""
        return state[:, -self.state_dim :]

    def to_physical_actions(
        self, pred_norm: torch.Tensor, state: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Convert normalized network outputs back to physical action units."""
        unnorm = self.unnormalize_actions(pred_norm)
        if self.config.action_mode == "delta":
            if state is None:
                raise ValueError(
                    "Current state is required to reconstruct absolute actions in delta mode"
                )
            return unnorm + self.extract_current_state(state).unsqueeze(1)
        return unnorm

    def encode_target_actions(
        self, raw_actions: torch.Tensor, state: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Convert physical target action chunks into normalized training target space."""
        if self.config.action_mode == "delta":
            if state is None:
                raise ValueError(
                    "Current state is required to compute delta targets in delta mode"
                )
            targets = raw_actions - self.extract_current_state(state).unsqueeze(1)
        else:
            targets = raw_actions
        return self.normalize_actions(targets)

    def encode_visual(self, images: torch.Tensor) -> torch.Tensor:
        """Validate and encode multi-camera images into visual patch tokens."""
        if (
            images is None
            or images.ndim != 5
            or images.shape[1:3] != (self.num_cameras, 3)
        ):
            raise ValueError(
                "Visual ACT requires all four image tensors; no state-only fallback"
            )
        return self.visual_backbone(images, self.camera_identity)

    def encode_observations(
        self,
        state: torch.Tensor,
        images: torch.Tensor | None = None,
        *,
        cached_camera_tokens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode proprioception and multi-camera images into shared observation memory."""
        batch_size = state.shape[0]
        if state.ndim != 2 or state.shape[1] != self.state_input_dim:
            raise ValueError("State dimension differs from selected profile")
        if cached_camera_tokens is None:
            if (
                images is None
                or images.ndim != 5
                or images.shape[:3] != (batch_size, self.num_cameras, 3)
            ):
                raise ValueError(
                    "Visual ACT requires all four image tensors; no state-only fallback"
                )
            camera_tokens = self.visual_backbone(images, self.camera_identity)
        else:
            if cached_camera_tokens.shape[0] != batch_size:
                raise ValueError("Cached camera token batch size mismatch")
            camera_tokens = cached_camera_tokens

        state_norm = self.normalize_state(state)
        if self.training and self.config.state_noise_std > 0.0:
            state_cond = state_norm + torch.randn_like(state_norm) * float(
                self.config.state_noise_std
            )
        else:
            state_cond = state_norm

        state_token = self.state_proj(state_cond).unsqueeze(1)
        if self.training and self.config.state_dropout_prob > 0.0:
            keep = (
                torch.rand((batch_size, 1, 1), device=state.device)
                >= float(self.config.state_dropout_prob)
            ).to(state_token.dtype)
            state_token = state_token * keep

        obs_memory = torch.cat([state_token, camera_tokens], dim=1)
        return state_cond, obs_memory

    def predict(self, state: torch.Tensor, images: torch.Tensor) -> torch.Tensor:
        """Run prior-only deterministic inference and return physical action chunks."""
        pred_norm, _, _ = self.forward(state=state, images=images)
        return self.to_physical_actions(pred_norm, state)

    def predict_physical(
        self,
        state: torch.Tensor,
        images: torch.Tensor | None = None,
        *,
        cached_camera_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Prior-only deterministic inference returning physical actions without calling forward()."""
        _, obs_memory = self.encode_observations(
            state, images, cached_camera_tokens=cached_camera_tokens
        )
        pred_norm = self.action_head.decode_prior(obs_memory)
        return self.to_physical_actions(pred_norm, state)

    def reparameterize(self, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        """Sample latent z using reparameterization trick."""
        log_var = torch.clamp(log_var, -20.0, 20.0)
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(
        self,
        state: torch.Tensor,
        images: torch.Tensor | None = None,
        actions: torch.Tensor | None = None,
        action_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Forward pass of ACT policy.

        Args:
            state: Proprioceptive joint/base states (B, state_dim * state_history_steps).
            images: Multi-camera images (B, num_cameras, 3, H, W).
            actions: Target action chunks (B, K, action_dim) for training mode.

        Returns:
            pred_actions: (B, chunk_size, action_dim) in normalized action space.
            mu: (B, latent_dim) or None
            log_var: (B, latent_dim) or None
        """
        B = state.shape[0]
        if state.ndim != 2 or state.shape[1] != self.state_input_dim:
            raise ValueError("State dimension differs from selected profile")
        if (
            images is None
            or images.ndim != 5
            or images.shape[:3] != (B, self.num_cameras, 3)
        ):
            raise ValueError(
                "Visual ACT requires all four image tensors; no state-only fallback"
            )
        if actions is not None and actions.shape != (
            B,
            self.chunk_size,
            self.action_dim,
        ):
            raise ValueError("Action chunk shape differs from configuration")

        state_cond, obs_memory = self.encode_observations(state, images)
        if actions is not None:
            actions_norm = self.encode_target_actions(actions, state)
            return self.action_head.forward_train(
                obs_memory, state_cond, actions_norm, action_mask
            )
        pred_actions = self.action_head.decode_prior(obs_memory)
        return pred_actions, None, None

    def set_angle_unit(self, unit: str) -> None:
        """Bind resolved physical angle unit ('degree' or 'radian') to the policy."""
        if unit not in ("degree", "radian"):
            raise ValueError(
                f"Unsupported angle_unit {unit!r}; expected 'degree' or 'radian'"
            )
        if self.config.angle_unit is not None and self.config.angle_unit != unit:
            raise ValueError(
                f"Dataset angle unit ({unit!r}) conflicts with configured angle_unit ({self.config.angle_unit!r})"
            )
        spec_unit = (self.config.kinematic_chain_spec or {}).get("angle_unit")
        if spec_unit is not None and spec_unit != unit:
            raise ValueError(
                f"Dataset angle unit ({unit!r}) conflicts with kinematic_chain_spec angle_unit ({spec_unit!r})"
            )
        self.angle_unit = unit

    def compute_loss(
        self,
        pred_actions: torch.Tensor,
        target_actions: torch.Tensor,
        mu: torch.Tensor | None,
        log_var: torch.Tensor | None,
        action_mask: torch.Tensor | None = None,
        l1_weight: float = 1.0,
        kl_weight: float = 10.0,
        sample_weights: torch.Tensor | None = None,
        state: torch.Tensor | None = None,
        raw_target_actions: torch.Tensor | None = None,
        angle_unit: str | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute combined L1 (gripper-weighted), KL, jerk, FK, and bimanual losses."""
        l1_diff = torch.abs(pred_actions - target_actions)

        channel_weights = torch.ones(
            self.action_dim, dtype=pred_actions.dtype, device=pred_actions.device
        )
        if (
            self.config.gripper_channel_indices
            and self.config.gripper_loss_weight != 1.0
        ):
            channel_weights[self.config.gripper_channel_indices] = float(
                self.config.gripper_loss_weight
            )
        weight_tensor = channel_weights.view(1, 1, self.action_dim)

        if action_mask is not None:
            mask = action_mask.unsqueeze(-1).to(pred_actions.dtype)
            if sample_weights is not None:
                mask = mask * sample_weights.view(-1, 1, 1).to(pred_actions.dtype)
            full_weights = mask * weight_tensor
        elif sample_weights is not None:
            full_weights = (
                sample_weights.view(-1, 1, 1).to(pred_actions.dtype) * weight_tensor
            ).expand_as(l1_diff)
        else:
            full_weights = weight_tensor.expand_as(l1_diff)

        denom = full_weights.sum()
        if float(denom.detach()) > 0.0:
            l1_loss = (l1_diff * full_weights).sum() / denom
        else:
            l1_loss = pred_actions.sum() * 0.0

        # KL divergence loss
        if mu is not None and log_var is not None:
            log_var = torch.clamp(log_var, -20.0, 20.0)
            kl_div = -0.5 * torch.sum(1.0 + log_var - mu.pow(2) - log_var.exp(), dim=-1)
            kl_loss = kl_div.mean()
        else:
            kl_loss = torch.tensor(0.0, device=pred_actions.device)

        # Second-order jerk smoothness penalty across valid 3-step windows
        jerk_loss = pred_actions.sum() * 0.0
        if self.config.jerk_loss_weight > 0.0 and pred_actions.shape[1] >= 3:
            d2 = (
                pred_actions[:, 2:, :]
                - 2.0 * pred_actions[:, 1:-1, :]
                + pred_actions[:, :-2, :]
            )
            if action_mask is not None:
                valid_3 = (
                    (
                        action_mask[:, 2:].bool()
                        & action_mask[:, 1:-1].bool()
                        & action_mask[:, :-2].bool()
                    )
                    .unsqueeze(-1)
                    .to(pred_actions.dtype)
                )
                if sample_weights is not None:
                    valid_3 = valid_3 * sample_weights.view(-1, 1, 1).to(
                        pred_actions.dtype
                    )
                j_denom = valid_3.sum() * self.action_dim
                if float(j_denom.detach()) > 0.0:
                    jerk_loss = (torch.abs(d2) * valid_3).sum() / j_denom
            else:
                jerk_loss = torch.abs(d2).mean()

        # Differentiable FK task-space and bimanual coupling loss
        fk_loss = pred_actions.sum() * 0.0
        bimanual_loss = pred_actions.sum() * 0.0
        if (
            self.config.fk_loss_weight > 0.0
            or self.config.bimanual_coupling_weight > 0.0
        ) and (
            self.config.left_arm_joint_indices or self.config.right_arm_joint_indices
        ):
            pred_phys = self.to_physical_actions(pred_actions, state)
            target_phys = (
                raw_target_actions
                if raw_target_actions is not None
                else self.to_physical_actions(target_actions, state)
            )
            resolved_unit = (
                angle_unit
                or (self.config.kinematic_chain_spec or {}).get("angle_unit")
                or self.angle_unit
            )
            if resolved_unit not in ("degree", "radian"):
                raise ValueError(
                    "FK/bimanual loss requires an explicit angle_unit ('degree' or 'radian') "
                    "from dataset metadata or configuration"
                )
            fk_loss, bimanual_loss = compute_fk_and_bimanual_loss(
                pred_phys,
                target_phys,
                action_mask,
                self.config.left_arm_joint_indices,
                self.config.right_arm_joint_indices,
                self.config.kinematic_chain_spec,
                angle_unit=resolved_unit,
            )

        total_loss = (
            l1_loss * l1_weight
            + kl_loss * kl_weight
            + jerk_loss * float(self.config.jerk_loss_weight)
            + fk_loss * float(self.config.fk_loss_weight)
            + bimanual_loss * float(self.config.bimanual_coupling_weight)
        )
        return {
            "loss": total_loss,
            "l1_loss": l1_loss,
            "kl_loss": kl_loss,
            "jerk_loss": jerk_loss,
            "fk_loss": fk_loss,
            "bimanual_loss": bimanual_loss,
        }


def build_optimizer_param_groups(
    policy: ACTPolicy, config: ACTConfig
) -> list[dict[str, Any]]:
    """Build differential LR parameter groups for visual backbone vs transformer policy."""
    backbone_params = [
        p for p in policy.visual_backbone.stem.parameters() if p.requires_grad
    ]
    backbone_ids = {id(p) for p in backbone_params}
    other_params = [
        p for p in policy.parameters() if p.requires_grad and id(p) not in backbone_ids
    ]
    groups: list[dict[str, Any]] = []
    if backbone_params:
        backbone_lr = (
            float(config.lr) * float(config.backbone_lr_scale)
            if config.pretrained_backbone
            else float(config.lr)
        )
        groups.append(
            {"name": "backbone", "params": backbone_params, "lr": backbone_lr}
        )
    if other_params:
        groups.append(
            {"name": "policy", "params": other_params, "lr": float(config.lr)}
        )
    return groups
