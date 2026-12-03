# SPDX-License-Identifier: MIT
"""Asymmetry-safe pure PyTorch visual augmentations for dual-arm manipulation.

Horizontal flips are strictly prohibited on OpenAMRobot because left and right
arms occupy mirrored workspace sides with opposite gripper sign conventions
(+0.7854 rad Left vs. -0.7854 rad Right).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .config import ACTConfig


class AsymmetrySafeAugmenter:
    """Apply geometry-preserving photometric, crop, cutout, and view-dropout augmentations."""

    ALLOW_HORIZONTAL_FLIP = False

    def __init__(self, config: ACTConfig, seed: int | None = None) -> None:
        self.config = config
        self.generator = torch.Generator(device="cpu")
        if seed is not None:
            self.generator.manual_seed(int(seed))

    def _rand_uniform(self, low: float, high: float) -> float:
        u = float(torch.rand((), generator=self.generator).item())
        return low + (high - low) * u

    def _apply_photometric(self, img: torch.Tensor) -> torch.Tensor:
        out = img
        if self.config.aug_brightness > 0.0:
            delta = self._rand_uniform(
                -self.config.aug_brightness, self.config.aug_brightness
            )
            out = out + delta
        if self.config.aug_contrast > 0.0:
            factor = max(
                0.0,
                1.0
                + self._rand_uniform(
                    -self.config.aug_contrast, self.config.aug_contrast
                ),
            )
            mean = out.mean(dim=(-2, -1), keepdim=True)
            out = (out - mean) * factor + mean
        if self.config.aug_saturation > 0.0:
            factor = max(
                0.0,
                1.0
                + self._rand_uniform(
                    -self.config.aug_saturation, self.config.aug_saturation
                ),
            )
            luma = 0.2989 * out[0:1] + 0.5870 * out[1:2] + 0.1140 * out[2:3]
            out = luma + (out - luma) * factor
        return out.clamp(0.0, 1.0)

    def _apply_random_crop(self, img: torch.Tensor) -> torch.Tensor:
        ratio = float(self.config.aug_crop_ratio)
        if ratio <= 0.0:
            return img
        _, h, w = img.shape
        crop_h = max(1, round(h * (1.0 - self._rand_uniform(0.0, ratio))))
        crop_w = max(1, round(w * (1.0 - self._rand_uniform(0.0, ratio))))
        if crop_h >= h and crop_w >= w:
            return img
        top = int(
            torch.randint(
                0, max(1, h - crop_h + 1), (), generator=self.generator
            ).item()
        )
        left = int(
            torch.randint(
                0, max(1, w - crop_w + 1), (), generator=self.generator
            ).item()
        )
        cropped = img[:, top : top + crop_h, left : left + crop_w].unsqueeze(0)
        resized = F.interpolate(
            cropped, size=(h, w), mode="bilinear", align_corners=False
        )
        return resized.squeeze(0).clamp(0.0, 1.0)

    def _apply_random_erasing(self, img: torch.Tensor) -> torch.Tensor:
        prob = float(self.config.aug_random_erasing_prob)
        if prob <= 0.0 or self._rand_uniform(0.0, 1.0) >= prob:
            return img
        _, h, w = img.shape
        eh = max(1, min(h, round(h * self._rand_uniform(0.08, 0.25))))
        ew = max(1, min(w, round(w * self._rand_uniform(0.08, 0.25))))
        top = int(
            torch.randint(0, max(1, h - eh + 1), (), generator=self.generator).item()
        )
        left = int(
            torch.randint(0, max(1, w - ew + 1), (), generator=self.generator).item()
        )
        out = img.clone()
        fill = out.mean(dim=(-2, -1), keepdim=True)
        out[:, top : top + eh, left : left + ew] = fill
        return out

    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        """Augment (num_cameras, 3, H, W) tensor in [0, 1] before ImageNet norm."""
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("Expected (num_cameras, 3, H, W) image stack")
        num_cams = images.shape[0]
        augmented = []
        for cam_idx in range(num_cams):
            img = images[cam_idx]
            if self.config.aug_photometric:
                img = self._apply_photometric(img)
            if self.config.aug_crop_ratio > 0.0:
                img = self._apply_random_crop(img)
            if self.config.aug_random_erasing_prob > 0.0:
                img = self._apply_random_erasing(img)
            augmented.append(img)
        stacked = torch.stack(augmented, dim=0)

        # Multi-camera view dropout: drop at most 1 non-primary camera when >1 camera exists
        drop_prob = float(self.config.view_dropout_prob)
        if (
            num_cams > 1
            and drop_prob > 0.0
            and self._rand_uniform(0.0, 1.0) < drop_prob
        ):
            drop_idx = int(
                torch.randint(1, num_cams, (), generator=self.generator).item()
            )
            stacked = stacked.clone()
            stacked[drop_idx] = 0.0
        return stacked
