# SPDX-License-Identifier: MIT
"""Differentiable nominal PyTorch Forward Kinematics for C11 auxiliary losses.

IMPORTANT: These are nominal configurable kinematic chain parameters for
software task-space / bimanual regularization only. They DO NOT copy URDF/MJCF/USD
files from openamr-upperbody-sw and DO NOT establish physical calibration or
safety acceptance (NOT_VERIFIED_PHYSICAL).
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple

import torch

# Nominal 7-DOF serial revolute chain per OpenArm 2.0 side (metres, unit axes).
# Callers may override via ACTConfig.kinematic_chain_spec.
DEFAULT_OPENARM_7DOF_CHAIN: Dict[str, Any] = {
    "left": {
        "base_offset": [0.0, 0.20, 0.0],
        "joints": [
            {"axis": [0.0, 0.0, 1.0], "offset": [0.0, 0.0, 0.05]},
            {"axis": [1.0, 0.0, 0.0], "offset": [0.0, 0.04, 0.0]},
            {"axis": [0.0, 0.0, 1.0], "offset": [0.0, 0.0, -0.22]},
            {"axis": [0.0, 1.0, 0.0], "offset": [0.0, 0.0, -0.04]},
            {"axis": [0.0, 0.0, 1.0], "offset": [0.0, 0.0, -0.22]},
            {"axis": [0.0, 1.0, 0.0], "offset": [0.0, 0.0, 0.0]},
            {"axis": [1.0, 0.0, 0.0], "offset": [0.0, 0.0, -0.06]},
        ],
        "tcp_offset": [0.0, 0.0, -0.10],
    },
    "right": {
        "base_offset": [0.0, -0.20, 0.0],
        "joints": [
            {"axis": [0.0, 0.0, 1.0], "offset": [0.0, 0.0, 0.05]},
            {"axis": [1.0, 0.0, 0.0], "offset": [0.0, -0.04, 0.0]},
            {"axis": [0.0, 0.0, 1.0], "offset": [0.0, 0.0, -0.22]},
            {"axis": [0.0, 1.0, 0.0], "offset": [0.0, 0.0, -0.04]},
            {"axis": [0.0, 0.0, 1.0], "offset": [0.0, 0.0, -0.22]},
            {"axis": [0.0, 1.0, 0.0], "offset": [0.0, 0.0, 0.0]},
            {"axis": [1.0, 0.0, 0.0], "offset": [0.0, 0.0, -0.06]},
        ],
        "tcp_offset": [0.0, 0.0, -0.10],
    },
}


def rodrigues_rotation_matrix(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Compute batched 3x3 rotation matrices from unit axis (3,) and angles (...)."""
    unit_axis = axis / torch.linalg.norm(axis).clamp_min(1e-8)
    kx, ky, kz = unit_axis[0], unit_axis[1], unit_axis[2]
    zero = torch.zeros_like(kx)
    K = torch.stack(
        [
            torch.stack([zero, -kz, ky]),
            torch.stack([kz, zero, -kx]),
            torch.stack([-ky, kx, zero]),
        ]
    )  # (3, 3)
    K2 = K @ K
    eye = torch.eye(3, dtype=angle.dtype, device=angle.device)
    sin_a = torch.sin(angle)[..., None, None]
    one_minus_cos = (1.0 - torch.cos(angle))[..., None, None]
    return eye + sin_a * K + one_minus_cos * K2


def compute_arm_tcp_positions(
    joint_angles: torch.Tensor,
    chain_spec: Optional[Dict[str, Any]] = None,
    *,
    side: str = "left",
    angle_unit: str = "radian",
) -> torch.Tensor:
    """Compute differentiable 3D TCP positions (..., 3) for a serial revolute arm."""
    if angle_unit not in ("radian", "degree"):
        raise ValueError("angle_unit must be 'radian' or 'degree'")
    spec_root = chain_spec or DEFAULT_OPENARM_7DOF_CHAIN
    side_spec = spec_root[side] if side in spec_root else spec_root
    joints = side_spec["joints"]
    if joint_angles.shape[-1] != len(joints):
        raise ValueError(
            f"Expected {len(joints)} joint angles for '{side}' chain, got {joint_angles.shape[-1]}"
        )
    angles = (
        joint_angles * (math.pi / 180.0) if angle_unit == "degree" else joint_angles
    )
    batch_shape = angles.shape[:-1]
    dtype = angles.dtype
    device = angles.device

    base = torch.tensor(
        side_spec.get("base_offset", [0.0, 0.0, 0.0]), dtype=dtype, device=device
    )
    pos = base.view(*([1] * len(batch_shape)), 3).expand(*batch_shape, 3).clone()
    rot = (
        torch.eye(3, dtype=dtype, device=device)
        .view(*([1] * len(batch_shape)), 3, 3)
        .expand(*batch_shape, 3, 3)
        .clone()
    )

    for j_idx, joint in enumerate(joints):
        offset = torch.tensor(joint["offset"], dtype=dtype, device=device)
        axis = torch.tensor(joint["axis"], dtype=dtype, device=device)
        pos = pos + torch.einsum("...ij,j->...i", rot, offset)
        rot_j = rodrigues_rotation_matrix(axis, angles[..., j_idx])
        rot = torch.matmul(rot, rot_j)

    tcp_offset = torch.tensor(
        side_spec.get("tcp_offset", [0.0, 0.0, 0.0]), dtype=dtype, device=device
    )
    pos = pos + torch.einsum("...ij,j->...i", rot, tcp_offset)
    return pos


def compute_fk_and_bimanual_loss(
    pred_physical: torch.Tensor,
    target_physical: torch.Tensor,
    action_mask: Optional[torch.Tensor],
    left_indices: Sequence[int],
    right_indices: Sequence[int],
    chain_spec: Optional[Dict[str, Any]] = None,
    *,
    angle_unit: str = "radian",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute masked task-space TCP L1 loss and inter-arm bimanual coupling loss."""
    zero = pred_physical.sum() * 0.0
    has_left = len(left_indices) > 0
    has_right = len(right_indices) > 0
    if not has_left and not has_right:
        return zero, zero

    if action_mask is not None:
        mask = action_mask.unsqueeze(-1).to(pred_physical.dtype)
        denom_base = mask.sum() * 3.0
        if float(denom_base.detach()) <= 0.0:
            return zero, zero
    else:
        mask = None
        denom_base = None

    def _masked_l1(err: torch.Tensor) -> torch.Tensor:
        if mask is None:
            return err.mean()
        return (err * mask).sum() / denom_base

    pred_left = (
        compute_arm_tcp_positions(
            pred_physical[..., list(left_indices)],
            chain_spec,
            side="left",
            angle_unit=angle_unit,
        )
        if has_left
        else None
    )
    target_left = (
        compute_arm_tcp_positions(
            target_physical[..., list(left_indices)],
            chain_spec,
            side="left",
            angle_unit=angle_unit,
        )
        if has_left
        else None
    )
    pred_right = (
        compute_arm_tcp_positions(
            pred_physical[..., list(right_indices)],
            chain_spec,
            side="right",
            angle_unit=angle_unit,
        )
        if has_right
        else None
    )
    target_right = (
        compute_arm_tcp_positions(
            target_physical[..., list(right_indices)],
            chain_spec,
            side="right",
            angle_unit=angle_unit,
        )
        if has_right
        else None
    )

    fk_terms = []
    if pred_left is not None and target_left is not None:
        fk_terms.append(_masked_l1(torch.abs(pred_left - target_left)))
    if pred_right is not None and target_right is not None:
        fk_terms.append(_masked_l1(torch.abs(pred_right - target_right)))
    fk_loss = sum(fk_terms) / float(len(fk_terms)) if fk_terms else zero

    if (
        pred_left is not None
        and target_left is not None
        and pred_right is not None
        and target_right is not None
    ):
        pred_rel = pred_left - pred_right
        target_rel = target_left - target_right
        bimanual_loss = _masked_l1(torch.abs(pred_rel - target_rel))
    else:
        bimanual_loss = zero

    return fk_loss, bimanual_loss
