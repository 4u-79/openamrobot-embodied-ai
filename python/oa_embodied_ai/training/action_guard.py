# SPDX-License-Identifier: MIT
"""Deterministic software bounded action filter for C11 policy runtime prep.

GOVERNANCE & SAFETY NOTICE:
  - SOFTWARE_GUARD_ONLY = True
  - SAFETY_CERTIFIED = False
  - ACCEPTANCE_STATUS = "NOT_VERIFIED_PHYSICAL"

This module is a pure software functional envelope ONLY. It is NOT a safety
function, does NOT replace hardware E-stop, SAFE-bus relays, or STM32 watchdogs,
and does NOT authorize physical robot actuation. Policy arm output remains
disabled by default (`policy_output_enabled=False`) pending RC2-P06/RC2-P07.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

SOFTWARE_GUARD_ONLY = True
SAFETY_CERTIFIED = False
ACCEPTANCE_STATUS = "NOT_VERIFIED_PHYSICAL"


@dataclass
class ActionGuardConfig:
    """Configuration for the deterministic software bounded action filter."""

    policy_output_enabled: bool = False
    allowed_arm_statuses: Tuple[str, ...] = ("READY", "ACTIVE_SIM")
    joint_lower_limits: Optional[Sequence[float]] = None
    joint_upper_limits: Optional[Sequence[float]] = None
    max_step_delta: Optional[float] = None
    max_observation_age_sec: float = 0.2


@dataclass
class FilteredActionResult:
    """Result of applying the software bounded action filter."""

    action: np.ndarray
    command_emitted: bool
    held_last_safe: bool
    clamped_limits: bool
    rate_limited: bool
    reason_codes: List[str]
    acceptance_status: str = ACCEPTANCE_STATUS
    software_guard_only: bool = SOFTWARE_GUARD_ONLY


class BoundedActionFilter:
    """Fail-closed software action envelope for C11 inference outputs."""

    def __init__(self, action_dim: int, config: Optional[ActionGuardConfig] = None) -> None:
        if action_dim < 1:
            raise ValueError("action_dim must be positive")
        self.action_dim = int(action_dim)
        self.config = config or ActionGuardConfig()
        self.last_safe_action: Optional[np.ndarray] = None

        self._lower = (
            np.asarray(self.config.joint_lower_limits, dtype=np.float64)
            if self.config.joint_lower_limits is not None
            else None
        )
        self._upper = (
            np.asarray(self.config.joint_upper_limits, dtype=np.float64)
            if self.config.joint_upper_limits is not None
            else None
        )
        if self._lower is not None and self._lower.shape != (self.action_dim,):
            raise ValueError("joint_lower_limits shape mismatch")
        if self._upper is not None and self._upper.shape != (self.action_dim,):
            raise ValueError("joint_upper_limits shape mismatch")

    def reset(self) -> None:
        """Clear stored last safe action."""
        self.last_safe_action = None

    def _safe_hold_target(self, current_state: Optional[np.ndarray]) -> np.ndarray:
        if self.last_safe_action is not None:
            return self.last_safe_action.copy()
        if current_state is not None:
            cur = np.asarray(current_state, dtype=np.float32)
            if cur.shape == (self.action_dim,) and np.isfinite(cur).all():
                return cur.copy()
        return np.zeros(self.action_dim, dtype=np.float32)

    def apply(
        self,
        action: np.ndarray,
        *,
        current_state: Optional[np.ndarray] = None,
        observation_age_sec: float = 0.0,
        arm_status: str = "UNKNOWN",
        permit_motion: bool = True,
    ) -> FilteredActionResult:
        """Validate, bound, and rate-limit a single predicted action step."""
        reasons: List[str] = []

        if not self.config.policy_output_enabled:
            reasons.append("POLICY_OUTPUT_DISABLED")
        if not permit_motion:
            reasons.append("POLICY_MOTION_PERMIT_DENIED")
        if arm_status not in self.config.allowed_arm_statuses:
            reasons.append(f"ARM_STATUS_NOT_ALLOWED:{arm_status}")
        if (
            isinstance(observation_age_sec, bool)
            or not isinstance(observation_age_sec, (int, float))
            or not math.isfinite(observation_age_sec)
            or observation_age_sec < 0.0
            or observation_age_sec > float(self.config.max_observation_age_sec)
        ):
            reasons.append("OBSERVATION_STALE_OR_INVALID")

        raw = np.asarray(action, dtype=np.float64)
        if raw.shape != (self.action_dim,) or not np.isfinite(raw).all():
            reasons.append("NONFINITE_OR_INVALID_ACTION")

        if reasons:
            return FilteredActionResult(
                action=self._safe_hold_target(current_state),
                command_emitted=False,
                held_last_safe=True,
                clamped_limits=False,
                rate_limited=False,
                reason_codes=reasons,
            )

        out = raw.copy()
        clamped = False
        if self._lower is not None:
            below = out < self._lower
            if np.any(below):
                clamped = True
                out = np.maximum(out, self._lower)
        if self._upper is not None:
            above = out > self._upper
            if np.any(above):
                clamped = True
                out = np.minimum(out, self._upper)
        if clamped:
            reasons.append("CLAMPED_JOINT_LIMITS")

        rate_limited = False
        if self.config.max_step_delta is not None:
            ref: Optional[np.ndarray] = None
            if self.last_safe_action is not None:
                ref = self.last_safe_action.astype(np.float64)
            elif current_state is not None:
                cur = np.asarray(current_state, dtype=np.float64)
                if cur.shape == (self.action_dim,) and np.isfinite(cur).all():
                    ref = cur
            if ref is not None:
                delta = out - ref
                max_delta = float(self.config.max_step_delta)
                if np.any(np.abs(delta) > max_delta):
                    rate_limited = True
                    out = ref + np.clip(delta, -max_delta, max_delta)
                    reasons.append("RATE_LIMITED_STEP_DELTA")

        result_arr = out.astype(np.float32)
        self.last_safe_action = result_arr.copy()
        return FilteredActionResult(
            action=result_arr,
            command_emitted=True,
            held_last_safe=False,
            clamped_limits=clamped,
            rate_limited=rate_limited,
            reason_codes=reasons,
        )
