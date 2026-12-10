# SPDX-License-Identifier: MIT
"""Offline trajectory imitation evaluation with temporal ensembling.

Deliverable C11: ACT Imitation Learning Baseline.
Resolves C10->C11 handoff findings:
3. Metric Disambiguation: Explicitly separate offline imitation loss
   from closed-loop rollout success.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..training.config import ACTConfig
from ..training.dataset import MultiCameraACTDataset, build_state_history_sequence

LOG = logging.getLogger("oa-c11-offline-eval")


def temporal_ensemble_predict(
    model: torch.nn.Module,
    state_sequence: np.ndarray,
    images_sequence: torch.Tensor | None = None,
    chunk_size: int = 100,
    device: str = "cpu",
    ensemble_lambda: float = 0.01,
    query_stride: int = 1,
    execution_delay_steps: int = 0,
    simulate_observation_delay: bool = False,
) -> np.ndarray:
    """Exponential-decay temporal ensembling across overlapping ACT chunk predictions.

    Supports receding-horizon querying (`query_stride`) and inference latency
    compensation (`execution_delay_steps`), matching `ACTInferenceSession` step-for-step.
    """
    T = len(state_sequence)
    if (
        T == 0
        or chunk_size < 1
        or not np.isfinite(ensemble_lambda)
        or ensemble_lambda < 0
        or query_stride < 1
        or not 0 <= execution_delay_steps < chunk_size
        or query_stride > chunk_size - execution_delay_steps
    ):
        raise ValueError("Invalid temporal ensemble inputs")
    action_dim = model.action_dim
    accum = np.zeros((T + chunk_size, action_dim), dtype=np.float64)
    weight_sum = np.zeros(T + chunk_size, dtype=np.float64)

    d = int(execution_delay_steps)
    effective_len = chunk_size - d
    weights = np.exp(-ensemble_lambda * np.arange(d, chunk_size, dtype=np.float64))
    model.eval()
    with torch.no_grad():
        for t in range(0, T, query_stride):
            obs_t = max(0, t - d) if simulate_observation_delay else t
            s_t = torch.from_numpy(state_sequence[obs_t : obs_t + 1]).float().to(device)
            img_t = (
                images_sequence[obs_t : obs_t + 1].to(device)
                if images_sequence is not None
                else None
            )
            pred_chunk, _, _ = model(state=s_t, images=img_t)
            if hasattr(model, "to_physical_actions"):
                pred_chunk = model.to_physical_actions(pred_chunk, s_t)
            elif hasattr(model, "unnormalize_actions"):
                pred_chunk = model.unnormalize_actions(pred_chunk)
            if (
                pred_chunk.shape != (1, chunk_size, action_dim)
                or not torch.isfinite(pred_chunk).all()
            ):
                raise ValueError("Invalid predicted action chunk")
            pred_np = pred_chunk[0].cpu().numpy().astype(np.float64)
            accum[t : t + effective_len] += weights[:, None] * pred_np[d:]
            weight_sum[t : t + effective_len] += weights

    safe_w = np.where(weight_sum[:T] > 0.0, weight_sum[:T], 1.0)
    return (accum[:T] / safe_w[:, None]).astype(np.float32)


def compute_chunk_discontinuity(
    model: torch.nn.Module,
    state_sequence: np.ndarray,
    images_sequence: torch.Tensor | None = None,
    chunk_size: int = 100,
    device: str = "cpu",
) -> float:
    """Compute chunk boundary discontinuity error between chunk k step K-1 and chunk k+1 step 0."""
    T = len(state_sequence)
    if T < chunk_size * 2:
        return None

    model.eval()
    discontinuities: list[float] = []

    with torch.no_grad():
        for start_t in range(0, T - chunk_size * 2 + 1, chunk_size):
            s_k = (
                torch.from_numpy(state_sequence[start_t : start_t + 1])
                .float()
                .to(device)
            )
            img_k = (
                images_sequence[start_t : start_t + 1].to(device)
                if images_sequence is not None
                else None
            )
            chunk_k, _, _ = model(state=s_k, images=img_k)
            if hasattr(model, "to_physical_actions"):
                chunk_k = model.to_physical_actions(chunk_k, s_k)
            elif hasattr(model, "unnormalize_actions"):
                chunk_k = model.unnormalize_actions(chunk_k)

            next_t = start_t + chunk_size
            s_k1 = (
                torch.from_numpy(state_sequence[next_t : next_t + 1]).float().to(device)
            )
            img_k1 = (
                images_sequence[next_t : next_t + 1].to(device)
                if images_sequence is not None
                else None
            )
            chunk_k1, _, _ = model(state=s_k1, images=img_k1)
            if hasattr(model, "to_physical_actions"):
                chunk_k1 = model.to_physical_actions(chunk_k1, s_k1)
            elif hasattr(model, "unnormalize_actions"):
                chunk_k1 = model.unnormalize_actions(chunk_k1)

            # Delta between last step of chunk k (index chunk_size - 1) and first step of chunk k+1 (index 0)
            last_k = chunk_k[0, chunk_size - 1].cpu().numpy()
            first_k1 = chunk_k1[0, 0].cpu().numpy()
            delta = float(np.mean(np.abs(last_k - first_k1)))
            discontinuities.append(delta)

    return float(np.mean(discontinuities)) if discontinuities else None


def compute_offline_metrics(
    gt_actions: np.ndarray,
    pred_actions: np.ndarray,
    channel_names: Sequence[str] | None = None,
    chunk_discontinuity: float = 0.0,
) -> dict[str, Any]:
    """Compute per-channel and overall L1 / MAE and MSE metrics.

    Args:
        gt_actions: Ground truth action array (N, action_dim).
        pred_actions: Predicted action array (N, action_dim).
        channel_names: Optional channel names.
        chunk_discontinuity: Computed chunk boundary discontinuity error.

    Returns:
        Dictionary containing overall_mae, overall_mse, per_channel dict, and chunk discontinuity.
    """
    if (
        gt_actions.ndim != 2
        or gt_actions.shape != pred_actions.shape
        or not len(gt_actions)
        or not np.isfinite(gt_actions).all()
        or not np.isfinite(pred_actions).all()
    ):
        raise ValueError(
            "Offline metrics require finite matching nonempty action matrices"
        )
    error = pred_actions - gt_actions
    overall_mae = float(np.mean(np.abs(error)))
    overall_mse = float(np.mean(error**2))

    num_channels = gt_actions.shape[-1]
    per_channel: dict[str, dict[str, float]] = {}

    for ch in range(num_channels):
        ch_name = (
            channel_names[ch]
            if channel_names and ch < len(channel_names)
            else f"channel_{ch}"
        )
        ch_err = error[:, ch]
        per_channel[ch_name] = {
            "mae": float(np.mean(np.abs(ch_err))),
            "mse": float(np.mean(ch_err**2)),
        }

    return {
        "overall_mae": overall_mae,
        "overall_mse": overall_mse,
        "chunk_boundary_discontinuity": chunk_discontinuity,
        "per_channel": per_channel,
    }


def segment_manipulation_phases(
    gt_actions: np.ndarray,
    gripper_indices: Sequence[int],
    window: int = 3,
    delta_threshold: float = 0.05,
) -> list[str] | None:
    """Heuristically segment an episode into approach/grasp/transport/release phases.

    Uses sum(|gripper_i|) so mirrored L/R grippers (+0.7854 / -0.7854 open, 0.0 closed)
    behave symmetrically. Returns None when no gripper channels are configured.
    """
    if not gripper_indices or len(gt_actions) == 0:
        return None
    T = len(gt_actions)
    if T == 1:
        return ["approach"]
    grip_openness = np.sum(np.abs(gt_actions[:, list(gripper_indices)]), axis=1)
    diff = np.diff(grip_openness, prepend=grip_openness[0])
    grasp_centers = np.where(diff < -delta_threshold)[0]
    release_centers = np.where(diff > delta_threshold)[0]

    first_grasp = int(grasp_centers[0]) if len(grasp_centers) > 0 else T
    first_release_after_grasp = next(
        (int(r) for r in release_centers if r > first_grasp), T
    )

    phases: list[str] = []
    for t in range(T):
        if any(abs(t - int(c)) <= window for c in grasp_centers):
            phases.append("grasp")
        elif any(abs(t - int(c)) <= window for c in release_centers):
            phases.append("release")
        elif t < first_grasp:
            phases.append("approach")
        elif t < first_release_after_grasp:
            phases.append("transport")
        else:
            phases.append("release")
    return phases


def _infer_physical_for_diagnostic(
    model: torch.nn.Module, state: torch.Tensor, images: torch.Tensor
) -> torch.Tensor:
    if hasattr(model, "predict_physical"):
        return model.predict_physical(state=state, images=images)
    out = model(state=state, images=images)
    pred = out[0] if isinstance(out, tuple) else out
    if hasattr(model, "to_physical_actions"):
        return model.to_physical_actions(pred, state)
    if hasattr(model, "unnormalize_actions"):
        return model.unnormalize_actions(pred)
    return pred


def compute_visual_sensitivity(
    model: torch.nn.Module,
    samples: Sequence[Any],
    camera_keys: Sequence[str],
    *,
    device: str = "cpu",
    max_frames: int = 32,
) -> dict[str, Any]:
    """Measure output sensitivity to visual perturbations (copycat detector).

    Uses model.predict_physical() when available and never passes images=None.
    """
    if not samples:
        raise ValueError("Cannot compute visual sensitivity on empty samples")
    n_total = len(samples)
    if n_total > max_frames:
        indices = np.linspace(0, n_total - 1, num=max_frames, dtype=int).tolist()
    else:
        indices = list(range(n_total))

    states_list = []
    images_list = []
    for idx in indices:
        item = samples[idx]
        if isinstance(item, dict):
            s_t = torch.as_tensor(item["state"], dtype=torch.float32)
            i_t = torch.as_tensor(item["images"], dtype=torch.float32)
        else:
            s_t = torch.as_tensor(item[0], dtype=torch.float32)
            i_t = torch.as_tensor(item[1], dtype=torch.float32)
        states_list.append(s_t)
        images_list.append(i_t)

    state_batch = torch.stack(states_list, dim=0).to(device)
    image_batch = torch.stack(images_list, dim=0).to(device)

    model.eval()
    with torch.no_grad():
        pred_clean = _infer_physical_for_diagnostic(model, state_batch, image_batch)
        if len(indices) >= 2:
            perturbed = torch.roll(image_batch, shifts=1, dims=0)
        else:
            perturbed = image_batch.clone()
        if torch.allclose(perturbed, image_batch):
            perturbed = (
                torch.zeros_like(image_batch)
                if float(image_batch.abs().sum()) > 0.0
                else torch.full_like(image_batch, 0.5)
            )
        pred_perturbed = _infer_physical_for_diagnostic(model, state_batch, perturbed)
        clean_norm = float(torch.abs(pred_clean).sum().item()) + 1e-6
        ratio = float(torch.abs(pred_clean - pred_perturbed).sum().item() / clean_norm)

        per_camera: dict[str, float] = {}
        for cam_idx, key in enumerate(camera_keys):
            cam_perturbed = image_batch.clone()
            cam_perturbed[:, cam_idx] = perturbed[:, cam_idx]
            pred_cam = _infer_physical_for_diagnostic(model, state_batch, cam_perturbed)
            per_camera[key] = float(
                torch.abs(pred_clean - pred_cam).sum().item() / clean_norm
            )

    return {
        "visual_sensitivity_ratio": ratio,
        "per_camera_sensitivity": per_camera,
        "num_frames_sampled": len(indices),
        "copycat_warning": bool(ratio < 0.01),
    }


def run_offline_eval(
    model: torch.nn.Module,
    dataset_path: Path,
    episode_paths: Sequence[Path],
    config: ACTConfig,
    device: str = "cpu",
    ensemble_lambda: float = 0.01,
    *,
    compute_visual_sensitivity_metric: bool = True,
    max_sensitivity_frames: int = 32,
    expected_state_unit: str | None = None,
    expected_action_unit: str | None = None,
) -> dict[str, Any]:
    """Run offline evaluation over specified episode parquet files."""
    abs_err_sum = np.zeros(config.action_dim, dtype=np.float64)
    sq_err_sum = np.zeros(config.action_dim, dtype=np.float64)
    total_steps = 0
    discontinuity_accum: list[float] = []
    resolved_state_unit: str | None = None
    resolved_action_unit: str | None = None
    resolved_codebase_version: str | None = None

    phase_names = ("approach", "grasp", "transport", "release")
    phase_stats: dict[str, dict[str, float]] = {
        p: {"frame_count": 0, "abs_err_sum": 0.0, "gripper_abs_err_sum": 0.0}
        for p in phase_names
    }
    has_phases = bool(config.gripper_channel_indices)

    has_limits = (
        config.joint_lower_limits is not None or config.joint_upper_limits is not None
    )
    lower_arr = (
        np.asarray(config.joint_lower_limits, dtype=np.float64)
        if config.joint_lower_limits is not None
        else None
    )
    upper_arr = (
        np.asarray(config.joint_upper_limits, dtype=np.float64)
        if config.joint_upper_limits is not None
        else None
    )
    limit_violations_per_ch = np.zeros(config.action_dim, dtype=np.int64)
    total_limit_violations = 0
    max_overshoot = 0.0

    max_step_delta = 0.0
    step_delta_exceedances = 0
    total_step_deltas = 0
    jerk_abs_sum = 0.0
    jerk_elem_count = 0

    sensitivity_samples: list[tuple[np.ndarray, torch.Tensor]] = []

    for episode in episode_paths:
        dataset = MultiCameraACTDataset(dataset_path, [episode], config)
        if (
            expected_state_unit is not None
            and dataset.state_unit != expected_state_unit
        ):
            raise ValueError(
                f"Dataset state_unit ({dataset.state_unit!r}) differs from checkpoint "
                f"expected_state_unit ({expected_state_unit!r})"
            )
        if (
            expected_action_unit is not None
            and dataset.action_unit != expected_action_unit
        ):
            raise ValueError(
                f"Dataset action_unit ({dataset.action_unit!r}) differs from checkpoint "
                f"expected_action_unit ({expected_action_unit!r})"
            )
        if (
            resolved_state_unit is not None
            and dataset.state_unit != resolved_state_unit
        ) or (
            resolved_action_unit is not None
            and dataset.action_unit != resolved_action_unit
        ):
            raise ValueError("Evaluated episodes declare inconsistent physical units")
        resolved_state_unit = dataset.state_unit
        resolved_action_unit = dataset.action_unit
        resolved_codebase_version = dataset.dataset_codebase_version
        raw_states = dataset.episodes_data[0]["states"]
        state_seq = build_state_history_sequence(raw_states, config.state_history_steps)
        act_raw = dataset.samples[0]["act_raw"]

        # Decode only the requested frames, keeping image memory bounded.
        class EpisodeImages:
            def __getitem__(self, selection, dataset=dataset):
                return torch.stack(
                    [
                        dataset[i]["images"]
                        for i in range(*selection.indices(len(dataset)))
                    ]
                )

        images = EpisodeImages()
        pred_ensembled = temporal_ensemble_predict(
            model=model,
            state_sequence=state_seq,
            images_sequence=images,
            chunk_size=config.chunk_size,
            device=device,
            ensemble_lambda=ensemble_lambda,
            query_stride=config.query_stride,
            execution_delay_steps=config.execution_delay_steps,
        )
        disc = compute_chunk_discontinuity(
            model=model,
            state_sequence=state_seq,
            images_sequence=images,
            chunk_size=config.chunk_size,
            device=device,
        )
        if disc is not None:
            discontinuity_accum.append(disc)

        if (
            act_raw.ndim != 2
            or act_raw.shape != pred_ensembled.shape
            or not len(act_raw)
            or not np.isfinite(act_raw).all()
            or not np.isfinite(pred_ensembled).all()
        ):
            raise ValueError(
                "Offline metrics require finite matching nonempty action matrices"
            )

        err = pred_ensembled.astype(np.float64) - act_raw.astype(np.float64)
        abs_err = np.abs(err)
        abs_err_sum += np.sum(abs_err, axis=0)
        sq_err_sum += np.sum(err**2, axis=0)
        total_steps += len(act_raw)

        if has_phases:
            ep_phases = segment_manipulation_phases(
                act_raw, config.gripper_channel_indices
            )
            if ep_phases is not None:
                grip_idx = list(config.gripper_channel_indices)
                for t_idx, p_name in enumerate(ep_phases):
                    phase_stats[p_name]["frame_count"] += 1
                    phase_stats[p_name]["abs_err_sum"] += float(np.mean(abs_err[t_idx]))
                    phase_stats[p_name]["gripper_abs_err_sum"] += float(
                        np.mean(abs_err[t_idx, grip_idx])
                    )

        pred_f64 = pred_ensembled.astype(np.float64)
        if has_limits:
            if lower_arr is not None:
                low_over = np.maximum(0.0, lower_arr[None, :] - pred_f64)
                low_mask = pred_f64 < lower_arr[None, :]
                total_limit_violations += int(np.sum(low_mask))
                limit_violations_per_ch += np.sum(low_mask, axis=0)
                max_overshoot = max(max_overshoot, float(np.max(low_over)))
            if upper_arr is not None:
                high_over = np.maximum(0.0, pred_f64 - upper_arr[None, :])
                high_mask = pred_f64 > upper_arr[None, :]
                total_limit_violations += int(np.sum(high_mask))
                limit_violations_per_ch += np.sum(high_mask, axis=0)
                max_overshoot = max(max_overshoot, float(np.max(high_over)))

        if len(pred_f64) >= 2:
            deltas = np.abs(np.diff(pred_f64, axis=0))
            max_step_delta = max(max_step_delta, float(np.max(deltas)))
            total_step_deltas += len(deltas)
            if config.max_action_step_delta is not None:
                step_delta_exceedances += int(
                    np.sum(np.max(deltas, axis=1) > float(config.max_action_step_delta))
                )

        if len(pred_f64) >= 3:
            jerk = np.abs(pred_f64[2:] - 2.0 * pred_f64[1:-1] + pred_f64[:-2])
            jerk_abs_sum += float(np.sum(jerk))
            jerk_elem_count += int(jerk.size)

        if (
            compute_visual_sensitivity_metric
            and len(sensitivity_samples) < max_sensitivity_frames
        ):
            remaining = max_sensitivity_frames - len(sensitivity_samples)
            for idx in range(min(remaining, len(dataset))):
                sensitivity_samples.append((state_seq[idx], dataset[idx]["images"]))

    if total_steps == 0:
        raise ValueError(
            f"No valid episodes found for offline evaluation under {dataset_path}"
        )

    mean_disc = float(np.mean(discontinuity_accum)) if discontinuity_accum else None
    overall_mae = float(np.sum(abs_err_sum) / (total_steps * config.action_dim))
    overall_mse = float(np.sum(sq_err_sum) / (total_steps * config.action_dim))

    channel_names = config.channel_names
    per_channel: dict[str, dict[str, float]] = {}
    for ch in range(config.action_dim):
        ch_name = (
            channel_names[ch]
            if channel_names and ch < len(channel_names)
            else f"channel_{ch}"
        )
        per_channel[ch_name] = {
            "mae": float(abs_err_sum[ch] / total_steps),
            "mse": float(sq_err_sum[ch] / total_steps),
        }

    phases_out: dict[str, dict[str, Any]] | None = None
    if has_phases:
        phases_out = {}
        for p_name in phase_names:
            cnt = int(phase_stats[p_name]["frame_count"])
            phases_out[p_name] = {
                "frame_count": cnt,
                "mae": (phase_stats[p_name]["abs_err_sum"] / cnt) if cnt > 0 else None,
                "gripper_mae": (
                    (phase_stats[p_name]["gripper_abs_err_sum"] / cnt)
                    if cnt > 0
                    else None
                ),
            }

    visual_sensitivity = (
        compute_visual_sensitivity(
            model,
            sensitivity_samples,
            config.camera_keys,
            device=device,
            max_frames=max_sensitivity_frames,
        )
        if compute_visual_sensitivity_metric and sensitivity_samples
        else None
    )

    per_ch_violations: dict[str, int] | None = None
    if has_limits:
        per_ch_violations = {}
        for ch in range(config.action_dim):
            ch_name = (
                channel_names[ch]
                if channel_names and ch < len(channel_names)
                else f"channel_{ch}"
            )
            per_ch_violations[ch_name] = int(limit_violations_per_ch[ch])

    safety_margins = {
        "joint_limit_violation_count": total_limit_violations if has_limits else None,
        "max_joint_limit_overshoot": max_overshoot if has_limits else None,
        "per_channel_limit_violations": per_ch_violations,
        "max_predicted_step_delta": max_step_delta if total_step_deltas > 0 else None,
        "step_delta_exceedance_count": (
            step_delta_exceedances
            if (config.max_action_step_delta is not None and total_step_deltas > 0)
            else None
        ),
        "mean_predicted_jerk": (
            (jerk_abs_sum / jerk_elem_count) if jerk_elem_count > 0 else None
        ),
    }

    return {
        "overall_mae": overall_mae,
        "overall_mse": overall_mse,
        "chunk_boundary_discontinuity": mean_disc,
        "per_channel": per_channel,
        "phases": phases_out,
        "visual_sensitivity": visual_sensitivity,
        "safety_margins": safety_margins,
        "dataset_metadata": {
            "state_unit": resolved_state_unit,
            "action_unit": resolved_action_unit,
            "dataset_codebase_version": resolved_codebase_version,
        },
    }
