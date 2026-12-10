# SPDX-License-Identifier: MIT
"""Vision-based multi-camera dataset and preprocessor for Deliverable C11.

Ingests LeRobotDataset v3.0 format:
  - Parquet state and action tables
  - 4 canonical C9 camera video streams:
    * observation.images.camera_wrist_left (480x640)
    * observation.images.camera_wrist_right (480x640)
    * observation.images.head (720x1280)
    * observation.images.base (480x640)
Applies ImageNet normalization and temporal chunking (K=100).
"""

from __future__ import annotations

import json
import logging
import math
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchvision.transforms as T
from torch.utils.data import Dataset

from ..dataset_qa.episode import inside, native_metadata, read_rows
from ..dataset_qa.strict_io import load_data
from ..dataset_qa.video import PROBE_ENTRIES, segment_positions
from .config import ACCEPTED_C9_16DOF_UNITS

LOG = logging.getLogger("oa-c11-dataset")

# Standard ImageNet normalization parameters
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class ImagePreprocessor:
    """Preprocesses camera images with resize and standard ImageNet normalization."""

    def __init__(
        self,
        image_size: tuple[int, int] = (224, 224),
        normalize: bool = True,
    ) -> None:
        self.image_size = image_size
        self.normalize = normalize
        self.resize_transform = T.Resize(image_size, antialias=True)
        self.norm_transform = (
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD) if normalize else None
        )
        transform_list: list[Any] = [self.resize_transform]
        if self.norm_transform is not None:
            transform_list.append(self.norm_transform)
        self.transform = T.Compose(transform_list)

    def to_float_resized(self, img_tensor: torch.Tensor) -> torch.Tensor:
        """Resize tensor and scale to [0, 1] float without ImageNet normalization."""
        if img_tensor.dtype == torch.uint8 or img_tensor.max() > 1.0:
            img_tensor = img_tensor.float() / 255.0
        else:
            img_tensor = img_tensor.float()
        return self.resize_transform(img_tensor)

    def apply_imagenet_norm(self, img_tensor: torch.Tensor) -> torch.Tensor:
        """Apply ImageNet normalization if configured."""
        if self.norm_transform is None:
            return img_tensor
        return self.norm_transform(img_tensor)

    def __call__(self, img_tensor: torch.Tensor) -> torch.Tensor:
        """Process tensor.

        Args:
            img_tensor: Tensor of shape (C, H, W) or (B, C, H, W) with values in [0, 1].

        Returns:
            Processed tensor of shape (..., C, *image_size).
        """
        out = self.to_float_resized(img_tensor)
        return self.apply_imagenet_norm(out)


@dataclass(frozen=True)
class NativeEpisode:
    """An episode identity, even when several episodes share a Parquet file."""

    episode_index: int
    path: Path
    metadata: dict


SUPPORTED_ANGLE_UNITS = ("degree", "radian")


def _validate_codebase_version(
    info: dict[str, Any], episodes: dict[int, dict[str, Any]]
) -> str | None:
    """Validate LeRobot dataset format version and v3.0 sharding consistency."""
    codebase_version = info.get("codebase_version")
    if codebase_version is not None and (
        not isinstance(codebase_version, str) or codebase_version != "v3.0"
    ):
        raise ValueError(
            f"Unsupported or mixed dataset codebase_version {codebase_version!r}; "
            "only 'v3.0' is supported"
        )
    data_path = info.get("data_path", "")
    if codebase_version == "v3.0" and "{episode_index" in data_path:
        raise ValueError(
            "Conflicting v3.0 codebase_version with per-episode v2.x data_path template"
        )
    if "{file_index" in data_path:
        for index, episode in episodes.items():
            chunk_idx = episode.get("data/chunk_index")
            file_idx = episode.get("data/file_index")
            if (
                type(chunk_idx) is not int
                or chunk_idx < 0
                or type(file_idx) is not int
                or file_idx < 0
            ):
                raise ValueError(
                    f"Episode {index} missing valid v3.0 data/chunk_index or data/file_index"
                )
            if "dataset_from_index" in episode and "dataset_to_index" in episode:
                ep_from = episode["dataset_from_index"]
                ep_to = episode["dataset_to_index"]
                length = episode.get("length")
                if (
                    type(ep_from) is not int
                    or type(ep_to) is not int
                    or type(length) is not int
                    or ep_to - ep_from != length
                ):
                    raise ValueError(
                        f"Episode {index} has inconsistent dataset_from_index/dataset_to_index/length"
                    )
    return codebase_version


def _resolve_feature_unit(descriptor: dict[str, Any], *, profile: str) -> str:
    """Resolve and validate declared per-channel physical unit from C9 sidecar descriptor."""
    dims = descriptor.get("dimensions")
    if not isinstance(dims, list) or not dims:
        raise ValueError("Sidecar feature descriptor requires non-empty dimensions")
    units = []
    for dim in dims:
        unit = dim.get("unit") if isinstance(dim, dict) else None
        if not isinstance(unit, str) or not unit.strip():
            raise ValueError("Sidecar dimension missing declared physical unit")
        units.append(unit)
    unique_units = set(units)
    if profile == "lerobot-v0.6.1-bi-openarm-position":
        if len(unique_units) != 1:
            raise ValueError(
                f"16-channel profile requires uniform units, got {sorted(unique_units)}"
            )
        unit = next(iter(unique_units))
        if unit not in ACCEPTED_C9_16DOF_UNITS:
            if unit == "radian":
                raise ValueError(
                    "16-channel C9 profile currently accepts only 'degree' units "
                    "(got 'radian'); canonical radians remain gated on "
                    "openamrobot-interfaces#42 (still Proposed)"
                )
            raise ValueError(
                f"16-channel C9 profile requires one of {ACCEPTED_C9_16DOF_UNITS}, got {unit!r}"
            )
        return unit
    if len(unique_units) == 1:
        unit = next(iter(unique_units))
        if unit in SUPPORTED_ANGLE_UNITS:
            return unit
    return "mixed"


def find_episode_parquet_files(dataset_path: Path) -> list[NativeEpisode]:
    """Resolve native data_path and episode metadata, without filename guessing."""
    root = Path(dataset_path).resolve()
    info, _, episodes = native_metadata(root)
    _validate_codebase_version(info, episodes)
    result = []
    for index, episode in sorted(episodes.items()):
        if type(index) is not int or index < 0:
            raise ValueError("Invalid native episode identity")
        template = info["data_path"]
        path = inside(
            root,
            template.format(
                episode_index=index,
                episode_chunk=index // info.get("chunks_size", 1000),
                chunk_index=episode.get("data/chunk_index", 0),
                file_index=episode.get("data/file_index", 0),
            ),
        )
        if not path.is_file():
            raise FileNotFoundError(f"Missing native data artifact: {path}")
        result.append(NativeEpisode(index, path, episode))
    return result


def partition_episodes(episode_paths, eval_split=0.2, seed=42):
    """Split by actual episode identity; never fall back to training as validation."""
    n = len(episode_paths)
    if n < 2 or not 0 < eval_split < 1:
        raise ValueError("Training requires at least two episodes and a held-out split")
    indices = np.random.RandomState(seed).permutation(n).tolist()
    num_eval = min(n - 1, max(1, round(n * eval_split)))
    val = [episode_paths[i] for i in sorted(indices[:num_eval])]
    train = [episode_paths[i] for i in sorted(indices[num_eval:])]
    return train, val, [e.episode_index for e in train], [e.episode_index for e in val]


_CAPTURE_CACHE: dict[tuple[int, str], Any] = {}
_MAX_CACHED_CAPTURES = 16


def release_capture_cache(prefix: str | None = None) -> None:
    """Release and clear cached VideoCapture instances, optionally filtered by path prefix."""
    import os
    import sys

    cv2_mod = sys.modules.get("cv2")
    release_errors: tuple[type[BaseException], ...] = (
        (OSError, RuntimeError, AttributeError, cv2_mod.error)
        if cv2_mod is not None and hasattr(cv2_mod, "error")
        else (OSError, RuntimeError, AttributeError)
    )

    if prefix is None:
        to_remove = list(_CAPTURE_CACHE.keys())
    else:
        norm_prefix = os.path.normcase(os.path.abspath(prefix))
        to_remove = [
            k
            for k in list(_CAPTURE_CACHE.keys())
            if norm_prefix in os.path.normcase(os.path.abspath(k[1])) or prefix in k[1]
        ]
    for k in to_remove:
        cap = _CAPTURE_CACHE.pop(k, None)
        if cap is not None:
            try:
                cap.release()
            except release_errors as exc:
                LOG.debug("Failed to release capture handle %s: %s", k, exc)


def extract_video_frame(video_path, frame_idx):
    """Decode the exact native segment frame ordinal or fail visibly."""
    import os

    import cv2

    key = (os.getpid(), str(video_path))
    cap = _CAPTURE_CACHE.get(key)
    if cap is None or not cap.isOpened():
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            cap.release()
            raise ValueError(f"Cannot open camera video: {video_path}")
        if len(_CAPTURE_CACHE) >= _MAX_CACHED_CAPTURES:
            _, oldest = _CAPTURE_CACHE.popitem()
            oldest.release()
        _CAPTURE_CACHE[key] = cap
    current_pos = round(cap.get(cv2.CAP_PROP_POS_FRAMES))
    if current_pos != frame_idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    if (
        not ok
        or frame is None
        or round(cap.get(cv2.CAP_PROP_POS_FRAMES)) != frame_idx + 1
    ):
        _CAPTURE_CACHE.pop(key, None)
        cap.release()
        raise ValueError(f"Cannot decode camera frame {frame_idx}: {video_path}")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


_PROBE_CACHE: dict[tuple[str, int, int], dict] = {}


def _probe_video(path: Path) -> dict:
    try:
        stat = path.stat()
        cache_key = (str(path), stat.st_mtime_ns, stat.st_size)
        cached = _PROBE_CACHE.get(cache_key)
        if cached is not None:
            return cached
    except OSError:
        pass
    process = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_frames",
            "-show_entries",
            PROBE_ENTRIES,
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    if process.stderr.strip():
        raise ValueError(process.stderr)
    probe = json.loads(process.stdout)
    try:
        stat = path.stat()
        _PROBE_CACHE[(str(path), stat.st_mtime_ns, stat.st_size)] = probe
    except OSError:
        pass
    return probe


def _video_binding(root, info, episode, key):
    template = info["video_path"]
    index = episode["episode_index"]
    shared = "{file_index" in template
    prefix = f"videos/{key}/"
    if shared and any(
        prefix + name not in episode
        for name in ("chunk_index", "file_index", "from_timestamp", "to_timestamp")
    ):
        raise ValueError(f"Missing shared-video binding: {key}")
    path = inside(
        root,
        template.format(
            video_key=key,
            episode_index=index,
            episode_chunk=index // info.get("chunks_size", 1000),
            chunk_index=episode.get(prefix + "chunk_index"),
            file_index=episode.get(prefix + "file_index"),
        ),
    )
    probe = _probe_video(path)
    # Same half-open native video segment convention as C10. The kth native
    # episode frame maps to the kth decoded frame within that segment.
    positions = segment_positions(probe)
    if shared:
        start, end = (
            episode[prefix + "from_timestamp"],
            episode[prefix + "to_timestamp"],
        )
        positions = segment_positions(probe, start, end)
    if len(positions) != episode["length"]:
        raise ValueError(f"Camera/native frame count mismatch: {key}")
    return path, positions


def build_state_history_sequence(
    states_raw: np.ndarray, state_history_steps: int
) -> np.ndarray:
    """Assemble [s_{t-H+1}, ..., s_t] with episode-start clamping for an episode."""
    if state_history_steps < 1:
        raise ValueError("state_history_steps must be >= 1")
    states_arr = np.asarray(states_raw, dtype=np.float32)
    if state_history_steps == 1:
        return states_arr
    T = len(states_arr)
    out = np.empty((T, state_history_steps * states_arr.shape[1]), dtype=np.float32)
    for t in range(T):
        slices = [
            states_arr[max(0, t - offset)]
            for offset in range(state_history_steps - 1, -1, -1)
        ]
        out[t] = np.concatenate(slices, axis=0)
    return out


class MultiCameraACTDataset(Dataset):
    """Native per-episode vectors plus four required video segments.

    No alias, guessed video path, unreadable-episode skip or zero-image fallback.
    """

    def __init__(
        self,
        dataset_path,
        episode_paths,
        config,
        load_images=True,
        normalize_images: bool | None = None,
        is_train: bool = False,
        aug_seed: int | None = None,
    ):
        config.validate()
        import cv2  # noqa: F401 - require the actual training decoder before model startup

        if not load_images:
            raise ValueError("Visual ACT requires image loading")
        self.dataset_path = Path(dataset_path).resolve()
        self.episode_paths = list(episode_paths)
        self.config = config
        self.chunk_size = config.chunk_size
        self.camera_keys = list(config.camera_keys)
        self.is_train = bool(is_train)
        use_norm = (
            bool(config.image_imagenet_norm)
            if normalize_images is None
            else bool(normalize_images)
        )
        self.preprocessor = ImagePreprocessor(config.image_size, use_norm)
        self.augmenter = None
        if self.is_train and (
            config.aug_photometric
            or config.aug_crop_ratio > 0.0
            or config.aug_random_erasing_prob > 0.0
            or config.view_dropout_prob > 0.0
        ):
            from .augment import AsymmetrySafeAugmenter

            self.augmenter = AsymmetrySafeAugmenter(config, seed=aug_seed)
        self.samples = []
        self.episodes_data: list[dict[str, Any]] = []
        self.state_unit: str = ""
        self.action_unit: str = ""
        self.dataset_codebase_version: str | None = None
        self.metadata: dict[str, Any] = {}
        self._load_dataset_index()
        if not self.samples:
            raise ValueError("No samples in selected native episodes")

    def _load_dataset_index(self):
        info, _, all_episodes = native_metadata(self.dataset_path)
        codebase_version = _validate_codebase_version(info, all_episodes)
        self.dataset_codebase_version = codebase_version
        for key, dim in (
            ("observation.state", self.config.state_dim),
            ("action", self.config.action_dim),
        ):
            feature = info["features"][key]
            if (
                feature["shape"] != [dim]
                or feature.get("names") != self.config.channel_names
            ):
                raise ValueError(
                    f"Native {key} shape/names differ from selected profile"
                )
        if info["fps"] != self.config.fps:
            raise ValueError("Native FPS differs from checkpoint configuration")
        for key in self.camera_keys:
            if info["features"].get(key, {}).get("dtype") != "video":
                raise ValueError(f"Missing canonical video feature: {key}")
        sidecars_by_index: dict[int, dict] = {}
        for path in sorted(
            (self.dataset_path / "meta/openamrobot/episodes").glob("episode-*")
        ):
            if path.suffix not in (".json", ".yaml", ".yml"):
                continue
            loaded = load_data(path)
            ep_idx = loaded["native_lerobot"]["episode_index"]
            if ep_idx in sidecars_by_index:
                raise ValueError("Expected one C9 sidecar per selected episode")
            sidecars_by_index[ep_idx] = loaded
        resolved_state_unit: str | None = None
        resolved_action_unit: str | None = None
        for episode_ref in self.episode_paths:
            index = episode_ref.episode_index
            episode = all_episodes[index]
            if index not in sidecars_by_index:
                raise ValueError("Expected one C9 sidecar per selected episode")
            matching = [sidecars_by_index[index]]
            ep_units: dict[str, str] = {}
            for key in ("observation.state", "action"):
                descriptor = matching[0]["native_lerobot"]["features"][key]
                if descriptor["profile"] != self.config.profile:
                    raise ValueError("Sidecar profile differs from configured profile")
                ep_units[key] = _resolve_feature_unit(
                    descriptor, profile=self.config.profile
                )
            ep_state_unit = ep_units["observation.state"]
            ep_action_unit = ep_units["action"]
            if ep_state_unit != ep_action_unit:
                raise ValueError(
                    f"Episode {index} has mismatched state_unit ({ep_state_unit!r}) "
                    f"and action_unit ({ep_action_unit!r})"
                )
            if resolved_state_unit is not None and ep_state_unit != resolved_state_unit:
                raise ValueError(
                    f"Inconsistent units across episodes: {resolved_state_unit!r} vs {ep_state_unit!r}"
                )
            if (
                self.config.angle_unit is not None
                and ep_state_unit in SUPPORTED_ANGLE_UNITS
                and self.config.angle_unit != ep_state_unit
            ):
                raise ValueError(
                    f"Configured angle_unit ({self.config.angle_unit!r}) conflicts with "
                    f"dataset unit ({ep_state_unit!r})"
                )
            resolved_state_unit = ep_state_unit
            resolved_action_unit = ep_action_unit

            findings = []
            rows = read_rows(
                self.dataset_path,
                info,
                episode,
                lambda check, status, findings=findings, **kw: findings.append(status),
                set(all_episodes),
            )
            if rows is None or any(status != "PASS" for status in findings):
                raise ValueError(f"Native data inspection failed for episode {index}")
            if len(rows) != episode["length"] or any(
                r.get("episode_index") != index for r in rows
            ):
                raise ValueError(
                    f"Native row count or episode_index mismatch for episode {index}"
                )
            if [r["frame_index"] for r in rows] != list(range(episode["length"])):
                raise ValueError(
                    "Native frame order/range differs from episode metadata"
                )
            if rows and "timestamp" in rows[0]:
                timestamps = [r.get("timestamp") for r in rows]
                if any(
                    isinstance(ts, bool)
                    or not isinstance(ts, (int, float))
                    or not math.isfinite(ts)
                    for ts in timestamps
                ):
                    raise ValueError(
                        f"Invalid non-finite per-episode timestamp in episode {index}"
                    )
                if any(
                    timestamps[i] >= timestamps[i + 1]
                    for i in range(len(timestamps) - 1)
                ):
                    raise ValueError(
                        f"Non-monotonic per-episode timestamps in episode {index}"
                    )
            states = np.asarray(
                [r["observation.state"] for r in rows], dtype=np.float32
            )
            actions = np.asarray([r["action"] for r in rows], dtype=np.float32)
            if (
                states.shape != (len(rows), self.config.state_dim)
                or actions.shape != (len(rows), self.config.action_dim)
                or not np.isfinite(states).all()
                or not np.isfinite(actions).all()
            ):
                raise ValueError("Invalid state/action vectors")
            videos = {
                key: _video_binding(self.dataset_path, info, episode, key)
                for key in self.camera_keys
            }
            self.episodes_data.append(
                {
                    "episode_index": index,
                    "states": states,
                    "actions": actions,
                }
            )
            state_hist = build_state_history_sequence(
                states, self.config.state_history_steps
            )
            for t in range(len(rows)):
                self.samples.append(
                    {
                        "episode_index": index,
                        "time_step": t,
                        "state": state_hist[t],
                        "state_current": states[t],
                        "act_raw": actions,
                        "video_map": videos,
                    }
                )
        self.state_unit = resolved_state_unit or ""
        self.action_unit = resolved_action_unit or ""
        self.metadata = {
            "state_unit": self.state_unit,
            "action_unit": self.action_unit,
            "dataset_codebase_version": self.dataset_codebase_version,
            "profile": self.config.profile,
            "fps": self.config.fps,
        }

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        t, actions = sample["time_step"], sample["act_raw"]
        count = min(self.chunk_size, len(actions) - t)
        chunk = np.zeros((self.chunk_size, self.config.action_dim), dtype=np.float32)
        chunk[:count] = actions[t : t + count]
        mask = torch.arange(self.chunk_size) < count
        sample_weight = 1.0
        if (
            self.config.min_motion_threshold > 0.0
            and self.config.idle_frame_weight < 1.0
            and count > 0
        ):
            if self.config.state_dim == self.config.action_dim:
                ref = sample["state_current"][None, :]
            else:
                ref = chunk[0:1]
            motion = float(np.max(np.abs(chunk[:count] - ref)))
            if motion < self.config.min_motion_threshold:
                sample_weight = float(self.config.idle_frame_weight)
        raw_resized = []
        for key in self.camera_keys:
            path, positions = sample["video_map"][key]
            frame = extract_video_frame(path, positions[t])
            raw_resized.append(
                self.preprocessor.to_float_resized(
                    torch.from_numpy(frame.transpose(2, 0, 1).copy())
                )
            )
        stacked = torch.stack(raw_resized)
        if self.augmenter is not None:
            stacked = self.augmenter(stacked)
        images = torch.stack(
            [self.preprocessor.apply_imagenet_norm(img) for img in stacked]
        )
        return {
            "state": torch.from_numpy(sample["state"]),
            "images": images,
            "actions": torch.from_numpy(chunk),
            "action_mask": mask,
            "sample_weight": torch.tensor(sample_weight, dtype=torch.float32),
        }


def compute_channel_normalization_stats(
    source: MultiCameraACTDataset | Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    eps: float = 1e-6,
    action_mode: str = "absolute",
    chunk_size: int | None = None,
) -> dict[str, Any]:
    """Compute per-channel mean/std strictly from training episodes without video decode.

    Channels with standard deviation below ``eps`` (constant channels such as fixed
    mast placeholders or discrete stops) have std clamped to ``1.0`` to avoid NaN/Inf.
    """
    if eps <= 0 or not np.isfinite(eps):
        raise ValueError("eps must be finite and positive")
    if action_mode not in ("absolute", "delta"):
        raise ValueError("action_mode must be 'absolute' or 'delta'")

    if isinstance(source, MultiCameraACTDataset):
        pairs = [(ep["states"], ep["actions"]) for ep in source.episodes_data]
        if chunk_size is None:
            chunk_size = source.chunk_size
    else:
        pairs = list(source)

    if not pairs:
        raise ValueError("Cannot compute normalization stats from empty episode set")

    state_list = []
    action_target_list = []
    for states, actions in pairs:
        states_arr = np.asarray(states, dtype=np.float64)
        actions_arr = np.asarray(actions, dtype=np.float64)
        if (
            states_arr.ndim != 2
            or actions_arr.ndim != 2
            or len(states_arr) != len(actions_arr)
        ):
            raise ValueError(
                "Episode state/action arrays must be 2D with matching length"
            )
        if len(states_arr) == 0:
            continue
        state_list.append(states_arr)
        if action_mode == "absolute":
            action_target_list.append(actions_arr)
        else:
            if states_arr.shape[1] != actions_arr.shape[1]:
                raise ValueError("action_mode='delta' requires state_dim == action_dim")
            k_max = int(chunk_size) if chunk_size is not None else len(actions_arr)
            deltas = []
            T = len(actions_arr)
            for t in range(T):
                count = min(k_max, T - t)
                deltas.append(actions_arr[t : t + count] - states_arr[t : t + 1])
            action_target_list.append(np.concatenate(deltas, axis=0))

    if not state_list or not action_target_list:
        raise ValueError("No valid frames available for normalization statistics")

    all_states = np.concatenate(state_list, axis=0)
    all_actions = np.concatenate(action_target_list, axis=0)

    state_mean = np.mean(all_states, axis=0)
    raw_state_std = np.std(all_states, axis=0)
    state_clamped = raw_state_std < eps
    state_std = np.where(state_clamped, 1.0, raw_state_std)

    action_mean = np.mean(all_actions, axis=0)
    raw_action_std = np.std(all_actions, axis=0)
    action_clamped = raw_action_std < eps
    action_std = np.where(action_clamped, 1.0, raw_action_std)

    return {
        "state_mean": state_mean.astype(np.float32),
        "state_std": state_std.astype(np.float32),
        "action_mean": action_mean.astype(np.float32),
        "action_std": action_std.astype(np.float32),
        "state_clamped_mask": [bool(x) for x in state_clamped.tolist()],
        "action_clamped_mask": [bool(x) for x in action_clamped.tolist()],
        "eps": float(eps),
        "action_mode": action_mode,
        "num_frames": len(all_states),
    }
