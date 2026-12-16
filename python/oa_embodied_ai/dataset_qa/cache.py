# SPDX-License-Identifier: MIT
"""Thread-safe per-run cache for shared v3.0 Parquet, video, and artifact checks."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

# ~67s measured for ffprobe -show_frames on 199 MB AG04 v3.0 MP4 shard on Windows;
# 300s provides ~4.5x headroom without changing any QA validation semantics.
VIDEO_SUBPROCESS_TIMEOUT_SEC = 300


class _RunCache:
    """Per-run single-flight memoization bound to caller-supplied I/O loaders."""

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._locks: dict[tuple[str, str], threading.Lock] = {}
        self._results: dict[tuple[str, str], tuple[bool, Any]] = {}

    def _single_flight(self, key: tuple[str, str], fn: Any) -> Any:
        with self._guard:
            if key in self._results:
                ok, payload = self._results[key]
                if ok:
                    return payload
                raise payload
            lock = self._locks.setdefault(key, threading.Lock())
        with lock:
            with self._guard:
                if key in self._results:
                    ok, payload = self._results[key]
                    if ok:
                        return payload
                    raise payload
            try:
                value = fn()
            except Exception as exc:
                # Re-raised identically to all single-flight waiters.
                with self._guard:
                    self._results[key] = (False, exc)
                raise
            with self._guard:
                self._results[key] = (True, value)
            return value

    def get_parquet_shard(self, path: str | Path, *, parquet_loader: Any) -> Any:
        """Load and group a Parquet shard once per unique resolved file path."""
        resolved = Path(path).resolve()

        def load_shard() -> dict[str, Any] | None:
            if not resolved.is_file():
                return None
            table = parquet_loader(resolved)
            all_rows = table.to_pylist()
            if any(
                type(row.get(key)) is not int or row[key] < 0
                for row in all_rows
                for key in ("episode_index", "frame_index", "task_index")
            ):
                raise ValueError(
                    "native row episode_index, frame_index and task_index must be nonnegative integers"
                )
            rows_by_episode: dict[int, list[dict[str, Any]]] = {}
            raw_episode_indices: set[int] = set()
            for row in all_rows:
                ep_idx = row["episode_index"]
                raw_episode_indices.add(ep_idx)
                rows_by_episode.setdefault(ep_idx, []).append(row)
            return {
                "table": table,
                "rows_by_episode": rows_by_episode,
                "raw_episode_indices": raw_episode_indices,
            }

        return self._single_flight(("parquet", str(resolved)), load_shard)

    def get_video_probe(
        self,
        path: str | Path,
        *,
        run_subprocess: Any,
        which: Any,
        probe_entries: str,
    ) -> dict[str, Any]:
        """Run ffprobe -show_frames once per unique resolved video file."""
        resolved = Path(path).resolve()

        def run_probe() -> dict[str, Any]:
            if not resolved.is_file():
                raise FileNotFoundError(str(resolved))
            if not which("ffprobe"):
                raise FileNotFoundError(
                    "ffprobe is unavailable; video decode/count was not performed"
                )
            proc = run_subprocess(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_frames",
                    "-show_entries",
                    probe_entries,
                    "-of",
                    "json",
                    str(resolved),
                ],
                capture_output=True,
                text=True,
                timeout=VIDEO_SUBPROCESS_TIMEOUT_SEC,
                check=False,
            )
            if proc.returncode or proc.stderr.strip():
                raise ValueError(proc.stderr or "ffprobe decode failed")
            return json.loads(proc.stdout)

        return self._single_flight(("ffprobe", str(resolved)), run_probe)

    def get_video_framemd5(
        self,
        path: str | Path,
        expected_frame_count: int,
        *,
        run_subprocess: Any,
        which: Any,
    ) -> list[str]:
        """Decode frame MD5 digests via ffmpeg once per unique resolved video file."""
        resolved = Path(path).resolve()

        def run_framemd5() -> list[str]:
            if not which("ffmpeg"):
                raise FileNotFoundError("ffmpeg is unavailable")
            decoded = run_subprocess(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-i",
                    str(resolved),
                    "-map",
                    "0:v:0",
                    "-f",
                    "framemd5",
                    "-",
                ],
                capture_output=True,
                text=True,
                timeout=VIDEO_SUBPROCESS_TIMEOUT_SEC,
                check=False,
            )
            if decoded.returncode or decoded.stderr.strip():
                raise ValueError(decoded.stderr or "ffmpeg content decode failed")
            hashes = [
                line.split(",")[-1].strip()
                for line in decoded.stdout.splitlines()
                if line and not line.startswith("#")
            ]
            if len(hashes) != expected_frame_count:
                raise ValueError(
                    "decoded image hashes and frame metadata count disagree"
                )
            return hashes

        return self._single_flight(("framemd5", str(resolved)), run_framemd5)

    def get_artifact_sha256(
        self,
        root: Path,
        relative_path: str,
        *,
        inside_fn: Any,
        sha256_fn: Any,
    ) -> str:
        """Hash an in-dataset immutable artifact once per run."""

        def read_digest() -> str:
            path = inside_fn(root, relative_path)
            if not path.is_file():
                raise FileNotFoundError(relative_path)
            return "sha256:" + sha256_fn(path.read_bytes()).hexdigest()

        return self._single_flight(("artifact", str(relative_path)), read_digest)
