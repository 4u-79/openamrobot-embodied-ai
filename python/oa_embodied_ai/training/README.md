<!-- SPDX-License-Identifier: CC-BY-4.0 -->
# C11 experimental custom visual imitation (`v0.2`–`v0.5`)

This is a custom ACT-like CVAE/ResNet18/Transformer implementation. It does not
execute upstream LeRobot ACT. Native metadata/media are read directly; upstream
LeRobot compatibility and any validated release remain `NOT_VERIFIED`.

Install from repository root with `python -m pip install -e 'python[test,native,training]'`
and provide ffmpeg/ffprobe. No ROS, simulator, GPU or robot is needed for tests.
The CPU-only CI uses PyTorch's CPU package index. Dependency constraints are
experimental software requirements, not an approved production release policy.

## Pre-Flight C10 Gate & Snapshot Integrity

Training requires a reviewed C10 policy and independently supplied input manifest:

```bash
oa-c11-train --dataset-path /immutable/dataset --policy /reviewed/policy.json \
  --input-manifest /reviewed/input-manifest.json --config /reviewed/training.yaml \
  --output-dir /fresh/output
```

The manifest is external to the dataset, contains `manifest_version: 1`, exact
`dataset_id`, `dataset_revision`, `episode_indices`, `profile`, `data_origin`
(actual or synthetic), nonempty `evidence`, `policy_sha256` (hex digest) and
`files_sha256` (every relative file path mapped to its full hex digest).
Release/recording owners provide identity/origin/policy bindings for actual data.
Do not derive them from a QA report or use a synthetic manifest for a recording.

C11 verifies the complete snapshot, copies it privately, invokes `check_dataset`
with that policy and selection, then calls canonical `training_readiness` with
independent expected identity. Missing, contradictory, stale or incomplete QA
blocks with exit 2. Registry quality labels cannot substitute. `--qa-report`,
if explicitly supplied, is only an exact comparison with fresh QA; no report
is discovered automatically. Output must be fresh and outside the dataset.

`--allow-synthetic-eval` permits software testing only when ALL diagnostics pass
except `C10_REAL_EPISODE`, which must say synthetic/`NOT_VERIFIED` for every selected
episode. Raw C10 readiness remains false, exit 2 and `NOT_VERIFIED`. `--smoke-test`
forces CPU, two epochs and at most two batches per training/validation epoch.
`--overfit-single-episode` runs a 1-episode sanity check explicitly flagged
`is_overfit_sanity_check: true` and `NOT_VERIFIED_PHYSICAL`.

## Profiles, Cameras & Kinematics

Four canonical camera keys in order: `head`, `base`, `camera_wrist_left`,
`camera_wrist_right` (each prefixed `observation.images.`), or a declared
ordered subset via `expected_camera_keys`/`camera_keys`. No camera alias,
missing-video zero substitute, or state-only fallback exists. Native `data_path`,
`video_path`, shared-file episode IDs and video segment offsets drive loading.
Profiles require exact names/dimensions; no padding, truncation, unit coercion or
lift action is introduced. See [the mapping](../../../docs/c10/robot-profile-compatibility-v1.md).

## `v0.2`–`v0.5` Capabilities

- **`v0.2` Convergence & Hygiene (`config.py`, `dataset.py`, `model.py`, `ema.py`, `cli.py`):**
  - Training-split-only Z-score normalization (`normalize_inputs`, `normalize_actions`, `norm_eps`) with zero-variance clamping (`std < norm_eps` → `1.0`) stored inside registered model buffers.
  - Linear LR warmup + cosine decay (`warmup_steps`, `lr_schedule`, `min_lr_ratio`), global gradient clipping (`grad_clip_norm`), KL weight warm-in (`kl_warmup_epochs`), `ModelEMA` (`ema_decay`), prior-only (`z = 0`) best validation checkpointing (`act_policy_best.pt`), `control_hz` / `chunk_duration_sec` validation, strict `is_pad` masking, and idle-frame downweighting (`min_motion_threshold`, `idle_frame_weight`).
- **`v0.3` Perception, Kinematics & Anti-Overfitting (`augment.py`, `kinematics.py`):**
  - Optional pretrained ResNet-18 (`pretrained_backbone`, `backbone_lr_scale`, `freeze_backbone_bn`, `image_imagenet_norm`).
  - Asymmetry-safe pure-PyTorch augmentations (`aug_photometric`, `aug_crop_ratio`, `aug_random_erasing_prob`, `view_dropout_prob`) with horizontal flips strictly prohibited (`ALLOW_HORIZONTAL_FLIP = False`) to preserve mirrored L/R gripper signs (`+0.7854` Left / `-0.7854` Right).
  - Short proprioceptive history (`state_history_steps`) with anti-copycat noise/dropout (`state_noise_std`, `state_dropout_prob`), gripper loss weighting (`gripper_channel_indices`, `gripper_loss_weight`), `action_mode` (`"absolute"` or `"delta"`), second-order jerk smoothness penalty (`jerk_loss_weight`), and optional nominal differentiable FK/bimanual coupling loss (`fk_loss_weight`, `bimanual_coupling_weight`).
- **`v0.4` Virtual AI Gym Support (`configs/c11_act_mujoco_gym.yaml`, `evidence.py`, `python/tools/benchmark_upstream_lerobot.py`):**
  - Modular `ActionHead` abstraction (`CVAETransformerActionHead`, reserved `"flow_matching"` slot) with backward-compatible legacy checkpoint key remapping.
  - Auto-generated `model_card.json` and `model_card.md` with provenance, split summary, and explicit `NOT_VERIFIED_PHYSICAL` boundaries.
  - Decoupled optional upstream `lerobot` parity benchmark (`benchmark_upstream_lerobot.py`) keeping `lerobot` outside `python/pyproject.toml`.
- **`v0.5` Edge Runtime Prep (`runtime.py`, `action_guard.py`, `python/tools/export_c11_policy.py`):**
  - `ACTInferenceSession` with SHA-256 checkpoint verification, `query_stride`, `cache_backbone_features`, and `execution_delay_steps` latency compensation.
  - `BoundedActionFilter`: **software functional guard only** (`SOFTWARE_GUARD_ONLY = True`, `SAFETY_CERTIFIED = False`, `policy_output_enabled=False` default OFF). It is **NOT** a safety function, does **NOT** replace hardware E-stop, SAFE-bus relays, or STM32 watchdogs, and does **NOT** authorize physical actuation.
  - TorchScript (and optional ONNX) export + numerical parity verification + latency profiling via `export_c11_policy.py`.

All software summaries, model cards, exports, and runtime outputs remain
`NOT_VERIFIED_PHYSICAL` with `production_acceptance: NOT_VERIFIED` and `0` executed
closed-loop rollouts. A bounded, honest synthetic evidence bundle can be generated
from the source tree:

```bash
python python/tools/run_c11_smoke.py --output-dir .verification/fresh-c11-smoke
```
