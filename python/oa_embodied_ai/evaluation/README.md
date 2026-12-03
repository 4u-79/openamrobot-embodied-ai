<!-- SPDX-License-Identifier: CC-BY-4.0 -->
# C11 offline evaluation and missing rollout evidence

`oa-c11-eval` consumes a strict checkpoint and reruns the same C10 gate with an
independent input manifest and reviewed policy. It loads all declared cameras
with the checkpoint preprocessing configuration, unnormalizes predictions back to
physical units (including `action_mode="delta"` reconstruction and
`state_history_steps` assembly), and supports receding-horizon `query_stride`
and `execution_delay_steps` latency compensation matching `ACTInferenceSession`.

Offline MAE/MSE, chunk-boundary discontinuity, phase-segmented MAE, visual
sensitivity, and safety-margin diagnostics are prediction metrics, never task
success. Short episodes with no chunk boundary measurement report `null` rather
than an invented zero.

```bash
oa-c11-eval --checkpoint /run/act_policy_last.pt --dataset-path /immutable/dataset \
  --input-manifest /reviewed/input-manifest.json --policy /reviewed/policy.json \
  --mode offline --output-report /fresh/evaluation.json
```

Same-snapshot evaluation requires the exact training input manifest and disjoint
held-out episode IDs. Missing or overlapping validation selection blocks; it never
falls back to training episodes. A distinct dataset ID uses its independently
gated selection; release owners must ensure external datasets do not duplicate
training data. `--allow-synthetic-eval` has only the narrow software-test semantics
described in the training guide. Gate failures exit 2 before model evaluation.

## `v0.4`–`v0.5` Diagnostics

- **Phase-segmented MAE (`phases`):** Segments ground-truth trajectories into
  `approach`, `grasp`, `transport`, and `release` using symmetric gripper
  openness transitions when `gripper_channel_indices` is configured (or `null`
  otherwise).
- **Visual sensitivity (`visual_sensitivity`):** Perturbs camera frames (never
  passing `images=None`) via `model.predict_physical()` to quantify visual
  grounding (`visual_sensitivity_ratio`, per-camera leave-one-out scores, and
  `copycat_warning` when `< 0.01`).
- **Safety-margin diagnostics (`safety_margins`):** Reports offline
  `joint_limit_violation_count`, `max_joint_limit_overshoot`,
  `max_predicted_step_delta`, `step_delta_exceedance_count`, and
  `mean_predicted_jerk` against configured bounds.
- **Model cards:** Offline evaluation writes `model_card.json` and
  `model_card.md` alongside the evaluation report with `closed_loop_rollouts: 0`.

No policy/environment rollout adapter is supplied. `--mode rollout` and `both`
return explicit `NOT_VERIFIED` evidence with zero executed rollouts, no success
count/rate/CI and CLI exit 2. `compute_wilson_ci` is a pure statistical helper
for externally obtained counts, not rollout evidence.

JSON and Markdown come from the same report object. Actual checkpoint bytes,
full dataset inventory, code hashes and installed dependency versions are recorded;
`lerobot` is `null` if absent. Every software report remains `NOT_VERIFIED_PHYSICAL`
and `production_acceptance: NOT_VERIFIED`, even for real-data offline evaluation.
No hardware or simulator acceptance is claimed.
