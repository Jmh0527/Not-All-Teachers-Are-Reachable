# Overlap and KL Reachability Probe

This directory implements the offline probe used in the paper. It compares the student's next-token distribution `p` with the reference distribution `q` at fixed positions on the student's own rollouts.

## Metrics

| Metric | Definition | Interpretation |
| --- | --- | --- |
| `overlap@k` | `E_t[ \|top-k(p_t) ∩ top-k(q_t)\| / k ]` | The fraction of top-k tokens shared by the two distributions. The paper reports k = 16, and the probe also records k = 4 and 64. |
| `KL(p‖q)` | `E_t[ D_KL(p_t ‖ q_t) ]` | Divergence between the full token distributions, reported in nats per token. |

High overlap with high KL indicates that the two distributions agree on the most probable tokens while assigning different probabilities to them. Strong fits can reach an overlap ratio around 0.97 or higher and KL around 0.003 or lower.

## Measurement protocol

The constants are defined at the top of [overlap_core.py](overlap_core.py). Use these settings to compare with the paper.

```text
Rollouts          temperature=1.0 / top_k=20 / top_p=1.0 / seed=42 / enable_thinking=False
Length limits     MAX_NEW = MAX_PREFIX = 8192
Probe positions   Every 64 tokens starting at position 16, counted across prompt and completion
Overlap filter    Keep positions where at most 25% of q's top 64 tie at rank 64
KL computation    Compute in log space to avoid underflow in low-probability tokens
```

The result files record three versions of overlap.

- `overlap_tie` is the **primary metric**. It filters positions with extensive ties at the top-64 cutoff.
- `overlap` uses the strict floor filter. It keeps positions where none of the reference's top 64 tokens are at or below `floor_eps`.
- `overlap_all` includes every probed position.

## Reference distributions

| `Q_KIND` | Distribution `q` | Paper setting |
| --- | --- | --- |
| `teacher` | A single teacher model | Same-pipeline RL teacher or larger same-family teacher |
| `egeo` | `log q = (1−λ)·log q1 + λ·log q2 − log Z_λ` | Geometric mixture teacher. Weights between 0 and 1 interpolate, and weights just above 1 give mild extrapolation. |
| `logmix` | `log q = log_softmax((1−w)·logit1 + w·logit2)` | Unrouted geometric mixture with equal weights (w = 0.5) |
| `probmix` | `log q = logaddexp(log q1 + log(1−w), log q2 + log w)` | Unrouted arithmetic mixture with equal weights (w = 0.5) |

The `egeo` and `logmix` modes share the same implementation for weighting and normalizing endpoint logits. The `probmix` mode averages endpoint probabilities.

## Usage

Run the full checkpoint trajectory on one eight-GPU node.

```bash
export NAME=my_traj
export RUN_DIR=/path/to/final_ckpt_new/my_traj       # Contains checkpoint-<step> directories
export INIT_MODEL=/path/to/models/Qwen3-4B         # Initial model for s000
export DATA=/path/to/train_mathcode_34k.jsonl        # Each row has an opd_teacher tag
export TEACHER_MATH=/path/to/4B_rl/checkpoint-543
export TEACHER_CODE=/path/to/4b_rl_code/checkpoint-543

bash scripts/tools/run_overlap_probe.sh
```

By default, GPUs 0–3 generate checkpoint rollouts in parallel. Each checkpoint's rollouts are generated once and reused for both domains. GPU 4 evaluates the student, and GPU 5 evaluates the reference, loading the math and code teachers in turn. Rerun the launcher to resume from existing outputs.

You can also run individual steps.

```bash
python3 scripts/tools/probe_overlap.py --list
python3 scripts/tools/probe_overlap.py --gen 100 --gpu 0
python3 scripts/tools/probe_overlap.py --probe 100 --gpu 4 --gpu-q 5
python3 scripts/tools/probe_overlap.py --summarize
```

The `--list` option prints the environment variables used by the probe.

| Variable | Purpose |
| --- | --- |
| `NAME` / `RUN_DIR` / `INIT_MODEL` | Run identifier, checkpoint directory, and initial model. |
| `DATA` | Tagged JSONL dataset used to generate rollouts. |
| `TEACHER_MATH` / `TEACHER_CODE` | Domain-specific teachers for `Q_KIND=teacher`. |
| `Q_KIND` / `Q1` / `Q2` / `LAMBDA` / `W` | Reference type, endpoints, and mixture weight. Use `LAMBDA` for `egeo` and `W` for `logmix` or `probmix`. |
| `STEPS` / `DOMAINS` / `N_PER_DOMAIN` | Checkpoints, domains, and number of prompts per domain. |
| `OUT_DIR` | Output directory. The launcher defaults to `scripts/tools/overlap_out/`. |
| `GEN_GPUS` / `PROBE_GPU` / `PROBE_GPU_Q` | GPU assignments for rollout generation, student evaluation, and reference evaluation. |
| `PYTHON` | Python interpreter used by the launcher, which defaults to `python3`. |

## Outputs

```text
<OUT_DIR>/
├── ctx_<NAME>/<NAME>_s<step>.json          Rollouts for one checkpoint, shared across domains
├── out_<NAME>/<NAME>_s<step>_<domain>.json
│                                           Summary and per-context metrics for one checkpoint and domain
└── TRACE_<NAME>.md                         Summary tables for overlap@16 and KL
```

Each result's `summary` also includes student and reference entropy `H(p)` and `H(q)`, their absolute difference `|ΔH|`, `KL(q‖p)`, `p_mass_in_q_top16`, and `kept_frac_tie`. A low `kept_frac_tie` means many positions were excluded due to ties.

## GPU memory and runtime

The student and reference typically use one GPU each. An 8B model fits on one H800 with an 8,192-token context. For reference models of 14B or larger, set `PROBE_GPU_Q=5,6` to shard the model across the specified GPUs using `max_memory`. Probing 24 rollouts of around 8,000 tokens each takes on the order of minutes on an H800. Rollout generation accounts for most of the runtime and runs on four workers in parallel by default.

## Training-time monitoring

The [training monitor](../../ms-swift/swift/rlhf_trainers/egeo_monitor.py) logs related metrics with its own sampling settings. These metrics are used for monitoring. The paper's reported values come from the offline probe.