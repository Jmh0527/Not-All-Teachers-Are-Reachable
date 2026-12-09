# Not All Teachers Are Reachable: A Statistical Manifold View of On-Policy Distillation

<p align="center">
  <a href="https://arxiv.org/abs/2612.11322"><img height="56" alt="arXiv: 2612.11322" src="https://img.shields.io/badge/arXiv-2612.11322-B31B1B?style=flat&amp;logo=arxiv&amp;logoColor=white"></a>
  <a href="https://huggingface.co/Suzally/Not-All-Teachers-Are-Reachable"><img height="56" alt="Hugging Face" src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-FFC107?style=flat"></a>
  <a href="https://jmh0527.github.io/Not-All-Teachers-Are-Reachable/"><img height="56" alt="Project page" src="https://img.shields.io/badge/Project%20Page-14618F?style=flat&amp;logo=readthedocs&amp;logoColor=white"></a>
</p>

Code for studying which teacher output distributions a student can reach through on-policy distillation (OPD). We use the student's **statistical manifold** to analyze single-teacher OPD, geometric mixtures, and multi-teacher distillation.

<p align="center">
  <img width="660" alt="Four teacher settings on the student manifold, showing the same-pipeline RL teacher, the projection of a larger same-family teacher, the geometric mixture teacher, and two domain-routed RL teachers." src="figures/fig1_motivation_readme.png">
</p>

## Key findings

1. **Same-pipeline RL teachers are reachable by construction, the larger same-family teachers are hard to reach.** Qwen3-1.7B distilled from its own RL model reaches a final top-16 overlap ratio of **0.9816** and KL divergence of **0.0016**. With Qwen3-4B-RL and Qwen3-8B-RL as teachers, overlap plateaus near **0.75**, with final KL values of **0.2907** and **0.1665**, respectively. With the same-pipeline teacher, distributional fit improves sharply in the first 50 steps. The final student nearly matches its own RL teacher's average math accuracy. [Training curves](figures/fig2_offmanifold.png)
2. **Geometric mixtures remain approximately reachable.** Students closely fit normalized geometric mixtures of their pre-RL and same-pipeline RL output distributions, including mild extrapolations. Across three Qwen3 sizes and five mixture weights from 0.8 to 1.2, final overlap ratios range from **0.9612 to 0.9829** and KL from **0.0013 to 0.0034**. Mild extrapolation (&lambda; = 1.2) improves average math accuracy over the corresponding RL model at all three sizes. [Training curves](figures/fig3_converge.png)
3. **Domain routing gives the closer fit in multi-teacher OPD than unrouted mixture teachers.** With the same math and code RL teachers, routing each prompt to its domain's teacher yields a closer fit to each specialist than distilling without routing from a mixture of their output distributions. ExOPD achieves the highest overall benchmark accuracy, followed by MOPD, GeoMix, and ProbMix. [Training curves](figures/fig4_mopd.png)

## Repository layout

| Path | Contents |
| --- | --- |
| [`scripts/1.7b/`](scripts/1.7b/), [`scripts/4b/`](scripts/4b/), [`scripts/8b/`](scripts/8b/) | GRPO and OPD training launchers by model size |
| [`scripts/4b/opd-rl/`](scripts/4b/opd-rl/) | Launchers for MOPD, ExOPD, GeoMix, and ProbMix |
| [`scripts/tools/`](scripts/tools/) | Offline overlap and KL probes |
| [`data/`](data/) | Math data converter and code dataset documentation |
| `figures/` | Paper figures and training curves |
| [`ms-swift/`](ms-swift/) | Modified training backend |

## Setup


<details>
<summary><strong>Install dependencies</strong></summary>

```bash
cd ms-swift
pip install -e ".[rlhf]"
pip install -e ".[megatron]"
sh requirements/install_all.sh --megatron-extra
cd ..
```

</details>

<details>
<summary><strong>Prepare training data</strong></summary>

**Math.** Download [`dapo_math_17k_grpo.jsonl`](https://huggingface.co/Suzally/Not-All-Teachers-Are-Reachable/resolve/main/data/math/dapo_math_17k_grpo.jsonl) to `data/math/`. To regenerate it, place the source Parquet at `data/math/dapo_math_17k/data/train-00000-of-00001.parquet` and run `python data/math/make_grpo_jsonl.py --write` with `pyarrow` installed.

**Code.** Download [`code_17k_grpo_meta.jsonl`](https://huggingface.co/Suzally/Not-All-Teachers-Are-Reachable/resolve/main/data/code/code_17k_grpo_meta.jsonl) to `data/code/`. Combine it with the math JSONL in `data/mathcode/train_mathcode_34k.jsonl`, using `opd_teacher` values of `math` and `code` for their respective rows. See the [code data guide](data/code/README.md) for sources, fields, and grading.

</details>

## Experiments

<details>
<summary><strong>1. Train the RL teachers with GRPO</strong></summary>

For multi-node math RL, use **four nodes with eight H800 GPUs per node**. List one `<ip> slots=8` entry per line, with the master first. Use the same model and Megatron-LM paths on each node. Run the launchers from the master, one model at a time.

```bash
export MGEORL_MODEL_ROOT=/path/to/models   # Contains the Qwen3 model directories
export MEGATRON_LM_PATH=/path/to/Megatron-LM
export TASK_HOST_FILE=/path/to/h800-hostfile

# Four nodes, eight H800 GPUs per node
bash scripts/4b/rl/run_rl_grpo_4b_multinode.sh
bash scripts/8b/rl/run_rl_grpo_8b_multinode.sh

# The released 1.7B launcher uses one eight-GPU node
bash scripts/1.7b/rl/run_rl_grpo_1.7b_megatron.sh
```

The math RL launchers use DAPO-Math-17k. For Section 7, also provide a Qwen3-4B code RL checkpoint trained with executable-test rewards. See the [code data and reward specification](data/code/README.md).

</details>

<details>
<summary><strong>2. Single-teacher OPD (Section 5)</strong></summary>

Use the same Qwen3-1.7B pre-RL student for all three runs. At mixture weight 1.0, the distillation signal comes entirely from the supplied RL teacher. Keep the model and Megatron-LM paths from the RL commands above, then set the checkpoint root and point each run to its teacher.

```bash
export MGEORL_CKPT_ROOT=/path/to/checkpoints   # Contains final_ckpt/

RL_CKPT="$MGEORL_CKPT_ROOT/final_ckpt/1.7B_rl/checkpoint-543" bash scripts/1.7b/run_egeo1_0_1.7b_train.sh
RL_CKPT="$MGEORL_CKPT_ROOT/final_ckpt/4B_rl/checkpoint-543"   bash scripts/1.7b/run_egeo1_0_1.7b_train.sh
RL_CKPT="$MGEORL_CKPT_ROOT/final_ckpt/8B_rl"                 bash scripts/1.7b/run_egeo1_0_1.7b_train.sh
```

Each run uses the same experiment name. Save the archived checkpoint and logs under a teacher-specific name before starting the next run.

</details>

<details>
<summary><strong>3. Geometric mixture OPD (Section 6)</strong></summary>

Distill from the geometric mixture of each pre-RL model and its same-pipeline math RL model. Place the corresponding RL checkpoints at the default paths expected by the launchers under `$MGEORL_CKPT_ROOT/final_ckpt/`. The sweep covers three student sizes and five mixture weights.

```bash
for model in 1.7b 4b 8b; do
  for weight in 0_8 0_9 1_0 1_1 1_2; do
    bash "scripts/$model/run_egeo${weight}_${model}_train.sh" || exit 1
  done
done
```

Each launcher reserves two GPUs to serve the frozen endpoints and six to train the student. The sampled-token advantage uses the weighted sum of endpoint log-probabilities minus the student's log-probability. Checkpoints and logs are archived under `final_ckpt_new/`.

</details>

<details>
<summary><strong>4. Multi-teacher OPD (Section 7)</strong></summary>

All four runs start from the same pre-RL Qwen3-4B model and use the same math and code RL teachers. Use the model and Megatron-LM paths, checkpoint root, and hostfile from the preceding commands. The launchers require the code teacher's Python dependencies, including an importable `pyext.RuntimeModule`.

```bash
export MATH_TEACHER="$MGEORL_CKPT_ROOT/final_ckpt/4B_rl/checkpoint-543"
export CODE_TEACHER=/path/to/code-rl-checkpoint
```

Run one launcher at a time from the master node. Each launcher starts its teacher services, then trains on the nodes listed in the hostfile. Checkpoints are written under `$MGEORL_CKPT_ROOT/ckpt/`.

| Method | Training target |
| --- | --- |
| MOPD | The RL teacher assigned to each prompt's domain. |
| ExOPD | A geometric extrapolation beyond the assigned RL teacher from the frozen pre-RL model (λ = 1.2). |
| GeoMix | The equal-weight average of the two teachers' token log-probabilities. |
| ProbMix | The log-probability of the equal-weight arithmetic mixture of the two teacher distributions. |

```bash
# MOPD
bash scripts/4b/opd-rl/run_mopd_4b_mathcode_multinode.sh

# ExOPD (lambda = 1.2)
bash scripts/4b/opd-rl/run_exopd12_4b_mathcode_multinode.sh

# GeoMix
TEACHER_MIX_WEIGHT=0.5 bash scripts/4b/opd-rl/run_logmix_4b_mathcode_multinode.sh

# ProbMix
TEACHER_MIX_WEIGHT=0.5 bash scripts/4b/opd-rl/run_probmix_4b_mathcode_multinode.sh
```

The launchers use six training GPUs per node. The master serves the math and code teachers on GPUs 0 and 1, respectively. For ExOPD, the frozen pre-RL model shares GPU 1 with the code teacher by default.

</details>

<details>
<summary><strong>5. Measuring reachability</strong></summary>

The offline probe measures top-16 overlap and full-vocabulary `KL(p‖q)` between the student and reference distributions at sampled positions on the student's rollouts.

```bash
export NAME=my_traj
export RUN_DIR=/path/to/final_ckpt_new/my_traj
export INIT_MODEL=/path/to/models/Qwen3-4B
export DATA=/path/to/train_mathcode_34k.jsonl
export TEACHER_MATH=/path/to/4B_rl/checkpoint-543
export TEACHER_CODE=/path/to/4b_rl_code/checkpoint-543

bash scripts/tools/run_overlap_probe.sh
```

The probe covers four teacher-side targets through one code path: a single teacher model, a geometric mixture at any weight, an unrouted log-space mixture, and an unrouted probability-space mixture. See the [tools guide](scripts/tools/README.md) for the measurement protocol, the memory layout, and the output format.

</details>

## Citation

```bibtex
@misc{jing2026notallteachers,
  title         = {Not All Teachers Are Reachable: A Statistical Manifold View of On-Policy Distillation},
  author        = {Jing, Mohan and Yang, Yue and Zhang, Kaili and Tang, Bo and Liu, Tao and Li, Weiqing},
  year          = {2026},
  eprint        = {2612.11322},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.11322}
}
```

## License

The repository is released under the [Apache License 2.0](LICENSE). The modified [ms-swift](https://github.com/modelscope/ms-swift) code retains its upstream license and copyright notices. Models and datasets are subject to their respective licenses.
