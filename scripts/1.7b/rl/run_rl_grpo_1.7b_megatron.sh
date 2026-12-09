#!/bin/bash
# =============================================================================
# RL (GRPO) — Qwen3-1.7B [math 域]  [单节点 8×H800, Megatron 后端]
# =============================================================================
# 参考: yy/.../sft2rl-node-4-0731-fipo/run-train.sh (Megatron GRPO+FIPO, 27B)
#       _exp/scripts/8gpu_0803/run_rl_9b_multinode_train.sh (Megatron GRPO+FIPO, 9B)
# 改为: 单节点 8 卡, Qwen3-1.7B, DAPO recipe (非 FIPO), TP=1 DP=8
#
# 模型: /tmp/Qwen3-1.7B (Qwen3ForCausalLM, 28层, hidden=2048, GQA 16Q/8KV)
# 数据: data/math/dapo_math_17k_grpo.jsonl (包内) (17398 条, DAPO 数学竞赛题)
#   格式: ms-swift messages + solution (ground truth), reward_funcs=accuracy
# 奖励: MathAccuracy (math_verify, 提取 \boxed{} 与 ground_truth 比对)
#
# 硬件: 单节点 8×H800 80G, NPROC=8
# 后端: megatron rlhf (mcore), TP=1, PP=1, DP=8, vLLM colocate
#
# DAPO recipe (与 4B 单节点/多节点脚本统一):
#   loss_type=dapo (token 级 loss), scale_rewards=none, dynamic_sample=true,
#   overlong_filter=true, rollout_importance_sampling_mode=token_truncate,
#   top_k=20, beta=0.0, epsilon_high=0.28
#
# Megatron 后端关键特性:
#   1. Megatron (mcore) 后端: 融合 kernel, 序列并行, 通信/计算 overlap
#      → 前向/反向比 HF transformers 快 ~1.5-2x
#   2. TP=1, DP=8: 1.7B 小模型单卡放得下, 全部 8 卡做数据并行, 最大化吞吐
#      (9B/27B 用 TP=8 因为模型大; 1.7B 不需要)
#   3. sleep_level=0: vLLM 永不 sleep, KV cache 常驻
#      → 消除 sleep/wake 开销 (transformers+sleep_level=1 时 step_time 19-66s 剧烈波动)
#      80GB 显存远超 1.7B 需求 (~3.4GB 权重), 完全可以同时容纳训练+vLLM
#   4. global_batch_size=256, micro_batch_size=2: 每步 256 completions, 32 unique prompts
#      → 更大批量, 更好 GPU 利用率, 更少通信开销
#   5. packing=false: 不打包, 按实际序列长度计算 (避免 12288 token 满序列 logits OOM)
#   6. overlap_grad_reduce + overlap_param_gather: 通信/计算 overlap
#   7. 无 optimizer CPU offload: 1.7B 优化器仅 ~14GB, 留在 GPU 避免 CPU 传输开销
#
# 显存预算 (per GPU, TP=1, sleep_level=0, 80GB):
#   vLLM (gpu_memory_utilization=0.25):          ~20 GB (权重 3.4G + KV cache ~16.6G)
#   训练权重 (bf16):                              ~3.4 GB
#   梯度 (bf16):                                 ~3.4 GB
#   优化器 (AdamW fp32 m+v, distributed):       ~6.8 GB (Zero 分片到 8 卡)
#   激活 (recompute uniform, 1层/checkpoint):    ~15-20 GB
#   合计:                                       ~49-54 GB / 80 GB ✓ (余量 ~26GB)
#   注: sleep_level=0 不释放 vLLM 显存, 需控制 vllm_gpu_memory_utilization 给训练留足空间
#   第一次尝试 util=0.4+micro_bs=4+recompute_layers=4 → OOM (反向需 12GB 仅剩 1.86GB)
#   修复: util 0.4→0.25, micro_bs 4→2, recompute_layers 4→1
#
# 用法:
#   bash scripts/1.7b/rl/run_rl_grpo_1.7b_megatron.sh
#
# 可选环境变量:
#   MODEL=...              # 覆盖模型路径 (默认 /tmp/Qwen3-1.7B)
#   GLOBAL_BATCH_SIZE=256  # 全局批次大小
#   MICRO_BATCH_SIZE=4     # 每卡微批次
#   MAX_LENGTH=12288        # 最大序列长度 (prompt + completion = 10240+2048)
#   MAX_COMP_LEN=10240      # 最大生成长度
# =============================================================================
set -e

# Megatron-LM 源码路径 (mcore-bridge 依赖), 需自行赋值
export MEGATRON_LM_PATH=${MEGATRON_LM_PATH:?"请先设置 MEGATRON_LM_PATH"}

# ---- 0. 实验标识 ----
DOMAIN=math
TODAY=$(date +"%Y%m%d")
MODE=rl_grpo_1.7b_${DOMAIN}_megatron${MODE_TAG:+_${MODE_TAG}}
export MGEORL_ROOT=${MGEORL_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}

# 基座模型根目录 (含 Qwen3-1.7B/4B/8B/14B/32B), 需自行赋值
export MGEORL_MODEL_ROOT=${MGEORL_MODEL_ROOT:?请先设置 MGEORL_MODEL_ROOT}
EXP_DIR=$MGEORL_ROOT/ckpt/${TODAY}/${MODE}
mkdir -p $EXP_DIR

# ---- 1. 环境配置 ----
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}
export NCCL_SOCKET_IFNAME=eth0
export NCCL_IB_DISABLE=0
export NCCL_TIMEOUT=1800
export ENCODE_TIMEOUT=300

# 本地缓存 (避免共享盘 NFS 竞争)
export HF_HOME=/tmp/hf_cache
export DATASETS_CACHE=/tmp/datasets_cache
export MODELSCOPE_CACHE=/tmp/modelscope_cache
export HUGGINGFACE_HUB_CACHE=/tmp/hf_cache
export HF_DATASETS_CACHE=/tmp/hf_datasets
export TRANSFORMERS_CACHE=/tmp/hf_models
mkdir -p $HF_HOME/datasets $DATASETS_CACHE $MODELSCOPE_CACHE $HUGGINGFACE_HUB_CACHE $HF_DATASETS_CACHE $TRANSFORMERS_CACHE

# pip 源 (内网镜像按需用 PIP_INDEX_URL 覆盖)
export PIP_INDEX_URL=${PIP_INDEX_URL:-https://pypi.org/simple}
export PIP_TRUSTED_HOST=${PIP_TRUSTED_HOST:-pypi.org}
export no_proxy="${no_proxy},${PIP_TRUSTED_HOST}"
export NO_PROXY="${NO_PROXY},${PIP_TRUSTED_HOST}"

time=$(date +"%Y%m%d_%H%M%S")
exec > ${EXP_DIR}/${time}-${MODE}.log 2>&1

# ---- 2. 依赖安装 ----
echo "================== Installing dependencies =================="
pip install weave -q 2>/dev/null || true
pip install "mcore-bridge==1.6.1" -q 2>/dev/null || true
pip install "megatron-core==0.16.1" -U -q 2>/dev/null || true
pip install "vllm==0.19.1" -U -q 2>/dev/null || true
pip install "transformers==5.9.0" -U -q 2>/dev/null || true
pip install "math_verify" -q 2>/dev/null || true
pip install "latex2sympy2_extended" -q 2>/dev/null || true

echo "==================ms-swift================"
cd "$MGEORL_ROOT/ms-swift"
pip install --upgrade pip -q 2>/dev/null || true
pip install -e . -q 2>/dev/null || true

# ---- 3. 路径 ----
# 模型: 优先用 /tmp 拷贝; 支持环境变量覆盖 (如用 SFT checkpoint 做 RL)
MODEL_SRC=${MODEL:-$MGEORL_MODEL_ROOT/Qwen3-1.7B}
if [ ! -d /tmp/Qwen3-1.7B ] && [[ "$MODEL_SRC" == "$MGEORL_MODEL_ROOT/Qwen3-1.7B" ]]; then
    echo "拷贝 Qwen3-1.7B 到 /tmp ..."
    cp -r "$MODEL_SRC" /tmp/Qwen3-1.7B
fi
if [ -z "${MODEL:-}" ]; then
    MODEL=/tmp/Qwen3-1.7B
else
    MODEL="$MODEL_SRC"
fi
DATASET=$MGEORL_ROOT/data/${DOMAIN}/dapo_math_17k_grpo.jsonl
OUTPUT_DIR=$EXP_DIR

[ -f "$DATASET" ] || { echo "❌ 数据集不存在: $DATASET"; exit 1; }
[ -d "$MEGATRON_LM_PATH" ] || { echo "❌ MEGATRON_LM_PATH 不存在: $MEGATRON_LM_PATH"; exit 1; }

echo "================== Megatron GRPO RL (Qwen3-1.7B ${DOMAIN}, single-node 8GPU) =================="
echo "model=$MODEL  dataset=$DATASET  output=$OUTPUT_DIR"
echo "MEGATRON_LM_PATH=$MEGATRON_LM_PATH"
cd "$MGEORL_ROOT/ms-swift"

# ---- 4. RL 训练 (Megatron 后端) ----
# 数据集分析 (dapo_math_17k, 17398 条):
#   prompt tokens: median=138, p95=248, p99=382, max=1545 (很短)
#   → max_prompt_length = max_length - max_completion_length = 12288 - 10240 = 2048
#     覆盖 100% prompt (max 1545 < 2048), 0% 截断
#   completions (训练中观测): mean=1512, max=4376 (远在 10240 限制内)
#
# 并行策略 (1.7B 小模型, 8×80GB):
#   TP=1: 1.7B 权重仅 3.4GB, 单卡放得下, 不需要张量并行
#   DP=8: 8 卡全部做数据并行, 最大化吞吐 (vs 9B/27B 用 TP=8)
#   PP=1, CP=1: 模型小, 不需要流水线/上下文并行
#
# 批次:
#   global_batch_size=256, micro_batch_size=2, DP=8
#   → gradient_accumulation = 256 / (2 × 8) = 16
#   → generation_batch_size = 256 (256 completions per vLLM rollout)
#   → 256 / num_generations(8) = 32 unique prompts per generation
#   → 17398 / 32 = ~544 steps/epoch
#
# vLLM (colocate, sleep_level=0):
#   - sleep_level=0: vLLM 永不 sleep, KV cache 常驻 20GB
#     消除 sleep/wake 开销 (transformers+sleep_level=1 时 step_time 19-66s 波动)
#   - vllm_tensor_parallel_size=1: 每卡独立 vLLM 引擎, 256/8=32 completions/卡
#   - vllm_gpu_memory_utilization=0.25: 25%×80GB=20GB 给 vLLM (权重+KV cache)
#   - prefix_caching=true (默认): 同一 prompt 的 8 个 generation 共享 prompt KV cache
#
# 速度优化:
#   - overlap_grad_reduce: 梯度 all-reduce 与反向计算 overlap
#   - overlap_param_gather: 参数 gather 与前向计算 overlap
#   - packing=false: 不打包, 按实际序列长度计算 (避免 12288 token 满序列 logits OOM)
#   - recompute full+uniform: 激活重计算, 节省显存 (1层/checkpoint, 28层→28组最省显存)
#   - attention_backend=flash: Flash Attention
#   - 无 optimizer CPU offload: 1.7B 优化器仅 14GB, 留 GPU 避免 CPU 传输
NPROC=${NPROC:-8}
PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7} \
NPROC_PER_NODE=$NPROC \
megatron rlhf \
    --rlhf_type grpo \
    --loss_type dapo \
    --importance_sampling_level token \
    --model $MODEL \
    --model_type qwen3 \
    --template qwen3 \
    --enable_thinking false \
    --dataset "$DATASET" \
    --output_dir $OUTPUT_DIR \
    --reward_funcs accuracy \
    --beta 0.0 \
    --epsilon 0.2 \
    --epsilon_high 0.28 \
    --scale_rewards none \
    --rollout_importance_sampling_mode token_truncate \
    --rollout_importance_sampling_threshold 2.0 \
    --overlong_filter true \
    --num_generations ${NUM_GENERATIONS:-8} \
    --max_length ${MAX_LENGTH:-12288} \
    --max_completion_length ${MAX_COMP_LEN:-10240} \
    --temperature 1.0 \
    --top_p 1.0 \
    --top_k 20 \
    --global_batch_size ${GLOBAL_BATCH_SIZE:-256} \
    --micro_batch_size ${MICRO_BATCH_SIZE:-2} \
    --steps_per_generation 1 \
    --num_train_epochs 1 \
    --lr 1e-6 \
    --lr_decay_style constant \
    --min_lr 1e-6 \
    --bf16 true \
    --tuner_type full \
    --freeze_llm false \
    --finetune true \
    --tensor_model_parallel_size 1 \
    --pipeline_model_parallel_size 1 \
    --context_parallel_size 1 \
    --sequence_parallel false \
    --use_vllm true \
    --vllm_mode colocate \
    --vllm_gpu_memory_utilization ${VLLM_MEM_UTIL:-0.25} \
    --vllm_tensor_parallel_size 1 \
    --vllm_max_model_len ${VLLM_MAX_LEN:-12288} \
    --sleep_level 0 \
    --recompute_granularity full \
    --recompute_method uniform \
    --recompute_num_layers 1 \
    --packing false \
    --attention_backend flash \
    --overlap_grad_reduce true \
    --overlap_param_gather true \
    --truncation_strategy left \
    --dynamic_sample true \
    --torch_dtype bfloat16 \
    --logging_steps 1 \
    --save_steps ${SAVE_STEPS:-100} \
    --save_total_limit 3 \
    --save_safetensors true \
    --no_save_optim false \
    --no_save_rng false \
    --dataloader_num_workers 8 \
    --dataset_num_proc 8 \
    --log_completions true \
    --report_to tensorboard

echo "Megatron RL training finished. ckpt at $OUTPUT_DIR"
# Megatron 保存到 $OUTPUT_DIR/v{N}-{timestamp}/checkpoint-{step}
LATEST=$(ls -d $OUTPUT_DIR/v[0-9]*/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1)
if [ -z "$LATEST" ]; then
    LATEST=$(ls -d $OUTPUT_DIR/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1)
fi
echo "1.7B-RL-GRPO (Megatron) checkpoint: $LATEST"
echo "$LATEST" > $EXP_DIR/latest_ckpt.txt
