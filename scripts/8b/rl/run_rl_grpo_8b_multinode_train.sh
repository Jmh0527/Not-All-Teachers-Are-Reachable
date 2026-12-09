#!/bin/bash
# =============================================================================
# RL (GRPO) — Qwen3-8B [math 域]  [4 节点 × 8×H800, Megatron 后端] — Train Script
# =============================================================================
# 由 launcher (run_rl_grpo_8b_multinode.sh) 通过 ssh 在每个节点上拉起, 传入位置参数:
#   $1=NNODES  $2=NODE_RANK  $3=MASTER_ADDR  $4=MASTER_PORT
#
# 训练完成后, 本脚本写出 $EXP_DIR/latest_ckpt.txt (最新 checkpoint 路径).
# launcher (run_rl_grpo_8b_multinode.sh) 在 master 训练结束后读取该文件,
# 在 master 节点 DP=8 自动评测.
#
# 参考:
#   27B run-train.sh  (TP=8, sleep_level=1, offload_optimizer, 4节点, 已验证可跑)
#   4B  multinode_train (TP=1, sleep_level=0, 4节点, 已验证可跑)
#
# swift 版本: 4.4.1 (本包统一版本)
#   ⚠️ 差异记录: 论文里的 8B-RL 基线当时实际是在 ms-swift 4.3.0 + mcore-bridge 1.3.0
#   下跑出来的 (与 27B 一致). 本包为了"统一 4.4.1"把路径与依赖 pin 改到 4.4.1 +
#   mcore-bridge 1.6.1 (与 1.7B/4B RL 脚本一致). 若要逐位复现原基线权重, 需改回
#   4.3.0 + 1.3.0. 训练超参与 DAPO recipe 未作任何改动.
#
# 模型: Qwen3-8B (Qwen3ForCausalLM, 36层, hidden=4096, GQA 32Q/8KV, 不 tie embeddings)
# 数据: dapo_math_17k_grpo.jsonl (17398 条, DAPO 数学竞赛题)
#   格式: ms-swift messages + solution (ground truth), reward_funcs=accuracy
# 奖励: MathAccuracy (math_verify, 提取 \boxed{} 与 ground_truth 比对)
#
# 硬件: 4 节点 × 8×H800 80G = 32 卡
# 后端: megatron rlhf (mcore), TP=8, PP=1, DP=4, vLLM colocate (vllm_TP=8)
#
# ======================= 关键设计: 为什么用 TP=8 =======================
# 8B 权重 bf16 ~16GB. TP=1 时每卡持有完整模型 + fp32 master params + fp32 grads
# = 16+32+32 = 80GB, vLLM 无显存可用 → OOM.
# TP=8 后每卡仅 8B/8=1B 参数, 显存充裕 (见下方预算).
#
# TP=8 同时规避了 vLLM logprobs KeyError bug:
#   vLLM 0.19.1 external_launcher 模式下, 每节点若有 >1 个 TP group,
#   非首 TP group 的 logprobs/token_ids 对齐错误.
#   TP=8 → 每节点 1 个 TP group → 无多 group 问题 (与 27B 一致).
#
# 主要训练参数与 4B multinode 保持一致:
#   sleep_level=0, 无 offload_optimizer, 无 optimizer_cpu_offload,
#   vllm_gpu_memory_utilization=0.2, packing=false, micro_batch_size=1,
#   top_k=20, recompute_num_layers=1, DAPO recipe (见下方注释)
# 唯一因 TP=8 而必须变化的: TP=8, vllm_TP=8, sequence_parallel=true, DP=4
#
# 显存预算 (per GPU, TP=8, sleep_level=0, 80GB):
#   vLLM (gpu_memory_utilization=0.2):            ~16 GB (权重 2G + KV cache ~14G)
#   训练权重 (bf16, TP=8):                         ~2 GB (8B×2/8)
#   fp32 master params (distributed optimizer):   ~4 GB (8B×4/8)
#   fp32 grads:                                   ~4 GB (8B×4/8)
#   fp32 exp_avg + exp_avg_sq (AdamW m,v):        ~8 GB (8B×4/8 ×2)
#   激活 (recompute uniform, 1层/checkpoint):     ~10-15 GB
#   合计:                                         ~44-49 GB / 80 GB ✓ 充裕
#
# 批次:
#   world_size=32, TP=8, DP=4
#   global_batch_size=256, micro_batch_size=1
#   → gradient_accumulation = 256 / (1 × 4) = 64
#   → generation_batch_size = 256 (256 completions per vLLM rollout)
#   → 256 / num_generations(8) = 32 unique prompts per generation
#   → 17398 / 32 = ~544 steps/epoch
#
# 批次约束检查:
#   world_size=32, TP=8, DP=4
#   vllm_TP=8: world_size(32) % 8 == 0 ✓
#   rollout_group_size = TP*PP*CP = 8, global_batch_size(256) % 8 == 0 ✓
#   global_batch_size(256) % num_generations(8) == 0 ✓
#   gradient_accumulation = 256 / (micro_bs(1) × DP(4)) = 64
#
# ================== DAPO recipe (与 4B 一致) ==================
# loss_type=dapo, beta=0.0, epsilon=0.2, epsilon_high=0.28, scale_rewards=none,
# dynamic_sample=true, overlong_filter=true,
# rollout_importance_sampling_mode=token_truncate, rollout_importance_sampling_threshold=2.0,
# top_k=20, packing=false, micro_batch_size=1
#
# ================== 长度奖励 (抗长度膨胀) ==================
# 问题: 仅用 accuracy 奖励时, 模型倾向生成冗长回复, 大量样本撞到 max_completion_length
#   被截断, 再被 overlong_filter 丢弃 → 这些样本零训练信号 (长度膨胀).
#   实测 8B 无长度惩罚训练: mean_length 从 ~2.4K 膨胀到 ~7.8K, 末期 93% 的 batch
#   有样本撞 10240 上限, 但 accuracy 在 mean_length >6K 后几乎停滞 → 长度膨胀无收益.
# 解决: accuracy (主奖励) + capped_soft_overlong (自定义长度惩罚, via external_plugins):
#   1) accuracy: MathAccuracy 正确性奖励, 作为唯一的主奖励信号.
#   2) capped_soft_overlong (基于 https://arxiv.org/abs/2503.14476, 自定义插件):
#      软性截断惩罚. 当长度进入 [soft_max_length - soft_cache_length, soft_max_length] 区间时,
#      给予平滑负奖励 (0→-1). 与 swift 内置 soft_overlong 的区别:
#      超过 soft_max_length 后惩罚封顶在 -1.0 (内置版本会继续加深, 如 10240 处达 -2.0).
#      → 减少撞 max_completion_length 被截断的样本数 → overlong_filter 丢弃的样本减少.
#   reward_weights: accuracy 1.0 + capped_soft_overlong 0.5 (辅助, 避免过度压制).
#   soft_max_length=8192, soft_cache_length=2048: 惩罚区间 [6144, 8192], max_completion_length=10240.
#   参数依据: 8B 训练日志显示 accuracy 在 mean_length≈6K 后停滞, 惩罚区间 [6144,8192]
#   覆盖了膨胀分布的主体, 8192 满惩罚点后到 10240 硬截断仍有 2048 tokens 缓冲.
# ==============================================================================
set -e

# Megatron-LM 源码路径 (mcore-bridge 依赖), 需自行赋值
export MEGATRON_LM_PATH=${MEGATRON_LM_PATH:?"请先设置 MEGATRON_LM_PATH"}

# ---- 0. 分布式参数 (由 launcher 传入) ----------------------------------------
NNODES=${1:?usage: $0 NNODES NODE_RANK MASTER_ADDR MASTER_PORT}
NODE_RANK=${2:?missing NODE_RANK}
MASTER_ADDR=${3:?missing MASTER_ADDR}
MASTER_PORT=${4:?missing MASTER_PORT}

# ---- 1. 实验标识 -------------------------------------------------------------
DOMAIN=math
TODAY=$(date +"%Y%m%d")
MODE=rl_grpo_8b_${DOMAIN}_megatron
export MGEORL_ROOT=${MGEORL_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}

# 基座模型根目录 (含 Qwen3-1.7B/4B/8B/14B/32B), 需自行赋值
export MGEORL_MODEL_ROOT=${MGEORL_MODEL_ROOT:?请先设置 MGEORL_MODEL_ROOT}
EXP_DIR=$MGEORL_ROOT/ckpt/${TODAY}/${MODE}
mkdir -p $EXP_DIR

# ---- 2. 环境配置 -------------------------------------------------------------
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}
export NCCL_SOCKET_IFNAME=eth0
export NCCL_IB_HCA=${NCCL_IB_HCA:-mlx5_2,mlx5_3,mlx5_6,mlx5_7}
export NCCL_IB_DISABLE=0
export NCCL_TIMEOUT=1800
export ENCODE_TIMEOUT=300

# 本地缓存 (多节点必须: 每节点独立 /tmp 缓存, 避免 NFS 缓存竞争)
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

# 日志 (每节点一份, HOSTNAME 区分)
time=$(date +"%Y%m%d_%H%M%S")
CONTAINER_NAME=${HOSTNAME}
exec > ${EXP_DIR}/${time}-${CONTAINER_NAME}-${MODE}-node${NODE_RANK}.log 2>&1

# ---- 3. 依赖安装 ----
echo "================== Node ${NODE_RANK}/${NNODES} (MASTER=${MASTER_ADDR}:${MASTER_PORT}) starting RL-GRPO-8B =="
pip install weave -q 2>/dev/null || true
pip install "mcore-bridge==1.6.1" -q 2>/dev/null || true   # 原 4.3.0 基线为 1.3.0
pip install "megatron-core==0.16.1" -U -q 2>/dev/null || true
pip install "vllm==0.19.1" -U -q 2>/dev/null || true
pip install "transformers==5.9.0" -U -q 2>/dev/null || true
pip install "math_verify" -q 2>/dev/null || true
pip install "latex2sympy2_extended" -q 2>/dev/null || true

echo "==================ms-swift================"
cd "$MGEORL_ROOT/ms-swift"
pip install --upgrade pip -q 2>/dev/null || true
pip install -e . -q 2>/dev/null || true

# ---- 4. 路径 -----------------------------------------------------------------
# 模型: 拷贝到各节点 /tmp 本地 (避免多节点并发读 NFS)
MODEL_SRC=${MODEL:-$MGEORL_MODEL_ROOT/Qwen3-8B}
if [ ! -d /tmp/Qwen3-8B ] && [[ "$MODEL_SRC" == "$MGEORL_MODEL_ROOT/Qwen3-8B" ]]; then
    echo "拷贝 Qwen3-8B 到 /tmp ..."
    cp -r "$MODEL_SRC" /tmp/Qwen3-8B
fi
if [ -z "${MODEL:-}" ]; then
    MODEL=/tmp/Qwen3-8B
else
    MODEL="$MODEL_SRC"
fi
DATASET=$MGEORL_ROOT/data/${DOMAIN}/dapo_math_17k_grpo.jsonl
OUTPUT_DIR=$EXP_DIR

[ -f "$DATASET" ] || { echo "❌ 数据集不存在: $DATASET"; exit 1; }
[ -d "$MEGATRON_LM_PATH" ] || { echo "❌ MEGATRON_LM_PATH 不存在: $MEGATRON_LM_PATH"; exit 1; }

# ================== 自动查找最新 RL checkpoint (断点续训) ==================
# 在 OUTPUT_DIR 下所有 v* 子目录中搜索 checkpoint-<纯数字>, 取编号最大的作为恢复点.
LATEST_CKPT=""
LATEST_STEP=0
for vdir in "${OUTPUT_DIR}"/v[0-9]*/; do
    for ckpt_dir in "${vdir}"checkpoint-*/; do
        [ -d "$ckpt_dir" ] || continue
        step=$(basename "$ckpt_dir" | sed -n 's/^checkpoint-\([0-9][0-9]*\)$/\1/p')
        [ -n "$step" ] || continue
        if [ "$step" -gt "$LATEST_STEP" ] 2>/dev/null; then
            LATEST_STEP=$step
            LATEST_CKPT=${ckpt_dir%/}
        fi
    done
done
if [ -n "$LATEST_CKPT" ]; then
    echo "==================Resuming RL from checkpoint================"
    echo "Found latest RL checkpoint: ${LATEST_CKPT} (step ${LATEST_STEP})"
    MCORE_MODEL_ARG="--mcore_model ${LATEST_CKPT}"
else
    echo "==================No RL checkpoint found, starting from base model================"
    MCORE_MODEL_ARG=""
fi
# ================== END RL 续训查找 ==================

echo "================== Megatron GRPO RL (Qwen3-8B ${DOMAIN}, ${NNODES}nodes×8GPU TP=8 DP=$((${NNODES}*8/8)) vLLM colocate, node ${NODE_RANK}) =================="
echo "EXP_DIR=$EXP_DIR  OUTPUT_DIR=$OUTPUT_DIR"
echo "MODEL=$MODEL  dataset=$DATASET"
cd "$MGEORL_ROOT/ms-swift"

# ---- 5. RL 训练 (Megatron 后端) ----
# 并行策略 (8B 模型, 32×80GB):
#   TP=8: 每节点 8 卡做张量并行, 每卡仅 1B 参数, 显存充裕
#   DP=4: 4 个数据并行组 (32 卡 / TP=8), 最大化吞吐
#   PP=1, CP=1: 模型不大, 不需要流水线/上下文并行
#   sequence_parallel=true: TP>1 时启用序列并行, 减少 TP allreduce 通信量
#
# vLLM (colocate, sleep_level=0, 与 4B 一致):
#   - sleep_level=0: vLLM 永不 sleep, KV cache 常驻, 消除 sleep/wake 开销
#   - vllm_tensor_parallel_size=8: 每节点 1 个 vLLM TP group (与训练 TP 对齐)
#     (关键: 每节点 1 个 TP group, 规避 logprobs KeyError bug)
#   - vllm_gpu_memory_utilization=0.2: 20%×80GB=16GB 给 vLLM (与 4B 一致)
#   - prefix_caching=true (默认): 同一 prompt 的 8 个 generation 共享 prompt KV cache
NPROC=${NPROC:-8}
PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
NNODES=$NNODES \
NODE_RANK=$NODE_RANK \
MASTER_ADDR=$MASTER_ADDR \
MASTER_PORT=$MASTER_PORT \
NPROC_PER_NODE=$NPROC \
megatron rlhf \
    --rlhf_type grpo \
    --loss_type dapo \
    --importance_sampling_level token \
    --model $MODEL \
    ${MCORE_MODEL_ARG} \
    --model_type qwen3 \
    --template qwen3 \
    --enable_thinking false \
    --external_plugins $(dirname "$0")/capped_soft_overlong.py \
    --dataset "$DATASET" \
    --output_dir $OUTPUT_DIR \
    --reward_funcs accuracy capped_soft_overlong \
    --reward_weights 1.0 0.5 \
    --beta 0.0 \
    --epsilon 0.2 \
    --epsilon_high 0.28 \
    --scale_rewards none \
    --rollout_importance_sampling_mode token_truncate \
    --rollout_importance_sampling_threshold 2.0 \
    --overlong_filter true \
    --soft_max_length ${SOFT_MAX_LENGTH:-10240} \
    --soft_cache_length ${SOFT_CACHE_LENGTH:-2048} \
    --num_generations ${NUM_GENERATIONS:-8} \
    --max_length ${MAX_LENGTH:-12288} \
    --max_completion_length ${MAX_COMP_LEN:-10240} \
    --temperature 1.0 \
    --top_p 1.0 \
    --top_k 20 \
    --global_batch_size ${GLOBAL_BATCH_SIZE:-256} \
    --micro_batch_size ${MICRO_BATCH_SIZE:-1} \
    --steps_per_generation 1 \
    --num_train_epochs 1 \
    --lr 1e-6 \
    --lr_decay_style constant \
    --min_lr 1e-6 \
    --bf16 true \
    --tuner_type full \
    --freeze_llm false \
    --finetune true \
    --tensor_model_parallel_size 8 \
    --pipeline_model_parallel_size 1 \
    --context_parallel_size 1 \
    --sequence_parallel true \
    --use_vllm true \
    --vllm_mode colocate \
    --vllm_gpu_memory_utilization ${VLLM_MEM_UTIL:-0.2} \
    --vllm_tensor_parallel_size 8 \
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

echo "RL training finished or exited on node ${NODE_RANK}."
LATEST=$(ls -d $OUTPUT_DIR/v[0-9]*/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1)
if [ -z "$LATEST" ]; then
    LATEST=$(ls -d $OUTPUT_DIR/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1)
fi
echo "8B-RL-GRPO (Megatron, multinode) checkpoint: $LATEST"
echo "$LATEST" > $EXP_DIR/latest_ckpt.txt
