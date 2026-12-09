#!/bin/bash
# =============================================================================
# RL (GRPO) — Qwen3-4B [math 域]  [4 节点 × 8×H800, Megatron 后端] — Train Script
# =============================================================================
# 由 launcher (run_rl_grpo_4b_multinode.sh) 通过 ssh 在每个节点上拉起, 传入位置参数:
#   $1=NNODES  $2=NODE_RANK  $3=MASTER_ADDR  $4=MASTER_PORT
#
# 模型: Qwen3-4B (Qwen3ForCausalLM, 36层, hidden=2560, GQA 32Q/8KV, tie_embeddings)
# 数据: dapo_math_17k_grpo.jsonl (17398 条, DAPO 数学竞赛题)
#   格式: ms-swift messages + solution (ground truth), reward_funcs=accuracy
# 奖励: MathAccuracy (math_verify, 提取 \boxed{} 与 ground_truth 比对)
#
# 硬件: 4 节点 × 8×H800 80G = 32 卡
# 后端: megatron rlhf (mcore), TP=1, PP=1, DP=32, vLLM colocate (vllm_TP=1)
#
# 多节点 vs 单节点关键差异:
#   1. 分布式 rendezvous: NNODES/NODE_RANK/MASTER_ADDR/MASTER_PORT 由 launcher 传入,
#      swift cli 自动拼 torchrun --nnodes --node_rank --master_addr --master_port
#   2. DP=32 (vs 单节点 DP=8): 32 卡数据并行, gradient_accumulation = 256/(1×32) = 8
#   3. 日志: 每节点一份 (HOSTNAME 区分), 共享盘 EXP_DIR 下各节点日志并存
#   4. 模型权重: 拷贝到各节点 /tmp 本地 (避免多节点并发读 NFS)
#   5. 断点续训: 自动查找最新 checkpoint, 通过 --mcore_model 恢复
#
# 显存预算 (per GPU, TP=1, sleep_level=0, 80GB) — 与单节点一致 (DP 维度扩容, 每卡负载不变):
#   vLLM (gpu_memory_utilization=0.2):           ~16 GB (权重 8G + KV cache ~8G)
#   训练权重 (bf16):                              ~8 GB
#   梯度 (bf16):                                 ~8 GB
#   优化器 (AdamW fp32 m+v, distributed):       ~16 GB (Zero 分片到 32 卡, 每卡 0.5GB)
#   激活 (recompute uniform, 1层/checkpoint):    ~20-25 GB
#   合计:                                       ~68-73 GB / 80 GB
#
# 批次约束检查:
#   world_size=32, TP=1, DP=32
#   vllm_TP=1: world_size(32) % 1 == 0 ✓
#   rollout_group_size = TP*PP*CP = 1, global_batch_size(256) % 1 == 0 ✓
#   global_batch_size(256) % num_generations(8) == 0 ✓
#   gradient_accumulation = 256 / (micro_bs(1) × DP(32)) = 8
# =============================================================================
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
MODE=rl_grpo_4b_${DOMAIN}_megatron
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
echo "================== Node ${NODE_RANK}/${NNODES} (MASTER=${MASTER_ADDR}:${MASTER_PORT}) starting RL-GRPO-4B =="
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

# ---- 4. 路径 -----------------------------------------------------------------
# 模型: 拷贝到各节点 /tmp 本地 (避免多节点并发读 NFS)
MODEL_SRC=${MODEL:-$MGEORL_MODEL_ROOT/Qwen3-4B}
if [ ! -d /tmp/Qwen3-4B ] && [[ "$MODEL_SRC" == "$MGEORL_MODEL_ROOT/Qwen3-4B" ]]; then
    echo "拷贝 Qwen3-4B 到 /tmp ..."
    cp -r "$MODEL_SRC" /tmp/Qwen3-4B
fi
if [ -z "${MODEL:-}" ]; then
    MODEL=/tmp/Qwen3-4B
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

echo "================== Megatron GRPO RL (Qwen3-4B ${DOMAIN}, ${NNODES}nodes×8GPU TP=1 DP=$((${NNODES}*8)) vLLM colocate, node ${NODE_RANK}) =================="
echo "EXP_DIR=$EXP_DIR  OUTPUT_DIR=$OUTPUT_DIR"
echo "MODEL=$MODEL  dataset=$DATASET"
cd "$MGEORL_ROOT/ms-swift"

# ---- 5. RL 训练 (Megatron 后端) ----
# 数据集分析 (dapo_math_17k, 17398 条):
#   prompt tokens: median=138, p95=248, p99=382, max=1545 (很短)
#   → max_prompt_length = 12288 - 10240 = 2048, 覆盖 100% prompt
#   completions (训练中观测): mean=1512, max=4376 (远在 10240 限制内)
#
# 并行策略 (4B 模型, 32×80GB):
#   TP=1: 4B 权重 8GB, 单卡放得下, 不需要张量并行
#   DP=32: 32 卡全部做数据并行, 最大化吞吐
#   PP=1, CP=1: 模型不大, 不需要流水线/上下文并行
#
# 批次:
#   global_batch_size=256, micro_batch_size=1, DP=32
#   → gradient_accumulation = 256 / (1 × 32) = 8
#   → generation_batch_size = 256 (256 completions per vLLM rollout)
#   → 256 / num_generations(8) = 32 unique prompts per generation
#   → 17398 / 32 = ~544 steps/epoch
#
# vLLM (colocate, sleep_level=0):
#   - sleep_level=0: vLLM 永不 sleep, KV cache 常驻 16GB, 消除 sleep/wake 开销
#   - vllm_tensor_parallel_size=1: 每卡独立 vLLM 引擎, 256/32=8 completions/卡
#   - vllm_gpu_memory_utilization=0.2: 20%×80GB=16GB 给 vLLM
#   - prefix_caching=true (默认): 同一 prompt 的 8 个 generation 共享 prompt KV cache
#
# 速度优化:
#   - overlap_grad_reduce + overlap_param_gather: 通信/计算 overlap
#   - packing=false: 按实际序列长度计算 (避免满序列 logits OOM)
#   - recompute full+uniform num_layers=1: 36层→36组, 最省显存
#   - attention_backend=flash: Flash Attention
#
# ================== DAPO recipe (论文分析优化, 2026-08-13) ==================
# 基于对 12 篇 Qwen3-4B RL 论文的对比分析, 修复原配置导致 RL 后性能下降的关键问题:
#
# 1. KL 系数 beta: 0.04 → 0.0
#    论文 (RLRT/SRPO/RLCSD/DAPO 等) 一致使用 KL=0.0. ms-swift 默认 grpo beta=0.04,
#    相对 lr=1e-6 过大, 会把模型拉回 base 分布, 抵消 RL 探索信号. beta=0.0 还可
#    跳过 ref model 前向, 节省显存与计算.
#
# 2. clip-higher (非对称裁剪): 新增 --epsilon_high 0.28
#    原 epsilon=0.2 对称裁剪 (上下限都是 0.2) 抑制探索. DAPO clip-higher 令
#    ε_low=0.2, ε_high=0.28, 放宽正向比率上界, 鼓励模型尝试高概率新 token.
#    (RLRT/SRPO/RLCSD 均采用此设置)
#
# 3. loss_type: grpo → dapo (token 级 loss 聚合)
#    grpo loss 先对每条序列求 token 均值, 再对 batch 求均值 → 长 completion 被
#    惩罚 (长序列每 token 权重更低). dapo loss 对全 batch 所有 token 求均值,
#    等权对待长短序列, 消除长度偏差. (DAPO/RLCSD recipe)
#
# 4. scale_rewards: group → none (关闭 advantage std 归一化)
#    GRPO 默认 A=(r-mean)/std 会因 std 归一化引入长短序列梯度偏差 (Dr.GRPO 论文
#    arXiv:2503.20783). 设为 none 后 A=r-mean, 消除该偏差. (RLRT 推荐)
#
# 5. dynamic_sample: false → true (DAPO 动态采样)
#    当一组 8 个 rollout 全部同分 (reward std=0), advantage=0, 无梯度信号.
#    dynamic_sample 会丢弃 std=0 的组并重采样 (最多 max_resample_times=3 次),
#    最大化有效训练样本. 对 accuracy-only reward 尤为关键 (全错/全对组很多).
#
# 6. overlong_filter: 新增 true
#    被截断的 completion (达到 max_completion_length) 不参与 loss 计算, 避免
#    把"未完成的长回答"当作负样本训练. (DAPO recipe)
#
# 7. rollout_importance_sampling_mode: 新增 token_truncate
#    vLLM rollout 概率与训练概率的比率 (IS ratio) 可能爆炸. token_truncate 将
#    逐 token IS ratio 截断在 [0, threshold=2.0], 防止极端比率导致梯度不稳定.
#    (DAPO recipe, vLLM 0.19.1 ≥ 0.10.2 支持)
#
# 8. top_k: 50 → 20 (更聚焦的探索, RLCSD 设置)
#
# 显存影响: beta=0.0 省去 ref model 前向 (~省 8GB 激活), max_completion_length
#   10240 (观测 max=4376, 余量充足), 总显存仍在 ~68-73GB 预算内.
#
# ================== 非thinking模式 + 提示词统一 (2026-08-13) ==================
# 9. --enable_thinking false: 显式关闭 thinking 模式 (非 thinking 训练)
#    qwen3 模板默认即非 thinking (is_thinking=True 且 non_thinking_prefix 非空 →
#    enable_thinking 默认 False), 但显式设置避免歧义. 论文 RLRT(2603.01683) 等
#    使用 enable_thinking=False 进行非 thinking RL 训练.
#
# 10. 训练数据提示词改为 Format B (与评测脚本一致):
#     原: "Solve the following math problem step by step. The last line of your
#          response should be of the form \boxed{Answer} where Answer is the answer
#          to the problem.\n\n{question}\n\nRemember to put your answer in \boxed{}
#          on its own line."
#     新: "{question}\nPlease reason step by step, and put your final answer within
#          \boxed{}."
#     理由: (1) 9/12 篇论文使用此 Format B; (2) 论文 2603.24472 实验确认 Format B
#     比 Format A 评测分数更高; (3) 论文 2606.01476 强调训练与评测必须使用完全
#     相同的提示词模板; (4) 评测脚本 batch_infer.py 的 MATH_PROMPT 已使用 Format B,
#     此前训练用 Format A → 训练-评测提示词不一致, 现已统一.
# ==============================================================================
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
    --num_generations 8 \
    --max_length 12288 \
    --max_completion_length 10240 \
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
    --tensor_model_parallel_size 1 \
    --pipeline_model_parallel_size 1 \
    --context_parallel_size 1 \
    --sequence_parallel false \
    --use_vllm true \
    --vllm_mode colocate \
    --vllm_gpu_memory_utilization ${VLLM_MEM_UTIL:-0.2} \
    --vllm_tensor_parallel_size 1 \
    --vllm_max_model_len 12288 \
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
echo "4B-RL-GRPO (Megatron, multinode) checkpoint: $LATEST"
echo "$LATEST" > $EXP_DIR/latest_ckpt.txt
