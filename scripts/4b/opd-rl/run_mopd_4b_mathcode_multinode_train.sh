#!/bin/bash
# =============================================================================
# 标准 MOPD (路由式, 纯蒸馏) — Qwen3-4B 学生 [math+code 双域] [4 节点 × 8×H800]
# =============================================================================
# 由 launcher (run_mopd_4b_mathcode_multinode.sh) 通过 ssh 在每个节点拉起, 位置参数:
#   $1=NNODES  $2=NODE_RANK  $3=MASTER_ADDR  $4=MASTER_PORT
#
# 算法: 标准 MOPD (路由式) — 纯蒸馏 (无 reward)
#   megatron rlhf --rlhf_type grpo, 不传 ego_lambda / init_student_model_server:
#   每样本按数据集 opd_teacher 顶层列路由到对应域教师 (teacher_tag_key=opd_teacher):
#     opd_teacher == 'math' → math 教师 (4B_rl/checkpoint-543, dapo_math RL 产物)
#     opd_teacher == 'code' → code 教师 (rl_grpo_4b_code checkpoint-543)
#   per-token advantage: adv_t = α·(teacher_logp_routed − student_logp.detach()), α=1.0
#   纯蒸馏: base_adv=0, num_generations=1, dynamic_sample=false (与 run_egeo1.0 一致)
#
# 数据: data/mathcode/train_mathcode_34k.jsonl (34796 = dapo_math 17398 + code_17k 17398)
#   顺序: 拼接后 swift --dataset_shuffle true 每 epoch 全局随机混合
#   (与 ExOPD verl data.shuffle=True 语义一致, 不需手工预混)
#
# GPU 布局 (4×8 = 32 卡, 每 8 卡节点):
#   node0: GPU0 math教师  GPU1 code教师  GPU2-7 训练 (6 进程)
#   node1-3: GPU0-1 空置  GPU2-7 训练 (6 进程)
#   → NPROC_PER_NODE=6 统一, world=24, TP=1 PP=1 CP=1 → DP=24
#   → 训练 vLLM colocate: 每训练卡 1 实例 (vllm_TP=1), 24 实例并行采样
#
# 批次:
#   global_batch_size=192, micro=1, DP=24 → grad_accum = 192/(1×24) = 8
#   num_generations=1 → 每 step 192 unique prompts (纯蒸馏无需组内多采样)
#   192/24=8 整除 ✓ (grad_accum=8 与单节点 run_egeo1.0 的 48/6=8 完全一致)
#   步数 = 34796/192 = 181 (drop_last), checkpoint 每 30 步, 上限 10 个
#
# 与 4B opd 训练超参对齐 (run_egeo1.0_train.sh 纯蒸馏模式):
#   lr=1e-6 constant, max_length=12288, max_completion_length=10240, temperature=1.0,
#   top_p=1.0, top_k=20, beta=0.0, epsilon 0.2/0.28, scale_rewards=none,
#   loss_type=grpo, teacher_kl_coef α=1.0, 1 epoch, save_safetensors
#   唯一差异: DP 6→24 (多节点扩容), gbs 48→192 (grad_accum 保持 8 与单节点一致)
#
# 日志/产物: $MGEORL_CKPT_ROOT/ckpt/<TODAY>/mopd_4b_mathcode_distill_megatron/
#   每节点一份日志 (HOSTNAME-node<N> 区分), checkpoint 共享盘 output_dir
# =============================================================================
set -e

NNODES=${1:?usage: $0 NNODES NODE_RANK MASTER_ADDR MASTER_PORT}
NODE_RANK=${2:?missing NODE_RANK}
MASTER_ADDR=${3:?missing MASTER_ADDR}
MASTER_PORT=${4:?missing MASTER_PORT}

# ---- 实验标识 ----
TODAY=$(date +"%Y%m%d")
MODE=mopd_4b_mathcode_distill_megatron
export MGEORL_ROOT=${MGEORL_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}
export MGEORL_CKPT_ROOT=${MGEORL_CKPT_ROOT:-$MGEORL_ROOT}
PROJ=$MGEORL_ROOT
EXP_DIR=$MGEORL_CKPT_ROOT/ckpt/${TODAY}/${MODE}
mkdir -p $EXP_DIR

# ---- 环境配置 ----
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}
export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-eth0}
export NCCL_IB_HCA=${NCCL_IB_HCA:-mlx5_2,mlx5_3,mlx5_6,mlx5_7}
export NCCL_IB_DISABLE=0
export NCCL_TIMEOUT=1800
export ENCODE_TIMEOUT=300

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

# per-node 编译缓存隔离: 防跨节点并发写同一缓存目录导致 cubin 损坏
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-/tmp/triton_cache_${HOSTNAME}}
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-/tmp/torchinductor_${HOSTNAME}}
export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-$HOME/.cache/vllm_${HOSTNAME}}
mkdir -p $TRITON_CACHE_DIR $TORCHINDUCTOR_CACHE_DIR $VLLM_CACHE_ROOT

time=$(date +"%Y%m%d_%H%M%S")
exec > ${EXP_DIR}/${time}-${HOSTNAME}-${MODE}-node${NODE_RANK}.log 2>&1

# ---- 依赖安装 ----
echo "================== Node ${NODE_RANK}/${NNODES} (MASTER=${MASTER_ADDR}:${MASTER_PORT}) starting MOPD-4B-mathcode =="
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

# Megatron-LM 源码路径, 需自行赋值
export MEGATRON_LM_PATH=${MEGATRON_LM_PATH:?"请先设置 MEGATRON_LM_PATH"}

# ---- 路径 ----
# 基座模型根目录 (含 Qwen3-1.7B/4B/8B/14B/32B), 需自行赋值
export MGEORL_MODEL_ROOT=${MGEORL_MODEL_ROOT:?请先设置 MGEORL_MODEL_ROOT}
MODEL_SRC=${MODEL:-$MGEORL_MODEL_ROOT/Qwen3-4B}
if [ ! -d /tmp/Qwen3-4B ] && [[ "$MODEL_SRC" == "$MGEORL_MODEL_ROOT/Qwen3-4B" ]]; then
    echo "拷贝 Qwen3-4B 到 /tmp ..."
    cp -r "$MODEL_SRC" /tmp/Qwen3-4B
fi
if [ -z "${MODEL:-}" ]; then
    STUDENT_MODEL=/tmp/Qwen3-4B
else
    STUDENT_MODEL="$MODEL_SRC"
fi
DATASET=$PROJ/data/mathcode/train_mathcode_34k.jsonl
OUTPUT_DIR=$EXP_DIR

[ -f "$DATASET" ] || { echo "❌ 数据集不存在: $DATASET (先跑 prepare_dapo_math_code_data.py)"; exit 1; }
[ -d "$MEGATRON_LM_PATH" ] || { echo "❌ MEGATRON_LM_PATH 不存在"; exit 1; }

# ---- 教师服务地址 (node0 上的双教师) ----
if [ -f "$PROJ/configs/servers_4b_mopd.env" ]; then
    source "$PROJ/configs/servers_4b_mopd.env"
fi
TEACHER_MASTER_IP=${TEACHER_MASTER_IP:-$MASTER_ADDR}
TEACHER_SERVER_JSON=${TEACHER_SERVER_JSON:-"[{\"url\":\"http://${TEACHER_MASTER_IP}:8000\",\"tags\":[\"math\"]},{\"url\":\"http://${TEACHER_MASTER_IP}:8001\",\"tags\":[\"code\"]}]"}

# ---- 服务可达性门 ----
export no_proxy="${no_proxy},localhost,127.0.0.1,::1"
export NO_PROXY="${NO_PROXY},localhost,127.0.0.1,::1"
check_server() {
    local url="$1" name="$2"
    for i in $(seq 1 60); do
        curl -sf --max-time 10 "$url/health/" >/dev/null 2>&1 && { echo "[GATE] $name 就绪: $url"; return 0; }
        sleep 5
    done
    echo "❌ $name 不可达: $url (先在 node0 跑 deploy_servers_mathcode_4b_mopd.sh)"; return 1
}
check_server "http://${TEACHER_MASTER_IP}:8000" "math teacher"
check_server "http://${TEACHER_MASTER_IP}:8001" "code teacher"

# ---- 超参 (对齐 run_egeo1.0 纯蒸馏, DP 6→24, gbs 48→192) ----
NPROC=${NPROC:-6}
NUM_GENERATIONS=1
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-192}
MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-1}
TEACHER_KL_COEF=${TEACHER_KL_COEF:-1.0}

echo "================== Megatron 标准 MOPD 路由式纯蒸馏 (Qwen3-4B math+code, 4×8, node ${NODE_RANK}) =================="
echo "student=$STUDENT_MODEL"
echo "teachers=$TEACHER_SERVER_JSON (tag_key=opd_teacher, α=$TEACHER_KL_COEF)"
echo "dataset=$DATASET (34796 条, shuffle=true)  output=$OUTPUT_DIR"
echo "mode=纯蒸馏 (无 reward, base_adv=0)  gbs=$GLOBAL_BATCH_SIZE DP=$((NNODES*NPROC))"
cd "$MGEORL_ROOT/ms-swift"

# ---- 训练 ----
# 并行: TP=1 (4B 单卡放下), DP=24, PP=1 CP=1, sequence_parallel=false
# 显存 (per 训练卡, sleep_level=0): vLLM 0.15 (~12GB) + 权重 8G + 梯度 8G +
#   优化器分片 ~5G + 激活 (recompute) ~22-28G ≈ 59-65 GB / 80GB ✓
PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
CUDA_VISIBLE_DEVICES=2,3,4,5,6,7 \
NNODES=$NNODES \
NODE_RANK=$NODE_RANK \
MASTER_ADDR=$MASTER_ADDR \
MASTER_PORT=$MASTER_PORT \
NPROC_PER_NODE=$NPROC \
megatron rlhf \
    --rlhf_type grpo \
    --loss_type grpo \
    --importance_sampling_level token \
    --model $STUDENT_MODEL \
    --model_type qwen3 \
    --template qwen3 \
    --enable_thinking false \
    --teacher_model_server "$TEACHER_SERVER_JSON" \
    --teacher_tag_key opd_teacher \
    --teacher_kl_coef $TEACHER_KL_COEF \
    --dataset "$DATASET" \
    --output_dir $OUTPUT_DIR \
    --load_from_cache_file false \
    --split_dataset_ratio 0.0 \
    --beta 0.0 \
    --epsilon 0.2 \
    --epsilon_high 0.28 \
    --scale_rewards none \
    --rollout_importance_sampling_mode token_truncate \
    --rollout_importance_sampling_threshold 2.0 \
    --overlong_filter true \
    --num_generations $NUM_GENERATIONS \
    --temperature 1.0 \
    --top_p 1.0 \
    --top_k 20 \
    --max_length 12288 \
    --max_completion_length 10240 \
    --torch_dtype bfloat16 \
    --tuner_type full \
    --num_train_epochs 1 \
    --global_batch_size $GLOBAL_BATCH_SIZE \
    --micro_batch_size $MICRO_BATCH_SIZE \
    --steps_per_generation 1 \
    --lr 1e-6 \
    --lr_decay_style constant \
    --min_lr 1e-6 \
    --bf16 true \
    --freeze_llm false \
    --finetune true \
    --tensor_model_parallel_size 1 \
    --pipeline_model_parallel_size 1 \
    --context_parallel_size 1 \
    --sequence_parallel false \
    --use_vllm true \
    --vllm_mode colocate \
    --vllm_gpu_memory_utilization ${VLLM_MEM_UTIL:-0.15} \
    --vllm_tensor_parallel_size 1 \
    --vllm_max_model_len 12288 \
    --vllm_enforce_eager ${VLLM_ENFORCE_EAGER:-false} \
    --sleep_level 0 \
    --recompute_granularity full \
    --recompute_method uniform \
    --recompute_num_layers 1 \
    --packing false \
    --attention_backend flash \
    --overlap_grad_reduce true \
    --overlap_param_gather true \
    --truncation_strategy left \
    --dynamic_sample false \
    --dataset_shuffle true \
    --logging_steps 1 \
    --save_steps ${SAVE_STEPS:-30} \
    --save_total_limit ${SAVE_TOTAL_LIMIT:-10} \
    --save_safetensors true \
    --no_save_optim false \
    --no_save_rng false \
    --dataloader_num_workers 8 \
    --dataset_num_proc 8 \
    --log_completions true \
    --report_to tensorboard

echo "MOPD training finished or exited on node ${NODE_RANK}."
LATEST=$(ls -d $OUTPUT_DIR/v[0-9]*/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1)
if [ -z "$LATEST" ]; then
    LATEST=$(ls -d $OUTPUT_DIR/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1)
fi
echo "4B-MOPD-mathcode (Megatron, multinode) checkpoint: $LATEST"
echo "$LATEST" > $EXP_DIR/latest_ckpt.txt
