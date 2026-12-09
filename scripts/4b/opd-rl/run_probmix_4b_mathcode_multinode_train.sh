#!/bin/bash
# =============================================================================
# prob-mix 概率空间混合教师 MOPD — Qwen3-4B 学生 [math+code 双域] [4×8 H800]
# =============================================================================
# 由 launcher (run_probmix_4b_mathcode_multinode.sh) 通过 ssh 在每个节点拉起, 位置参数:
#   $1=NNODES  $2=NODE_RANK  $3=MASTER_ADDR  $4=MASTER_PORT
#
# 算法: 两个教师给 EVERY token 打分 (无 opd_teacher 路由), 目标分布 = 概率空间加权混合:
#     q(y) = (1−w)·p_math(y) + w·p_code(y)     [w = TEACHER_MIX_WEIGHT, 默认 0.5]
#     adv_t = α·(log q(y) − student_logp.detach()), α = teacher_kl_coef = 1.0
#   概率混合权重和为 1 → q 是严格归一化的合法分布 (vs log-mix 的未归一化几何混合
#   需丢逐位置 log Z; 概率混合无此近似 — 这是与 log-mix 臂唯一的算法差异).
#   纯蒸馏: base_adv=0, num_generations=1, dynamic_sample=false (与 run_egeo1.0 一致)
#
# 实现路径 (复用 m-geo 融合, 零代码改动, 参照 run_mgeo1.0.sh / run_opd_rl_mgeo_math_4b_megatron.sh):
#   --init_student_model_server  <math 教师 URL>   (m-geo 的 "init-student" 槽位, 权重 1−w)
#   --teacher_model_server       <code 教师 URL>   (m-geo 的 "teacher" 槽位, 权重 w)
#   --mgeo_lambda $w                               (λ=w ∈ (0,1), 走 logaddexp 插值分支)
#   swift 分支: mgeo_lambda 非空 → fuse_geodesic_parsed(p_math, p_code, λ=w, topk=1):
#     logaddexp(log p_math + log(1−w), log p_code + log w) = log[(1−w)·p_math + w·p_code]
#   数值验证 (本 fork 实测): 与直接概率混合逐位一致 (误差 < 1e-10), 无 residual-mass 问题
#     (sampled-token 模式 topk=0 → 每位置单 token, union 就是该 token).
#
# 与 log-mix (run_logmix_4b_mathcode_multinode_train.sh) 的差异仅教师 3 个 flag:
#   log-mix: --teacher_model_server '<math URL>' --second_teacher_model_server '<code URL>'
#            --teacher_mix_weight w              (fuse_logmix, log 空间平均)
#   prob-mix: --init_student_model_server '<math URL>' --teacher_model_server '<code URL>'
#            --mgeo_lambda w                     (fuse_geodesic_parsed, 概率空间混合)
#
# 数据: data/mathcode/train_mathcode_34k.jsonl (34796 行, 与其他两臂共用同一份数据;
#   顺序混合同样靠 swift --dataset_shuffle true, opd_teacher 列存在但被忽略)
#
# GPU 布局 (与 log-mix 完全一致):
#   node0: GPU0 math教师  GPU1 code教师  GPU2-7 训练 (6 进程)
#   node1-3: GPU2-7 训练 (6 进程)
#   → world=24, TP=1 → DP=24; gbs=192, grad_accum=8 (与单节点 run_egeo1.0 的 48/6=8 一致)
#   步数 = 34796/192 = 181 (drop_last), checkpoint 每 30 步, 上限 10 个
#
# 超参: 与 run_egeo1.0 纯蒸馏配方逐项一致 (lr=1e-6, 12288/10240, T=1.0/top_p=1.0/
#   top_k=20, α=1.0, loss=grpo, eps 0.2/0.28, scale_rewards=none, 1 epoch)
# =============================================================================
set -e

NNODES=${1:?usage: $0 NNODES NODE_RANK MASTER_ADDR MASTER_PORT}
NODE_RANK=${2:?missing NODE_RANK}
MASTER_ADDR=${3:?missing MASTER_ADDR}
MASTER_PORT=${4:?missing MASTER_PORT}

# ---- 实验标识 ----
TODAY=$(date +"%Y%m%d")
MODE=probmix_4b_mathcode_distill_megatron
export MGEORL_ROOT=${MGEORL_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}
export MGEORL_CKPT_ROOT=${MGEORL_CKPT_ROOT:-$MGEORL_ROOT}
PROJ=$MGEORL_ROOT
EXP_DIR=$MGEORL_CKPT_ROOT/ckpt/${TODAY}/${MODE}
mkdir -p $EXP_DIR

# ---- 环境配置 ----
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}
export NCCL_SOCKET_IFNAME=eth0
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
# (20261127 node1/node2 出现 triton kernel "CUDA driver error: invalid argument")
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-/tmp/triton_cache_${HOSTNAME}}
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-/tmp/torchinductor_${HOSTNAME}}
export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-$HOME/.cache/vllm_${HOSTNAME}}
mkdir -p $TRITON_CACHE_DIR $TORCHINDUCTOR_CACHE_DIR $VLLM_CACHE_ROOT

time=$(date +"%Y%m%d_%H%M%S")
exec > ${EXP_DIR}/${time}-${HOSTNAME}-${MODE}-node${NODE_RANK}.log 2>&1

# ---- 依赖安装 ----
echo "================== Node ${NODE_RANK}/${NNODES} (MASTER=${MASTER_ADDR}:${MASTER_PORT}) starting PROBMIX-4B-mathcode =="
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

# ---- 教师服务地址 (node0 上的双教师, 与路由式/log-mix 同一部署) ----
if [ -f "$PROJ/configs/servers_4b_mopd.env" ]; then
    source "$PROJ/configs/servers_4b_mopd.env"
fi
TEACHER_MASTER_IP=${TEACHER_MASTER_IP:-$MASTER_ADDR}
MATH_SERVER=${MATH_SERVER:-"http://${TEACHER_MASTER_IP}:8000"}      # math 教师 → m-geo "init-student" 槽位 (权重 1−w)
CODE_SERVER=${CODE_SERVER:-"http://${TEACHER_MASTER_IP}:8001"}      # code 教师 → m-geo "teacher" 槽位 (权重 w)
TEACHER_MIX_WEIGHT=${TEACHER_MIX_WEIGHT:-0.5}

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
check_server "$MATH_SERVER" "math teacher (m-geo init-student 槽位)"
check_server "$CODE_SERVER" "code teacher (m-geo teacher 槽位)"

# ---- 超参 (对齐 run_egeo1.0 纯蒸馏, DP 6→24, gbs 48→192) ----
NPROC=${NPROC:-6}
NUM_GENERATIONS=1
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-192}
MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-1}
TEACHER_KL_COEF=${TEACHER_KL_COEF:-1.0}
# m-geo 概率 floor ε (λ>1 外推分支才生效; λ=w≤1 走 logaddexp 分支用不到, 保留默认)
MGEO_FLOOR_EPS=${MGEO_FLOOR_EPS:-1e-13}

echo "================== Megatron prob-mix 概率混合教师纯蒸馏 (Qwen3-4B math+code, w=$TEACHER_MIX_WEIGHT, 4×8, node ${NODE_RANK}) =================="
echo "student=$STUDENT_MODEL"
echo "math=$MATH_SERVER (init-student 槽位, 权重 1−w)  code=$CODE_SERVER (teacher 槽位, 权重 w)"
echo "dataset=$DATASET (34796 条, shuffle=true)  output=$OUTPUT_DIR"
echo "mode=纯蒸馏  q=(1−w)·p_math+w·p_code 概率空间 (严格归一化)  gbs=$GLOBAL_BATCH_SIZE DP=$((NNODES*NPROC))"
cd "$MGEORL_ROOT/ms-swift"

# ---- 训练 (与 log-mix 唯一差异: 教师 3 个 flag) ----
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
    --init_student_model_server "$MATH_SERVER" \
    --teacher_model_server "$CODE_SERVER" \
    --mgeo_lambda $TEACHER_MIX_WEIGHT \
    --mgeo_floor_eps $MGEO_FLOOR_EPS \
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

echo "PROB-MIX MOPD training finished or exited on node ${NODE_RANK}."
LATEST=$(ls -d $OUTPUT_DIR/v[0-9]*/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1)
if [ -z "$LATEST" ]; then
    LATEST=$(ls -d $OUTPUT_DIR/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1)
fi
echo "4B-PROBMIX-mathcode (Megatron, multinode) checkpoint: $LATEST"
echo "$LATEST" > $EXP_DIR/latest_ckpt.txt
