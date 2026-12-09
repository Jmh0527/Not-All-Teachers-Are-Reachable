#!/bin/bash
# =============================================================================
# OPD (On-Policy Distillation) — 单教师纯蒸馏 → Qwen3-4B [math 域]
#   教师 = 8B / 14B / 32B (跨尺寸, 无 m-geo / e-geo 混合)
#                                              [Megatron 后端, 单节点 8×H800]
# =============================================================================
# 与 run_opd_rl_mgeo_math_4b_megatron.sh 的差异:
#   - 【无 m-geo / e-geo】不传 --mgeo_lambda / --ego_lambda / --mgeo_floor_eps
#   - 【无 init_student 端点】不传 --init_student_model_server
#     → teacher_per_token_logps 就是纯教师 sampled-token logp, 由
#       fetch_teacher_parsed_by_routing 直接拉取 (不走 fuse_geodesic_parsed)
#   - 【教师跨尺寸】教师 = Qwen3-8B/14B/32B (学生 = Qwen3-4B)
#     词表同为 151936, tokenizer 相同 → sampled-token logp 按 token id 对齐, 无需改代码
#
# 算法 (GRPO 框架下的 OPD-RL 纯蒸馏):
#   megatron rlhf --rlhf_type grpo
#     --teacher_model_server URL : 教师 logp 走 API (topk=0, sampled token)
#     --teacher_kl_coef α        : 教师信号在 per-token advantage 中的系数 (默认 1.0)
#   优势构造 (per-token):
#     adv_t = base_adv + α · (teacher_logp − student_logp.detach())
#     纯蒸馏时 base_adv = 0 (无 reward_funcs), 只剩教师 reverse-KL k1 信号
#
# 模式 (env 控制):
#   REWARD_FUNCS=""          → 纯蒸馏:  base_adv = 0, 仅教师 KL (num_generations=1)
#   REWARD_FUNCS=accuracy    → RL+蒸馏: base_adv = DAPO advantage, 叠加教师 KL
#   批次/并行参数按模式自动适配。
#
# 数据: data/math/dapo_math_17k_grpo.jsonl (包内) (仅问题, student 自采样)
#   17398 条, 来源: DAPO-Math-17k (数学竞赛题)。跑完整 1 epoch, 不限步数。
#
# GPU 分配 (8卡):
#   GPU0-1: 教师 vLLM (swift deploy, TP=2, 由 deploy_servers_teacher_x2gpu.sh 部署)
#   GPU2-7: OPD 训练 (NPROC=6, colocate vLLM, tp=1)
#
# 显存预算 (per training GPU, TP=1, sleep_level=0, 80GB H800):
#   vLLM (gpu_memory_utilization=0.15):          ~12 GB (权重 7.88G + KV cache ~4.1G)
#   训练权重 (bf16):                              ~7.88 GB
#   梯度 (bf16):                                 ~7.88 GB
#   优化器 (AdamW fp32 m+v, distributed/6):      ~5.25 GB
#   激活 (recompute uniform, 1层/checkpoint, 12K): ~22-28 GB
#   logits 张量 (12K×151936×bf16):               ~3.73 GB
#   合计:                                       ~59-65 GB / 80GB ✓
#
# 用法:
#   1. 先部署教师:  TEACHER_MODEL=/.../Qwen3-14B bash scripts/4b/opd-rl/deploy_servers_teacher_x2gpu.sh
#   2. 再跑训练:    TEACHER_TAG=14B bash scripts/4b/opd-rl/run_opd_teacher_math_4b_megatron.sh
#
# 可选环境变量:
#   TEACHER_TAG=14B         # 教师标签, 决定 env 文件名与实验目录名 (必填, 或由 TEACHER_SERVER 反推)
#   TEACHER_SERVER          # 教师 URL (默认从 configs/servers_4b_teacher<TAG>.env 读, 再退回 :8001)
#   REWARD_FUNCS=""         # 奖励函数 (空=纯蒸馏, accuracy=RL+蒸馏); 默认 空
#   TEACHER_KL_COEF=1.0     # 教师信号系数 α
#   EXPERIMENT_NAME         # 实验名前缀 (默认 opd_4b_math_teacher<TAG>)
#   MAX_LENGTH=12288        # 训练截断长度
#   MAX_COMP_LEN=10240      # 生成截断长度
#   MICRO_BATCH_SIZE=1      # 每卡微批次
#   VLLM_MEM_UTIL=0.15      # 训练侧 colocate vLLM 显存占比
# =============================================================================
set -e

# Megatron-LM 源码路径 (mcore-bridge 依赖), 需自行赋值
export MEGATRON_LM_PATH=${MEGATRON_LM_PATH:?"请先设置 MEGATRON_LM_PATH"}

# ---- 0. 实验标识 ----
DOMAIN=math
TODAY=$(date +"%Y%m%d")
TEACHER_TAG=${TEACHER_TAG:-}
export MGEORL_ROOT=${MGEORL_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}

# 基座模型根目录 (含 Qwen3-1.7B/4B/8B/14B/32B), 需自行赋值
export MGEORL_MODEL_ROOT=${MGEORL_MODEL_ROOT:?请先设置 MGEORL_MODEL_ROOT}

# 教师 URL: 显式传入 > 按 TEACHER_TAG 读 env > 退回默认端口
if [ -z "${TEACHER_SERVER:-}" ] && [ -n "$TEACHER_TAG" ] \
   && [ -f "$MGEORL_ROOT/configs/servers_4b_teacher${TEACHER_TAG}.env" ]; then
    source "$MGEORL_ROOT/configs/servers_4b_teacher${TEACHER_TAG}.env"
fi
if [ -z "$TEACHER_TAG" ]; then
    echo "❌ 必须指定 TEACHER_TAG (如 8B / 14B / 32B), 或直接给 TEACHER_SERVER"
    exit 1
fi
TEACHER_SERVER=${TEACHER_SERVER:-http://localhost:8001}

TEACHER_KL_COEF=${TEACHER_KL_COEF:-1.0}
# 模式: REWARD_FUNCS 非空 → RL+蒸馏; 空 → 纯蒸馏 (默认)
REWARD_FUNCS=${REWARD_FUNCS-}
if [ -n "$REWARD_FUNCS" ]; then
    MODE_TAG=${MODE_TAG:-rl-distill}
else
    MODE_TAG=${MODE_TAG:-distill}
fi
EXP_NAME=${EXPERIMENT_NAME:-opd_4b_${DOMAIN}_teacher${TEACHER_TAG}}
MODE=${EXP_NAME}_${MODE_TAG}_megatron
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
if [ ! -d /tmp/Qwen3-4B ]; then
    echo "拷贝 Qwen3-4B 到 /tmp ..."
    cp -r $MGEORL_MODEL_ROOT/Qwen3-4B /tmp/Qwen3-4B
fi
STUDENT_MODEL=/tmp/Qwen3-4B
DATASET=$MGEORL_ROOT/data/${DOMAIN}/dapo_math_17k_grpo.jsonl
OUTPUT_DIR=$EXP_DIR

[ -f "$DATASET" ] || { echo "❌ 数据集不存在: $DATASET"; exit 1; }
[ -d "$MEGATRON_LM_PATH" ] || { echo "❌ MEGATRON_LM_PATH 不存在: $MEGATRON_LM_PATH"; exit 1; }

# ---- 4. 配置回显 ----
echo "student = Qwen3-4B   teacher = $TEACHER_TAG   (跨尺寸单教师, 无 m-geo/e-geo)"
echo "teacher_server = $TEACHER_SERVER"
echo "teacher_kl_coef α = $TEACHER_KL_COEF"
echo "reward_funcs = '${REWARD_FUNCS}' ($([ -n "$REWARD_FUNCS" ] && echo 'RL+蒸馏' || echo '纯蒸馏'))"

# ---- 模式自适应参数 ----
# RL+蒸馏 (有 reward_funcs): DAPO recipe, num_generations=8, dynamic_sample=true
# 纯蒸馏 (无 reward_funcs):   base_adv=0, num_generations=1, dynamic_sample=false
#   (dynamic_sample 依赖 reward 方差, 纯蒸馏无 reward → 必须关闭)
if [ -n "$REWARD_FUNCS" ]; then
    NPROC=${NPROC:-6}
    NUM_GENERATIONS=${NUM_GENERATIONS:-8}
    GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-240}
    MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-1}
    DYNAMIC_SAMPLE=${DYNAMIC_SAMPLE:-true}
    LOSS_TYPE=${LOSS_TYPE:-dapo}
    SCALE_REWARDS=${SCALE_REWARDS:-none}
    EPSILON=${EPSILON:-0.2}
    EPSILON_HIGH=${EPSILON_HIGH:-0.28}
    TOP_K_SAMPLING=${TOP_K_SAMPLING:-20}
    BETA=${BETA:-0.0}
else
    NPROC=${NPROC:-6}
    NUM_GENERATIONS=${NUM_GENERATIONS:-1}
    GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-48}
    MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-1}
    DYNAMIC_SAMPLE=${DYNAMIC_SAMPLE:-false}
    LOSS_TYPE=${LOSS_TYPE:-grpo}
    SCALE_REWARDS=${SCALE_REWARDS:-none}
    EPSILON=${EPSILON:-0.2}
    EPSILON_HIGH=${EPSILON_HIGH:-0.28}
    TOP_K_SAMPLING=${TOP_K_SAMPLING:-20}
    BETA=${BETA:-0.0}
fi

# ---- 服务可达性门 ----
export no_proxy="${no_proxy},localhost,127.0.0.1,::1"
export NO_PROXY="${NO_PROXY},localhost,127.0.0.1,::1"
check_server() {
    local url="$1" name="$2"
    for i in $(seq 1 60); do
        curl -sf --max-time 10 "$url/health/" >/dev/null 2>&1 && { echo "[GATE] $name 就绪: $url"; return 0; }
        sleep 5
    done
    echo "❌ $name 不可达: $url  (先跑 deploy_servers_teacher_x2gpu.sh)"; return 1
}
check_server "$TEACHER_SERVER" "teacher ($TEACHER_TAG)"

echo "================== Megatron OPD 纯蒸馏 (Qwen3-4B ${DOMAIN}, teacher=${TEACHER_TAG}, α=$TEACHER_KL_COEF) =================="
echo "dataset=$DATASET (17398 条)  output=$OUTPUT_DIR"
echo "模式: $([ -n "$REWARD_FUNCS" ] && echo 'RL+蒸馏 (DAPO + 教师 KL)' || echo '纯蒸馏 (仅教师 KL)')"
echo "训练: 完整 1 epoch (不限步数)"
cd "$MGEORL_ROOT/ms-swift"

# ---- 5. 训练 (Megatron 后端) ----
# 并行策略 (4B): TP=1 (权重 7.88GB 单卡放得下), DP=NPROC=6, PP=1, CP=1
# 批次: 纯蒸馏 global_batch_size=48, micro=1, DP=6 → grad_accum=8, num_generations=1
#
# 教师信号 (无 geo 融合):
#   teacher_model_server 直连, sampled-token (topk=0) logp 作为 teacher_per_token_logps
#   → expand_advantage_to_per_token: adv_t = base_adv + α · (teacher_logp − student_logp.detach())
#   纯蒸馏下 base_adv = 0
REWARD_ARGS=""
if [ -n "$REWARD_FUNCS" ]; then
    REWARD_ARGS="--reward_funcs $REWARD_FUNCS"
fi

PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-2,3,4,5,6,7} \
NPROC_PER_NODE=$NPROC \
megatron rlhf \
    --rlhf_type grpo \
    --loss_type $LOSS_TYPE \
    --importance_sampling_level token \
    --model $STUDENT_MODEL \
    --model_type qwen3 \
    --template qwen3 \
    --enable_thinking false \
    --teacher_model_server "$TEACHER_SERVER" \
    --teacher_kl_coef $TEACHER_KL_COEF \
    $REWARD_ARGS \
    --dataset "$DATASET" \
    --output_dir $OUTPUT_DIR \
    --load_from_cache_file true \
    --split_dataset_ratio 0.0 \
    --beta $BETA \
    --epsilon $EPSILON \
    --epsilon_high $EPSILON_HIGH \
    --scale_rewards $SCALE_REWARDS \
    --rollout_importance_sampling_mode token_truncate \
    --rollout_importance_sampling_threshold 2.0 \
    --overlong_filter true \
    --num_generations $NUM_GENERATIONS \
    --temperature 1.0 \
    --top_p 1.0 \
    --top_k $TOP_K_SAMPLING \
    --max_length ${MAX_LENGTH:-12288} \
    --max_completion_length ${MAX_COMP_LEN:-10240} \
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
    --dynamic_sample $DYNAMIC_SAMPLE \
    --logging_steps 1 \
    --save_steps ${SAVE_STEPS:-50} \
    --save_total_limit ${SAVE_TOTAL_LIMIT:-10} \
    --save_safetensors true \
    --no_save_optim false \
    --no_save_rng false \
    --dataloader_num_workers 8 \
    --dataset_num_proc 8 \
    --log_completions true \
    --report_to tensorboard

echo "Megatron OPD training finished. ckpt at $OUTPUT_DIR"
# Megatron 保存到 $OUTPUT_DIR/v{N}-{timestamp}/checkpoint-{step}
LATEST=$(ls -d $OUTPUT_DIR/v[0-9]*/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1)
if [ -z "$LATEST" ]; then
    LATEST=$(ls -d $OUTPUT_DIR/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1)
fi
echo "4B-OPD (teacher=${TEACHER_TAG}) checkpoint: $LATEST"
echo "$LATEST" > $EXP_DIR/latest_ckpt.txt
