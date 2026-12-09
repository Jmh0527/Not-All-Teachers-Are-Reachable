#!/bin/bash
# =============================================================================
# OPD-RL (On-Policy Distillation as RL) — e-geo 插值教师 → Qwen3-8B [math 域]
#                                  [Megatron 后端, 单节点 8×H800]
# =============================================================================
# 算法 (GRPO + e-geo OPD-RL):
#   megatron rlhf --rlhf_type grpo
#     --ego_lambda λ          : e-geo log 空间插值 (sampled-token, topk=0)
#     --teacher_kl_coef α     : 教师信号在 per-token advantage 中的系数 (默认 1.0)
#   优势构造 (per-token):
#     adv_t = base_adv + α · (egeo_logp − student_logp.detach())
#     其中 egeo_logp = (1−λ)·init_student_logp + λ·teacher_logp  (log 空间线性插值)
#     在 sampled token 上计算 (topk=0, token-in-token-out).
#   目标: 让 "学生输出分布" 逼近 "教师与初始学生的 log 空间插值 (e-geo mixture)".
#
# e-geo 定义:
#   log q_λ(id) = (1−λ)·log p_s(id) + λ·log p_t(id)   [不归一化, log 空间线性插值]
#   严格归一化分布 q_λ ∝ p_s^(1−λ)·p_t^λ 的常数 log Z_λ 需全词表求和, sampled-token
#   模式拿不到; 因两端均 frozen, 省略 log Z_λ 只给 per-token advantage 加一个与 student
#   参数无关的偏移 (详见 swift/rlhf_trainers/gkd_helpers.py::fuse_egeodesic_parsed_sampled).
#
# λ 取值范围 (rlhf_args 校验):
#   仅校验 0 < λ <= 2 (本地 fork 放宽上限); log 空间插值是有限值组合, 不会产生 −inf/≤0 概率.
#
# 与 OPD (gkd e-geo) 的区别:
#   - OPD (gkd): 全分布 top-K KL (gkd_logits_topk + residual-mass fill), --ego_lambda/--beta 控制 KL 方向
#   - OPD-RL (grpo): sampled-token per-token advantage 注入, 走 GRPO 框架
#     可叠加 DAPO recipe (loss_type=dapo, scale_rewards=none, dynamic_sample ...),
#     也可纯蒸馏 (无 reward_funcs, base_adv=0, 仅教师 KL 信号).
#
# ⚠️ e-geo 需要两个外部 vLLM 服务 (swift deploy):
#   --init_student_model_server : 加载 base Qwen3-8B (frozen, init-student sampled-token logprobs)
#   --teacher_model_server      : 加载 8B-RL checkpoint (frozen, teacher sampled-token logprobs)
#   两个服务的 sampled-token logprobs 并行拉取, fuse_egeodesic_parsed_sampled (log 空间插值) 融合,
#   作为 teacher_per_token_logps 写入 GRPOBatch → expand_advantage_to_per_token 注入 advantage.
#
# 模式切换 (env 控制):
#   REWARD_FUNCS=accuracy   → RL+蒸馏: base_adv = DAPO advantage, 叠加教师 KL 信号
#   REWARD_FUNCS=""         → 纯蒸馏:  base_adv = 0, 仅教师 KL 信号 (纯 OPD-RL distillation)
#   批次/并行参数按模式自动适配 (纯蒸馏 num_generations=1, 无 dynamic_sample).
#
# 数据: data/math/dapo_math_17k_grpo.jsonl (包内) (仅问题, student 自采样)
#   17398 条, 来源: DAPO-Math-17k (数学竞赛题)
#   完整训练: 跑完整 1 epoch (允许训练慢一些), 不限步数。
#
# ======================= 关键设计: Megatron TP=2, DP=3 + vLLM TP=1 =======================
# 沿用 8B OPD-RL 的并行/显存策略 (TP=2 训练, vLLM TP=1).
#
# 8B vs 4B 的核心差异:
#   - 4B: TP=1, vLLM TP=1 — 每卡完整模型, 简单直接
#   - 8B: Megatron TP=2 (训练侧分片), vLLM TP=1 (rollout 侧独立引擎)
#
# 为什么 Megatron TP=2:
#   8B 单卡 bf16 权重 16GB, distributed optimizer (swift 4.4.1 默认) 将 fp32
#   master/grads/AdamW 按 DP 分片. TP=2 时训练侧仅 ~29GB, 留足 headroom.
#   (TP 必须整除 num_attention_heads=32; TP=2 ✓, TP=6 不可行 32%6≠0)
#
# 为什么 vLLM TP=1 (≠ Megatron TP=2):
#   vLLM external_launcher 模式下 TP>1+DP>1 有设备索引 bug:
#     非首 TP group 的 rank 在 kernel warmup (flashinfer_autotune → _dummy_run →
#     synchronize_input_prep → prepare_inputs_event.record()) 处报
#     "Event device index does not match recording stream's device index".
#   vLLM TP=1 → 每个 rank 独立运行完整 vLLM 引擎 (无 TP group), 彻底规避该 bug.
#   权重同步: mcore-bridge.export_weights 内部 _all_gather_tp 会将 Megatron
#   TP=2 分片权重 gather 为完整权重, 再 load_weights 到 vLLM TP=1 引擎 ✓
#   (与 4B 完全相同的 rollout 路径, 只是训练侧 TP 不同)
#
# GPU 分配 (8卡):
#   GPU0:   base vLLM (swift deploy, init_student_model_server)
#   GPU1:   RL-teacher vLLM (swift deploy, teacher_model_server)
#   GPU2-7: OPD-RL 训练 (NPROC=6, Megatron TP=2, DP=3, vLLM TP=1)
#
# Megatron 后端关键特性:
#   1. Megatron (mcore) 后端: 融合 kernel, 通信/计算 overlap → 前向/反向更快
#   2. Megatron TP=2, DP=3: 2 卡张量并行 × 3 数据并行, 6 卡全部利用
#   3. vLLM TP=1: 每个 rank 独立 vLLM 引擎 (规避 external_launcher TP>1 device bug)
#   4. sleep_level=1: vLLM 训练时 sleep 释放权重显存 (~16G), rollout 时 wake_up 恢复,
#      训练 forward/backward 期间腾出 vLLM 权重+KV cache 显存, 解决长序列 logits log_softmax 峰值 OOM
#   5. optimizer_cpu_offload=true: fp32 优化器状态全卸 CPU, 腾 ~7-10G 常驻显存容纳 logits 峰值
#      (HybridDeviceOptimizer 替代 DistributedOptimizer; use_precision_aware_optimizer 与之互斥)
#   6. packing=false + max_length=32768: 避免 Megatron 按 seq_length 分配 logits 导致 OOM
#   7. recompute full+uniform, 1层/checkpoint: 激活重算最省显存 (recompute_num_layers=1 为下限)
#   8. e-geo 融合: trainer 并行拉取 init_student + teacher sampled-token logprobs, log 空间插值
#   9. sequence_parallel=true: Megatron TP>1 时启用序列并行, 减少 TP allreduce 通信量
#
# 显存预算 (per training GPU, Megatron TP=2, DP=3, vLLM TP=1, sleep_level=1, optimizer_cpu_offload, 80GB H800):
#   sleep_level=1: 训练时 vLLM sleep 释放权重, 仅 rollout 时占显存
#   optimizer_cpu_offload: fp32 master/grads/AdamW 状态全卸 CPU (offload_fraction=1),
#     替代 distributed optimizer 的 GPU 分片状态, 腾出 ~7-10G 常驻显存容纳 logits 峰值
#     (HybridDeviceOptimizer 替代 DistributedOptimizer, 走 mcore optimizer/__init__.py 的
#      optimizer_cpu_offload 分支; use_precision_aware_optimizer 与之互斥, 不可同开)
#   rollout 阶段 vLLM (gpu_memory_utilization=0.3, TP=1): ~24 GB (完整 8B 权重 16G + KV cache ~8G)
#   训练阶段 vLLM 释放后训练侧可用: vLLM 权重 ~16G 移出 GPU, 腾给 logits 峰值
#   训练权重 (bf16, Megatron TP=2):                  ~8 GB (8B×2/2)
#   fp32 master/grads/exp_avg/exp_avg_sq:           ~0 GB (cpu_offload=1, 全在 CPU)
#   激活 (recompute uniform, 1层/checkpoint, 32K):   ~5 GB (TP=2 分片后)
#   logits 张量 (32K×151936×bf16/TP=2):              ~1.9 GB (峰值多份临时 ~7G)
#   合计:                                            ~50 GB / 80GB ✓ (余量 ~30GB, 含 logits 峰值)
#
# 批次 (Megatron TP=2, DP=3, vLLM TP=1, world_size=6):
#   rollout_group_size = Megatron TP×PP×CP = 2
#   纯蒸馏: global_batch_size=48, micro=1, num_generations=1
#     48%2==0 ✓, 48%1==0 ✓, per_device=48/6=8 ✓
#     grad_accum = 48/(1×3) = 16
#   RL+蒸馏: global_batch_size=240, micro=1, num_generations=8
#     240%8==0 ✓, 240%2==0 ✓, per_device=240/6=40
#     num_rollout_prompt=240/8=30, 30%3==0 ✓
#     grad_accum = 240/(1×3) = 80
#
# 用法:
#   1. 先部署服务:  bash scripts/8b/opd-rl/deploy_servers_math_8b.sh
#   2. 再跑训练:    bash scripts/8b/opd-rl/run_opd_rl_egeo_math_8b_megatron.sh
#
# 可选环境变量:
#   REWARD_FUNCS=accuracy   # 奖励函数 (accuracy=RL+蒸馏, 空=纯蒸馏); 默认 accuracy
#   TEACHER_KL_COEF=1.0     # 教师信号系数 α (默认 1.0)
#   EGO_LAMBDA=0.9          # e-geo 插值系数 λ (0<λ<1, 加在 teacher 一侧; 默认 0.9)
#   MAX_LENGTH=32768         # 训练截断长度 (默认 32768, 不可调大: logits 峰值已近显存上限)
#   MAX_COMP_LEN=25000       # 生成截断长度
#   MICRO_BATCH_SIZE=1      # 每卡微批次
#   VLLM_MEM_UTIL=0.3       # vLLM 显存占比
# =============================================================================
set -e

# Megatron-LM 源码路径 (mcore-bridge 依赖), 需自行赋值
export MEGATRON_LM_PATH=${MEGATRON_LM_PATH:?"请先设置 MEGATRON_LM_PATH"}

# ---- 0. 实验标识 ----
DOMAIN=math
TODAY=$(date +"%Y%m%d")
EGO_LAMBDA=${EGO_LAMBDA:-0.9}
TEACHER_KL_COEF=${TEACHER_KL_COEF:-1.0}
# 模式: REWARD_FUNCS 非空 → RL+蒸馏 (accuracy); 空 → 纯蒸馏
REWARD_FUNCS=${REWARD_FUNCS-accuracy}
if [ -n "$REWARD_FUNCS" ]; then
    MODE_TAG=rl${MODE_TAG:+_${MODE_TAG}}
else
    MODE_TAG=distill${MODE_TAG:+_${MODE_TAG}}
fi
MODE=opd_rl_8b_${DOMAIN}_egeo${EGO_LAMBDA}_${MODE_TAG}_megatron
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
if [ ! -d /tmp/Qwen3-8B ]; then
    echo "拷贝 Qwen3-8B 到 /tmp ..."
    cp -r $MGEORL_MODEL_ROOT/Qwen3-8B /tmp/Qwen3-8B
fi
STUDENT_MODEL=/tmp/Qwen3-8B
DATASET=$MGEORL_ROOT/data/${DOMAIN}/dapo_math_17k_grpo.jsonl
OUTPUT_DIR=$EXP_DIR

[ -f "$DATASET" ] || { echo "❌ 数据集不存在: $DATASET"; exit 1; }
[ -d "$MEGATRON_LM_PATH" ] || { echo "❌ MEGATRON_LM_PATH 不存在: $MEGATRON_LM_PATH"; exit 1; }

# ---- 4. 教师服务地址 ----
if [ -f "$MGEORL_ROOT/configs/servers_8b.env" ]; then
    source "$MGEORL_ROOT/configs/servers_8b.env"
fi
TEACHER_SERVER=${TEACHER_SERVER:-http://localhost:8001}
INIT_STUDENT_SERVER=${BASE_SERVER:-http://localhost:8000}

# ---- 5. e-geo λ ----
echo "e-geo λ = $EGO_LAMBDA (domain=$DOMAIN, 0<λ<1, log 空间插值, 加在 teacher 一侧)"
echo "teacher_kl_coef α = $TEACHER_KL_COEF"
echo "reward_funcs = '${REWARD_FUNCS}' ($([ -n "$REWARD_FUNCS" ] && echo 'RL+蒸馏' || echo '纯蒸馏'))"

# ---- 模式自适应参数 ----
# RL+蒸馏 (有 reward_funcs): DAPO recipe, num_generations=8, dynamic_sample=true
# 纯蒸馏 (无 reward_funcs):   base_adv=0, num_generations=1, dynamic_sample=false
#   (dynamic_sample 依赖 reward 方差, 纯蒸馏无 reward → 必须关闭)
#
# 8B vs 4B 差异:
#   - Megatron TP=2, DP=3 (4B 用 TP=1, DP=6): 8B 训练侧用 TP=2 分片
#   - vLLM TP=1 (4B 也是 TP=1): rollout 用独立引擎, 规避 vLLM TP>1 device bug
#   - sequence_parallel=true (4B 用 false): Megatron TP>1 时启用序列并行
#   - vllm_gpu_memory_utilization=0.25 (4B 用 0.15; 8B vLLM TP=1 需完整 16G 权重)
if [ -n "$REWARD_FUNCS" ]; then
    # RL+蒸馏: DAPO, 8 generations
    # RL+蒸馏模式: gbs=240, num_gen=8
    NPROC=${NPROC:-6}
    NUM_GENERATIONS=${NUM_GENERATIONS:-8}
    GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-240}
    MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-1}
    DYNAMIC_SAMPLE=${DYNAMIC_SAMPLE:-true}
    LOSS_TYPE=${LOSS_TYPE:-dapo}
    SCALE_REWARDS=${SCALE_REWARDS:-none}
    EPSILON=${EPSILON:-0.2}
    EPSILON_HIGH=${EPSILON_HIGH:-0.28}
    TOP_K_SAMPLING=${TOP_K_SAMPLING:--1}
    BETA=${BETA:-0.0}
else
    # 纯蒸馏: 1 generation
    # 纯蒸馏模式: gbs=48, num_gen=1
    NPROC=${NPROC:-6}
    NUM_GENERATIONS=${NUM_GENERATIONS:-1}
    GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-48}
    MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-1}
    DYNAMIC_SAMPLE=${DYNAMIC_SAMPLE:-false}
    LOSS_TYPE=${LOSS_TYPE:-grpo}
    SCALE_REWARDS=${SCALE_REWARDS:-none}
    EPSILON=${EPSILON:-0.2}
    EPSILON_HIGH=${EPSILON_HIGH:-0.28}
    TOP_K_SAMPLING=${TOP_K_SAMPLING:--1}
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
    echo "❌ $name 不可达: $url  (先跑 deploy_servers_math_8b.sh)"; return 1
}
check_server "$TEACHER_SERVER" "teacher (RL)"
check_server "$INIT_STUDENT_SERVER" "init-student (base)"

echo "================== Megatron OPD-RL e-geo (Qwen3-8B ${DOMAIN}, λ=$EGO_LAMBDA, α=$TEACHER_KL_COEF) =================="
echo "student=$STUDENT_MODEL  teacher=$TEACHER_SERVER  init_student=$INIT_STUDENT_SERVER"
echo "dataset=$DATASET (17398 条)  output=$OUTPUT_DIR"
echo "模式: $([ -n "$REWARD_FUNCS" ] && echo 'RL+蒸馏 (DAPO + 教师 KL)' || echo '纯蒸馏 (仅教师 KL)')"
echo "训练: 完整 1 epoch (不限步数, 允许训练慢一些)"
cd "$MGEORL_ROOT/ms-swift"

# ---- 6. 训练 (Megatron 后端) ----
# 非thinking模式 (与 RL/SFT/OPD/评测统一):
#   --enable_thinking false: 显式关闭 thinking. 学生 rollout 与评测均在此模式下进行.
#   数据 dapo_math_17k_grpo.jsonl 已使用 Format B 提示词.
#
# 并行策略 (8B, 单节点 6 训练卡):
#   Megatron TP=2: 2 卡做张量并行, 每卡仅 8B/2=4B 参数, 显存充裕
#         (TP 必须整除 num_attention_heads=32, TP=2 ✓; TP=6 不可行 32%6≠0)
#   DP=3: 3 数据并行组 (6 卡 / TP=2), 最大化吞吐
#   vLLM TP=1: 每 rank 独立 vLLM 引擎 (≠ Megatron TP=2), 规避 external_launcher
#         TP>1+DP>1 device 索引 bug. 权重同步靠 bridge _all_gather_tp.
#   PP=1, CP=1: 模型不大, 不需要流水线/上下文并行
#   sequence_parallel=true: Megatron TP>1 时启用序列并行, 减少 TP allreduce 通信量
#
# 批次 (按模式自适应, TP=2, DP=3):
#   RL+蒸馏: global_batch_size=240, micro=1, DP=3 → grad_accum=240/(1×3)=80
#            num_generations=8 → 240/8=30 unique prompts/generation
#            240%2==0 ✓ (rollout_group), 30%3==0 ✓ (DP)
#            per_device_generation_batch_size=240/6=40 ✓
#   纯蒸馏:  global_batch_size=48, micro=1, DP=3 → grad_accum=48/(1×3)=16
#            num_generations=1 (纯蒸馏无需多采样)
#            per_device_generation_batch_size=48/6=8 ✓
#
# e-geo 融合 (OPD-RL sampled-token):
#   - init_student_model_server + teacher_model_server 并行拉取 sampled-token logprobs (topk=0)
#   - fuse_egeodesic_parsed_sampled(topk=1): 融合为 log q_λ = (1−λ)·log p_s + λ·log p_t (sampled token)
#     λ∈(0,1) → 纯 log 空间插值, 有限值组合, 无 floor 需求
#   - 融合后 logp 作为 teacher_per_token_logps → expand_advantage_to_per_token 注入:
#       adv_t = base_adv + α · (egeo_logp − student_logp.detach())
#   - student_logp 已是 old/detached logps (policy_per_token_logps=old_per_token_logps), 故 .detach() 天然满足
#
# DAPO recipe (仅 RL+蒸馏 模式生效; 纯蒸馏 loss_type=grpo):
#   loss_type=dapo, scale_rewards=none, dynamic_sample=true,
#   overlong_filter=true, rollout_importance_sampling_mode=token_truncate,
#   top_k=20, beta=0.0, epsilon_high=0.28
#
# 显存优化 (8B + 32K, 解决 step4 logits 峰值 OOM):
#   - sleep_level=1: 训练时 vLLM sleep 释放 ~16G 权重显存, 解决 vocab_parallel_log_softmax
#     在长序列上的多份中间张量峰值 (~7G) 导致的 OOM (sleep_level=0 时峰值达 76.9G/80G)
#   - optimizer_cpu_offload=true (offload_fraction=1): fp32 master/grads/AdamW 状态全卸 CPU,
#     腾出 ~7-10G 常驻显存容纳 vocab_parallel_log_softmax 的 logits 峰值。
#     HybridDeviceOptimizer 替代 DistributedOptimizer (mcore if/elif 互斥分支),
#     use_precision_aware_optimizer 与之互斥, 不可同开。
#     代价: optimizer.step 走 CPUAdam + H2D param copyback, 训练略慢 (可接受)。
#   - vllm_gpu_memory_utilization=0.3 (vLLM TP=1): 完整 8B 权重 16G + KV cache (仅 rollout 期)
#   - max_length=32768: Megatron seq_length=max_length, logits 张量 = 32K×151936×bf16/TP=2
#   - packing=false: 不打包 (Megatron 仍按 seq_length 分配, 但 packing=false 避免满序列)
#   - recompute full+uniform, 1层/checkpoint: 激活重算最省显存 (recompute_num_layers 越小越省,
#     =1 为下限; 改大会减少重算 → 增加激活显存, 方向相反, 勿调大)
#
# 构建 reward_funcs / dynamic_sample 参数 (空 REWARD_FUNCS → 不传 --reward_funcs)
REWARD_ARGS=""
if [ -n "$REWARD_FUNCS" ]; then
    REWARD_ARGS="--reward_funcs $REWARD_FUNCS"
fi
DYNAMIC_SAMPLE_ARG="--dynamic_sample $DYNAMIC_SAMPLE"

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
    --init_student_model_server "$INIT_STUDENT_SERVER" \
    --ego_lambda $EGO_LAMBDA \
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
    --temperature 0.7 \
    --top_p 1.0 \
    --top_k $TOP_K_SAMPLING \
    --max_length ${MAX_LENGTH:-32768} \
    --max_completion_length ${MAX_COMP_LEN:-25000} \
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
    --tensor_model_parallel_size 2 \
    --pipeline_model_parallel_size 1 \
    --context_parallel_size 1 \
    --sequence_parallel true \
    --use_vllm true \
    --vllm_mode colocate \
    --vllm_gpu_memory_utilization ${VLLM_MEM_UTIL:-0.3} \
    --vllm_tensor_parallel_size 1 \
    --vllm_max_model_len ${VLLM_MAX_LEN:-32768} \
    --sleep_level 1 \
    --optimizer_cpu_offload true \
    --optimizer_offload_fraction 1 \
    --recompute_granularity full \
    --recompute_method uniform \
    --recompute_num_layers 1 \
    --packing false \
    --attention_backend flash \
    --overlap_grad_reduce true \
    --overlap_param_gather true \
    --truncation_strategy left \
    $DYNAMIC_SAMPLE_ARG \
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

echo "Megatron OPD-RL training finished. ckpt at $OUTPUT_DIR"
# Megatron 保存到 $OUTPUT_DIR/v{N}-{timestamp}/checkpoint-{step}
LATEST=$(ls -d $OUTPUT_DIR/v[0-9]*/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1)
if [ -z "$LATEST" ]; then
    LATEST=$(ls -d $OUTPUT_DIR/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1)
fi
echo "8B-OPD-RL (Megatron) checkpoint: $LATEST"
echo "$LATEST" > $EXP_DIR/latest_ckpt.txt
