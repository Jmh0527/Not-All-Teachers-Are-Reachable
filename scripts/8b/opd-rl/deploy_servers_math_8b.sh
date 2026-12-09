#!/bin/bash
# =============================================================================
# 部署 base + RL-teacher 两个 vLLM 服务 (swift deploy) — Qwen3-8B [math 域]
# =============================================================================
# OPD-RL (megatron rlhf --rlhf_type grpo --ego_lambda) 需要:
#   --init_student_model_server : 加载 base Qwen3-8B (frozen, 提供 init-student sampled-token logprobs)
#   --teacher_model_server      : 加载 8B-RL checkpoint (frozen, 提供 teacher sampled-token logprobs)
#   两个服务的 sampled-token logprobs 在训练端并行拉取,
#   经 log 空间插值 fuse_egeodesic_parsed 融合为 e-geo 目标分布作为 per-token advantage target.
#
# ⚠️ 必须用 `swift deploy` (非 vllm.entrypoints.openai.api_server):
#   GRPO/OPD-RL 训练的 vllm_client.py 调用自定义 /infer/ /health/ /get_world_size/ 端点,
#   这些端点只有 swift deploy (LLMInferEngine 的 server 模式) 才提供.
#
# GPU 分配 (8卡, OPD-RL 阶段):
#   GPU0: base vLLM (8000)    GPU1: RL-teacher vLLM (8001)
#   GPU2-7: OPD-RL 训练 (colocate vLLM, Megatron TP=2, DP=3, vLLM TP=1)
#
# 8B 模型显存预算 (per deploy GPU, TP=1, 80GB H800):
#   8B 权重 (bf16):           ~16 GB
#   KV cache (0.9×80 - 16):    ~56 GB  → ~380K tokens, 48 并发长请求绰绰有余
#   vllm_gpu_memory_utilization=0.9: 72 GB 总计
#   (GPU0/GPU1 为部署专用, 无训练进程, 可用 0.9)
#
# 用法:
#   BASE_MODEL=... TEACHER_MODEL=... bash scripts/8b/opd-rl/deploy_servers_math_8b.sh
# =============================================================================
set -e

DOMAIN=math
export MGEORL_ROOT=${MGEORL_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}

# 基座模型根目录 (含 Qwen3-1.7B/4B/8B/14B/32B), 需自行赋值
export MGEORL_MODEL_ROOT=${MGEORL_MODEL_ROOT:?请先设置 MGEORL_MODEL_ROOT}

# 训练产物根目录 (下有 final_ckpt/, ckpt/), 需自行赋值
export MGEORL_CKPT_ROOT=${MGEORL_CKPT_ROOT:?请先设置 MGEORL_CKPT_ROOT}

# 模型路径
# init_student (base) = Qwen3-8B, teacher = 8B-RL
[ -n "${BASE_MODEL:-}" ] && BASE_MODEL_EXPLICIT=1
[ -n "${TEACHER_MODEL:-}" ] && TEACHER_MODEL_EXPLICIT=1
BASE_MODEL=${BASE_MODEL:-$MGEORL_MODEL_ROOT/Qwen3-8B}
TEACHER_MODEL=${TEACHER_MODEL:-$MGEORL_CKPT_ROOT/final_ckpt/8B_rl}

# 拷贝到 /tmp 加速 (避免 NFS 竞争); 显式传入 BASE_MODEL/TEACHER_MODEL 时保留原路径
if [ -z "${BASE_MODEL_EXPLICIT:-}" ]; then
    if [ ! -d /tmp/Qwen3-8B ]; then
        echo "拷贝 Qwen3-8B (base) 到 /tmp ..."
        cp -r "$BASE_MODEL" /tmp/Qwen3-8B
    fi
    BASE_MODEL=/tmp/Qwen3-8B
fi
if [ -z "${TEACHER_MODEL_EXPLICIT:-}" ]; then
    if [ ! -d /tmp/8B-RL ]; then
        echo "拷贝 8B-RL (teacher) 到 /tmp ..."
        cp -r "$TEACHER_MODEL" /tmp/8B-RL
    fi
    TEACHER_MODEL=/tmp/8B-RL
fi

[ -e "$BASE_MODEL" ]   || { echo "❌ BASE_MODEL 不存在: $BASE_MODEL"; exit 1; }
[ -e "$TEACHER_MODEL" ] || { echo "❌ TEACHER_MODEL 不存在: $TEACHER_MODEL"; exit 1; }

# 服务端口与 GPU
BASE_PORT=${BASE_PORT:-8000}
TEACHER_PORT=${TEACHER_PORT:-8001}
BASE_GPU=${BASE_GPU:-0}
TEACHER_GPU=${TEACHER_GPU:-1}
MAX_LOGPROBS=${MAX_LOGPROBS:-64}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-32768}

# 环境依赖
# pip 源 (内网镜像按需用 PIP_INDEX_URL 覆盖)
export PIP_INDEX_URL=${PIP_INDEX_URL:-https://pypi.org/simple}
export PIP_TRUSTED_HOST=${PIP_TRUSTED_HOST:-pypi.org}
export no_proxy="${no_proxy},${PIP_TRUSTED_HOST}"
export NO_PROXY="${NO_PROXY},${PIP_TRUSTED_HOST}"
cd "$MGEORL_ROOT/ms-swift"
pip install -e . -q 2>/dev/null || true
pip install "vllm==0.19.1" -q 2>/dev/null || true
pip install "transformers==5.9.0" -U -q 2>/dev/null || true

mkdir -p $MGEORL_ROOT/logs $MGEORL_ROOT/configs

# localhost 不走代理
export no_proxy="${no_proxy},localhost,127.0.0.1,::1"
export NO_PROXY="${NO_PROXY},localhost,127.0.0.1,::1"

# ---- 启动 base vLLM 服务 (swift deploy) ----
echo "部署 base vLLM @ $BASE_PORT (GPU${BASE_GPU}, swift deploy, max_model_len=$MAX_MODEL_LEN) ..."
CUDA_VISIBLE_DEVICES=$BASE_GPU \
nohup swift deploy \
    --model "$BASE_MODEL" \
    --model_type qwen3 \
    --template qwen3 \
    --enable_thinking false \
    --infer_backend vllm \
    --host 0.0.0.0 \
    --port $BASE_PORT \
    --max_logprobs $MAX_LOGPROBS \
    --max_length $MAX_MODEL_LEN \
    --vllm_max_model_len $MAX_MODEL_LEN \
    --vllm_gpu_memory_utilization ${VLLM_MEM_UTIL:-0.9} \
    --vllm_tensor_parallel_size 1 \
    > $MGEORL_ROOT/logs/vllm_base_8b_${DOMAIN}.log 2>&1 &
BASE_PID=$!
echo "  base PID=$BASE_PID  log=$MGEORL_ROOT/logs/vllm_base_8b_${DOMAIN}.log"

# ---- 启动 RL-teacher vLLM 服务 (swift deploy) ----
echo "部署 RL-teacher vLLM @ $TEACHER_PORT (GPU${TEACHER_GPU}, swift deploy, max_model_len=$MAX_MODEL_LEN) ..."
CUDA_VISIBLE_DEVICES=$TEACHER_GPU \
nohup swift deploy \
    --model "$TEACHER_MODEL" \
    --model_type qwen3 \
    --template qwen3 \
    --enable_thinking false \
    --infer_backend vllm \
    --host 0.0.0.0 \
    --port $TEACHER_PORT \
    --max_logprobs $MAX_LOGPROBS \
    --max_length $MAX_MODEL_LEN \
    --vllm_max_model_len $MAX_MODEL_LEN \
    --vllm_gpu_memory_utilization ${VLLM_MEM_UTIL:-0.9} \
    --vllm_tensor_parallel_size 1 \
    > $MGEORL_ROOT/logs/vllm_teacher_8b_${DOMAIN}.log 2>&1 &
TEACHER_PID=$!
echo "  teacher PID=$TEACHER_PID  log=$MGEORL_ROOT/logs/vllm_teacher_8b_${DOMAIN}.log"

# ---- 等待两个服务就绪 ----
# 注意: 仅检查 /health/ 不够 — 若端口上有残留旧进程, health check 会命中旧进程
# 而新进程已崩溃. 因此同时检查新进程是否存活 (kill -0).
wait_server() {
    local url="$1" name="$2" pid="$3"
    for i in $(seq 1 120); do
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "❌ $name 进程已退出 (PID=$pid), 请检查日志"; return 1
        fi
        if curl -sf --max-time 5 "$url/health/" >/dev/null 2>&1; then
            echo "[GATE] $name 就绪: $url"; return 0
        fi
        sleep 5
    done
    echo "❌ $name 启动超时: $url"; return 1
}
wait_server "http://localhost:$BASE_PORT" "base vLLM" "$BASE_PID"
wait_server "http://localhost:$TEACHER_PORT" "teacher vLLM" "$TEACHER_PID"

echo "================ 两个服务就绪 (Qwen3-8B, domain=${DOMAIN}) ================"
echo "base (init_student): http://localhost:$BASE_PORT  (PID $BASE_PID, GPU${BASE_GPU})"
echo "teacher (RL-ckpt):   http://localhost:$TEACHER_PORT  (PID $TEACHER_PID, GPU${TEACHER_GPU})"
echo "停止: kill $BASE_PID $TEACHER_PID"

# 记录 PID 与端口供训练脚本读
cat > $MGEORL_ROOT/configs/servers_8b.env << EOF
BASE_SERVER=http://localhost:$BASE_PORT
TEACHER_SERVER=http://localhost:$TEACHER_PORT
BASE_PID=$BASE_PID
TEACHER_PID=$TEACHER_PID
DOMAIN=$DOMAIN
EOF
echo "配置写入 $MGEORL_ROOT/configs/servers_8b.env"
