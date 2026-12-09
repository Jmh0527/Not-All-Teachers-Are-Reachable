#!/bin/bash
# =============================================================================
# 部署教师模型 vLLM 服务 (swift deploy, TP=2 双卡) — 跨尺寸 OPD 教师
# =============================================================================
# 与 deploy_servers_xmgeo_4b.sh 的区别:
#   - 只部署【一个】教师端点 (无 init_student / base 端点): 本实验不走 m-geo/e-geo,
#     teacher logp 直接作为 per-token advantage target, 不需要冻结的 init-student。
#   - 教师用 2 张卡 (TP=2), 因为 14B/32B 单卡放不下或余量过紧。
#
# ⚠️ 必须用 `swift deploy` (非 vllm.entrypoints.openai.api_server):
#   OPD-RL 的 vllm_client.py 调用自定义 /infer/ /health/ /get_world_size/ 端点,
#   这些端点只有 swift deploy (LLMInferEngine 的 server 模式) 才提供.
#
# 跨尺寸可行性: Qwen3-4B / 8B / 14B / 32B 词表同为 151936, tokenizer 相同
#   → sampled-token logprob 按 token id 对齐, 训练端无需任何修改.
#
# GPU 分配 (per machine, 8×H800):
#   GPU0-1: teacher vLLM (TP=2, port 8001)
#   GPU2-7: OPD 训练 (colocate vLLM)
#
# 显存预算 (TP=2 切分, per GPU, 80GB H800):
#   Qwen3-8B : 权重 16.4G/2 = 8.2G,  util 0.45 → 36G, KV ~28G  (~190K tokens)
#   Qwen3-14B: 权重 28G/2   = 14G,   util 0.55 → 44G, KV ~30G  (~115K tokens)
#   Qwen3-32B: 权重 62G/2   = 31G,   util 0.85 → 69G, KV ~38G  (~145K tokens)
#
# 用法:
#   TEACHER_MODEL=/.../Qwen3-14B TEACHER_TAG=14B bash scripts/4b/opd-rl/deploy_servers_teacher_x2gpu.sh
#
# 可选环境变量:
#   TEACHER_MODEL        教师权重路径 (必填)
#   TEACHER_TAG          标签, 用于日志/环境文件名 (默认 由路径 basename 推导)
#   TEACHER_PORT         端口 (默认 8001)
#   TEACHER_GPUS         GPU 列表 (默认 0,1)
#   TEACHER_TP           张量并行度 (默认 2)
#   TEACHER_MEM_UTIL     vLLM 显存占比 (默认 0.55)
#   TEACHER_MAX_MODEL_LEN (默认 12288, 与训练侧 max_length 一致)
#   WAIT_ITERS           等待就绪轮数, 每轮 5s (默认 240 = 20 分钟)
# =============================================================================
set -e

DOMAIN=math
export MGEORL_ROOT=${MGEORL_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}

TEACHER_MODEL=${TEACHER_MODEL:-}
[ -n "$TEACHER_MODEL" ] || { echo "❌ 必须指定 TEACHER_MODEL"; exit 1; }
[ -e "$TEACHER_MODEL" ] || { echo "❌ TEACHER_MODEL 不存在: $TEACHER_MODEL"; exit 1; }

TEACHER_TAG=${TEACHER_TAG:-$(basename "$TEACHER_MODEL")}
TEACHER_PORT=${TEACHER_PORT:-8001}
TEACHER_GPUS=${TEACHER_GPUS:-0,1}
TEACHER_TP=${TEACHER_TP:-2}
TEACHER_MEM_UTIL=${TEACHER_MEM_UTIL:-0.55}
TEACHER_MAX_MODEL_LEN=${TEACHER_MAX_MODEL_LEN:-12288}
MAX_LOGPROBS=${MAX_LOGPROBS:-64}
WAIT_ITERS=${WAIT_ITERS:-240}
ENV_FILE=$MGEORL_ROOT/configs/servers_4b_teacher${TEACHER_TAG}.env
LOG_FILE=$MGEORL_ROOT/logs/vllm_teacher_${TEACHER_TAG}_${DOMAIN}.log

# 环境依赖
# pip 源 (内网镜像按需用 PIP_INDEX_URL 覆盖)
export PIP_INDEX_URL=${PIP_INDEX_URL:-https://pypi.org/simple}
export PIP_TRUSTED_HOST=${PIP_TRUSTED_HOST:-pypi.org}
export no_proxy="${no_proxy},${PIP_TRUSTED_HOST}"
export NO_PROXY="${NO_PROXY},${PIP_TRUSTED_HOST}"
export no_proxy="${no_proxy},localhost,127.0.0.1,::1"
export NO_PROXY="${NO_PROXY},localhost,127.0.0.1,::1"
cd "$MGEORL_ROOT/ms-swift"
pip install -e . -q 2>/dev/null || true
pip install "vllm==0.19.1" -q 2>/dev/null || true
pip install "transformers==5.9.0" -U -q 2>/dev/null || true

mkdir -p $MGEORL_ROOT/logs $MGEORL_ROOT/configs

# ---- 清理旧教师 ----
# ⚠️ 关键: swift deploy 的实际命令行是
#     python .../_aclcode/ms-swift/swift/cli/deploy.py --model ...
#   其中【不含】'swift deploy' 这个子串, 所以 pkill -f 'swift deploy' 永远匹配不到!
#   必须用 deploy.py 路径 + VLLM 双 pattern。
#   ⚠️ 严禁 pkill -f python (会误杀 litellm 等共享进程)。
kill_old_teachers() {
    pkill -f 'swift/cli/deploy\.py' 2>/dev/null || true
    pkill -f 'swift deploy'         2>/dev/null || true
    pkill -f VLLM                   2>/dev/null || true
}
if curl -sf --max-time 3 "http://localhost:$TEACHER_PORT/health/" >/dev/null 2>&1; then
    echo "⚠️  端口 $TEACHER_PORT 已有服务在跑, 先停掉旧教师 ..."
    kill_old_teachers
    sleep 8
fi

# 端口必须空出来。否则 swift 的 find_free_port 会静默顺延到 8002, 而 env 仍写 8001
# → 训练门 curl 8001 命中的是【旧】教师, 新教师躲在 8002 里无人使用,
#   同时 GPU0-1 上驻留两份权重 → EngineCore 崩溃 → 所有请求 500。
for i in $(seq 1 30); do
    curl -sf --max-time 2 "http://localhost:$TEACHER_PORT/health/" >/dev/null 2>&1 || break
    if [ "$i" -eq 1 ]; then
        echo "  端口 $TEACHER_PORT 仍被占用, 再强杀一轮 ..."
        kill_old_teachers
        sleep 5
    fi
    sleep 2
done
if curl -sf --max-time 2 "http://localhost:$TEACHER_PORT/health/" >/dev/null 2>&1; then
    echo "❌ 端口 $TEACHER_PORT 仍被占用, 拒绝部署 (否则端口会静默顺延, 训练连错端点)"
    echo "   占用进程:"
    ss -lptn "sport = :$TEACHER_PORT" 2>/dev/null || true
    exit 1
fi

echo "[$(date +%T)] 部署 teacher vLLM @ :$TEACHER_PORT (GPU${TEACHER_GPUS}, TP=${TEACHER_TP}, util=${TEACHER_MEM_UTIL}) ..."
echo "  teacher model: $TEACHER_MODEL"

CUDA_VISIBLE_DEVICES=$TEACHER_GPUS \
nohup swift deploy \
    --model "$TEACHER_MODEL" \
    --model_type qwen3 \
    --template qwen3 \
    --enable_thinking false \
    --infer_backend vllm \
    --host 0.0.0.0 \
    --port $TEACHER_PORT \
    --max_logprobs $MAX_LOGPROBS \
    --max_length $TEACHER_MAX_MODEL_LEN \
    --vllm_max_model_len $TEACHER_MAX_MODEL_LEN \
    --vllm_gpu_memory_utilization $TEACHER_MEM_UTIL \
    --vllm_tensor_parallel_size $TEACHER_TP \
    --vllm_data_parallel_size 1 \
    > $LOG_FILE 2>&1 &
TEACHER_PID=$!
echo "  teacher PID=$TEACHER_PID  log=$LOG_FILE"

# 等待就绪: 同时检查进程存活 (避免 health 命中旧进程)
for i in $(seq 1 $WAIT_ITERS); do
    if ! kill -0 "$TEACHER_PID" 2>/dev/null; then
        echo "❌ teacher 进程已退出 (PID=$TEACHER_PID), 日志尾部:"
        tail -40 "$LOG_FILE" || true
        exit 1
    fi
    if curl -sf --max-time 5 "http://localhost:$TEACHER_PORT/health/" >/dev/null 2>&1; then
        echo "[GATE] teacher 就绪: http://localhost:$TEACHER_PORT (等待 $((i*5))s)"
        break
    fi
    if [ "$i" -eq "$WAIT_ITERS" ]; then
        echo "❌ teacher 启动超时 (${WAIT_ITERS}×5s), 日志尾部:"
        tail -40 "$LOG_FILE" || true
        exit 1
    fi
    sleep 5
done

# 实际监听端口校验: swift 的 find_free_port 在端口被占时会【静默顺延】,
# 而 env 里写的仍是请求端口 → 训练会连到别的进程上。这里以日志为准做硬校验。
ACTUAL_PORT=$(tr -d '\000' < "$LOG_FILE" | grep -oE 'Uvicorn running on http://[0-9.]+:[0-9]+' \
              | tail -1 | grep -oE '[0-9]+$')
if [ -n "$ACTUAL_PORT" ] && [ "$ACTUAL_PORT" != "$TEACHER_PORT" ]; then
    echo "❌ 端口被静默顺延: 请求 $TEACHER_PORT, 实际监听 $ACTUAL_PORT"
    echo "   说明还有旧进程占着 $TEACHER_PORT, 先彻底清理再重跑本脚本"
    exit 1
fi
echo "[GATE] teacher 监听端口=${ACTUAL_PORT:-$TEACHER_PORT} (期望 $TEACHER_PORT)"

# TP 自校验: /get_world_size/ 在本部署路径下返回 404, 改用 vLLM worker 日志里的 world_size
WS=$(tr -d '\000' < "$LOG_FILE" | grep -oE 'world_size=[0-9]+' | tail -1 | cut -d= -f2)
echo "[GATE] teacher world_size=${WS:-?} (期望 $TEACHER_TP)"
if [ -n "$WS" ] && [ "$WS" != "$TEACHER_TP" ]; then
    echo "❌ teacher TP 未生效 (日志 world_size=$WS, 期望 $TEACHER_TP)"
    exit 1
fi

echo "================ 教师服务就绪 (tag=${TEACHER_TAG}, domain=${DOMAIN}) ================"
echo "teacher: http://localhost:$TEACHER_PORT  (PID $TEACHER_PID, GPU${TEACHER_GPUS}, TP=$TEACHER_TP)"
echo "停止: kill $TEACHER_PID"

# 记录 PID 与端口供训练脚本读 (每台机器各写自己那份, 避免三机并发写同一文件)
cat > $ENV_FILE << EOF
TEACHER_SERVER=http://localhost:$TEACHER_PORT
TEACHER_PID=$TEACHER_PID
TEACHER_TAG=$TEACHER_TAG
TEACHER_MODEL=$TEACHER_MODEL
DOMAIN=$DOMAIN
EOF
echo "配置写入 $ENV_FILE"
