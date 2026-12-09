#!/bin/bash
# =============================================================================
# 部署 MOPD 双教师 vLLM 服务 (swift deploy) — Qwen3-4B [math+code 双域]
# =============================================================================
# 标准 MOPD (路由式) 需要 2 个教师服务, 训练端按样本 opd_teacher 标签路由:
#   math 教师 : 4B_rl/checkpoint-543        (dapo_math_17k RL 产物, accuracy 奖励)
#   code 教师 : rl_grpo_4b_code ckpt-543    (code_17k_grpo_meta RL 产物, g_opd 沙箱)
#
# 部署位置: 4×8 集群的 node0 (MASTER) 的 GPU0/GPU1 — swift 教师打分 client 只在
# 全局 last rank 建立连接, 多节点训练下只有 node3 一个进程拉全部打分请求, 但
# 服务本身部署在 node0 (训练进程经内网 HTTP 跨节点访问, prompt_logprobs 响应
# 每样本 ~几百 KB, 内网无压力)。
#
# ⚠️ 必须用 `swift deploy` (非 vllm.entrypoints.openai.api_server):
#   GRPO/OPD-RL 训练的 vllm_client.py 调用自定义 /infer/ /health/ 端点.
#
# ⚠️ code 教师 ckpt 的 args.json 挂着 external_plugins=[g_opd_reward.py], swift deploy
#   启动时硬 import 该插件 → 依赖 pyext (prime_code testing_util). 20261127 曾因
#   node0 缺 pyext 直接 ModuleNotFoundError 退出. 本脚本部署前先装齐:
#   python-Levenshtein + jsonpickle (pip) + pyext (vendor 拷贝, 见下; 训练节点由 launcher 统一装).
#
# 显存 (each, TP=1, 80GB H800): 权重 ~8GB + KV cache 0.35×80−8 ≈ 20GB
#
# 用法 (node0 上, 由 run_{probmix,logmix}_4b_mathcode_multinode.sh 自动调用;
#       也可手动执行, 此时需自行导出下面几个路径变量):
#   bash scripts/4b/opd-rl/deploy_servers_mathcode_4b_mopd.sh
# 停止:
#   pkill -f VLLM; pkill -f 'swift deploy'
# =============================================================================
set -e

export MGEORL_ROOT=${MGEORL_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}
PROJ=$MGEORL_ROOT

# 训练产物根目录 (下有 final_ckpt/, ckpt/), 需自行赋值
export MGEORL_CKPT_ROOT=${MGEORL_CKPT_ROOT:?请先设置 MGEORL_CKPT_ROOT}

MATH_TEACHER=${MATH_TEACHER:-$MGEORL_CKPT_ROOT/final_ckpt/4B_rl/checkpoint-543}
# code 教师取 code RL run 的 checkpoint-543 (路径含时间戳, 需按实际 run 目录覆盖)
CODE_TEACHER=${CODE_TEACHER:?请先设置 CODE_TEACHER (code RL 教师 checkpoint 路径)}

[ -e "$MATH_TEACHER" ] || { echo "❌ math 教师不存在: $MATH_TEACHER"; exit 1; }
[ -e "$CODE_TEACHER" ] || { echo "❌ code 教师不存在: $CODE_TEACHER"; exit 1; }

MATH_PORT=${MATH_PORT:-8000}
CODE_PORT=${CODE_PORT:-8001}
MATH_GPU=${MATH_GPU:-0}
CODE_GPU=${CODE_GPU:-1}
MAX_LOGPROBS=${MAX_LOGPROBS:-64}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-12288}

# pip 源 (内网镜像按需用 PIP_INDEX_URL 覆盖)
export PIP_INDEX_URL=${PIP_INDEX_URL:-https://pypi.org/simple}
export PIP_TRUSTED_HOST=${PIP_TRUSTED_HOST:-pypi.org}
export no_proxy="${no_proxy},${PIP_TRUSTED_HOST}"
export NO_PROXY="${NO_PROXY},${PIP_TRUSTED_HOST}"
# 逐条 -i 显式指定源 (节点 pip.conf 可能指向不可用默认源, 仅靠 export 曾被覆盖)
PIP_SRC="-i ${PIP_INDEX_URL:-https://pypi.org/simple}"
cd "$MGEORL_ROOT/ms-swift"
pip install $PIP_SRC -e . -q || echo "[WARN] ms-swift -e . 失败, 继续"
pip install $PIP_SRC "vllm==0.19.1" -q || echo "[WARN] vllm 失败, 继续"
pip install $PIP_SRC "transformers==5.9.0" -U -q || echo "[WARN] transformers 失败, 继续"

# ---- g_opd 插件依赖 (code ckpt external_plugins 硬 import 链, 缺失则 deploy 直接死) ----
echo "安装 code 教师插件依赖 (python-Levenshtein / jsonpickle) ..."
pip install $PIP_SRC python-Levenshtein jsonpickle -q \
    || echo "[WARN] Levenshtein/jsonpickle 失败 (可选依赖), 继续"
# ⚠️ pyext 不可 pip install: 0.7 只有 sdist 且 setup.py 顶层 import pyext 在 py3.11+
#   自爆 (inspect.getargspec 已删, 20261127 报错) → vendor 单文件拷进 site-packages
#   (修法同 scripts/4b/rl/run_rl_grpo_4b_code_multinode_train.sh, 20261124 code RL 验证过)
PYEXT_VENDOR=${PYEXT_VENDOR:-$MGEORL_ROOT/scripts/4b/rl/vendor/pyext.py}
if ! python3 -c "import pyext" 2>/dev/null; then
    [ -f "$PYEXT_VENDOR" ] || { echo "❌ 缺 vendor pyext.py: $PYEXT_VENDOR"; exit 1; }
    cp "$PYEXT_VENDOR" "$(python3 -c 'import site; print(site.getsitepackages()[0])')/pyext.py"
    echo "[deps] vendored pyext.py -> site-packages"
fi
python3 -c "from pyext import RuntimeModule" 2>/dev/null \
    || { echo "❌ pyext 不可用, code 教师 deploy 会因 ModuleNotFoundError 退出"; exit 1; }
echo "[GATE] g_opd 插件依赖就绪"

mkdir -p $PROJ/logs
export no_proxy="${no_proxy},localhost,127.0.0.1,::1"
export NO_PROXY="${NO_PROXY},localhost,127.0.0.1,::1"

echo "部署 math 教师 vLLM @ $MATH_PORT (GPU$MATH_GPU) ..."
CUDA_VISIBLE_DEVICES=$MATH_GPU \
nohup swift deploy \
    --model "$MATH_TEACHER" \
    --enable_thinking false \
    --infer_backend vllm \
    --host 0.0.0.0 \
    --port $MATH_PORT \
    --max_logprobs $MAX_LOGPROBS \
    --max_length $MAX_MODEL_LEN \
    --vllm_max_model_len $MAX_MODEL_LEN \
    --vllm_gpu_memory_utilization ${VLLM_MEM_UTIL:-0.35} \
    --vllm_tensor_parallel_size 1 \
    > $PROJ/logs/vllm_teacher_math_4b_mopd.log 2>&1 &
MATH_PID=$!
echo "  math teacher PID=$MATH_PID  log=$PROJ/logs/vllm_teacher_math_4b_mopd.log"

echo "部署 code 教师 vLLM @ $CODE_PORT (GPU$CODE_GPU) ..."
CUDA_VISIBLE_DEVICES=$CODE_GPU \
nohup swift deploy \
    --model "$CODE_TEACHER" \
    --enable_thinking false \
    --infer_backend vllm \
    --host 0.0.0.0 \
    --port $CODE_PORT \
    --max_logprobs $MAX_LOGPROBS \
    --max_length $MAX_MODEL_LEN \
    --vllm_max_model_len $MAX_MODEL_LEN \
    --vllm_gpu_memory_utilization ${VLLM_MEM_UTIL:-0.35} \
    --vllm_tensor_parallel_size 1 \
    > $PROJ/logs/vllm_teacher_code_4b_mopd.log 2>&1 &
CODE_PID=$!
echo "  code teacher PID=$CODE_PID  log=$PROJ/logs/vllm_teacher_code_4b_mopd.log"

wait_server() {
    local url="$1" name="$2"
    for i in $(seq 1 120); do
        if curl -sf --max-time 5 "$url/health/" >/dev/null 2>&1; then
            echo "[GATE] $name 就绪: $url"; return 0
        fi
        sleep 5
    done
    echo "❌ $name 启动超时: $url"; return 1
}
wait_server "http://localhost:$MATH_PORT" "math teacher"
wait_server "http://localhost:$CODE_PORT" "code teacher"

echo "================ 双教师服务就绪 (MOPD 4×8) ================"
echo "math teacher (4B_rl ckpt-543):  http://$(hostname -I | awk '{print $1}'):$MATH_PORT  (GPU$MATH_GPU, PID $MATH_PID)"
echo "code teacher (rl_grpo ckpt-543): http://$(hostname -I | awk '{print $1}'):$CODE_PORT  (GPU$CODE_GPU, PID $CODE_PID)"
echo "停止: kill $MATH_PID $CODE_PID"
