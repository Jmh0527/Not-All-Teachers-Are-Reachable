#!/bin/bash
# =============================================================================
# 部署 e-geo 路由外推 (ExOPD λ=1.2) 三端点 vLLM 服务 — Qwen3-4B [math+code]
# =============================================================================
# 三端点, 占用 node0 的 GPU0/GPU1 两张卡 (4B 单份 ~8GB, 两张卡各放 1.5 份):
#
#   GPU0: math 教师  @8000  final_ckpt/4B_rl/checkpoint-543                (dapo_math RL 产物)
#   GPU1: code 教师  @8001  code RL run 的 checkpoint-543                  (code_17k RL 产物)
#   GPU1: 自身(init) @8002  Qwen3-4B base (frozen)          (训练起点, 与 GPU1 的 code 教师共卡)
#
# ⚠️ 为什么 init-student 可以和 code 教师共用 GPU1:
#   vllm_gpu_memory_utilization 是「本引擎在整卡上的总占用上限」, 不是增量额度。
#   后启动的引擎可用 KV ≈ util×80 − 先启动者已占的全部足迹 − 自身权重(7.56) − cudagraph。
#   所以共卡时必须 util 之和 > 1, 且两者必须严格串行启动(先起者健康后再起后者)。
#   ⚠️ 但 util 只管 KV 预留, 打分请求的 fp32 logits 等临时张量在预留之外, 必须另留余量。
#   当前 code util=0.22(先) / init util=0.52(后), 物理合计约 66/79 GiB, 留约 13 GiB 给激活值。
#   若显存吃紧可用 INIT_ON_SEPARATE_GPU=1 把 init 挪到 GPU2 —— 但注意 node0 的 GPU2
#   属于训练进程(CUDA_VISIBLE_DEVICES=2,3,4,5,6,7), 训练在跑时不可用。
#
# 训练目标 (train 脚本侧): log q(y) = (1−λ)·log p_init(y) + λ·log p_routed(y), λ=1.2
#   = 1.2·log p_teacher(y) − 0.2·log p_init(y)      ← 外推越过教师
#   每个样本按数据集 opd_teacher 顶层列路由到 math 或 code 教师; init 端点全局共用。
#
# ⚠️ 必须用 `swift deploy` (非 vllm.entrypoints.openai.api_server):
#   vllm_client.py 调用自定义 /infer/ /health/ 端点。
#
# ⚠️ code 教师 ckpt 的 args.json 挂 external_plugins=[g_opd_reward.py], swift deploy
#   启动时硬 import → 依赖 pyext (prime_code). 缺 pyext 会直接退出。
#   本脚本部署前先装齐: python-Levenshtein + jsonpickle + pyext (vendor 拷贝)。
#
# 用法 (node0 上, 由 run_exopd12_4b_mathcode_multinode.sh 自动调用):
#   bash scripts/4b/opd-rl/deploy_servers_mathcode_4b_exopd.sh
# 停止:
#   pkill -f 'swift deploy'
# =============================================================================
set -e

export MGEORL_ROOT=${MGEORL_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}
PROJ=$MGEORL_ROOT

# 训练产物根目录 (下有 final_ckpt/, ckpt/), 需自行赋值
export MGEORL_CKPT_ROOT=${MGEORL_CKPT_ROOT:?请先设置 MGEORL_CKPT_ROOT}
# 基座模型根目录 (含 Qwen3-1.7B/4B/8B/14B/32B), 需自行赋值
export MGEORL_MODEL_ROOT=${MGEORL_MODEL_ROOT:?请先设置 MGEORL_MODEL_ROOT}

MATH_TEACHER=${MATH_TEACHER:-$MGEORL_CKPT_ROOT/final_ckpt/4B_rl/checkpoint-543}
# code 教师取 code RL run 的 checkpoint-543 (路径含时间戳, 需按实际 run 目录覆盖)
CODE_TEACHER=${CODE_TEACHER:?请先设置 CODE_TEACHER (code RL 教师 checkpoint 路径)}
INIT_STUDENT=${INIT_STUDENT:-$MGEORL_MODEL_ROOT/Qwen3-4B}

[ -e "$MATH_TEACHER" ] || { echo "❌ math 教师不存在: $MATH_TEACHER"; exit 1; }
[ -e "$CODE_TEACHER" ] || { echo "❌ code 教师不存在: $CODE_TEACHER"; exit 1; }
[ -e "$INIT_STUDENT" ] || { echo "❌ init-student (base 4B) 不存在: $INIT_STUDENT"; exit 1; }

MATH_PORT=${MATH_PORT:-8000}
CODE_PORT=${CODE_PORT:-8001}
INIT_PORT=${INIT_PORT:-8002}

# ---- GPU 布局 ----
# 默认: GPU0=math, GPU1=code + init (两张卡放三个服务)
# INIT_ON_SEPARATE_GPU=1 时: GPU0=math, GPU1=code, GPU2=init (三张卡各一份, util 可放大)
INIT_ON_SEPARATE_GPU=${INIT_ON_SEPARATE_GPU:-0}
MATH_GPU=${MATH_GPU:-0}
CODE_GPU=${CODE_GPU:-1}
if [ "$INIT_ON_SEPARATE_GPU" = "1" ]; then
    INIT_GPU=${INIT_GPU:-2}
    MATH_UTIL=${MATH_UTIL:-0.42}
    CODE_UTIL=${CODE_UTIL:-0.42}
    INIT_UTIL=${INIT_UTIL:-0.42}
else
    INIT_GPU=${INIT_GPU:-1}          # 与 code 教师共卡
    MATH_UTIL=${MATH_UTIL:-0.42}
    # ⚠️ GPU1 共卡时的显存账 (上一版 0.30/0.60 会 OOM):
    #    (1) util 是「本引擎在整卡上的总占用上限」, 后启动者可用 KV
    #        ≈ util×80 − 先启动者已占的全部足迹 − 自身权重(7.56) − cudagraph。
    #        故共卡时两者之和必须 > 1, 且后起者要大到装下前者。
    #    (2) 但 util 只决定 KV 预留, **激活值/logits 等运行时临时张量不计入预留**,
    #        必须额外留白。实测 0.30/0.60 时 code 26.48 + init 52.31 = 78.79 GiB,
    #        仅剩 292 MiB, 第一个 /infer/ 打分请求在
    #        logits.log_softmax(dim=-1, fp32) 处要 1.04 GiB 直接 OOM。
    #        单个 2048-token prefill 的 fp32 logits = 2048×151936×4 ≈ 1.04 GiB。
    #    现取 0.22/0.52 (顺序固定为 code 先起、等健康后再起 init):
    #      code: 0.22×80=17.6 − 7.56 − 0.65 ≈ 9.4 GiB KV, 物理 ≈ 20 GiB
    #      init: 0.52×80=41.6 − 20(code足迹) − 7.56 − 0.1 ≈ 13.9 GiB KV, 物理 ≈ 46 GiB
    #     物理合计 ≈ 66 GiB < 79 GiB → 约 13 GiB 运行时余量。改这两个值务必按上式重算。
    CODE_UTIL=${CODE_UTIL:-0.22}     # 与 init 共 GPU1, 先启动
    INIT_UTIL=${INIT_UTIL:-0.52}     # 与 code 共 GPU1, 后启动
fi

# 运行时临时张量(激活/logits)靠这段减少碎片, vLLM 自己的 OOM 提示也建议开。
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}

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
echo "安装 code 教师插件依赖 (python-Levenshtein / jsonpickle / pyext) ..."
pip install $PIP_SRC python-Levenshtein jsonpickle -q \
    || echo "[WARN] Levenshtein/jsonpickle 失败 (可选依赖), 继续"
# ⚠️ pyext 不可 pip install: 0.7 只有 sdist 且 setup.py 顶层 import pyext 在 py3.11+
#   自爆 (inspect.getargspec 已删) → vendor 单文件拷进 site-packages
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

# ---- 三个服务 ----
echo "部署 math 教师 vLLM @ $MATH_PORT (GPU$MATH_GPU, util=$MATH_UTIL) ..."
CUDA_VISIBLE_DEVICES=$MATH_GPU \
nohup swift deploy \
    --model "$MATH_TEACHER" --enable_thinking false --infer_backend vllm \
    --host 0.0.0.0 --port $MATH_PORT --max_logprobs $MAX_LOGPROBS \
    --max_length $MAX_MODEL_LEN --vllm_max_model_len $MAX_MODEL_LEN \
    --vllm_gpu_memory_utilization $MATH_UTIL --vllm_tensor_parallel_size 1 \
    > $PROJ/logs/vllm_teacher_math_4b_exopd.log 2>&1 &
MATH_PID=$!
echo "  math teacher PID=$MATH_PID  log=$PROJ/logs/vllm_teacher_math_4b_exopd.log"

echo "部署 code 教师 vLLM @ $CODE_PORT (GPU$CODE_GPU, util=$CODE_UTIL) ..."
CUDA_VISIBLE_DEVICES=$CODE_GPU \
nohup swift deploy \
    --model "$CODE_TEACHER" --enable_thinking false --infer_backend vllm \
    --host 0.0.0.0 --port $CODE_PORT --max_logprobs $MAX_LOGPROBS \
    --max_length $MAX_MODEL_LEN --vllm_max_model_len $MAX_MODEL_LEN \
    --vllm_gpu_memory_utilization $CODE_UTIL --vllm_tensor_parallel_size 1 \
    > $PROJ/logs/vllm_teacher_code_4b_exopd.log 2>&1 &
CODE_PID=$!
echo "  code teacher PID=$CODE_PID  log=$PROJ/logs/vllm_teacher_code_4b_exopd.log"

# init-student 与 code 教师共卡时必须严格串行: 等 code 把手里的显存占实了再起 init。
# 固定 sleep 不可靠 —— 两个进程 import 耗时不同(code 约 24s, init 约 4s, 模块已缓存),
# 会被吃掉, 导致两边几乎同时做 KV 分配, 后起者算出负的可用显存。
wait_server() {
    local url="$1" name="$2"
    for i in $(seq 1 150); do
        if curl -sf --max-time 5 "$url/health/" >/dev/null 2>&1; then
            echo "[GATE] $name 就绪: $url"; return 0
        fi
        sleep 5
    done
    echo "❌ $name 启动超时: $url"; return 1
}

if [ "$INIT_GPU" = "$CODE_GPU" ] && [ "$INIT_ON_SEPARATE_GPU" != "1" ]; then
    echo "GPU$INIT_GPU 共卡: 等 code 教师健康后再起 init-student..."
    wait_server "http://localhost:$CODE_PORT" "code teacher" || exit 1
fi
echo "部署 init-student vLLM @ $INIT_PORT (GPU$INIT_GPU, util=$INIT_UTIL) ..."
CUDA_VISIBLE_DEVICES=$INIT_GPU \
nohup swift deploy \
    --model "$INIT_STUDENT" --enable_thinking false --infer_backend vllm \
    --host 0.0.0.0 --port $INIT_PORT --max_logprobs $MAX_LOGPROBS \
    --max_length $MAX_MODEL_LEN --vllm_max_model_len $MAX_MODEL_LEN \
    --vllm_gpu_memory_utilization $INIT_UTIL --vllm_tensor_parallel_size 1 \
    > $PROJ/logs/vllm_init_student_4b_exopd.log 2>&1 &
INIT_PID=$!
echo "  init-student PID=$INIT_PID  log=$PROJ/logs/vllm_init_student_4b_exopd.log"

wait_server "http://localhost:$MATH_PORT" "math teacher"
wait_server "http://localhost:$CODE_PORT" "code teacher"
wait_server "http://localhost:$INIT_PORT" "init-student"

echo "============ 三端点服务就绪 (e-geo 路由外推 λ=1.2) ============"
IP=$(hostname -I | awk '{print $1}')
echo "math teacher  (4B_rl ckpt-543):      http://$IP:$MATH_PORT   (GPU$MATH_GPU, PID $MATH_PID)"
echo "code teacher  (code RL ckpt-543):     http://$IP:$CODE_PORT   (GPU$CODE_GPU, PID $CODE_PID)"
echo "init-student  (Qwen3-4B base frozen): http://$IP:$INIT_PORT   (GPU$INIT_GPU, PID $INIT_PID)"
echo "目标: log q = 1.2·log p_routed − 0.2·log p_init"
echo "停止: kill $MATH_PID $CODE_PID $INIT_PID"
