#!/bin/bash
# =============================================================================
# e-geo 路由外推 (ExOPD λ=1.2) — Qwen3-4B [math+code 双域] [4×8 H800] — 一键 Launcher
# =============================================================================
# 一键流程 (deploy_servers_mathcode_4b_exopd.sh 已并入, 无需单独跑部署):
#   [1/3] 4 节点并行 ssh 环境安装 (训练栈钉版本 + g_opd 插件依赖 pyext 等, 幂等)
#   [2/3] node0 三端点部署 (math@8000 / code@8001 / init-student@8002, 占 GPU0+GPU1)
#         已有健康服务则跳过; code ckpt 挂 g_opd 插件, deploy 前先装 pyext
#   [3/3] ssh 分发 worker 节点训练 (后台) + master 阻塞执行 NODE_RANK=0
#
# 算法: 目标 log q(y) = (1−λ)·log p_init(y) + λ·log p_routed(y), λ=1.2
#                 = 1.2·log p_teacher(y) − 0.2·log p_init(y)   (外推越过教师)
#   每样本按 opd_teacher 列路由到 math/code 教师; init-student 全局共用 (base 4B, frozen)
#   与 run_mopd (λ 无, 纯路由) / run_probmix (概率空间混合) 的区别仅在此目标式。
#
# 用法 (node0 上):
#   bash scripts/4b/opd-rl/run_exopd12_4b_mathcode_multinode.sh
#   bash scripts/4b/opd-rl/run_exopd12_4b_mathcode_multinode.sh --kill   # 全节点清残留
#
# 必设 env:
#   MGEORL_MODEL_ROOT  基座模型根目录        MEGATRON_LM_PATH  Megatron-LM 源码目录
#   MGEORL_CKPT_ROOT   训练产物根目录 (含 final_ckpt/)    CODE_TEACHER  code 教师 checkpoint 路径
# 可选 env (透传 train 脚本):
#   EGO_LAMBDA=1.2  GLOBAL_BATCH_SIZE=192  MICRO_BATCH_SIZE=1
#   VLLM_MEM_UTIL=0.15  SAVE_STEPS=30  TEACHER_MASTER_IP=<默认 hostfile 首行>
#   INIT_ON_SEPARATE_GPU=1   # 若 GPU1 放两份显存不够, 三端点可拆到 GPU0/1/2
#   MATH_TEACHER=<默认 $MGEORL_CKPT_ROOT/final_ckpt/4B_rl/checkpoint-543>
# =============================================================================
export TASK_HOST_FILE=${TASK_HOST_FILE:-$HOME/zaip_hostfile}
export TASK_MASTER_IP=$(head -n 1 $TASK_HOST_FILE | awk -F ' ' '{print $1}')
export TASK_MASTER_PORT=${TASK_MASTER_PORT:-29500}
export TASK_EXP_DIR=$(cd $(dirname $0); pwd)
export TASK_NNODES=$(cat $TASK_HOST_FILE | grep slots | wc -l)
export TEACHER_MASTER_IP=${TEACHER_MASTER_IP:-$TASK_MASTER_IP}

CUR_DIR=$(cd $(dirname $0); pwd)
export MGEORL_ROOT=${MGEORL_ROOT:-$(cd "$CUR_DIR/../../.." && pwd)}
# 基座模型根目录 (含 Qwen3-1.7B/4B/8B/14B/32B), 需自行赋值
export MGEORL_MODEL_ROOT=${MGEORL_MODEL_ROOT:?请先设置 MGEORL_MODEL_ROOT}
# 训练产物根目录 (下有 final_ckpt/, ckpt/); 默认与仓库同级
export MGEORL_CKPT_ROOT=${MGEORL_CKPT_ROOT:-$MGEORL_ROOT}
cd $CUR_DIR
cp $TASK_HOST_FILE ${CUR_DIR}/hostfile
sed -i '${/^$/d;}' hostfile

EGO_LAMBDA=${EGO_LAMBDA:-1.2}
LAMBDA_TAG=$(echo $EGO_LAMBDA | tr '.' 'p')
# 不用 bc (部分节点无): 用 awk 算 1−λ, 保持与 train 脚本展示一致
INIT_COEF=$(awk -v l="$EGO_LAMBDA" 'BEGIN{printf "%.4g", 1-l}')

echo "================== ExOPD-λ${EGO_LAMBDA}-4B-mathcode Multi-node Launcher =="
echo "TASK_HOST_FILE    = $TASK_HOST_FILE"
echo "TASK_MASTER_IP    = $TASK_MASTER_IP (master)"
echo "TASK_MASTER_PORT  = $TASK_MASTER_PORT"
echo "TASK_NNODES       = $TASK_NNODES"
echo "TEACHER_MASTER_IP = $TEACHER_MASTER_IP (三端点部署节点, GPU0/GPU1)"
echo "TASK_EXP_DIR      = $TASK_EXP_DIR"
echo "EGO_LAMBDA        = $EGO_LAMBDA  (目标 = ${EGO_LAMBDA}·log p_t - ${INIT_COEF}·log p_s)"
echo "hostfile:"
cat hostfile

TRAIN_SCRIPT=$CUR_DIR/run_exopd12_4b_mathcode_multinode_train.sh
[ -f "$TRAIN_SCRIPT" ] || { echo "❌ train 脚本不存在: $TRAIN_SCRIPT"; exit 1; }

if [[ "$1" == "--kill" ]]; then
  echo "Killing residual training processes on all nodes..."
  while read node; do
    node_name=$(echo $node | cut -d ' ' -f1)
    echo "Killing on $node_name"
    ssh -o StrictHostKeyChecking=no $node_name "pkill -f 'megatron rlhf' || true; pkill -f 'torch.distributed.run' || true" &
  done < hostfile
  wait
  pkill -f 'megatron rlhf' 2>/dev/null || true
  pkill -f 'torch.distributed.run' 2>/dev/null || true
  echo "Done."
  exit 0
fi

# ---- 前置检查: 数据 ----
PROJ=$MGEORL_ROOT
[ -f "$PROJ/data/mathcode/train_mathcode_34k.jsonl" ] || {
    echo "❌ 数据集不存在, 先跑: python3 $PROJ/scripts/4b/opd-rl/prepare_dapo_math_code_data.py"; exit 1; }

# ---- 环境安装: 4 节点并行 ssh 补齐依赖 (幂等, 已装则秒过) ----
echo "================== [1/3] 4 节点并行环境安装 =="
install_deps() {
    local node_ip=$1
    ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10 root@$node_ip \
        "MGEORL_ROOT=$MGEORL_ROOT PIP_INDEX_URL=${PIP_INDEX_URL:-https://pypi.org/simple} bash -s" <<'DEPEOF'
set -e
PIP_SRC="-i ${PIP_INDEX_URL:-https://pypi.org/simple}"
for pkg in "mcore-bridge==1.6.1" "megatron-core==0.16.1" "vllm==0.19.1" \
           "transformers==5.9.0" "math_verify" "latex2sympy2_extended" "weave"; do
    pip install $PIP_SRC "$pkg" -q \
        || echo "[WARN] $(hostname): $pkg 安装失败 (可能已装或源抖动), 继续"
done
cd "$MGEORL_ROOT/ms-swift" && pip install $PIP_SRC -e . -q \
    || echo "[WARN] $(hostname): ms-swift -e . 安装失败, 继续"
pip install $PIP_SRC python-Levenshtein jsonpickle -q \
    || echo "[WARN] $(hostname): Levenshtein/jsonpickle 失败 (可选依赖), 继续"
PYEXT_VENDOR=${PYEXT_VENDOR:-$MGEORL_ROOT/scripts/4b/rl/vendor/pyext.py}
if ! python3 -c "import pyext" 2>/dev/null; then
    [ -f "$PYEXT_VENDOR" ] \
        || { echo "ENV_FAIL: $(hostname) 缺 vendor 文件 $PYEXT_VENDOR"; exit 9; }
    cp "$PYEXT_VENDOR" "$(python3 -c 'import site; print(site.getsitepackages()[0])')/pyext.py"
    echo "[deps] $(hostname): vendored pyext.py -> site-packages"
fi
python3 -c "from pyext import RuntimeModule" \
    || { echo "ENV_FAIL: $(hostname) pyext 不可用"; exit 9; }
echo "ENV_OK: $(hostname)"
DEPEOF
}
ENV_FAILED=0
while read node; do
    node_ip=$(echo $node | cut -d ' ' -f1)
    install_deps $node_ip &
done < hostfile
wait
while read node; do
    node_ip=$(echo $node | cut -d ' ' -f1)
    if ! ssh -o StrictHostKeyChecking=no root@$node_ip \
        "python3 -c 'from pyext import RuntimeModule' 2>/dev/null" ; then
        echo "❌ $node_ip 环境不完整 (pyext 不可用)"; ENV_FAILED=1
    else
        echo "[ENV] $node_ip 就绪"
    fi
done < hostfile
[ $ENV_FAILED -eq 0 ] || { echo "❌ 有节点环境安装失败, 终止 (修好后重跑)"; exit 1; }
echo "[GATE] 4 节点环境就绪"

# ---- [2/3] 三端点部署: node0 (幂等; 三个都有健康服务才跳过) ----
echo "================== [2/3] 三端点部署检查/启动 (node0 GPU0/GPU1) =="
DEPLOY_SCRIPT=$CUR_DIR/deploy_servers_mathcode_4b_exopd.sh
if curl -sf --max-time 5 "http://${TEACHER_MASTER_IP}:8000/health/" >/dev/null 2>&1 \
   && curl -sf --max-time 5 "http://${TEACHER_MASTER_IP}:8001/health/" >/dev/null 2>&1 \
   && curl -sf --max-time 5 "http://${TEACHER_MASTER_IP}:8002/health/" >/dev/null 2>&1; then
    echo "[GATE] 三端点已全部在运行, 跳过部署"
else
    # 清掉可能残留的半死 deploy 进程 (会顺带清掉只有两个端点的旧布局)
    ssh -o StrictHostKeyChecking=no root@$TEACHER_MASTER_IP \
        "pkill -f 'swift/cli/deploy.py' 2>/dev/null || true; sleep 3; rm -f '$PROJ/logs/vllm_teacher_math_4b_exopd.log' '$PROJ/logs/vllm_teacher_code_4b_exopd.log' '$PROJ/logs/vllm_init_student_4b_exopd.log'" \
        || true
    echo "在本机(node0)部署三端点: math@8000/GPU0 + code@8001/GPU1 + init@8002/GPU1 ..."
    bash $DEPLOY_SCRIPT || { echo "❌ 三端点部署失败, 看日志: \$PROJ/logs/vllm_{teacher_math,teacher_code,init_student}_4b_exopd.log"; exit 1; }
fi

# ---- 三端点健康门 ----
curl -sf --max-time 5 "http://${TEACHER_MASTER_IP}:8000/health/" >/dev/null 2>&1 \
    || { echo "❌ math 教师不可达: http://${TEACHER_MASTER_IP}:8000"; exit 1; }
curl -sf --max-time 5 "http://${TEACHER_MASTER_IP}:8001/health/" >/dev/null 2>&1 \
    || { echo "❌ code 教师不可达: http://${TEACHER_MASTER_IP}:8001"; exit 1; }
curl -sf --max-time 5 "http://${TEACHER_MASTER_IP}:8002/health/" >/dev/null 2>&1 \
    || { echo "❌ init-student 不可达: http://${TEACHER_MASTER_IP}:8002"; exit 1; }
echo "[GATE] 三端点服务就绪 (math/code/init)"

# ---- [3/3] 启动 worker 节点 (hostfile 第 2 行起) ----
echo "================== [3/3] 启动 4 节点训练 =="
export MEGATRON_LM_PATH=${MEGATRON_LM_PATH:?请先设置 MEGATRON_LM_PATH}
PATH_ENV="MGEORL_ROOT=$MGEORL_ROOT MGEORL_MODEL_ROOT=$MGEORL_MODEL_ROOT MEGATRON_LM_PATH=$MEGATRON_LM_PATH"
if [ -n "${MGEORL_CKPT_ROOT:-}" ]; then
    PATH_ENV="$PATH_ENV MGEORL_CKPT_ROOT=$MGEORL_CKPT_ROOT"
fi
i=0
while read node; do
    node_ip=$(echo $node | cut -d ' ' -f1)
    if [ "$node_ip" == "$TASK_MASTER_IP" ]; then
        continue
    fi
    i=$((i+1))
    node_rank=$i
    echo "ssh $node_ip 'NODE_RANK=$node_rank ...' bash $TRAIN_SCRIPT $TASK_NNODES $node_rank $TASK_MASTER_IP $TASK_MASTER_PORT"
    ssh -o StrictHostKeyChecking=no $node_ip \
        "cd $TASK_EXP_DIR && \
         NNODES=$TASK_NNODES NODE_RANK=$node_rank MASTER_ADDR=$TASK_MASTER_IP MASTER_PORT=$TASK_MASTER_PORT \
         TEACHER_MASTER_IP=$TEACHER_MASTER_IP EGO_LAMBDA=$EGO_LAMBDA \
         GLOBAL_BATCH_SIZE=$GLOBAL_BATCH_SIZE MICRO_BATCH_SIZE=$MICRO_BATCH_SIZE \
         VLLM_MEM_UTIL=$VLLM_MEM_UTIL SAVE_STEPS=$SAVE_STEPS MODEL=$MODEL \
         $PATH_ENV \
         nohup bash $TRAIN_SCRIPT $TASK_NNODES $node_rank $TASK_MASTER_IP $TASK_MASTER_PORT \
         > /dev/null 2>&1 &" &
done < hostfile

# ---- master 阻塞执行 (NODE_RANK=0) ----
echo "master 节点阻塞执行 NODE_RANK=0 ..."
NODE_RANK=0 MASTER_ADDR=$TASK_MASTER_IP MASTER_PORT=$TASK_MASTER_PORT \
TEACHER_MASTER_IP=$TEACHER_MASTER_IP EGO_LAMBDA=$EGO_LAMBDA \
GLOBAL_BATCH_SIZE=$GLOBAL_BATCH_SIZE MICRO_BATCH_SIZE=$MICRO_BATCH_SIZE \
VLLM_MEM_UTIL=$VLLM_MEM_UTIL SAVE_STEPS=$SAVE_STEPS MODEL=$MODEL \
$PATH_ENV \
bash $TRAIN_SCRIPT $TASK_NNODES 0 $TASK_MASTER_IP $TASK_MASTER_PORT
RC=$?

echo "==== ExOPD-λ${EGO_LAMBDA} launcher 结束 (master exit=$RC) ===="
exit $RC
