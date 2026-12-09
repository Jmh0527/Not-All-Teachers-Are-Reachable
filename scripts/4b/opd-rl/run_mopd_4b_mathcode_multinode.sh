#!/bin/bash
# =============================================================================
# 标准 MOPD (路由式, 纯蒸馏) — Qwen3-4B [math+code 双域] [4×8 H800] — 一键 Launcher
# =============================================================================
# 一键流程 (deploy_servers_mathcode_4b_mopd.sh 已并入, 无需单独跑部署):
#   [1/3] 4 节点并行 ssh 环境安装 (训练栈钉版本 + g_opd 插件依赖 pyext 等, 幂等)
#   [2/3] node0 双教师部署 (已有健康服务则跳过; code ckpt 挂 g_opd 插件, deploy 前
#         先装 pyext — 曾因缺 pyext deploy 直接退出)
#   [3/3] ssh 分发 worker 节点训练 (后台) + master 阻塞执行 NODE_RANK=0
#
# train 细节: run_mopd_4b_mathcode_multinode_train.sh (由本脚本经 ssh 拉起)
# 数据前置 (一次性): python3 scripts/4b/opd-rl/prepare_dapo_math_code_data.py
#
# 用法 (node0 上):
#   bash scripts/4b/opd-rl/run_mopd_4b_mathcode_multinode.sh
#   bash scripts/4b/opd-rl/run_mopd_4b_mathcode_multinode.sh --kill   # 全节点清残留
#
# 必设 env:
#   MGEORL_MODEL_ROOT  基座模型根目录        MEGATRON_LM_PATH  Megatron-LM 源码目录
#   MGEORL_CKPT_ROOT   训练产物根目录 (含 final_ckpt/)    CODE_TEACHER  code 教师 checkpoint 路径
# 可选 env (透传 train 脚本):
#   GLOBAL_BATCH_SIZE=192  MICRO_BATCH_SIZE=1  VLLM_MEM_UTIL=0.15  SAVE_STEPS=30
#   TEACHER_MASTER_IP=<默认取 hostfile 首行>  MODEL=<自定义学生路径>
#   MATH_TEACHER=<默认 $MGEORL_CKPT_ROOT/final_ckpt/4B_rl/checkpoint-543>
# =============================================================================
export TASK_HOST_FILE=${TASK_HOST_FILE:-$HOME/zaip_hostfile}
export TASK_MASTER_IP=$(head -n 1 $TASK_HOST_FILE | awk -F ' ' '{print $1}')
export TASK_MASTER_PORT=${TASK_MASTER_PORT:-29500}
export TASK_EXP_DIR=$(cd $(dirname $0); pwd)
export TASK_NNODES=$(cat $TASK_HOST_FILE | grep slots | wc -l)
# 教师服务所在节点 (默认 master = hostfile 首行)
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

echo "================== MOPD-4B-mathcode Multi-node Launcher =="
echo "TASK_HOST_FILE    = $TASK_HOST_FILE"
echo "TASK_MASTER_IP    = $TASK_MASTER_IP (master)"
echo "TASK_MASTER_PORT  = $TASK_MASTER_PORT"
echo "TASK_NNODES       = $TASK_NNODES"
echo "TEACHER_MASTER_IP = $TEACHER_MASTER_IP (双教师部署节点, GPU0/1)"
echo "TASK_EXP_DIR      = $TASK_EXP_DIR"
echo "hostfile:"
cat hostfile

TRAIN_SCRIPT=$CUR_DIR/run_mopd_4b_mathcode_multinode_train.sh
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
# 基础栈 (训练节点必需): vllm/transformers/megatron-core/mcore-bridge/math_verify...
# 插件依赖 (教师节点必需, 训练节点保险也装): code ckpt 的 args.json 挂 g_opd 插件,
#   swift deploy 启动时硬 import → pyext
echo "================== [1/3] 4 节点并行环境安装 =="
install_deps() {
    local node_ip=$1
    ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10 root@$node_ip \
        "MGEORL_ROOT=$MGEORL_ROOT PIP_INDEX_URL=${PIP_INDEX_URL:-https://pypi.org/simple} bash -s" <<'DEPEOF'
set -e
PIP_SRC="-i ${PIP_INDEX_URL:-https://pypi.org/simple}"
# 训练栈版本钉死 (与 train 脚本一致); 单包失败打印警告不阻断
for pkg in "mcore-bridge==1.6.1" "megatron-core==0.16.1" "vllm==0.19.1" \
           "transformers==5.9.0" "math_verify" "latex2sympy2_extended" "weave"; do
    pip install $PIP_SRC "$pkg" -q \
        || echo "[WARN] $(hostname): $pkg 安装失败 (可能已装或源抖动), 继续"
done
cd "$MGEORL_ROOT/ms-swift" && pip install $PIP_SRC -e . -q \
    || echo "[WARN] $(hostname): ms-swift -e . 安装失败, 继续"
# prime_code 沙箱依赖 (testing_util.py: from pyext import RuntimeModule).
# ⚠️ pyext 不可 pip install: 0.7 只有 sdist 且 setup.py 顶层 import pyext 在
#   py3.11+ 自爆 (inspect.getargspec 已删). 修法: vendor 单文件模块拷进 site-packages.
#   (python-Levenshtein/jsonpickle: prime_code 依赖链可选, pip 装失败不阻断)
pip install $PIP_SRC python-Levenshtein jsonpickle -q \
    || echo "[WARN] $(hostname): Levenshtein/jsonpickle 失败 (可选依赖), 继续"
# ⚠️ 本 heredoc 经 ssh 'bash -s' (stdin) 执行, 远端 $0=bash, $(dirname $0) 不可用,
#    必须用绝对路径 ($MGEORL_ROOT 由外层 launcher 导出)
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
# 汇总各节点安装结果 (逐台重验, 并行输出已混在一起不可靠)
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

# ---- [2/3] 教师部署: node0 双教师 (幂等; 已有健康服务则跳过部署) ----
echo "================== [2/3] 双教师部署检查/启动 (node0 GPU0/1) =="
DEPLOY_SCRIPT=$CUR_DIR/deploy_servers_mathcode_4b_mopd.sh
if curl -sf --max-time 5 "http://${TEACHER_MASTER_IP}:8000/health/" >/dev/null 2>&1 \
   && curl -sf --max-time 5 "http://${TEACHER_MASTER_IP}:8001/health/" >/dev/null 2>&1; then
    echo "[GATE] 双教师已在运行, 跳过部署"
else
    # 清掉可能残留的半死 deploy 进程 (只清目标端口归属, 不误杀其他任务)
    ssh -o StrictHostKeyChecking=no root@$TEACHER_MASTER_IP \
        "pkill -f 'swift/cli/deploy.py' 2>/dev/null || true; sleep 3; rm -f '$PROJ/logs/vllm_teacher_math_4b_mopd.log' '$PROJ/logs/vllm_teacher_code_4b_mopd.log'" \
        || true
    echo "在本机(node0)部署双教师: math@8000/GPU0 + code@8001/GPU1 ..."
    bash $DEPLOY_SCRIPT || { echo "❌ 双教师部署失败, 看日志: \$PROJ/logs/vllm_teacher_{math,code}_4b_mopd.log"; exit 1; }
fi

# ---- 教师健康门 ----
curl -sf --max-time 5 "http://${TEACHER_MASTER_IP}:8000/health/" >/dev/null 2>&1 \
    || { echo "❌ math 教师不可达: http://${TEACHER_MASTER_IP}:8000"; exit 1; }
curl -sf --max-time 5 "http://${TEACHER_MASTER_IP}:8001/health/" >/dev/null 2>&1 \
    || { echo "❌ code 教师不可达: http://${TEACHER_MASTER_IP}:8001"; exit 1; }
echo "[GATE] 双教师服务就绪"

# ---- [3/3] 启动 worker 节点 (hostfile 第 2 行起) ----
echo "================== [3/3] 启动 4 节点训练 =="
# 透传给各节点 train 脚本的路径变量 (train 侧会校验非空)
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
         TEACHER_MASTER_IP=$TEACHER_MASTER_IP \
         GLOBAL_BATCH_SIZE=$GLOBAL_BATCH_SIZE MICRO_BATCH_SIZE=$MICRO_BATCH_SIZE \
         VLLM_MEM_UTIL=$VLLM_MEM_UTIL SAVE_STEPS=$SAVE_STEPS MODEL=$MODEL \
         $PATH_ENV \
         nohup bash $TRAIN_SCRIPT $TASK_NNODES $node_rank $TASK_MASTER_IP $TASK_MASTER_PORT \
         > /dev/null 2>&1 &" &
done < hostfile

# ---- master 阻塞执行 (NODE_RANK=0) ----
echo "master 节点阻塞执行 NODE_RANK=0 ..."
NODE_RANK=0 MASTER_ADDR=$TASK_MASTER_IP MASTER_PORT=$TASK_MASTER_PORT \
TEACHER_MASTER_IP=$TEACHER_MASTER_IP \
GLOBAL_BATCH_SIZE=$GLOBAL_BATCH_SIZE MICRO_BATCH_SIZE=$MICRO_BATCH_SIZE \
VLLM_MEM_UTIL=$VLLM_MEM_UTIL SAVE_STEPS=$SAVE_STEPS MODEL=$MODEL \
$PATH_ENV \
bash $TRAIN_SCRIPT $TASK_NNODES 0 $TASK_MASTER_IP $TASK_MASTER_PORT
RC=$?

echo "==== MOPD launcher 结束 (master exit=$RC) ===="
exit $RC
