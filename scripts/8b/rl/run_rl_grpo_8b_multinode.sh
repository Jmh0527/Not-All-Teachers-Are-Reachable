#!/bin/bash
# =============================================================================
# RL (GRPO) — Qwen3-8B [math 域]  [4 节点 × 8×H800, Megatron 后端] — Launcher
# =============================================================================
# 参考: 4b/rl/run_rl_grpo_4b_multinode.sh (4B 多节点 RL launcher)
#
# 用法:
#   bash run_rl_grpo_8b_multinode.sh            # 启动多节点 RL 训练 → 训练后自动评测
#   bash run_rl_grpo_8b_multinode.sh --kill     # 杀掉 hostfile 中各节点残留进程
#
# 评测需要论文完整评测套件 (scripts/common/run_eval_dp.sh, 不在本代码包内):
#   未找到时自动跳过评测; 也可 SKIP_EVAL=1 显式跳过, 或 EVAL_SCRIPT=/path/run_eval_dp.sh 指定.
#
# hostfile: $TASK_HOST_FILE (默认 ~/zaip_hostfile), 每行 "<ip> slots=8". 首行为 master.
#   示例 (4 节点):
#     192.168.1.10 slots=8
#     192.168.1.11 slots=8
#     192.168.1.12 slots=8
#     192.168.1.13 slots=8
#
# 原理:
#   - master 节点读本脚本, 通过 ssh 在各 worker 节点后台拉起 train 脚本,
#     传入 NNODES/NODE_RANK/MASTER_ADDR/MASTER_PORT; 再在 master 上阻塞执行同一训练脚本.
#   - 训练脚本用这些 env 前缀让 swift cli 自动拼 torchrun 多节点.
#   - 脚本/数据/OUTPUT_DIR 在共享盘上各节点路径一致, HF 缓存走各节点 /tmp 本地.
#   - 训练完成后: 清理各节点残留进程 → 等待 master
#     GPU 显存释放 → 定位最新 checkpoint (latest_ckpt.txt) → 在 master 节点 DP=8 评测.
# =============================================================================
export MGEORL_ROOT=${MGEORL_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}
# 训练节点需要的环境变量 (随 ssh 命令行透传到各 worker)
export MGEORL_MODEL_ROOT=${MGEORL_MODEL_ROOT:?请先设置 MGEORL_MODEL_ROOT}
export MEGATRON_LM_PATH=${MEGATRON_LM_PATH:?请先设置 MEGATRON_LM_PATH}
ENV_PREFIX="MGEORL_ROOT=$MGEORL_ROOT MGEORL_MODEL_ROOT=$MGEORL_MODEL_ROOT MEGATRON_LM_PATH=$MEGATRON_LM_PATH"

export TASK_HOST_FILE=${TASK_HOST_FILE:-$HOME/zaip_hostfile}
export TASK_MASTER_IP=$(head -n 1 $TASK_HOST_FILE | awk -F ' ' '{print $1}')
export TASK_MASTER_PORT=${TASK_MASTER_PORT:-29500}
# 脚本所在目录 (共享盘, 各节点同路径); train 脚本与之同目录
export TASK_EXP_DIR=$(cd $(dirname $0); pwd)
export TASK_NNODES=$(cat $TASK_HOST_FILE | grep slots | wc -l)

CUR_DIR=$(cd $(dirname $0); pwd)
cd $CUR_DIR
# 拷贝并清理 hostfile 末尾空行
cp ~/zaip_hostfile ${CUR_DIR}/hostfile 2>/dev/null || cp $TASK_HOST_FILE ${CUR_DIR}/hostfile
sed -i '${/^$/d;}' hostfile

echo "================== RL-GRPO-8B Multi-node Launcher =="
echo "TASK_HOST_FILE  = $TASK_HOST_FILE"
echo "TASK_MASTER_IP  = $TASK_MASTER_IP (master)"
echo "TASK_MASTER_PORT= $TASK_MASTER_PORT"
echo "TASK_NNODES     = $TASK_NNODES"
echo "TASK_EXP_DIR    = $TASK_EXP_DIR"
echo "hostfile:"
cat hostfile

# ---- --kill: 杀掉各节点残留训练进程后退出 ----
if [[ "$1" == "--kill" ]]; then
  echo "Killing residual training processes on all nodes..."
  while read node; do
    node_name=$(echo $node | cut -d ' ' -f1)
    echo "Killing on $node_name"
    ssh -n -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null $node_name \
      'pkill -f -9 "[r]un_rl_grpo_8b_multinode_train"; pkill -f -9 "[t]orchrun"; pkill -f -9 "[m]egatron rlhf"; pkill -9 python3.11; pkill -9 python' 2>/dev/null
  done < hostfile
  exit 0
fi

echo "#### TASK_MASTER_IP is $TASK_MASTER_IP"

# worker 节点: 后台 ssh 拉起 (NODE_RANK 从 1 开始)
export TASK_NODE_K=1
for TASK_NODE_IP in $(cat $TASK_HOST_FILE | grep slots | grep -v $TASK_MASTER_IP | awk -F ' ' '{print $1}'); do
    echo "#### TASK_NODE_IP is $TASK_NODE_IP (NODE_RANK=$TASK_NODE_K)"
    ssh -f -p 22 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
      root@$TASK_NODE_IP \
      "$ENV_PREFIX bash $TASK_EXP_DIR/run_rl_grpo_8b_multinode_train.sh $TASK_NNODES $TASK_NODE_K $TASK_MASTER_IP $TASK_MASTER_PORT" &
    export TASK_NODE_K=$(( $TASK_NODE_K+1 ))
done

# master 节点: 阻塞等待训练完成 (NODE_RANK=0)
echo "#### TASK_MASTER_IP is $TASK_MASTER_IP (NODE_RANK=0, blocking)"
ssh -p 22 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  root@$TASK_MASTER_IP \
  "$ENV_PREFIX bash $TASK_EXP_DIR/run_rl_grpo_8b_multinode_train.sh $TASK_NNODES 0 $TASK_MASTER_IP $TASK_MASTER_PORT"

EXIT_CODE=$?
echo "Training finished or exited. (exit code=$EXIT_CODE)"

# ---- 训练后评测 ----
# 仅当训练成功时执行. master 节点用 DP=8 跑评测.
MODE=rl_grpo_8b_math_megatron
MODEL_TAG=rl_grpo_8b

if [ $EXIT_CODE -ne 0 ]; then
  echo "❌ 训练失败 (exit=$EXIT_CODE), 跳过评测"
  exit $EXIT_CODE
fi

# ---- a. 清理各节点残留训练进程 (确保 GPU 释放) ----
echo "[$(date +%T)] 清理各节点残留进程..."
while read node; do
  node_name=$(echo $node | cut -d ' ' -f1)
  ssh -n -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null $node_name \
    'pkill -f -9 "[t]orchrun"; pkill -f -9 "[m]egatron rlhf"; pkill -9 python3.11; pkill -9 python' 2>/dev/null || true
done < hostfile

# ---- b. 等待 master 节点 GPU 显存释放 (评测在 master 上跑, 只需 master 8 卡空闲) ----
echo "[$(date +%T)] 等待 master 节点 GPU 显存释放 ..."
for i in $(seq 1 60); do
    sleep 5
    MAX_USED=$(ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
      root@$TASK_MASTER_IP \
      'nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | sort -rn | head -1')
    MAX_USED=${MAX_USED:-99999}
    if [ "$MAX_USED" -lt 3000 ] 2>/dev/null; then
        echo "  master GPU 显存已释放 (max used=${MAX_USED}MiB)"
        break
    fi
    echo "  仍在等待 master GPU (max used=${MAX_USED}MiB) ..."
done

# ---- c. 定位最新 checkpoint (latest_ckpt.txt 由 train 脚本写出) ----
# 在 EXP_DIR 下所有 v* 子目录中搜索 checkpoint-<纯数字>, 取编号最大的作为评测点.
# (与 train 脚本内查找逻辑一致, 此处独立查找以兼容已退出但 latest_ckpt.txt 未写的场景)
LATEST_CKPT=""
LATEST_STEP=0
SEARCH_DIR=$MGEORL_ROOT/ckpt/$(date +"%Y%m%d")/${MODE}
# 找不到今天的则回退到最近一天
[ -d "$SEARCH_DIR" ] || SEARCH_DIR=$(ls -td $MGEORL_ROOT/ckpt/*/${MODE} 2>/dev/null | head -1)
if [ -n "$SEARCH_DIR" ] && [ -d "$SEARCH_DIR" ]; then
  for vdir in "${SEARCH_DIR}"/v[0-9]*/; do
      for ckpt_dir in "${vdir}"checkpoint-*/; do
          [ -d "$ckpt_dir" ] || continue
          step=$(basename "$ckpt_dir" | sed -n 's/^checkpoint-\([0-9][0-9]*\)$/\1/p')
          [ -n "$step" ] || continue
          if [ "$step" -gt "$LATEST_STEP" ] 2>/dev/null; then
              LATEST_STEP=$step
              LATEST_CKPT=${ckpt_dir%/}
          fi
      done
  done
fi
# 优先用 train 脚本写的 latest_ckpt.txt (最可靠)
LATEST_TXT="${SEARCH_DIR}/latest_ckpt.txt"
if [ -f "$LATEST_TXT" ]; then
  TXT_CKPT=$(tr -d '[:space:]' < "$LATEST_TXT")
  [ -n "$TXT_CKPT" ] && [ -d "$TXT_CKPT" ] && LATEST_CKPT="$TXT_CKPT"
fi

if [ -z "$LATEST_CKPT" ] || [ ! -d "$LATEST_CKPT" ]; then
  echo "❌ 找不到 RL checkpoint, 无法评测"
  echo "   搜索目录: $SEARCH_DIR"
  exit 1
fi
echo "[$(date +%T)] 评测模型: $LATEST_CKPT"

# ---- d. 在 master 节点 DP=8 评测 (GPU0-7) ----
# 评测脚本 (scripts/common/run_eval_dp.sh + batch_infer.py) 属于论文完整评测套件,
# 不在本代码包内. 设置了 EVAL_SCRIPT 才评测, 否则跳过 (只训练).
EVAL_SCRIPT=${EVAL_SCRIPT:-$MGEORL_ROOT/scripts/common/run_eval_dp.sh}
if [ "${SKIP_EVAL:-0}" = "1" ] || [ ! -f "$EVAL_SCRIPT" ]; then
  echo "==== [$(date +%T)] 跳过评测 (SKIP_EVAL=${SKIP_EVAL:-0}, EVAL_SCRIPT=$EVAL_SCRIPT) ===="
  echo "    checkpoint: $LATEST_CKPT"
  exit 0
fi

echo "==== [$(date +%T)] 启动 DP=8 评测 (master=$TASK_MASTER_IP, tag=$MODEL_TAG) ===="
ssh -p 22 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  root@$TASK_MASTER_IP \
  "MODEL_PATH='$LATEST_CKPT' MODEL_TAG='$MODEL_TAG' DP_SIZE=8 GPUS=0,1,2,3,4,5,6,7 \
   bash '$EVAL_SCRIPT'"

echo "==== [$(date +%T)] RL 训练+评测全部完成 ===="
echo "    评测结果: $MGEORL_ROOT/eval_results/*_${MODEL_TAG}/"
