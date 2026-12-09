#!/bin/bash
# =============================================================================
# 【跨尺寸教师】Qwen3-4B 学生 ← Qwen3-32B 教师, 纯蒸馏 (单教师, 无 e-geo 融合)
# =============================================================================
# 产物 (全部存到 final_ckpt_new/):
#   final_ckpt_new/4B_32Bteacher/
#     ├── checkpoint-<N>/          最终权重 (Megatron 导出的 HF 格式)
#     ├── logging.jsonl            训练指标日志
#     ├── completions.jsonl        rollout 完整记录
#     ├── args.json                训练参数
#     ├── runs/                    tensorboard
#     ├── train_full.log           完整训练日志
#     ├── teacher.txt              教师权重路径
#     └── latest_ckpt.txt          最新 checkpoint 路径
#
# 与 run_egeo*_train.sh 的差别:
#   - 无 e-geo 混合: 只有【一个】教师端点, 没有 init_student 端点
#   - 教师用 GPU0-1 双卡 TP=2 部署 (32B 单卡放不下), 训练 GPU2-7
#
# 用法 (训练机, tmux 内前台执行):
#   tmux new -s 32B_4b
#   cd <代码包根目录>
#   bash scripts/4b/run_teacher_32B_4b_train.sh
#   # detach: Ctrl-b d ; 重连: tmux attach -t 32B_4b
#
# 可选环境变量:
#   TEACHER_CKPT       教师权重路径 (默认 $MGEORL_MODEL_ROOT/Qwen3-32B)
#   TEACHER_MEM_UTIL   教师 vLLM 显存占比 (默认按尺寸: 8B 0.45 / 14B 0.55 / 32B 0.85)
#   TEACHER_GPUS       教师占用显卡 (默认 0,1)
#   TEACHER_TP         教师张量并行度 (默认 2; 32B 权重 62G, 单卡放不下, 必须 >=2)
# =============================================================================
set -e

TEACHER_TAG=32B
MODEL_TAG=4B_32Bteacher

# 保存策略: 每 50 步存一次, 最多保留 10 个 (可环境变量覆盖)
SAVE_STEPS=${SAVE_STEPS:-50}
SAVE_TOTAL_LIMIT=${SAVE_TOTAL_LIMIT:-10}

export MGEORL_ROOT=${MGEORL_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}

# 基座模型根目录 (含 Qwen3-1.7B/4B/8B/14B/32B), 需自行赋值
export MGEORL_MODEL_ROOT=${MGEORL_MODEL_ROOT:?请先设置 MGEORL_MODEL_ROOT}
STUDENT_MODEL=$MGEORL_MODEL_ROOT/Qwen3-4B
TEACHER_CKPT=${TEACHER_CKPT:-$MGEORL_MODEL_ROOT/Qwen3-32B}
case "$TEACHER_TAG" in
    8B)  DEFAULT_MEM=0.45 ;;
    14B) DEFAULT_MEM=0.55 ;;
    32B) DEFAULT_MEM=0.85 ;;
esac
TEACHER_MEM_UTIL=${TEACHER_MEM_UTIL:-$DEFAULT_MEM}
TEACHER_GPUS=${TEACHER_GPUS:-0,1}
TEACHER_TP=${TEACHER_TP:-2}
ARCHIVE_ROOT=$MGEORL_ROOT/final_ckpt_new
ARCHIVE_DIR=$ARCHIVE_ROOT/$MODEL_TAG

[ -e "$STUDENT_MODEL" ] || { echo "❌ 学生 base 模型不存在: $STUDENT_MODEL"; exit 1; }
[ -e "$TEACHER_CKPT" ]  || { echo "❌ 教师模型不存在: $TEACHER_CKPT"; exit 1; }
mkdir -p "$ARCHIVE_ROOT"

EXP_NAME=opd_4b_math_teacher${TEACHER_TAG}
EXP_GLOB_BASE="$MGEORL_ROOT/ckpt/*/${EXP_NAME}_distill_megatron"

# ---- 0. 清理残留 (严禁 pkill -f python, 会误杀 litellm) ----
echo "[$(date +%T)] 清理残留进程..."
pkill -f 'megatron rlhf'          2>/dev/null || true
pkill -f 'torch.distributed.run'  2>/dev/null || true
# ⚠️ swift deploy 的实际命令行是 `python .../swift/cli/deploy.py ...`, 不含 'swift deploy'
#    子串, 光靠 pkill -f 'swift deploy' 永远杀不掉旧教师 → 端口被占后新教师静默顺延到
#    8002, 而 env 仍写 8001, GPU 上驻留两份权重 → EngineCore 崩溃 → 请求全 500。
pkill -f 'swift/cli/deploy\.py'  2>/dev/null || true
pkill -f 'swift deploy'           2>/dev/null || true
pkill -f VLLM                     2>/dev/null || true
sleep 5
# 残留的 deploy 进程若还占着显存, 再等一轮
for _ in $(seq 1 10); do
    pgrep -f 'swift/cli/deploy\.py' >/dev/null 2>&1 || break
    sleep 3
done

# ---- 1. 部署教师 (TP=2 双卡, port 8001) ----
echo "[$(date +%T)] 部署教师 (Qwen3-${TEACHER_TAG} @GPU${TEACHER_GPUS} :8001, TP=${TEACHER_TP}, util=$TEACHER_MEM_UTIL) ..."
TEACHER_MODEL="$TEACHER_CKPT" TEACHER_TAG="$TEACHER_TAG" TEACHER_MEM_UTIL="$TEACHER_MEM_UTIL" \
TEACHER_GPUS="$TEACHER_GPUS" TEACHER_TP="$TEACHER_TP" \
    bash "$MGEORL_ROOT/scripts/4b/opd-rl/deploy_servers_teacher_x2gpu.sh"

# TP 自校验: 从 vLLM worker 日志读 world_size (不能依赖 /get_world_size/ HTTP 端点,
# 该端点在此部署脚本下可能返回 404; vLLM 启动时一定会打印 "world_size=N")
WS=$(grep -oE 'world_size=[0-9]+' "$MGEORL_ROOT/logs/vllm_teacher_${TEACHER_TAG}_math.log" 2>/dev/null \
     | tail -1 | cut -d= -f2)
echo "[GATE] 教师 world_size=${WS:-?} (期望 $TEACHER_TP)"
if [ -n "$WS" ] && [ "$WS" != "$TEACHER_TP" ]; then
    echo "❌ 教师 TP 未生效 (日志 world_size=$WS, 期望 $TEACHER_TP), 中止"
    exit 1
fi

# ---- 2. 前台启动 OPD 纯蒸馏训练 (GPU2-7) + 实时 tail 日志 ----
echo "[$(date +%T)] 启动训练 (教师=${TEACHER_TAG}, 纯蒸馏, GPU2-7) ..."
TEACHER_TAG="$TEACHER_TAG" REWARD_FUNCS="" \
SAVE_STEPS="$SAVE_STEPS" SAVE_TOTAL_LIMIT="$SAVE_TOTAL_LIMIT" \
    bash "$MGEORL_ROOT/scripts/4b/opd-rl/run_opd_teacher_math_4b_megatron.sh" &
TRAIN_PID=$!
echo "  训练 PID=$TRAIN_PID"

LOG=""
for i in $(seq 1 60); do
    LOG=$(ls -t $EXP_GLOB_BASE/*.log 2>/dev/null | head -1)
    [ -n "$LOG" ] && break
    sleep 5
done
if [ -n "$LOG" ]; then
    echo "[$(date +%T)] 实时跟踪日志: $LOG  (首步出现即训练正常)"
    tail -f "$LOG" &
    TAIL_PID=$!
    set +e
    wait $TRAIN_PID
    RC=$?
    set -e
    kill $TAIL_PID 2>/dev/null || true
else
    echo "⚠️ [$(date +%T)] 5 分钟内未生成训练日志, 等待训练进程..."
    set +e
    wait $TRAIN_PID
    RC=$?
    set -e
fi

echo "==== [$(date +%T)] 训练结束 (教师=${TEACHER_TAG}, exit=$RC) ===="
if [ $RC -ne 0 ]; then
    echo "❌ 训练失败 (exit=$RC), 跳过归档"
    exit $RC
fi

# ---- 3. 停止教师服务, 释放 GPU ----
echo "[$(date +%T)] 停止 VLLM 服务 (pkill -f VLLM) ..."
pkill -f 'swift/cli/deploy\.py'  2>/dev/null || true
pkill -f 'swift deploy'           2>/dev/null || true
pkill -f VLLM                     2>/dev/null || true
sleep 5

# ---- 4. 定位最新 run 目录并归档权重+日志到 final_ckpt_new/ ----
RUN_DIR=$(ls -dt $EXP_GLOB_BASE/v[0-9]* 2>/dev/null | head -1)
if [ -z "$RUN_DIR" ]; then
    CKPT_FILE=$(ls -t $EXP_GLOB_BASE/latest_ckpt.txt 2>/dev/null | head -1)
    if [ -n "$CKPT_FILE" ] && [ -f "$CKPT_FILE" ]; then
        MODEL_PATH=$(tr -d '[:space:]' < "$CKPT_FILE")
        RUN_DIR=$(dirname "$MODEL_PATH")
    fi
fi
if [ -z "$RUN_DIR" ] || [ ! -d "$RUN_DIR" ]; then
    echo "❌ 找不到训练 run 目录, 无法归档"
    echo "   glob: $EXP_GLOB_BASE/v[0-9]*"
    exit 1
fi
echo "[$(date +%T)] 训练 run 目录: $RUN_DIR"

# sort -t- -k2 -n 在完整路径上会把日期字段当 key (v3-20261114-151823), 全部相等后退化为
# 字母序, 而 "checkpoint-50" > "checkpoint-362" (字符 '5'>'3') → 错选 checkpoint-50!
# 改为对 basename 的数字部分排序:
MODEL_PATH=$(ls -d "$RUN_DIR"/checkpoint-* 2>/dev/null | awk -F/ '{print $NF" "$0}' | sort -k1.12 -n | cut -d' ' -f2- | tail -1)
if [ -z "$MODEL_PATH" ] || [ ! -d "$MODEL_PATH" ]; then
    echo "❌ run 目录内无 checkpoint-*: $RUN_DIR"
    exit 1
fi
CKPT_NAME=$(basename "$MODEL_PATH")

if [ -d "$ARCHIVE_DIR/$CKPT_NAME" ]; then
    echo "[$(date +%T)] 归档已存在, 跳过: $ARCHIVE_DIR/$CKPT_NAME"
else
    echo "[$(date +%T)] 归档权重 → $ARCHIVE_DIR/$CKPT_NAME ..."
    mkdir -p "$ARCHIVE_DIR"
    cp -r "$MODEL_PATH" "$ARCHIVE_DIR/$CKPT_NAME"
    echo "[$(date +%T)] 权重归档完成"
fi

echo "[$(date +%T)] 归档训练日志 → $ARCHIVE_DIR ..."
for f in logging.jsonl args.json completions.jsonl; do
    [ -f "$RUN_DIR/$f" ] && cp "$RUN_DIR/$f" "$ARCHIVE_DIR/$f"
done
[ -d "$RUN_DIR/runs" ] && { mkdir -p "$ARCHIVE_DIR/runs"; cp -r "$RUN_DIR/runs/." "$ARCHIVE_DIR/runs/"; }
TOP_LOG=$(ls -t $EXP_GLOB_BASE/*.log 2>/dev/null | head -1)
[ -n "$TOP_LOG" ] && cp "$TOP_LOG" "$ARCHIVE_DIR/train_full.log"

echo "$ARCHIVE_DIR/$CKPT_NAME" > "$ARCHIVE_DIR/latest_ckpt.txt"
echo "$TEACHER_CKPT" > "$ARCHIVE_DIR/teacher.txt"

echo "==== [$(date +%T)] 跨尺寸教师训练完成 (学生=Qwen3-4B, 教师=Qwen3-${TEACHER_TAG}) ===="
echo "    权重+日志: $ARCHIVE_DIR/$CKPT_NAME"
echo "    指标: $ARCHIVE_DIR/logging.jsonl"
