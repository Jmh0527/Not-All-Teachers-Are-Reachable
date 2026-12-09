#!/bin/bash
# =============================================================================
# 【仅训练】e-geo λ=0.9 纯蒸馏 — Qwen3-1.7B 学生, 1.7B-RL 教师
# =============================================================================
# 产物 (全部存到 final_ckpt_new/):
#   final_ckpt_new/1.7B_egeo0_9/
#     ├── checkpoint-<N>/          最终权重 (Megatron 导出的 HF 格式)
#     ├── logging.jsonl            训练指标日志
#     ├── completions.jsonl        rollout 完整记录
#     ├── args.json / lambda.txt   训练参数 / λ 值
#     ├── runs/                    tensorboard
#     ├── train_full.log           完整训练日志
#     └── latest_ckpt.txt          最新 checkpoint 路径
#
# 教师 = e-geo log 空间插值: (1−λ)·log p_init_student + λ·log p_teacher
#   init_student  GPU0 :8000 = Qwen3-1.7B base (log 权重 1−λ)
#   teacher       GPU1 :8001 = 1.7B-RL checkpoint (log 权重 λ)
#   训练          GPU2-7     = Qwen3-1.7B student (纯蒸馏)
#
# # λ<1: 内插 (student 与 teacher 之间的 e-geo 混合, teacher 侧权重 λ).
#
# 用法 (训练机, tmux 内前台执行):
#   tmux new -s egeo091p7b
#   cd <代码包根目录>
#   bash scripts/1.7b/run_egeo0_9_1.7b_train.sh
#   # detach: Ctrl-b d ; 重连: tmux attach -t egeo091p7b
# =============================================================================
set -e

EGO_LAMBDA=0.9
LAMBDA_TAG=0_9
MODEL_TAG=1.7B_egeo0_9

# 保存策略: 每 50 步存一次, 最多保留 10 个 (可环境变量覆盖)
SAVE_STEPS=${SAVE_STEPS:-50}
SAVE_TOTAL_LIMIT=${SAVE_TOTAL_LIMIT:-10}

export MGEORL_ROOT=${MGEORL_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}

# 基座模型根目录 (含 Qwen3-1.7B/4B/8B/14B/32B), 需自行赋值
export MGEORL_MODEL_ROOT=${MGEORL_MODEL_ROOT:?请先设置 MGEORL_MODEL_ROOT}

# 训练产物根目录 (下有 final_ckpt/, ckpt/), 需自行赋值
export MGEORL_CKPT_ROOT=${MGEORL_CKPT_ROOT:?请先设置 MGEORL_CKPT_ROOT}
BASE_MODEL=$MGEORL_MODEL_ROOT/Qwen3-1.7B
RL_CKPT=${RL_CKPT:-$MGEORL_CKPT_ROOT/final_ckpt/1.7B_rl/checkpoint-543}
ARCHIVE_ROOT=$MGEORL_ROOT/final_ckpt_new
ARCHIVE_DIR=$ARCHIVE_ROOT/$MODEL_TAG

[ -e "$BASE_MODEL" ] || { echo "❌ base 模型不存在: $BASE_MODEL"; exit 1; }
[ -e "$RL_CKPT" ]    || { echo "❌ RL 教师不存在: $RL_CKPT"; exit 1; }
mkdir -p "$ARCHIVE_ROOT"

# ---- 0. 清理残留 (严禁 pkill -f python, 会误杀 litellm) ----
echo "[$(date +%T)] 清理残留进程..."
pkill -f 'megatron rlhf'          2>/dev/null || true
pkill -f 'torch.distributed.run'  2>/dev/null || true
# ⚠️ swift deploy 的实际命令行是 `python .../swift/cli/deploy.py ...`, 不含 'swift deploy'
#    子串, 只靠旧 pattern 杀不掉旧服务 → 端口被占后新服务静默顺延, GPU 上驻留两份权重。
pkill -f 'swift/cli/deploy\.py'  2>/dev/null || true
pkill -f 'swift deploy'           2>/dev/null || true
pkill -f VLLM                     2>/dev/null || true
sleep 5

# ---- 1. 部署双端点 (base@GPU0:8000 + RL-teacher@GPU1:8001) ----
echo "[$(date +%T)] 部署教师服务 (base @GPU0:8000, 1.7B-RL@GPU1:8001) ..."
BASE_MODEL=$BASE_MODEL TEACHER_MODEL=$RL_CKPT \
    bash "$MGEORL_ROOT/scripts/1.7b/opd-rl/deploy_servers_math_1.7b.sh"

# ---- 2. 前台启动 OPD-RL 纯蒸馏训练 (GPU2-7) + 实时 tail 日志 ----
echo "[$(date +%T)] 启动训练 (λ=$EGO_LAMBDA, 纯蒸馏, GPU2-7) ..."
EGO_LAMBDA=$EGO_LAMBDA REWARD_FUNCS="" SAVE_STEPS="$SAVE_STEPS" SAVE_TOTAL_LIMIT="$SAVE_TOTAL_LIMIT" \
    bash "$MGEORL_ROOT/scripts/1.7b/opd-rl/run_opd_rl_egeo_math_1.7b_megatron.sh" &
TRAIN_PID=$!
echo "  训练 PID=$TRAIN_PID"

EXP_GLOB="$MGEORL_ROOT/ckpt/*/opd_rl_1.7b_math_egeo${EGO_LAMBDA}_distill_megatron/*.log"
LOG=""
for i in $(seq 1 60); do
    LOG=$(ls -t $EXP_GLOB 2>/dev/null | head -1)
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

echo "==== [$(date +%T)] λ=$EGO_LAMBDA 训练结束 (exit=$RC) ===="
if [ $RC -ne 0 ]; then
    echo "❌ 训练失败 (exit=$RC), 跳过归档"
    exit $RC
fi

# ---- 3. 停止 VLLM 服务 (训练已完成, 释放 GPU 给下一个 λ) ----
echo "[$(date +%T)] 停止 VLLM 服务 (pkill -f VLLM) ..."
pkill -f 'swift/cli/deploy\.py'  2>/dev/null || true
pkill -f 'swift deploy'           2>/dev/null || true
pkill -f VLLM                     2>/dev/null || true
sleep 5

# ---- 4. 定位最新 run 目录并归档权重+日志到 final_ckpt_new/ ----
RUN_DIR=$(ls -dt $MGEORL_ROOT/ckpt/*/opd_rl_1.7b_math_egeo${EGO_LAMBDA}_distill_megatron/v[0-9]* 2>/dev/null | head -1)
if [ -z "$RUN_DIR" ]; then
    # 兜底: 经 latest_ckpt.txt 定位
    CKPT_FILE=$(ls -t $MGEORL_ROOT/ckpt/*/opd_rl_1.7b_math_egeo${EGO_LAMBDA}_distill_megatron/latest_ckpt.txt 2>/dev/null | head -1)
    if [ -n "$CKPT_FILE" ] && [ -f "$CKPT_FILE" ]; then
        MODEL_PATH=$(tr -d '[:space:]' < "$CKPT_FILE")
        RUN_DIR=$(dirname "$MODEL_PATH")
    fi
fi
if [ -z "$RUN_DIR" ] || [ ! -d "$RUN_DIR" ]; then
    echo "❌ 找不到训练 run 目录, 无法归档"
    echo "   glob: $MGEORL_ROOT/ckpt/*/opd_rl_1.7b_math_egeo${EGO_LAMBDA}_distill_megatron/v[0-9]*"
    exit 1
fi
echo "[$(date +%T)] 训练 run 目录: $RUN_DIR"

# 最新 checkpoint (Megatron 导出的 HF 格式目录, 与 final_ckpt/ 旧归档格式一致)
MODEL_PATH=$(ls -d "$RUN_DIR"/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1)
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

# 训练日志: logging.jsonl (指标), completions.jsonl, args.json, tensorboard runs/, 顶层训练 .log
echo "[$(date +%T)] 归档训练日志 → $ARCHIVE_DIR ..."
for f in logging.jsonl args.json completions.jsonl; do
    [ -f "$RUN_DIR/$f" ] && cp "$RUN_DIR/$f" "$ARCHIVE_DIR/$f"
done
[ -d "$RUN_DIR/runs" ] && { mkdir -p "$ARCHIVE_DIR/runs"; cp -r "$RUN_DIR/runs/." "$ARCHIVE_DIR/runs/"; }
TOP_LOG=$(ls -t $MGEORL_ROOT/ckpt/*/opd_rl_1.7b_math_egeo${EGO_LAMBDA}_distill_megatron/*.log 2>/dev/null | head -1)
[ -n "$TOP_LOG" ] && cp "$TOP_LOG" "$ARCHIVE_DIR/train_full.log"

echo "$ARCHIVE_DIR/$CKPT_NAME" > "$ARCHIVE_DIR/latest_ckpt.txt"
echo "λ=$EGO_LAMBDA" > "$ARCHIVE_DIR/lambda.txt"

echo "==== [$(date +%T)] λ=$EGO_LAMBDA (1.7B) 训练完成 ===="
echo "    权重+日志: $ARCHIVE_DIR/$CKPT_NAME"
echo "    指标: $ARCHIVE_DIR/logging.jsonl"
