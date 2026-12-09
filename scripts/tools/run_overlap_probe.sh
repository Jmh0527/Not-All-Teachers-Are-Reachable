#!/bin/bash
# =============================================================================
# 逐 checkpoint 计算 overlap 与 KL（单机多卡，p 与 q 分卡）
# =============================================================================
# 给一条训练轨迹，逐 checkpoint 算两件事：
#   math 域：该状态模型在 math 题上的 on-policy rollout  vs 数学教师
#   code 域：该状态模型在 code 题上的 on-policy rollout  vs 代码教师
#
# 口径全部在 overlap_core.py 里，本脚本只做编排与并发，不复制任何常量：
#   temp=1.0 / top_k=20 / top_p=1.0 / seed=42、MAX_NEW=8192 / MAX_PREFIX=8192、
#   探针位置自 16 起每 64 一个、overlap 主报平局口径、KL 全 log 空间。
#
# 布局（默认 8 卡）：
#   GPU 0-3  4 个生成 worker，并行采各轨迹点的 rollout（每点只采一次，两域共用）
#   GPU 4    探针的 p 模型（学生）
#   GPU 5    探针的 q（教师；math / code 教师按域分时复用这一张卡）
#
# 用法：
#   export NAME=my_traj
#   export RUN_DIR=/path/to/final_ckpt_new/my_traj
#   export INIT_MODEL=/path/to/models/Qwen3-4B
#   export DATA=/path/to/train_mathcode_34k.jsonl
#   export TEACHER_MATH=/path/to/4B_rl/checkpoint-543
#   export TEACHER_CODE=/path/to/4b_rl_code/checkpoint-543
#   bash scripts/tools/run_overlap_probe.sh
#
# 常用可选变量：
#   STEPS="0 50 100 150 200 250 300 350 362"   轨迹点；不测 s000 就写 "50 100 ..."
#   DOMAINS="math"                             只测某几域；默认 "math code"
#   N_PER_DOMAIN=24                            每域采样题数
#   Q_KIND=teacher                             换成 egeo / logmix / probmix 时用 Q1/Q2 端点
#   GEN_GPUS="0 1 2 3"  PROBE_GPU=4  PROBE_GPU_Q=5
#   RESET=1                                    清锁重跑（清理上次异常退出的锁）
#
# 断点续跑：直接再跑一次，cartesian 产物已存在的自动跳过。
# =============================================================================
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE"

SCRIPT=$HERE/probe_overlap.py
[ -f "$SCRIPT" ] || { echo "❌ 缺 $SCRIPT"; exit 1; }
PYTHON=${PYTHON:-python3}

# ---- 必填：轨迹三要素 + 题集 ----
for v in NAME RUN_DIR INIT_MODEL DATA; do
    [ -n "${!v:-}" ] || {
        echo "❌ 未设置 $v"
        echo "   必需：NAME（轨迹名，用于产物命名）"
        echo "         RUN_DIR（轨迹根目录，内含 checkpoint-<step>）"
        echo "         INIT_MODEL（s000 起点模型，一般是该尺寸的 base 目录）"
        echo "         DATA（分层题集 jsonl，每行带 opd_teacher 标签）"
        exit 1; }
done
[ -d "$RUN_DIR" ]    || { echo "❌ RUN_DIR 不存在: $RUN_DIR"; exit 1; }
[ -d "$INIT_MODEL" ] || { echo "❌ INIT_MODEL 不存在: $INIT_MODEL"; exit 1; }
[ -f "$DATA" ]       || { echo "❌ DATA 不存在: $DATA"; exit 1; }

export Q_KIND=${Q_KIND:-teacher}
export N_PER_DOMAIN=${N_PER_DOMAIN:-24}
export STEPS=${STEPS:-"0 50 100 150 200 250 300 350 362"}
export DOMAINS=${DOMAINS:-"math code"}
export OUT_DIR=${OUT_DIR:-$HERE/overlap_out}

DOMAINS="${DOMAINS//,/ }"
DOM_ARR=()
for d in $DOMAINS; do
    case "$d" in
        math|code) DOM_ARR+=("$d") ;;
        *) echo "❌ DOMAINS 里有未知域: $d（可选 math / code）"; exit 1 ;;
    esac
done
[ ${#DOM_ARR[@]} -gt 0 ] || { echo "❌ DOMAINS 为空"; exit 1; }

# teacher 模式下只校验用到的教师，没选中的域不给它设门槛
if [ "$Q_KIND" = teacher ]; then
    for d in "${DOM_ARR[@]}"; do
        if [ "$d" = math ]; then
            [ -n "${TEACHER_MATH:-}" ] || { echo "❌ math 域缺教师：请设置 TEACHER_MATH"; exit 1; }
            [ -d "$TEACHER_MATH" ] || { echo "❌ 数学教师目录不存在: $TEACHER_MATH"; exit 1; }
            export TEACHER_MATH
        else
            [ -n "${TEACHER_CODE:-}" ] || { echo "❌ code 域缺教师：请设置 TEACHER_CODE"; exit 1; }
            [ -d "$TEACHER_CODE" ] || { echo "❌ 代码教师目录不存在: $TEACHER_CODE"; exit 1; }
            export TEACHER_CODE
        fi
    done
else
    for v in Q1 Q2; do
        [ -n "${!v:-}" ] || { echo "❌ Q_KIND=$Q_KIND 需要 $v"; exit 1; }
        [ -d "${!v}" ] || { echo "❌ $v 不存在: ${!v}"; exit 1; }
    done
    [ "$Q_KIND" = egeo ] && [ -z "${LAMBDA:-}" ] && { echo "❌ Q_KIND=egeo 需要 LAMBDA"; exit 1; }
    case "$Q_KIND" in logmix|probmix) [ -n "${W:-}" ] || { echo "❌ Q_KIND=$Q_KIND 需要 W"; exit 1; } ;; esac
fi

GEN_GPUS=(${GEN_GPUS:-0 1 2 3})
PROBE_GPU=${PROBE_GPU:-4}
PROBE_GPU_Q=${PROBE_GPU_Q:-5}

CTX_DIR=$OUT_DIR/ctx_$NAME
OUT_SUB=$OUT_DIR/out_$NAME
TRACE_MD=$OUT_DIR/TRACE_$NAME.md
LOCK_DIR=$HERE/.locks_$NAME
LOG_DIR=$HERE/logs_$NAME

mkdir -p "$CTX_DIR" "$OUT_SUB" "$LOCK_DIR" "$LOG_DIR"
[ "${RESET:-0}" = "1" ] && { echo "[reset] 清空 $LOCK_DIR"; rm -rf "${LOCK_DIR:?}"/*; }

STEPS_ARR=($STEPS)

echo "================== $NAME 轨迹 ${DOM_ARR[*]} 域 overlap / KL =================="
echo "run dir : $RUN_DIR"
echo "init    : $INIT_MODEL"
echo "题集    : $DATA"
echo "q 类型  : $Q_KIND"
if [ "$Q_KIND" = teacher ]; then
    for d in "${DOM_ARR[@]}"; do
        [ "$d" = math ] && echo "数学教师: $TEACHER_MATH" || echo "代码教师: $TEACHER_CODE"
    done
else
    echo "端点    : Q1=$Q1 Q2=$Q2 λ=${LAMBDA:-} w=${W:-}"
fi
echo "轨迹点  : ${STEPS_ARR[*]}"
echo "测试域  : ${DOM_ARR[*]}"
echo "每域题数: $N_PER_DOMAIN"
echo "gen GPU : ${GEN_GPUS[*]}   probe: p=GPU$PROBE_GPU q=GPU$PROBE_GPU_Q"
echo "产物    : $CTX_DIR, $OUT_SUB, $TRACE_MD"
echo ""

# ---- 环境预检 ----
$PYTHON - <<PYEOF || { echo "❌ 环境预检失败"; exit 1; }
import os, sys
sys.path.insert(0, "$HERE")
import torch
assert torch.cuda.is_available(), "无 CUDA"
need = max([int(g) for g in "${GEN_GPUS[*]}".split()] +
           [int(g) for g in "$PROBE_GPU".split(",")] +
           [int(g) for g in "$PROBE_GPU_Q".split(",")]) + 1
assert torch.cuda.device_count() >= need, f"需 ≥{need} 张卡, 实际 {torch.cuda.device_count()}"
print(f"[env] torch {torch.__version__}, {torch.cuda.device_count()} GPUs")
for st in "${STEPS_ARR[*]}".split():
    d = "$INIT_MODEL" if int(st) == 0 else os.path.join("$RUN_DIR", f"checkpoint-{st}")
    assert os.path.isdir(d), f"缺轨迹点权重: {d}"
print("[env] 轨迹点权重齐备")
PYEOF

# ---- 带残留锁清理的认领 ----
claim() {
    local lock="$LOCK_DIR/$1"
    if mkdir "$lock" 2>/dev/null; then echo $$ > "$lock/pid"; return 0; fi
    local pid=""
    [ -f "$lock/pid" ] && pid=$(cat "$lock/pid" 2>/dev/null)
    local stale=0
    if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then stale=1; fi
    if [ -d "$lock" ] && [ -z "$(find "$lock" -maxdepth 0 -mmin -360 2>/dev/null)" ]; then stale=1; fi
    if [ $stale -eq 1 ]; then
        rm -rf "$lock" 2>/dev/null
        if mkdir "$lock" 2>/dev/null; then echo $$ > "$lock/pid"; return 0; fi
    fi
    return 1
}

# ---- 生成 worker：抢还没采过的轨迹点 ----
gen_worker() {
    local gpu=$1 fails=0
    while true; do
        local got=""
        for st in "${STEPS_ARR[@]}"; do
            local tag=${NAME}_s${st}
            [ -f "$CTX_DIR/$tag.json" ] && continue
            claim "gen_$tag" || continue
            got=$tag
            echo "[$(date +%T)] GPU$gpu gen s$st"
            $PYTHON "$SCRIPT" --gen "$st" --gpu "$gpu" \
                > "$LOG_DIR/gen_${tag}_gpu${gpu}.log" 2>&1
            local rc=$?
            echo "[$(date +%T)] GPU$gpu gen s$st rc=$rc"
            # 失败且没落 rollout 就放锁；连续失败 3 次退出该 worker，避免死循环
            if [ $rc -ne 0 ] && [ ! -f "$CTX_DIR/$tag.json" ]; then
                rm -rf "$LOCK_DIR/gen_$tag"
                fails=$((fails + 1))
                if [ $fails -ge 3 ]; then
                    echo "[$(date +%T)] ⚠️ GPU$gpu 连续失败 $fails 次，退出该 worker"
                    return 1
                fi
            else
                fails=0
            fi
            break
        done
        [ -z "$got" ] && break
    done
    echo "[$(date +%T)] GPU$gpu gen 结束"
}

# ---- 探针：每个轨迹点 rollout 就绪即探，串行（逐域各一臂）----
probe_serial() {
    for st in "${STEPS_ARR[@]}"; do
        local tag=${NAME}_s${st} done_all=1
        for d in "${DOM_ARR[@]}"; do
            [ -f "$OUT_SUB/${tag}_${d}.json" ] || { done_all=0; break; }
        done
        [ $done_all -eq 1 ] && continue
        until [ -f "$CTX_DIR/$tag.json" ]; do
            pgrep -f "probe_overlap.py --gen $st" >/dev/null 2>&1 \
                || { echo "[$(date +%T)] ⚠️ s$st 无 rollout 且 gen 已结束，跳过"; break; }
            sleep 15
        done
        [ -f "$CTX_DIR/$tag.json" ] || continue
        claim "probe_$tag" || continue
        echo "[$(date +%T)] probe s$st (p=GPU$PROBE_GPU q=GPU$PROBE_GPU_Q)"
        $PYTHON "$SCRIPT" --probe "$st" --gpu "$PROBE_GPU" --gpu-q "$PROBE_GPU_Q" \
            > "$LOG_DIR/probe_${tag}.log" 2>&1
        echo "[$(date +%T)] probe s$st rc=$?"
    done
}

PIDS=()
for g in "${GEN_GPUS[@]}"; do
    gen_worker "$g" & PIDS+=($!)
done
probe_serial & PIDS+=($!)
for p in "${PIDS[@]}"; do wait $p; done

echo ""
$PYTHON "$SCRIPT" --summarize 2>&1 | tee "$LOG_DIR/summarize.log"
echo ""
echo "############ $NAME 完成 OVERLAP-PROBE-DONE ############"
echo "汇总: $TRACE_MD"
echo "日志: $LOG_DIR"
