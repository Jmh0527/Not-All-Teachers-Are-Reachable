#!/usr/bin/env python
"""
probe_overlap.py —— 逐 checkpoint 计算 overlap 与 KL 的 CLI

给一条 ckpt 轨迹（若干 step 的 checkpoint）或单个模型，逐状态算：
    p = 该状态模型在自己 rollout 上的输出分布
    q = 教师端分布（教师模型 / 几何混合 / log 混合 / 概率混合）

每个状态只采一次 rollout（两域共用），然后按域各探一次。

用法：
    python3 probe_overlap.py --list
    python3 probe_overlap.py --gen 100 --gpu 0
    python3 probe_overlap.py --probe 100 --gpu 4 --gpu-q 5
    python3 probe_overlap.py --summarize

配置全部走环境变量（--list 打印清单）：
    NAME           轨迹名，用于产物命名（必填）
    RUN_DIR        轨迹根目录，内含 checkpoint-<step>（必填）
    INIT_MODEL     step 0 用的起点模型（必填）
    TEACHER_MATH   数学教师路径
    TEACHER_CODE   代码教师路径
    DATA           分层题集 jsonl（含 messages[0].content 与 opd_teacher）
    OUT_DIR        产物目录
    STEPS          逗号分隔的轨迹点
    DOMAINS        math / code / "math code"
    N_PER_DOMAIN   每域采样题数
    Q_KIND         teacher / egeo / logmix / probmix
    Q1 / Q2        q 的端点模型（egeo / logmix / probmix 需要两个端点）
    LAMBDA         egeo 的 λ
    W              logmix / probmix 的混合权重

产物：
    <OUT_DIR>/ctx_<NAME>/<NAME>_s<step>.json             该状态的 rollout
    <OUT_DIR>/out_<NAME>/<NAME>_s<step>_<domain>.json    该状态该域的结果
    <OUT_DIR>/TRACE_<NAME>.md                            汇总矩阵
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import overlap_core as oc  # noqa: E402

ENV_HELP = [
    ("NAME", "轨迹名，用于产物命名（必填）"),
    ("RUN_DIR", "轨迹根目录，内含 checkpoint-<step>（必填）"),
    ("INIT_MODEL", "s000 起点模型目录（必填）"),
    ("TEACHER_MATH", "数学教师权重路径"),
    ("TEACHER_CODE", "代码教师权重路径"),
    ("DATA", "分层题集 jsonl（每行 messages[0].content + opd_teacher）"),
    ("OUT_DIR", "产物目录，默认 ./overlap_out"),
    ("STEPS", "0,50,100,150,200,250,300,350,362"),
    ("DOMAINS", "math code（只测数学写 math）"),
    ("N_PER_DOMAIN", "24"),
    ("Q_KIND", "teacher / egeo / logmix / probmix（默认 teacher）"),
    ("Q1, Q2", "q 的端点模型；两个教师混合类需要两个"),
    ("LAMBDA", "egeo 的 λ"),
    ("W", "logmix / probmix 的混合权重（第二端点的权重）"),
]


def _env_or(arg, key, default=None, cast=str):
    if arg is not None:
        return arg
    v = os.environ.get(key)
    if v is None or v == "":
        return default
    return cast(v)


def cfg(args):
    """汇总配置；缺必填项直接报错，避免默认值蒙对。"""
    need = ["NAME", "RUN_DIR", "INIT_MODEL"]
    miss = [k for k in need if not os.environ.get(k)]
    if miss:
        raise SystemExit(f"缺环境变量 {miss}，用 --list 看说明")

    steps_raw = _env_or(None, "STEPS", "0,50,100,150,200,250,300,350,362")
    steps = [int(s) for s in steps_raw.replace(",", " ").split() if s.strip()]
    domains_raw = _env_or(None, "DOMAINS", "math code")
    doms = [d for d in domains_raw.replace(",", " ").split() if d.strip()]
    bad = [d for d in doms if d not in oc.DOMAINS]
    if bad:
        raise SystemExit(f"DOMAINS 里有未知域 {bad}，可选 {oc.DOMAINS}")
    if not doms:
        raise SystemExit("DOMAINS 为空")

    q_kind = _env_or(None, "Q_KIND", "teacher")
    if q_kind not in oc.Q_KINDS:
        raise SystemExit(f"未知 Q_KIND: {q_kind}，可选 {oc.Q_KINDS}")

    out_dir = _env_or(None, "OUT_DIR", os.path.join(os.getcwd(), "overlap_out"))

    return dict(
        name=os.environ["NAME"],
        run_dir=os.environ["RUN_DIR"].rstrip("/"),
        init=os.environ["INIT_MODEL"].rstrip("/"),
        teacher_math=_env_or(None, "TEACHER_MATH"),
        teacher_code=_env_or(None, "TEACHER_CODE"),
        data=_env_or(None, "DATA"),
        out_dir=out_dir,
        steps=steps,
        domains=tuple(d for d in oc.DOMAINS if d in doms),
        n_per_domain=int(_env_or(None, "N_PER_DOMAIN", "24")),
        q_kind=q_kind,
        q1=_env_or(None, "Q1"),
        q2=_env_or(None, "Q2"),
        lam=_env_or(None, "LAMBDA", None, float),
        w=_env_or(None, "W", None, float),
    )


def paths(c):
    return (os.path.join(c["out_dir"], f"ctx_{c['name']}"),
            os.path.join(c["out_dir"], f"out_{c['name']}"),
            os.path.join(c["out_dir"], f"TRACE_{c['name']}.md"))


def model_at(c, step):
    return c["init"] if step == 0 else f"{c['run_dir']}/checkpoint-{step}"


def q_spec_for(c, domain):
    """按域给出 q 的端点。teacher 模式下逐域取对应教师。"""
    if c["q_kind"] == "teacher":
        q = c["teacher_math"] if domain == "math" else c["teacher_code"]
        if not q:
            raise SystemExit(f"{domain} 域缺教师路径（TEACHER_MATH / TEACHER_CODE）")
        return dict(kind="teacher", q1=q, q2=None, lam=None, w=None)
    if not c["q1"] or not c["q2"]:
        raise SystemExit(f"Q_KIND={c['q_kind']} 需要 Q1 与 Q2 两个端点")
    if c["q_kind"] == "egeo" and c["lam"] is None:
        raise SystemExit("Q_KIND=egeo 需要 LAMBDA")
    if c["q_kind"] in ("logmix", "probmix") and c["w"] is None:
        raise SystemExit(f"Q_KIND={c['q_kind']} 需要 W")
    return dict(kind=c["q_kind"], q1=c["q1"], q2=c["q2"],
                lam=c["lam"], w=c["w"])


def check_env(c):
    for k in ("run_dir", "init"):
        if not os.path.isdir(c[k]):
            raise SystemExit(f"{k} 不存在: {c[k]}")
    if not c["data"] or not os.path.isfile(c["data"]):
        raise SystemExit(f"DATA 不存在: {c['data']}")
    for st in c["steps"]:
        d = model_at(c, st)
        if not os.path.isdir(d):
            raise SystemExit(f"缺轨迹点权重: {d}")
    for d in c["domains"]:
        q_spec_for(c, d)   # 只为暴露缺配置


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="打印环境变量说明")
    ap.add_argument("--gen", type=int, default=None, help="生成该 step 的 rollout")
    ap.add_argument("--probe", type=int, default=None, help="探该 step（逐域各一次）")
    ap.add_argument("--summarize", action="store_true", help="写 TRACE_<NAME>.md")
    ap.add_argument("--gpu", default="0", help="p（学生）所在卡")
    ap.add_argument("--gpu-q", default="1", help="q（教师）所在卡")
    ap.add_argument("--gen-batch", type=int, default=12, help="rollout 生成批大小")
    ap.add_argument("--max-prefix", type=int, default=oc.MAX_PREFIX)
    args = ap.parse_args()

    if args.list:
        for k, v in ENV_HELP:
            print(f"  {k:14s} {v}")
        return

    c = cfg(args)
    need_gpu = (args.gen is not None) or (args.probe is not None)
    if need_gpu and oc.torch is None:
        raise SystemExit(f"这个解释器没有可用的 torch：{oc._IMPORT_ERR}")
    ctx_dir, out_dir, md_path = paths(c)
    os.makedirs(ctx_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    if args.gen is not None:
        tag = f"{c['name']}_s{args.gen}"
        src = os.path.join(ctx_dir, f"{tag}.json")
        if os.path.exists(src):
            print(f"[{tag}] 复用已有 rollout {src}")
        else:
            check_env(c)
            prompts = oc.load_prompts(c["data"], c["n_per_domain"], c["domains"])
            print(f"[{tag}] p = {model_at(c, args.gen)}，{len(prompts)} 条题", flush=True)
            ctxs = oc.gen_rollouts(model_at(c, args.gen), prompts, args.gpu,
                                   gen_batch=args.gen_batch)
            json.dump(ctxs, open(src, "w"))
            print(f"[{tag}] 写入 {src}", flush=True)

    if args.probe is not None:
        tag = f"{c['name']}_s{args.probe}"
        src = os.path.join(ctx_dir, f"{tag}.json")
        if not os.path.exists(src):
            raise SystemExit(f"缺 rollout: {src}（先跑 --gen {args.probe}）")
        ctxs_all = json.load(open(src))
        check_env(c)
        for dom in c["domains"]:
            out = os.path.join(out_dir, f"{tag}_{dom}.json")
            if os.path.exists(out):
                print(f"[{tag}_{dom}] 已有结果，跳过")
                continue
            ctxs = [x for x in ctxs_all if x.get("opd_teacher", "math") == dom]
            if not ctxs:
                print(f"[{tag}_{dom}] 该域无 rollout，跳过")
                continue
            print(f"[{tag}_{dom}] p={model_at(c, args.probe)}  q={q_spec_for(c, dom)['kind']}",
                  flush=True)
            s, pc = oc.probe_domain(model_at(c, args.probe), ctxs, q_spec_for(c, dom),
                                    dom, args.gpu, args.gpu_q, args.max_prefix)
            json.dump({"summary": s, "per_ctx": pc}, open(out, "w"),
                      indent=2, ensure_ascii=False)
            print(f"[{tag}_{dom}] ov@16={s['overlap_tie']['k16']} "
                  f"KL={s['KL_p_q']}  -> {out}", flush=True)

    if args.summarize:
        summarize(c, out_dir, md_path)


def summarize(c, out_dir, md_path):
    lines = [oc.SUMMARY_HEADER, "-" * len(oc.SUMMARY_HEADER)]
    cell = {}
    for step in c["steps"]:
        for dom in c["domains"]:
            p = os.path.join(out_dir, f"{c['name']}_s{step}_{dom}.json")
            if not os.path.exists(p):
                lines.append(f"{'s'+str(step):>8s} {dom:>6s}  (无结果)")
                cell[(step, dom)] = None
                continue
            s = json.load(open(p))["summary"]
            cell[(step, dom)] = s
            lines.append(oc.format_row(f"s{step}", s))
    text = "\n".join(lines)
    print(text, flush=True)

    def matrix(key):
        w = 11
        head = f"{'domain':>6s} " + " ".join(f"{('s'+str(s)):>{w}s}" for s in c["steps"])
        rows = [head, "-" * len(head)]
        for dom in c["domains"]:
            cols = []
            for step in c["steps"]:
                s = cell.get((step, dom))
                if s is None:
                    cols.append("--".rjust(w))
                else:
                    v = s["overlap_tie"]["k16"] if key == "ov" else s["KL_p_q"]
                    cols.append(f"{v:.4f}".rjust(w))
            rows.append(f"{dom:>6s} " + " ".join(cols))
        return "\n".join(rows)

    md = [
        f"# TRACE —— {c['name']} 轨迹上的 overlap 与 KL",
        "",
        f"轨迹根目录: `{c['run_dir']}`（{len(c['steps'])} 个状态：{c['steps']}）",
        f"s000 起点: `{c['init']}`",
        f"题集: `{c['data']}`（每域 {c['n_per_domain']} 条，按 opd_teacher 分层）",
        "",
        "p = 各状态模型的 on-policy rollout，q = 教师端分布"
        f"（q_kind = {c['q_kind']}）。",
        "",
        f"口径: temp=1.0 / top_k=20 / top_p=1.0 / seed={oc.SEED}、"
        f"MAX_NEW={oc.MAX_NEW} / MAX_PREFIX={oc.MAX_PREFIX}、"
        f"探针位置自 {oc.PROBE_START} 起每 {oc.PROBE_EVERY} 一个、"
        f"overlap 报平局口径（tie_tol={oc.TIE_TOL}）、KL 全 log 空间。",
        "",
        "## overlap@16（平局口径）",
        "",
        "```", matrix("ov"), "```",
        "",
        "## KL(p‖q)",
        "",
        "```", matrix("kl"), "```",
        "",
        "## 全指标",
        "",
        "```", text, "```",
        "",
    ]
    with open(md_path, "w") as f:
        f.write("\n".join(md))
    print(f"\nwrote {md_path}", flush=True)


if __name__ == "__main__":
    main()
