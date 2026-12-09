#!/usr/bin/env python
"""
overlap_core.py —— OPD 可达性探针的内核：on-policy rollout + top-k overlap + KL

给一对 (p, q)：p 是学生自己的 on-policy rollout 产生的状态分布，q 是教师端分布。
在被采样的轨迹位置上逐 token 比较两者的全词表分布。

口径（与论文正文各条的 trace 完全一致，改任何一个数都会不可比）：
    rollout    temp=1.0 / top_k=20 / top_p=1.0 / seed=42 / enable_thinking=False
    MAX_NEW = MAX_PREFIX = 8192
    探针位置   自 position 16 起，每 64 token 一个，按 prompt+generation 计
    overlap   ov@k = |top-k(p) ∩ top-k(q)| / k，主报平局口径（q 的 top-64 平局比例 ≤ 0.25）
    KL        全 log 空间计算，避免尾部概率下溢成 log(0+eps) 的伪影

q 的四种形态（对应论文里四类教师目标）：
    teacher   q = 单个教师的输出分布
    egeo      log q = (1−λ)·log q1 + λ·log q2 − log Z_λ     （几何混合 / 轻度外推）
    logmix    log q = log_softmax((1−w)·logit1 + w·logit2)  （归一化几何混合，两教师等权即 w=0.5）
    probmix   log q = logaddexp(log q1 + log(1−w), log q2 + log w)  （严格概率混合）

本模块不含任何绝对路径，路径一律由调用方传入。
"""
import gc
import json
import math
import os
import time

# 导入失败不在这里炸：--list 与 --summarize 只需要标准库，批处理机上没有可用的
# torch 也应该能查配置、重算汇总表。真正要用到模型时由调用方检查 torch is None。
try:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer
except Exception as _e:                # noqa: BLE001  缺包、版次不兼容都算「本机没有」
    torch = None
    F = None
    AutoModelForCausalLM = AutoTokenizer = None
    _IMPORT_ERR = _e

    def no_grad():
        return lambda fn: fn
else:
    _IMPORT_ERR = None

    def no_grad():
        return torch.no_grad()


# ============================ 口径常量 ============================
KS = (4, 16, 64)          # 报告的 top-k 宽度
PROBE_EVERY = 64          # 每隔多少 token 探一个位置
PROBE_START = 16          # 首个探针位置
MAX_PREFIX = 8192         # 探针只看前多少 token
MAX_NEW = 8192            # rollout 最大生成长度
TIE_TOL = 0.25            # 平局口径阈值：q 的 top-64 里并列比例高于此值的位置不计入
FLOOR_EPS = 1e-13         # 概率钳制下限（判断 q 的 top-64 里是否混入被钳制 token）
CHUNK = 256               # 每次搬多少个位置的整词表分布到计算卡
SEED = 42
EOS, IM_END = 151643, 151645

Q_KINDS = ("teacher", "egeo", "logmix", "probmix")
DOMAINS = ("math", "code")


# ============================ 模型与数据 ============================
def load_model(path, device):
    """加载 HF 因果语言模型。device 可以是 "0"、"1"，也可以是 "0,1"（跨卡）。"""
    t0 = time.time()
    device = str(device).strip()
    if device.startswith("cuda:"):
        device = device[len("cuda:"):]
    kw = dict(dtype=torch.bfloat16, low_cpu_mem_usage=True)
    if "," in device:
        use = [int(d) for d in device.split(",") if d.strip().isdigit()]
        n = torch.cuda.device_count()
        # 只允许落在 use 列的卡上，其余卡给 0GiB，宁可报错也不悄悄 offload 到别处
        kw["device_map"] = "auto"
        kw["max_memory"] = {i: ("78GiB" if i in use else "0GiB") for i in range(n)}
        dev = f"cuda:{use[0]}"
    else:
        kw["device_map"] = f"cuda:{device}"
        dev = kw["device_map"]
    try:
        m = AutoModelForCausalLM.from_pretrained(
            path, attn_implementation="flash_attention_2", **kw)
    except (ImportError, ValueError, AttributeError) as e:
        # 只对「装了但用不了 flash-attn」这一类回退 sdpa，别把 OOM / 权重缺失一起吞掉
        print(f"  flash_attention_2 不可用 ({type(e).__name__}: {e})，回退 sdpa", flush=True)
        m = AutoModelForCausalLM.from_pretrained(
            path, attn_implementation="sdpa", **kw)
    m.eval()
    print(f"  loaded {path} on {dev} in {time.time()-t0:.0f}s", flush=True)
    return m


def unload(*models):
    for m in models:
        if m is not None:
            del m
    gc.collect()
    if torch is not None:
        torch.cuda.empty_cache()


def render(tok, user_msg):
    """Qwen3 chat template + 空 think 块，与训练时 add_non_thinking_prefix=True 一致。"""
    ids = tok.apply_chat_template([{"role": "user", "content": user_msg}],
                                  tokenize=True, add_generation_prompt=True,
                                  enable_thinking=False)
    if hasattr(ids, "keys"):
        ids = ids["input_ids"]
    ids = list(ids)
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return ids


def load_prompts(data_path, n_per_domain, domains):
    """按 opd_teacher 分层取题。

    数据每行形如 {"messages": [{"role": "user", "content": ...}], "opd_teacher": "math"|"code"}。
    没有 opd_teacher 标签的行按 math 处理。返回 [(prompt, domain), ...]，文件序确定。
    """
    want = [d for d in DOMAINS if d in domains]
    buckets = {d: [] for d in want}
    with open(data_path) as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            r = json.loads(ln)
            tag = r.get("opd_teacher", "math")
            if tag not in buckets or len(buckets[tag]) >= n_per_domain:
                if all(len(v) >= n_per_domain for v in buckets.values()):
                    break
                continue
            buckets[tag].append(r["messages"][0]["content"])
            if all(len(v) >= n_per_domain for v in buckets.values()):
                break
    short = {d: len(v) for d, v in buckets.items() if len(v) < n_per_domain}
    assert not short, f"数据不足: {short}（每域需要 {n_per_domain} 条，检查 {data_path}）"
    return [(p, d) for d in want for p in buckets[d]]


# ============================ 阶段一：生成 rollout ============================
@no_grad()
def gen_rollouts(model_path, prompts, gpu, max_new=MAX_NEW, gen_batch=12):
    """用 model_path 自己采 rollout。prompts 是 [(prompt, domain), ...]。

    返回 ctxs: [{"prompt", "gen_ids", "opd_teacher"}, ...]。
    """
    tok = AutoTokenizer.from_pretrained(model_path)
    model = load_model(model_path, gpu)
    dev = f"cuda:{str(gpu).split(',')[0]}"
    encs = [render(tok, p) for p, _ in prompts]
    pad_id = tok.pad_token_id or EOS

    torch.manual_seed(SEED)
    t0 = time.time()
    gens = []
    n_batch = (len(encs) + gen_batch - 1) // gen_batch
    for b0 in range(0, len(encs), gen_batch):
        chunk = encs[b0:b0 + gen_batch]
        maxlen = max(len(e) for e in chunk)
        ids = torch.full((len(chunk), maxlen), pad_id, dtype=torch.long)
        att = torch.zeros((len(chunk), maxlen), dtype=torch.long)
        for i, e in enumerate(chunk):
            ids[i, maxlen - len(e):] = torch.tensor(e)
            att[i, maxlen - len(e):] = 1
        o = model.generate(input_ids=ids.to(dev), attention_mask=att.to(dev),
                           max_new_tokens=max_new, do_sample=True,
                           temperature=1.0, top_k=20, top_p=1.0,
                           eos_token_id=[IM_END, EOS], pad_token_id=pad_id)
        for i in range(len(chunk)):
            g = o[i, maxlen:].tolist()
            if IM_END in g:
                g = g[:g.index(IM_END) + 1]
            gens.append(g)
        print(f"  rollout batch {b0//gen_batch+1}/{n_batch} done", flush=True)

    lens = [len(g) for g in gens]
    n_top = sum(1 for n in lens if n >= max_new)
    print(f"  生成 {len(gens)} 条 in {time.time()-t0:.0f}s，长度 "
          f"mean {sum(lens)/len(lens):.0f} min {min(lens)} max {max(lens)} 撞顶 {n_top}",
          flush=True)

    ctxs = [{"prompt": prompts[i][0], "gen_ids": gens[i], "opd_teacher": prompts[i][1]}
            for i in range(len(prompts))]
    unload(model)
    return ctxs


# ============================ 对数域工具 ============================
# 全词表 float32 softmax 会把 log ≈ −106 的尾部 token 压成 0，随后 log(0+eps) 变成假值，
# 给 KL 带出 1e-2 量级的伪影。因此 q 侧一律在 log 空间构造，KL 由两个 log-prob 直接相减。
def entropy_from_logp(lp):
    """H = −Σ p·log p，p = exp(lp)；p = 0 处按 0·log0 = 0 处理。"""
    p = lp.exp()
    return -torch.where(p > 0, p * lp, torch.zeros_like(p)).sum(dim=-1)


def kl_from_logp(lp, lq):
    """KL(p‖q) = Σ p·(log p − log q)。p = 0 处计 0，不写成 p·(lp−lq)（避免 −inf−(−inf)=nan）。"""
    p = lp.exp()
    return torch.where(p > 0, p * (lp - lq), torch.zeros_like(p)).sum(dim=-1)


def topk_from_logp(lp, k):
    """log 空间与概率空间 top-k 同序（log 单调），且不受下溢影响。"""
    return torch.topk(lp, k).indices


def _logits_at(model, ids, pos_idx):
    """取 pos_idx 位置的全词表 logits（bf16）。

    优先 logits_to_keep（只为这些位置算 lm_head，省时省显存），
    不被支持或返回形状不符时回退到全量 logits 再切片。
    """
    L = ids.shape[1]
    keep = pos_idx.numel()
    for k in (pos_idx, pos_idx.tolist()):
        try:
            lg = model(input_ids=ids, logits_to_keep=k).logits
        except Exception:
            continue
        if lg.shape[1] == keep:
            return lg[0]
        if lg.shape[1] == L:
            return lg[0][pos_idx]
    return model(input_ids=ids).logits[0][pos_idx]


def q_from_endpoints(kind, lg1, lg2=None, lam=None, w=None):
    """由端点 logits 构造 q 的 log 分布（输入输出都在 log 空间，lg 为原始 logits）。"""
    l1 = F.log_softmax(lg1.float(), dim=-1)
    if kind == "teacher":
        return l1
    assert lg2 is not None, f"{kind} 需要第二个端点"
    if kind == "egeo":
        # log q_λ = (1−λ)·log p1 + λ·log p2 − log Z_λ，等价于对 logits 做线性插值再归一化
        m = (1.0 - lam) * lg1.float() + lam * lg2.float()
        return m - m.logsumexp(-1, keepdim=True)
    if kind == "logmix":
        return F.log_softmax((1.0 - w) * lg1.float() + w * lg2.float(), dim=-1)
    if kind == "probmix":
        l2 = F.log_softmax(lg2.float(), dim=-1)
        return torch.logaddexp(l1 + math.log(1.0 - w), l2 + math.log(w))
    raise ValueError(f"未知 q_kind: {kind}（可选 {Q_KINDS}）")


# ============================ 阶段二：探针 ============================
@no_grad()
def probe_domain(p_path, ctxs, q_spec, domain, gpu, gpu_q, max_prefix=MAX_PREFIX):
    """在一个域上探针：p 的 rollout 已由 ctxs 给出，q 由 q_spec 描述。

    q_spec = {"kind": ..., "q1": path, "q2": path|None, "lam": float|None, "w": float|None}
    返回 (summary, per_ctx)。
    """
    dev = f"cuda:{str(gpu).split(',')[0]}"
    dev_q = f"cuda:{str(gpu_q).split(',')[0]}"
    torch.set_grad_enabled(False)

    tok = AutoTokenizer.from_pretrained(p_path)
    p_model = load_model(p_path, gpu)
    q1 = load_model(q_spec["q1"], gpu_q)
    q2 = load_model(q_spec["q2"], gpu_q) if q_spec.get("q2") else None

    ov_all = {k: [] for k in KS}
    ov_tie = {k: [] for k in KS}
    ov_strict = {k: [] for k in KS}
    Hp, Hq, dH, kl_pq, kl_qp, mass16 = [], [], [], [], [], []
    tie_frac, floor_frac = [], []
    keep_tie, keep_strict = [], []
    per_ctx = []
    n_tok = 0
    t0 = time.time()
    log_floor = math.log(FLOOR_EPS * 1.001)

    for ci, c in enumerate(ctxs):
        full = (render(tok, c["prompt"]) + c["gen_ids"])[:max_prefix]
        pos = list(range(PROBE_START, len(full), PROBE_EVERY))
        if not pos:
            per_ctx.append({"ctx_idx": ci, "n_probe": 0})
            continue

        ids = torch.tensor([full], device=dev)
        idx = torch.tensor(pos, device=dev)
        lp_sel = _logits_at(p_model, ids, idx).to(dev_q)
        ids_q = ids.to(dev_q)
        idx_q = idx.to(dev_q)
        l1_sel = _logits_at(q1, ids_q, idx_q).to(dev_q)
        l2_sel = _logits_at(q2, ids_q, idx_q).to(dev_q) if q2 is not None else None
        ctx_counts = {k: [] for k in KS}

        for s in range(0, len(pos), CHUNK):
            sl = slice(s, min(s + CHUNK, len(pos)))
            n = min(CHUNK, len(pos) - s)
            lp = F.log_softmax(lp_sel[sl].float(), dim=-1)
            lq = q_from_endpoints(q_spec["kind"],
                                  l1_sel[sl],
                                  l2_sel[sl] if l2_sel is not None else None,
                                  lam=q_spec.get("lam"), w=q_spec.get("w"))

            for i in range(n):
                n_tok += 1
                # 平局诊断：log 空间等值 ⇔ 概率空间等值，且不会因下溢造出假平局
                v64 = torch.sort(lq[i], descending=True).values[:64]
                tf = (v64 == v64[-1]).float().mean().item()
                tie_frac.append(tf)
                kt = tf <= TIE_TOL
                keep_tie.append(kt)
                # 严格口径：q 的 top-64 里混入被钳制 token 的位置不计入
                top64 = topk_from_logp(lq[i], 64)
                nf = int((lq[i][top64] <= log_floor).sum().item())
                floor_frac.append(nf / 64.0)
                ks_ = nf == 0
                keep_strict.append(ks_)

                for k in KS:
                    sp = set(topk_from_logp(lp[i], k).tolist())
                    sq = set(topk_from_logp(lq[i], k).tolist())
                    v = len(sp & sq) / k
                    ov_all[k].append(v)
                    if kt:
                        ov_tie[k].append(v)
                        ctx_counts[k].append(v)
                    if ks_:
                        ov_strict[k].append(v)

                hp = entropy_from_logp(lp[i]).item()
                hq = entropy_from_logp(lq[i]).item()
                Hp.append(hp)
                Hq.append(hq)
                dH.append(abs(hp - hq))
                kl_pq.append(kl_from_logp(lp[i], lq[i]).item())
                kl_qp.append(kl_from_logp(lq[i], lp[i]).item())
                top16 = topk_from_logp(lq[i], 16)
                mass16.append(lp[i][top16].exp().sum().item())
            del lp, lq
            torch.cuda.empty_cache()

        per_ctx.append({"ctx_idx": ci, "n_probe": len(pos), "full_len": len(full),
                        "domain": domain,
                        "ov_tie": {k: (sum(v) / len(v) if v else None)
                                   for k, v in ctx_counts.items()}})
        if (ci + 1) % 4 == 0 or ci + 1 == len(ctxs):
            print(f"  ctx {ci+1}/{len(ctxs)}  positions={n_tok}  "
                  f"elapsed {time.time()-t0:.0f}s", flush=True)
        del lp_sel, l1_sel
        if l2_sel is not None:
            del l2_sel
        torch.cuda.empty_cache()

    def mean(v):
        return round(sum(v) / len(v), 4) if v else None

    summary = {
        "domain": domain,
        "p_student": p_path,
        "q_kind": q_spec["kind"],
        "q1": q_spec["q1"],
        "q2": q_spec.get("q2"),
        "lambda": q_spec.get("lam"),
        "w": q_spec.get("w"),
        "n_ctx": len(ctxs),
        "n_probe_tokens": n_tok,
        "probe_every": PROBE_EVERY,
        "max_prefix": max_prefix,
        "overlap": {f"k{k}": mean(ov_strict[k]) for k in KS},       # 严格（无 floor token）
        "overlap_tie": {f"k{k}": mean(ov_tie[k]) for k in KS},     # 平局口径（主报）
        "overlap_all": {f"k{k}": mean(ov_all[k]) for k in KS},     # 全部位置
        "tie_tol": TIE_TOL,
        "kept_frac_tie": round(len([x for x in keep_tie if x]) / len(keep_tie), 4) if keep_tie else None,
        "kept_frac_strict": round(len([x for x in keep_strict if x]) / len(keep_strict), 4) if keep_strict else None,
        "H_p": mean(Hp), "H_q": mean(Hq), "dH_abs": mean(dH),
        "KL_p_q": mean(kl_pq), "KL_q_p": mean(kl_qp),
        "p_mass_in_q_top16": mean(mass16),
        "top64_tie_frac": mean(tie_frac),
        "floor_in_top64_frac": mean(floor_frac),
        "elapsed_s": round(time.time() - t0, 1),
    }
    unload(p_model, q1, q2)
    return summary, per_ctx


# ============================ 汇总 ============================
SUMMARY_HEADER = (f"{'state':>8s} {'domain':>6s} {'n_pos':>6s} "
                  f"{'ov@4':>7s} {'ov@16':>7s} {'ov@64':>7s} "
                  f"{'KL(p||q)':>10s} {'KL(q||p)':>10s} "
                  f"{'H(p)':>6s} {'H(q)':>6s} {'|dH|':>6s} {'p>q16':>7s}")


def format_row(state, summary):
    ov = summary["overlap_tie"]
    return (f"{state:>8s} {summary['domain']:>6s} {summary['n_probe_tokens']:>6d} "
            f"{ov['k4']:>7.4f} {ov['k16']:>7.4f} {ov['k64']:>7.4f} "
            f"{summary['KL_p_q']:>10.4f} {summary['KL_q_p']:>10.4f} "
            f"{summary['H_p']:>6.3f} {summary['H_q']:>6.3f} "
            f"{summary['dH_abs']:>6.3f} {summary['p_mass_in_q_top16']:>7.4f}")
