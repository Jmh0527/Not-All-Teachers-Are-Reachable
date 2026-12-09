# Copyright (c) ModelScope Contributors. All rights reserved.
"""e-geo overlap / KL training monitor (monitoring only, never in the loss).

Training-time counterpart of the offline reachability probe, with a denser and more exact
computation:

- **All completion positions** of the monitored sequences are evaluated (the probe samples
  one position every 64 tokens); values are token-weighted means over the DP group.
- **Student side is exact**: the live student's top-K comes from its own full-vocab
  ``log_softmax`` in the same no-grad forward that computes ``old_per_token_logps``.
- **Target side** q_λ is the e-geodesic mixture of the two frozen endpoints,

      log q_λ(v) = (1−λ)·log p_init(v) + λ·log p_teacher(v) − log Z_λ,

  fused on the union of the endpoints' top-K token sets with residual-mass fill
  (same construction as :func:`swift.rlhf_trainers.gkd_helpers.fuse_egeodesic_parsed`,
  plus an approximate ``log Z_λ`` so KL/entropy act on a normalised distribution).
  With K = 64 the union typically captures >99% of q's mass, so the top-16 of q inside
  the union is the exact top-16.

Metrics (overlap follows the paper definition
``M_overlap = E_t[|TopK(p_t,16) ∩ TopK(q_t,16)| / 16]``):

- ``egeo/overlap_k{k}`` (k ∈ {4, 16, 64}): top-k set intersection ratio, student p vs
  the e-geo target q_λ (the distribution actually trained against).
- ``egeo/teacher_overlap_k{k}``: same, student p vs the *pure teacher* endpoint
  (the paper's literal student-vs-teacher definition; teacher top-K is exact).
- ``egeo/KL_p_q`` / ``egeo/KL_q_p``: KL(p‖q_λ) / KL(q_λ‖p) over the union support with
  uniform residual-mass tails.
- ``egeo/H_p`` / ``egeo/H_q`` / ``egeo/dH_abs``: entropies (captured top-K + residual tail).
- ``egeo/p_mass_in_q_top16``: p's probability mass on q's top-16 tokens.

All math is log-space (``p·(lp−lq)`` with ``p = exp(lp)``; 0·log0 = 0), matching the probe's
numerics. Metrics are emitted through the ``custom_metrics`` channel (per-step values; the
``self._metrics`` lists are never cleared and would become cumulative running means).
"""
import math
from typing import List, Optional, Tuple

import torch

from swift.utils import get_logger

logger = get_logger()

# overlap@k widths reported by the monitor. k=16 is the paper's primary definition
# (M_overlap); 4/64 are secondary curves. All must be <= egeo_monitor_topk (K).
OVERLAP_KS = (4, 16, 64)


def pad_topk_back_to_batch(
    topk_rmpad: torch.Tensor,
    logits_to_keep: int,
    batch_size: int,
    seq_lengths: torch.Tensor,
    pad_value: float = -1e10,
) -> torch.Tensor:
    """3-D variant of :func:`pad_logps_back_to_batch` for ``[1, total, K]`` top-K tensors.

    Same packing convention (padding-free, left-padded output right-aligned to the
    ``logits_to_keep`` frame): ``topk_rmpad`` holds the *full sequence* (prompt + completion)
    per position and is scattered onto ``[batch_size, logits_to_keep, K]``. Mirrors the 2-D
    implementation's cu_seqlens / short-input handling exactly.
    """
    device = topk_rmpad.device
    K = topk_rmpad.shape[-1]
    dtype = topk_rmpad.dtype
    seq_lengths = seq_lengths.to(device)
    cu_seqlens = torch.cumsum(torch.cat([torch.zeros(1, device=device, dtype=torch.long), seq_lengths]), dim=0)
    max_seq_len = logits_to_keep
    topk_padded = torch.full((batch_size, max_seq_len, K), pad_value, dtype=dtype, device=device)
    flat = topk_rmpad.squeeze(0)  # [total, K]
    for i in range(batch_size):
        start_idx = cu_seqlens[i].item()
        end_idx = cu_seqlens[i + 1].item()
        seq_len = int(seq_lengths[i].item())
        actual_end_idx = min(end_idx, flat.shape[0])
        actual_len = actual_end_idx - start_idx
        if actual_len <= 0:
            continue
        pad_len = max_seq_len - seq_len
        if actual_len < seq_len:
            data_pad_len = max_seq_len - actual_len
            topk_padded[i, data_pad_len:] = flat[start_idx:actual_end_idx]
        else:
            topk_padded[i, pad_len:] = flat[start_idx:end_idx]
    return topk_padded


def _parsed_to_tensors(lps: List[List[float]], ixs: List[List[int]],
                       K: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convert one sequence's parsed top-K (ragged Python lists) to ``[P, K]`` tensors.

    Rows shorter than K (server returned fewer entries) are padded with ``-inf`` logp /
    ``-1`` id so they never win a top-k selection or a set intersection.
    """
    P = len(lps)
    if P == 0:
        return (torch.zeros(0, K, dtype=torch.float32), torch.zeros(0, K, dtype=torch.long))
    if all(len(r) == K for r in lps) and all(len(r) == K for r in ixs):
        return torch.tensor(lps, dtype=torch.float32), torch.tensor(ixs, dtype=torch.long)
    lp_t = torch.full((P, K), float('-inf'), dtype=torch.float32)
    ix_t = torch.full((P, K), -1, dtype=torch.long)
    for p in range(P):
        n = min(len(lps[p]), K)
        if n:
            lp_t[p, :n] = torch.tensor(lps[p][:n], dtype=torch.float32)
        m = min(len(ixs[p]), K)
        if m:
            ix_t[p, :m] = torch.tensor(ixs[p][:m], dtype=torch.long)
    return lp_t, ix_t


def fuse_egeo_monitor_topk(
    parsed_s: Tuple,
    parsed_t: Tuple,
    ego_lambda: float,
    K: int,
    vocab_size: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fuse one sequence's init-student + teacher top-K into q_λ's normalised top-K.

    Vectorised (torch) version of the GKD :func:`fuse_egeodesic_parsed` residual-mass
    construction, plus an approximate normalisation constant::

        log Z_λ ≈ log( Σ_{v∈union} exp(m(v)) + (V−|union|)·exp(r_λ) ),
        r_λ = (1−λ)·s_resid + λ·t_resid

    Args:
        parsed_s / parsed_t: ``(lps, ixs)`` for ONE sequence (``parse_prompt_logprobs``
            with ``topk=K``), covering the full server-side sequence (prompt + response).
        ego_lambda: λ (teacher-side weight).
        K: top-K width.
        vocab_size: full vocabulary size V.

    Returns:
        ``(q_lp [P, K], q_ix [P, K], t_lp [P, K], t_ix [P, K])`` — q's normalised
        top-K (descending) and the teacher endpoint's raw top-K (exact, descending).
    """
    s_lp, s_ix = _parsed_to_tensors(*parsed_s, K)
    t_lp, t_ix = _parsed_to_tensors(*parsed_t, K)
    assert s_lp.shape[0] == t_lp.shape[0], \
        f'init/teacher position count mismatch: {s_lp.shape[0]} vs {t_lp.shape[0]}'
    P = s_lp.shape[0]
    if P == 0:
        return s_lp, s_ix, t_lp, t_ix

    lam = ego_lambda
    one_minus = 1.0 - ego_lambda

    # Residual mass per endpoint (uniform over the V−K absent tokens).
    # Same numerical guard as in compute_egeo_monitor_metrics: a captured mass that rounds
    # above 1 (or a row of padding logps that rounds it to ~0) would otherwise turn the
    # residual into log(negative) = NaN / a -20-ish log that explodes the tail term below.
    def _resid_log(x: torch.Tensor) -> torch.Tensor:
        # fp32 mass: same bf16-rounding guard as in compute_egeo_monitor_metrics — in bf16
        # the 1.0-1e-6 clamp bound rounds to exactly 1.0, so a saturated mass survives the
        # clamp and log(1-1) = -inf poisons the fused-q normalisation downstream.
        mass = x.exp().sum(-1, dtype=torch.float32).clamp(min=1e-6, max=1.0 - 1e-6)
        return ((1.0 - mass) / (vocab_size - K)).log()

    s_resid = _resid_log(s_lp)
    t_resid = _resid_log(t_lp)

    # Cross matches: eq[p, i, j] = (s token i == t token j).
    eq = s_ix.unsqueeze(-1) == t_ix.unsqueeze(-2)  # [P, K, K]
    s_in_t = eq.any(-1)  # [P, K]
    t_in_s = eq.any(-2)  # [P, K]

    # Cross logps: t's value at s's tokens (matched t_lp else t_resid) and vice versa.
    j_star = eq.float().argmax(-1)  # [P, K_s]
    t_val_for_s = t_lp.gather(-1, j_star)  # [P, K_s]
    i_star = eq.transpose(1, 2).float().argmax(-1)  # [P, K_t]
    s_val_for_t = s_lp.gather(-1, i_star)  # [P, K_t]

    # Unnormalised mixture scores on each endpoint's top-K tokens.
    m_s = one_minus * s_lp + lam * torch.where(s_in_t, t_val_for_s, t_resid.unsqueeze(-1))  # [P, K]
    m_t = one_minus * torch.where(t_in_s, s_val_for_t, s_resid.unsqueeze(-1)) + lam * t_lp  # [P, K]

    # Union top-K: matched t-side candidates duplicate an s-side candidate with an
    # identical score — mask them out, then top-k the rectangular [P, 2K] array.
    scores2 = torch.cat([m_s, m_t.masked_fill(t_in_s, float('-inf'))], dim=-1)  # [P, 2K]
    ids2 = torch.cat([s_ix, t_ix], dim=-1)  # [P, 2K]
    K_eff = min(K, 2 * K)
    q_raw, q_arg = torch.topk(scores2, K_eff, dim=-1)  # [P, K]
    q_ix = ids2.gather(-1, q_arg)  # [P, K]

    # Approximate log Z over the union support + uniform residual tail.
    #
    # Computed in log-space (logsumexp) rather than as `log(head + tail)` on raw masses:
    # the old `clamp(min=1e-30).log()` form silently produced log_z ≈ -69 whenever both the
    # union head and the tail under-flowed, and `q_lp = q_raw - log_z` then shifted q up by
    # ~69 nats — exp() of that overflows to inf and poisons every KL/entropy that reads q.
    head = m_s.exp().sum(-1) + (m_t.exp() * (~t_in_s).float()).sum(-1)  # union tokens counted once
    n_union = 2 * K - t_in_s.float().sum(-1)  # [P]
    r_mix = one_minus * s_resid + lam * t_resid  # [P]
    tail_count = (vocab_size - n_union).clamp(min=0.0)
    # log Z = log( head + tail_count * exp(r_mix) )
    #       = logsumexp( [log(head), log(tail_count) + r_mix] )
    nonempty_tail = tail_count > 0
    log_head = head.clamp(min=1e-30).log()
    log_tail = torch.where(nonempty_tail, tail_count.clamp(min=1e-30).log() + r_mix,
                           torch.full_like(r_mix, float('-inf')))
    log_z = torch.logaddexp(log_head, log_tail)  # [P]

    q_lp = q_raw - log_z.unsqueeze(-1)
    return q_lp, q_ix, t_lp, t_ix


def fuse_two_teacher_topk(
    parsed_m: Tuple,
    parsed_c: Tuple,
    mix_weight: float,
    K: int,
    vocab_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fuse math + code teacher top-K into the mixture teacher ``p_mix``'s top-K.

    Two-teacher (non-routed) monitor front-end: the e-geo target's *teacher endpoint* is the
    probability-space mixture ``log p_mix = logaddexp(log p_math + log(1−w), log p_code + log w)``
    (verl C-arm log-mix semantics). The mixture is formed on the union of the two teachers'
    top-K sets with uniform residual-mass fill (same construction as
    :func:`fuse_egeo_monitor_topk`), then re-truncated to the top-K highest-mixture tokens.
    The result can be fed to :func:`fuse_egeo_monitor_topk` as the ``parsed_t`` endpoint.

    Args:
        parsed_m / parsed_c: ``(lps, ixs)`` for ONE sequence (``parse_prompt_logprobs`` with
            ``topk=K``), covering the full server-side sequence (prompt + response).
        mix_weight: w ∈ (0, 1), the second (code) teacher's weight.
        K: top-K width.
        vocab_size: full vocabulary size V (residual-mass terms).

    Returns:
        ``(mix_lp [P, K], mix_ix [P, K])`` — the mixture's top-K (descending).
    """
    assert 0.0 < mix_weight < 1.0, f'mix_weight must be in (0, 1), got {mix_weight}'
    m_lp, m_ix = _parsed_to_tensors(*parsed_m, K)
    c_lp, c_ix = _parsed_to_tensors(*parsed_c, K)
    assert m_lp.shape[0] == c_lp.shape[0], \
        f'math/code teacher position count mismatch: {m_lp.shape[0]} vs {c_lp.shape[0]}'
    P = m_lp.shape[0]
    if P == 0:
        return m_lp, m_ix

    def _resid_log(x: torch.Tensor) -> torch.Tensor:
        mass = x.exp().sum(-1, dtype=torch.float32).clamp(min=1e-6, max=1.0 - 1e-6)
        return ((1.0 - mass) / (vocab_size - K)).log()

    m_resid = _resid_log(m_lp)
    c_resid = _resid_log(c_lp)

    # Cross matches: eq[p, i, j] = (math token i == code token j).
    eq = m_ix.unsqueeze(-1) == c_ix.unsqueeze(-2)  # [P, K, K]
    m_in_c = eq.any(-1)  # [P, K]
    c_in_m = eq.any(-2)  # [P, K]

    # Cross logps: code's value at math's tokens (matched c_lp else c_resid) and vice versa.
    j_star = eq.float().argmax(-1)  # [P, K_m]
    c_val_for_m = c_lp.gather(-1, j_star)  # [P, K_m]
    i_star = eq.transpose(1, 2).float().argmax(-1)  # [P, K_c]
    m_val_for_c = m_lp.gather(-1, i_star)  # [P, K_c]

    log_w = math.log(mix_weight)
    log_1mw = math.log1p(-mix_weight)

    # Mixture log-prob on each teacher's top-K tokens (union support; absent side = residual).
    mix_m = torch.logaddexp(m_lp + log_1mw, torch.where(m_in_c, c_val_for_m, c_resid.unsqueeze(-1)) + log_w)
    mix_c = torch.logaddexp(torch.where(c_in_m, m_val_for_c, m_resid.unsqueeze(-1)) + log_1mw, c_lp + log_w)

    # Union top-K: matched code-side candidates duplicate a math-side candidate with an
    # identical score — mask them out, then top-k the rectangular [P, 2K] array.
    scores2 = torch.cat([mix_m, mix_c.masked_fill(c_in_m, float('-inf'))], dim=-1)  # [P, 2K]
    ids2 = torch.cat([m_ix, c_ix], dim=-1)  # [P, 2K]
    K_eff = min(K, 2 * K)
    mix_raw, mix_arg = torch.topk(scores2, K_eff, dim=-1)  # [P, K]
    mix_ix = ids2.gather(-1, mix_arg)  # [P, K]
    return mix_raw, mix_ix


def fuse_logmix_two_teacher_topk(
    parsed_m: Tuple,
    parsed_c: Tuple,
    mix_weight: float,
    K: int,
    vocab_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Log-space average of math + code teacher top-K (no extrapolation, monitor front-end).

    Target distribution for the two-teacher **log-mix** mode (no init-student endpoint,
    no λ)::

        log q = (1−w)·log p_math + w·log p_code

    (with ``w=0.5``: the plain arithmetic mean of the two teachers' log-probs). Built on the
    union of the two teachers' top-K sets with uniform residual-mass fill (same construction
    as :func:`fuse_two_teacher_topk`, but the fusion is the plain weighted log-space SUM
    rather than ``logaddexp`` probability mixing).

    Args:
        parsed_m / parsed_c: ``(lps, ixs)`` for ONE sequence (``parse_prompt_logprobs`` with
            ``topk=K``), covering the full server-side sequence (prompt + response).
        mix_weight: w ∈ [0, 1], the second (code) teacher's log-space weight.
        K: top-K width.
        vocab_size: full vocabulary size V (residual-mass terms).

    Returns:
        ``(q_lp [P, K], q_ix [P, K])`` — the averaged log-mix target's top-K (descending).
    """
    m_lp, m_ix = _parsed_to_tensors(*parsed_m, K)
    c_lp, c_ix = _parsed_to_tensors(*parsed_c, K)
    assert m_lp.shape[0] == c_lp.shape[0], \
        f'math/code teacher position count mismatch: {m_lp.shape[0]} vs {c_lp.shape[0]}'
    P = m_lp.shape[0]
    if P == 0:
        return m_lp, m_ix

    def _resid_log(x: torch.Tensor) -> torch.Tensor:
        mass = x.exp().sum(-1, dtype=torch.float32).clamp(min=1e-6, max=1.0 - 1e-6)
        return ((1.0 - mass) / (vocab_size - K)).log()

    m_resid = _resid_log(m_lp)
    c_resid = _resid_log(c_lp)

    # Cross matches: eq[p, i, j] = (math token i == code token j).
    eq = m_ix.unsqueeze(-1) == c_ix.unsqueeze(-2)  # [P, K, K]
    m_in_c = eq.any(-1)  # [P, K]
    c_in_m = eq.any(-2)  # [P, K]

    # Cross logps: code's value at math's tokens (matched c_lp else c_resid) and vice versa.
    j_star = eq.float().argmax(-1)  # [P, K_m]
    c_val_for_m = c_lp.gather(-1, j_star)  # [P, K_m]
    i_star = eq.transpose(1, 2).float().argmax(-1)  # [P, K_c]
    m_val_for_c = m_lp.gather(-1, i_star)  # [P, K_c]

    # Weighted log-space SUM on each teacher's top-K tokens (union support; the absent
    # side contributes its uniform residual logp — same approximation class as
    # fuse_two_teacher_topk / fuse_egeo_monitor_topk).
    mix_m = (1.0 - mix_weight) * m_lp + mix_weight * torch.where(
        m_in_c, c_val_for_m, c_resid.unsqueeze(-1))
    mix_c = (1.0 - mix_weight) * torch.where(
        c_in_m, m_val_for_c, m_resid.unsqueeze(-1)) + mix_weight * c_lp

    # Union top-K: matched code-side candidates duplicate a math-side candidate with an
    # identical score — mask them out, then top-k the rectangular [P, 2K] array.
    scores2 = torch.cat([mix_m, mix_c.masked_fill(c_in_m, float('-inf'))], dim=-1)  # [P, 2K]
    ids2 = torch.cat([m_ix, c_ix], dim=-1)  # [P, 2K]
    K_eff = min(K, 2 * K)
    mix_raw, mix_arg = torch.topk(scores2, K_eff, dim=-1)  # [P, K]
    mix_ix = ids2.gather(-1, mix_arg)  # [P, K]
    return mix_raw, mix_ix


def compute_egeo_monitor_metrics(
    student_topk: torch.Tensor,
    student_topk_idx: torch.Tensor,
    q_topk: torch.Tensor,
    q_topk_idx: torch.Tensor,
    teacher_topk: torch.Tensor,
    teacher_topk_idx: torch.Tensor,
    completion_mask: torch.Tensor,
    vocab_size: int,
) -> dict:
    """Overlap / KL / entropy metrics between the live student p, the e-geo target q_λ
    and the pure teacher, over the staged (valid) positions.

    Args:
        student_topk / student_topk_idx: [B, T, K] live-student top-K (exact, descending).
        q_topk / q_topk_idx: [B, T, K] fused q_λ top-K (normalised, descending).
        teacher_topk / teacher_topk_idx: [B, T, K] teacher endpoint top-K (exact, descending).
        completion_mask: [B, T] bool; True only where BOTH sides are staged (see caller).
        vocab_size: full vocabulary size V (residual-mass terms).

    Returns:
        Dict of scalar tensors (means over the valid positions). ``n_positions`` carries
        the position count so the caller can form token-weighted DP-level means.
    """
    mask = completion_mask.to(student_topk.device).bool()
    if q_topk.shape != student_topk.shape or teacher_topk.shape != student_topk.shape:
        raise ValueError(f'top-K shape mismatch: student {student_topk.shape} vs q {q_topk.shape} '
                         f'vs teacher {teacher_topk.shape}')
    K = student_topk.shape[-1]

    pos = mask.nonzero(as_tuple=False)  # [N, 2]
    if pos.shape[0] == 0:
        return {}
    n_pos = pos.shape[0]

    s_lp = student_topk[pos[:, 0], pos[:, 1]]  # [N, K]
    s_ix = student_topk_idx[pos[:, 0], pos[:, 1]]
    q_lp = q_topk[pos[:, 0], pos[:, 1]]
    q_ix = q_topk_idx[pos[:, 0], pos[:, 1]]
    t_lp = teacher_topk[pos[:, 0], pos[:, 1]]
    t_ix = teacher_topk_idx[pos[:, 0], pos[:, 1]]

    metrics: dict = {}

    # A top-K row whose captured mass is ~0 carries no usable distribution: every entry is
    # padding (-inf / -1e10) or the row is degenerate. exp(-inf) * -inf is NaN, which would
    # poison the entropy / KL means for the whole DP group, so drop such positions up front.
    # (overlap@k only needs the token indices and stays valid, but we drop the row entirely
    # so that every reported metric covers the same position set.)
    def _usable(lp: torch.Tensor) -> torch.Tensor:
        # Also require the *mass* to be finite: a logp > +88 is finite but exp() overflows
        # to inf, mass=inf passes the `> 0` test, and inf * 0 (e.g. an identical-token
        # difference in the KL terms) then poisons the row with NaN.
        mass = lp.exp().sum(-1)
        return torch.isfinite(lp).all(-1) & torch.isfinite(mass) & (mass > 0)

    keep = _usable(s_lp) & _usable(q_lp) & _usable(t_lp)
    if not bool(keep.any()):
        return {}
    # One-shot diagnostic: if KL/H still come out non-finite we want the actual tensor
    # statistics in the log rather than another round of guessing.
    if not getattr(compute_egeo_monitor_metrics, '_diag_done', False):
        compute_egeo_monitor_metrics._diag_done = True
        _d = []
        for _nm, _t in (('s', s_lp), ('q', q_lp), ('t', t_lp)):
            _f = torch.isfinite(_t)
            _mass = _t.exp().sum(-1)
            _d.append(
                f'{_nm}: nan={int(torch.isnan(_t).sum())} -inf={int(torch.isinf(_t).sum())} '
                f'min={float(_t[_f].min()) if _f.any() else "n/a"} '
                f'max={float(_t[_f].max()) if _f.any() else "n/a"} '
                f'mass[min={float(_mass.min()):.4g},max={float(_mass.max()):.4g}]')
        _d.append(f'pos={n_pos} dropped={int((~keep).sum())}')
        print('[egeo-diag] ' + ' | '.join(_d), flush=True)
    s_lp, s_ix = s_lp[keep], s_ix[keep]
    q_lp, q_ix = q_lp[keep], q_ix[keep]
    t_lp, t_ix = t_lp[keep], t_ix[keep]
    n_pos = s_lp.shape[0]

    # ---- overlap@k: |top-k(p) ∩ top-k(q)| / k, plus the pure-teacher variant ----
    def _overlap(a_ix: torch.Tensor, b_ix: torch.Tensor, k: int) -> torch.Tensor:
        a, b = a_ix[:, :k], b_ix[:, :k]  # [N, k]
        inter = (a.unsqueeze(-1) == b.unsqueeze(-2)).any(-1).float().sum(-1)  # [N]
        return (inter / k).mean()

    for k in OVERLAP_KS:
        if k > K:
            continue
        metrics[f'overlap_k{k}'] = _overlap(s_ix, q_ix, k)  # student vs e-geo target
        metrics[f'teacher_overlap_k{k}'] = _overlap(s_ix, t_ix, k)  # student vs pure teacher

    # ---- residual masses (uniform over the V−K absent tokens) ----
    # The top-K captured mass can exceed 1 by a hair through fp accumulation, and the
    # reject/padding rows (-inf or -1e10 logps) can make it ~0. Both extremes blow up the
    # residual tail: a negative (1 − mass) gives log(neg) = NaN, and a mass pinned at the
    # 1 − 1e-7 clamp multiplies a ~-21 log-residual by up to V, drowning the real terms.
    # Clamp the mass into a numerically sane band; K=64 out of V≈152k means the true tail
    # mass is always far from both bounds in practice.
    def _resid_log(topk_lp: torch.Tensor) -> torch.Tensor:
        # fp32 for the mass: topk_lp can be bf16 (live student forward), and in bf16 the
        # clamp bound 1.0-1e-6 rounds to exactly 1.0 (eps(bf16)≈0.0078) — the clamp then
        # never fires, a mass of exactly 1.0 survives, 1-mass = +0.0 and log(+0) = -inf.
        # That -inf then poisons everything downstream: exp(-inf)*(-inf-q_resid) = 0*(-inf)
        # = NaN in KL_p_q / H_p, and (q_resid - (-inf)) = +inf in KL_q_p. In fp32 the bound
        # is representable and 1-mass >= 9.5e-7, so the log stays finite.
        mass = topk_lp.exp().sum(-1, dtype=torch.float32)  # [N]
        # keep at least 1e-6 of the mass in the tail, and never let it exceed 1.
        mass = mass.clamp(min=1e-6, max=1.0 - 1e-6)
        return ((1.0 - mass) / (vocab_size - K)).log()

    s_resid = _resid_log(s_lp)
    q_resid = _resid_log(q_lp)

    # ---- cross lookup: one distribution's logp at the other's tokens ----
    def _lookup(src_lp, src_ix, dst_ix, dst_resid):
        # value of src at dst's tokens: matched src_lp, else src's residual.
        eq = (dst_ix.unsqueeze(-1) == src_ix.unsqueeze(-2))  # [N, K_dst, K_src]
        match = eq.any(-1)  # [N, K_dst]
        idx = eq.float().argmax(-1)  # [N, K_dst]
        gathered = src_lp.gather(-1, idx)
        return torch.where(match, gathered, dst_resid.unsqueeze(-1).expand_as(dst_ix)), match

    q_lp_under_p, q_in_s = _lookup(s_lp, s_ix, q_ix, s_resid)
    s_lp_under_q, s_in_q = _lookup(q_lp, q_ix, s_ix, q_resid)

    # ---- KL(p‖q) over the union support (topK(p) ∪ topK(q) ∪ doubly-absent tail) ----
    # Σ_v p(v)·(lp(v) − lq(v)):
    #   p's top-K:               p = exp(s_lp), lp = s_lp, lq = s_lp_under_q
    #   q's top-K not in p's:    p = exp(s_resid) each, lp = s_resid, lq = q_lp
    #   doubly-absent (V−|union|): p = exp(s_resid) each, lp = s_resid, lq = q_resid
    kl_pq = (s_lp.exp() * (s_lp - s_lp_under_q)).sum(-1)
    q_only = (~q_in_s).float()  # [N, K]
    kl_pq = kl_pq + (q_only * s_resid.unsqueeze(-1).exp() * (s_resid.unsqueeze(-1) - q_lp)).sum(-1)
    n_doubly = (vocab_size - 2 * K + q_in_s.float().sum(-1)).clamp(min=0.0)  # V − |union|
    kl_pq = kl_pq + n_doubly * s_resid.exp() * (s_resid - q_resid)
    metrics['KL_p_q'] = kl_pq.mean()

    # Result-side diagnostics: the input-side one-shot diag above only sees rank0's first
    # micro-batch; a NaN that appears on later micro-batches / other ranks was invisible.
    # Fire this whenever THIS micro-batch's outputs are non-finite (throttled to 3 prints).
    def _nonfinite_report(name, *tensors):
        if getattr(compute_egeo_monitor_metrics, '_result_diag_n', 0) >= 3:
            return
        if not any(not bool(torch.isfinite(t).all()) for t in tensors):
            return
        bad = [(f't{i}', t) for i, t in enumerate(tensors) if not bool(torch.isfinite(t).all())]
        if not bad:
            return
        compute_egeo_monitor_metrics._result_diag_n = getattr(compute_egeo_monitor_metrics, '_result_diag_n', 0) + 1
        parts = [f'{tn}: nonfinite={int((~torch.isfinite(t)).sum())}/{t.numel()} '
                 f'min={float(t[torch.isfinite(t)].min()) if bool(torch.isfinite(t).any()) else "n/a"} '
                 f'max={float(t[torch.isfinite(t)].max()) if bool(torch.isfinite(t).any()) else "n/a"}'
                 for tn, t in bad]
        parts.append(f's: nan={int(torch.isnan(s_lp).sum())} -1e10-ish={int((s_lp < -1e9).sum())} '
                     f'mass[{float(s_lp.exp().sum(-1).min()):.4g},{float(s_lp.exp().sum(-1).max()):.4g}]')
        parts.append(f'q: nan={int(torch.isnan(q_lp).sum())} -inf={int(torch.isinf(q_lp).sum())} '
                     f'mass[{float(q_lp.exp().sum(-1).min()):.4g},{float(q_lp.exp().sum(-1).max()):.4g}]')
        parts.append(f's_resid[{float(s_resid.min()):.3g},{float(s_resid.max()):.3g}] '
                     f'q_resid[{float(q_resid.min()):.3g},{float(q_resid.max()):.3g}]')
        print(f'[egeo-bad/{name}] ' + ' | '.join(parts), flush=True)

    _nonfinite_report('kl_pq', kl_pq)

    # ---- KL(q‖p): symmetric swap ----
    kl_qp = (q_lp.exp() * (q_lp - q_lp_under_p)).sum(-1)
    s_only = (~s_in_q).float()
    kl_qp = kl_qp + (s_only * q_resid.unsqueeze(-1).exp() * (q_resid.unsqueeze(-1) - s_lp)).sum(-1)
    n_doubly_q = (vocab_size - 2 * K + s_in_q.float().sum(-1)).clamp(min=0.0)
    kl_qp = kl_qp + n_doubly_q * q_resid.exp() * (q_resid - s_resid)
    metrics['KL_q_p'] = kl_qp.mean()

    # ---- entropies: captured top-K + uniform residual tail ----
    h_p = -(s_lp.exp() * s_lp).sum(-1) - (vocab_size - K) * s_resid.exp() * s_resid
    h_q = -(q_lp.exp() * q_lp).sum(-1) - (vocab_size - K) * q_resid.exp() * q_resid
    metrics['H_p'] = h_p.mean()
    metrics['H_q'] = h_q.mean()
    metrics['dH_abs'] = (h_p - h_q).abs().mean()
    _nonfinite_report('h_p_h_q', h_p, h_q)
    _nonfinite_report('kl_pq_all', kl_pq)
    _nonfinite_report('kl_qp', kl_qp)

    # ---- p's mass on q's top-16 (paper's overlap companion: how much of p
    #      concentrates where q does) ----
    if K >= 16:
        top16_under_p, _ = _lookup(s_lp, s_ix, q_ix[:, :16], s_resid)
        metrics['p_mass_in_q_top16'] = top16_under_p.exp().sum(-1).mean()

    metrics['n_positions'] = torch.tensor(float(n_pos), device=student_topk.device)
    return metrics
