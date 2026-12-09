# Copyright (c) ModelScope Contributors. All rights reserved.
"""Backend-agnostic GKD teacher / encoding helpers.

These functions are stateless: they operate on ``GKDSample`` objects and a
``Template`` and return encoded dicts / teacher requests / assembled teacher
outputs.  Shared by the HF and Megatron GKD trainers.
"""
import math
import torch
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from swift.rl_core.data import GKDSample, OnPolicySample
from swift.template.base import Template
from swift.utils import get_cu_seqlens_from_position_ids, get_logger, json_parse_to_dict
from .gkd_loss import TeacherOutput
from .utils import (assemble_teacher_topk_logprobs, encode_sample, get_response_prefix_ids,
                    replace_assistant_response_with_ids)

logger = get_logger()


def encode_teacher_view(
    sample: OnPolicySample,
    template: Template,
) -> Dict[str, Any]:
    """Encode the OPSD teacher view (teacher_prompt + the shared on-policy response).

    Does NOT mutate ``sample.teacher_messages`` — works on copied message dicts
    so the sample's teacher view can be re-encoded across steps_per_generation.
    Caller must have invoked ``sample.build_teacher_view()`` first.
    """
    teacher_row = sample.to_teacher_template_dict()
    msgs = teacher_row.get('messages')
    if msgs is not None:
        teacher_row['messages'] = [m.copy() for m in msgs]
    if teacher_row.get('response_token_ids'):
        loss_mask = teacher_row.get('response_loss_mask') or None
        ctk = sample.extra.get('chat_template_kwargs') or {}
        sample_et = ctk.get('enable_thinking')
        prefix_ids = get_response_prefix_ids(template, sample_enable_thinking=sample_et)
        teacher_row['messages'] = replace_assistant_response_with_ids(
            teacher_row['messages'],
            teacher_row['response_token_ids'],
            loss_mask=loss_mask,
            non_thinking_prefix_ids=prefix_ids)
    teacher_encoded = template.encode(teacher_row, return_length=True)
    teacher_encoded.pop('_extra_kwargs', None)
    return teacher_encoded


def encode_gkd_samples(
    samples: List[GKDSample],
    template: Template,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], bool]:
    """Encode student and (OPSD) teacher views for a list of GKDSample objects.

    Returns ``(student_encoded_list, teacher_encoded_list, has_opsd)``.
    Trainers are responsible for collation and device placement.
    """
    student_encoded_list: List[Dict[str, Any]] = []
    teacher_encoded_list: List[Dict[str, Any]] = []
    # Cannot use any() here because it short-circuits: build_teacher_view()
    # must be called for ALL samples to populate teacher_messages on each.
    has_opsd = False
    for s in samples:
        if s.build_teacher_view():
            has_opsd = True

    for s in samples:
        encoded = encode_sample(s, template)
        encoded.pop('_extra_kwargs', None)
        student_encoded_list.append(encoded)

        if has_opsd:
            teacher_encoded = encode_teacher_view(s, template)
            teacher_encoded_list.append(teacher_encoded)
        else:
            teacher_encoded_list.append(encoded.copy())

    return student_encoded_list, teacher_encoded_list, has_opsd


def build_teacher_requests(samples: List[OnPolicySample], template: Optional[Template] = None) -> List[Any]:
    """Build teacher API requests from samples (GKD or GRPO/OPD-RL).

    For GKD OPSD samples, ``teacher_messages`` replaces the request messages;
    GRPO samples have no OPSD view, so the on-policy request is used as-is.

    When ``template`` is given and the sample carries ``response_token_ids``, the assistant
    response is sent as raw token ids (mirroring :func:`encode_sample`) so the teacher server
    forwards the *same* tokens the student sampled instead of re-tokenizing the decoded text.
    Re-tokenization can split the response into a different number of tokens, breaking the
    token-in-token-out alignment the teacher KL relies on. Teacher and student must share the
    tokenizer/vocabulary (a prerequisite of distillation) for the ids to be meaningful.
    """
    requests = []
    for s in samples:
        req = s.to_infer_request()
        # OPSD: score the teacher on its privileged prompt instead of the student prompt.
        teacher_messages = getattr(s, 'teacher_messages', None)
        messages = teacher_messages if teacher_messages else req.messages
        if template is not None and s.response_token_ids:
            # Send the sampled response as raw token ids (token-in-token-out) so the teacher server
            # forwards the *same* tokens the student sampled instead of re-tokenizing the decoded text.
            # Re-tokenization can split the response into a different number of tokens, breaking the
            # alignment the teacher KL relies on. Applies to both the on-policy prompt (GRPO/OPD-RL)
            # and the OPSD teacher prompt (which shares the same response tokens).
            loss_mask = s.response_loss_mask or None
            ctk = s.extra.get('chat_template_kwargs') or {}
            prefix_ids = get_response_prefix_ids(template, sample_enable_thinking=ctk.get('enable_thinking'))
            messages = replace_assistant_response_with_ids([m.copy() for m in messages],
                                                           s.response_token_ids,
                                                           loss_mask,
                                                           non_thinking_prefix_ids=prefix_ids)
        req.messages = messages
        requests.append(req)
    return requests


def assemble_teacher_output(
    parsed: List[Tuple],
    teacher_model_inputs: Dict[str, torch.Tensor],
    topk: Optional[int],
    template_padding_free: bool,
    device: torch.device,
) -> TeacherOutput:
    """Build a full-sequence ``TeacherOutput`` (GKD) from parsed teacher prompt logprobs.

    Produces a ``[B, S, K]`` top-k frame aligned to the teacher's full input sequence,
    masked later by ``labels`` in :func:`gkd_loss`. Handles both packed (padding_free)
    and non-packed layouts, including mrope / position-id based cu_seqlens detection.
    GRPO/OPD-RL uses :func:`assemble_teacher_completion_logprobs` instead (completion frame).
    """
    K = topk or 1
    input_ids = teacher_model_inputs['input_ids']
    batch_size, seq_len = input_ids.shape

    cu_seqlens = None
    offsets = None
    if template_padding_free:
        cu_seqlens = [0]
        for lps, ixs in parsed:
            cu_seqlens.append(cu_seqlens[-1] + len(lps) + 1)
        trainer_seq_lens = teacher_model_inputs.get('cu_seq_lens_q')
        if trainer_seq_lens is None:
            position_ids = teacher_model_inputs.get('text_position_ids')
            if position_ids is None:
                position_ids = teacher_model_inputs.get('position_ids')
            if position_ids is not None:
                trainer_seq_lens = get_cu_seqlens_from_position_ids(position_ids)
        if trainer_seq_lens is not None and cu_seqlens[-1] != int(trainer_seq_lens[-1]):
            logger.warning('The number of tokens returned by the teacher server differs from that of the trainer. '
                           'This may be caused by non-aligned processing.')
    else:
        attention_mask = teacher_model_inputs.get('attention_mask')
        if attention_mask is not None:
            offsets = []
            for i in range(attention_mask.shape[0]):
                nz = attention_mask[i].nonzero().flatten()
                offsets.append(int(nz[0]) if nz.numel() else 0)
        else:
            offsets = None

    topk_logprobs, topk_indices = assemble_teacher_topk_logprobs(
        parsed,
        batch_size=batch_size,
        seq_len=seq_len,
        cu_seqlens=cu_seqlens,
        topk=K,
        device=device,
        offsets=offsets,
    )

    teacher_out = TeacherOutput(topk_logprobs=topk_logprobs, topk_indices=topk_indices)
    if 'labels' in teacher_model_inputs:
        teacher_out.labels = teacher_model_inputs['labels']
    return teacher_out


def assemble_teacher_completion_logprobs(
    parsed: List[Tuple],
    completion_mask: torch.Tensor,
    device: torch.device,
    response_token_ids: Optional[List[List[int]]] = None,
    starts_out: Optional[List[Optional[int]]] = None,
) -> TeacherOutput:
    """Align parsed teacher *sampled-token* prompt logprobs to a ``[B, T, 1]`` completion frame (GRPO/OPD-RL).

    ``parsed[i] = (lps, ixs)`` come from :func:`parse_prompt_logprobs` with ``topk=0``,
    i.e. the sampled token's logp/id at each position. They are placed on
    ``completion_mask``'s response region.

    When the teacher API returns logprobs for the **full sequence** (prompt + response
    + end tokens), ``response_token_ids`` is used to locate the response portion by
    matching token IDs from the end of the sequence (the response is the last
    ``count`` tokens before the end tokens).

    ``starts_out`` (optional, length == len(parsed)) receives the resolved response
    start index per sequence in the *parsed* frame (``lps[start:start+count]``), or
    ``None`` when the sequence has no completion positions. Used by the e-geo
    top-K monitor to reuse this exact alignment for its ``topk=K`` fetch of the
    same requests.
    """
    batch_size, seq_len = completion_mask.shape
    out_lp = torch.zeros(batch_size, seq_len, 1, dtype=torch.float32, device=device)
    out_ix = torch.zeros(batch_size, seq_len, 1, dtype=torch.long, device=device)
    for i, (lps, ixs) in enumerate(parsed):
        completion_indices = completion_mask[i].nonzero(as_tuple=True)[0]
        count = completion_indices.numel()
        if count == 0:
            if starts_out is not None:
                starts_out.append(None)
            continue
        if len(lps) == count + 1:
            lps, ixs = lps[:count], ixs[:count]
            start = 0
        elif len(lps) > count + 1 and response_token_ids is not None:
            # Teacher returned logprobs for the full sequence (prompt + response + end tokens).
            # Locate the response portion by matching token IDs from the end.
            rti = response_token_ids[i]
            if isinstance(rti[0], list):
                rti = rti[0]  # flatten [[1,2,3]] -> [1,2,3]
            flat_ixs = [ix[0] for ix in ixs]  # each ix is a single-element list [token_id]
            # Search from the end: find the starting index where the last `count` tokens
            # match the response token IDs (allowing 0-2 end tokens after the response).
            start = None
            for offset in range(min(3, len(lps) - count + 1)):  # try 0, 1, 2 end tokens
                candidate_start = len(flat_ixs) - count - offset
                if candidate_start < 0:
                    continue
                if flat_ixs[candidate_start:candidate_start + count] == rti[:count]:
                    start = candidate_start
                    break
            if start is None:
                # The response token ids did not align anywhere in the returned sequence: the teacher
                # tokenized differently than the student, so any slice would yield a meaningless
                # per-token KL. Fail loudly rather than silently mis-aligning.
                raise ValueError(
                    f'Teacher returned {len(lps)} logprobs but could not locate the {count} sampled response '
                    'tokens by id. The teacher server must use the same tokenizer as the student '
                    '(token-in-token-out).')
            lps = lps[start:start + count]
            ixs = ixs[start:start + count]
        else:
            start = 0
        if starts_out is not None:
            starts_out.append(start)
        assert len(lps) == count, (f'Teacher logp count {len(lps)} != sampled tokens {count}. The teacher server '
                                   'must use the same tokenizer as the student (token-in-token-out).')
        # lps/ixs are per-position single-element lists ([[lp], ...]) -> [count, 1].
        out_lp[i, completion_indices] = torch.tensor(lps, dtype=torch.float32, device=device)
        out_ix[i, completion_indices] = torch.tensor(ixs, dtype=torch.long, device=device)
    return TeacherOutput(topk_logprobs=out_lp, topk_indices=out_ix)


@dataclass
class TeacherServerConfig:
    """Configuration for a single teacher model server.

    Args:
        url: Teacher server URL (e.g., 'http://localhost:8000').
        tags: Tags this teacher handles. With multiple teachers each sample is routed to
            exactly one teacher by tag. Empty only for the single-teacher case (one teacher
            handles all samples). All teachers share the global ``--teacher_kl_coef``.
    """
    url: str
    tags: List[str] = field(default_factory=list)


def parse_teacher_model_server(val: Optional[str]) -> Optional[List[TeacherServerConfig]]:
    """Parse ``teacher_model_server``: single URL string or JSON multi-teacher config.

    Accepts two formats:
    - Single URL (backward compatible): ``'http://localhost:8000'`` -> one teacher, no tags,
      handles all samples.
    - Multi-teacher JSON: ``'[{"url":"http://localhost:8000","tags":["math"]}, ...]'``.
      With multiple teachers each entry MUST have non-empty ``tags`` and tags MUST NOT overlap
      across teachers (each sample routes to exactly one teacher).

    Returns ``None`` when *val* is ``None``. Otherwise returns a list of
    :class:`TeacherServerConfig` (always a list, even for single teacher).
    """
    if val is None:
        return None
    val = val.strip()
    if not val.startswith('['):
        return [TeacherServerConfig(url=val, tags=[])]

    # JSON list of teachers: reuse swift's shared JSON parser (repairs malformed JSON), matching
    # how other JSON-valued args (e.g. model_kwargs) are parsed rather than a bespoke json.loads.
    configs_raw = json_parse_to_dict(val)
    if not isinstance(configs_raw, list):
        raise ValueError(f'teacher_model_server must be a JSON list of {{url, tags}}, got {type(configs_raw)}.')
    if not configs_raw:
        raise ValueError('teacher_model_server JSON list is empty.')
    configs = []
    for i, c in enumerate(configs_raw):
        if not isinstance(c, dict):
            raise ValueError(f'teacher_model_server[{i}] must be a dict, got {type(c)}.')
        url = c.get('url')
        if not url:
            raise ValueError(f'teacher_model_server[{i}]: "url" is required.')
        tags = c.get('tags', [])
        if not isinstance(tags, list):
            raise ValueError(f'teacher_model_server[{i}]: "tags" must be a list, got {type(tags)}.')
        # get_tag returns str, so normalize tags to str for consistent matching (a numeric dataset
        # name would otherwise never match the routing tag).
        tags = [str(t) for t in tags]
        configs.append(TeacherServerConfig(url=url, tags=tags))

    if len(configs) > 1:
        seen = {}
        for i, cfg in enumerate(configs):
            if not cfg.tags:
                raise ValueError(f'teacher_model_server[{i}]: "tags" must be non-empty with multiple teachers '
                                 '(each sample routes to exactly one teacher).')
            for tag in cfg.tags:
                if tag in seen:
                    raise ValueError(f'teacher_model_server: tag "{tag}" appears in both teacher[{seen[tag]}] '
                                     f'and teacher[{i}]; tags must not overlap.')
                seen[tag] = i
    return configs


def route_samples_to_teachers(
    samples: List[OnPolicySample],
    teacher_configs: List[TeacherServerConfig],
    tag_key: str = 'dataset',
) -> Dict[int, List[int]]:
    """Route each sample to exactly one teacher, returning ``{teacher_index: [sample_indices]}``.

    Single teacher: all samples route to it (tags ignored). Multiple teachers: route by tag;
    ``parse_teacher_model_server`` guarantees tags are non-empty and non-overlapping, so a tag
    maps to at most one teacher. Fails fast when a sample's tag matches no teacher.
    """
    routing: Dict[int, List[int]] = {i: [] for i in range(len(teacher_configs))}
    if len(teacher_configs) == 1:
        routing[0] = list(range(len(samples)))
        return routing

    tag_to_teacher = {tag: t_idx for t_idx, cfg in enumerate(teacher_configs) for tag in cfg.tags}
    for s_idx, sample in enumerate(samples):
        tag = sample.get_tag(tag_key)
        t_idx = tag_to_teacher.get(tag)
        if t_idx is None:
            raise ValueError(f'sample[{s_idx}] tag {tag!r} (from "{tag_key}") matches no teacher; '
                             f'available tags: {sorted(tag_to_teacher)}')
        routing[t_idx].append(s_idx)
    return routing


def fetch_teacher_parsed_by_routing(
    samples: List[OnPolicySample],
    requests: List[Any],
    teacher_configs: List[TeacherServerConfig],
    teacher_clients: List[Any],
    fetch_fn=None,
    tag_key: str = 'dataset',
    *,
    gather_fn=None,
    infer_fn=None,
    scatter_fn=None,
    is_main_process: bool = False,
) -> List[Any]:
    routing = route_samples_to_teachers(samples, teacher_configs, tag_key=tag_key)
    num_teachers = len(teacher_configs)

    def subset_requests(t_idx):
        return [requests[i] for i in routing[t_idx]]

    def client_for(t_idx):
        # teacher_clients is empty on non-main ranks (client is only used during infer on the main
        # process); pass None there and let the fetcher resolve its default.
        return teacher_clients[t_idx] if t_idx < len(teacher_clients) else None

    parsed: List[Any] = [None] * len(requests)

    def scatter_back(t_idx, subset):
        for local_i, s_idx in enumerate(routing[t_idx]):
            parsed[s_idx] = subset[local_i]

    if gather_fn is not None:
        # Phase A: gather every teacher's requests (serial collectives, same order on all ranks).
        handles = [gather_fn(subset_requests(t_idx)) for t_idx in range(num_teachers)]
        # Phase B: infer concurrently on the main process (HTTP to distinct teacher servers).
        parsed_globals: List[Any] = [None] * num_teachers
        if is_main_process:

            def _handle_requests(handle):
                if isinstance(handle, dict):
                    return handle.get('all_requests', handle)
                return handle

            def _infer_or_empty(t_idx):
                handle = handles[t_idx]
                if not _handle_requests(handle):
                    return []
                return infer_fn(handle, client_for(t_idx))

            if num_teachers == 1:
                parsed_globals[0] = _infer_or_empty(0)
            else:
                from concurrent.futures import ThreadPoolExecutor
                with ThreadPoolExecutor(max_workers=num_teachers) as pool:
                    futures = {
                        pool.submit(_infer_or_empty, t): t
                        for t in range(num_teachers) if _handle_requests(handles[t])
                    }
                    for t in range(num_teachers):
                        if not _handle_requests(handles[t]):
                            parsed_globals[t] = []
                    for fut in futures:
                        parsed_globals[futures[fut]] = fut.result()
        # Phase C: broadcast + slice each teacher's result back (serial collectives, rank-ordered).
        for t_idx in range(num_teachers):
            scatter_back(t_idx, scatter_fn(handles[t_idx], parsed_globals[t_idx]))
        return parsed

    for t_idx in range(num_teachers):
        scatter_back(t_idx, fetch_fn(subset_requests(t_idx), client_for(t_idx)))
    return parsed


def fetch_routed_teacher_and_init_parsed_sampled(
    samples: List[OnPolicySample],
    requests: List[Any],
    teacher_configs: List[TeacherServerConfig],
    teacher_clients: List[Any],
    init_client: Any,
    tag_key: str = 'dataset',
    *,
    include_init: bool = False,
    gather_fn=None,
    infer_fn=None,
    scatter_fn=None,
    is_main_process: bool = False,
) -> Tuple[List[Any], List[Any]]:
    """Routed e-geo (ExOPD) fetch: per-sample routed teacher **and** global init-student.

    The ExOPD B-arm needs two different endpoint views over the SAME batch:

    - the **teacher** endpoint is *routed* — each sample is scored by the one teacher its
      ``opd_teacher`` tag selects (multi-teacher JSON config; the A-arm routing machinery);
    - the **init-student** endpoint is *global* — every sample is scored by the single frozen
      init-student server (the e-geo λ mixture's other endpoint).

    Because every endpoint serves the same ``requests``, the DP gather runs once per endpoint
    group (one handle for the routed teacher subsets + one for the init-student full set, all
    gathered up front), the HTTP infer calls fire concurrently on the main process (one per
    routed teacher + one init-student), and the scatter collectives run back-to-back in the
    same order on every rank. ``init_client`` may be ``None`` on non-main ranks (the client is
    only used during infer).

    **Collective-order invariant**: the init-student gather/scatter are collective operations —
    they run on every rank iff ``include_init`` is true, which must be rank-independent (pass
    ``include_init=init_client is not None`` from a call site where that expression is the same
    on all ranks, e.g. keyed off ``args.init_student_model_server``). Gating on ``init_client``
    itself deadlocks: the client exists only on the last rank, so ranks would disagree on
    whether the init gather/scatter run.

    Returns ``(parsed_teacher, parsed_init)`` — both aligned 1:1 with ``requests``;
    ``parsed_teacher[i]`` is the routed teacher's sampled-token parse for sample ``i``.
    When ``include_init`` is false, ``parsed_init`` is ``[None] * len(requests)``.
    """
    routing = route_samples_to_teachers(samples, teacher_configs, tag_key=tag_key)
    num_teachers = len(teacher_configs)
    if is_main_process:
        sizes = {t: len(routing[t]) for t in range(num_teachers)}
        urls = [cfg.url for cfg in teacher_configs]
        print(f'[routed-fetch] batch={len(requests)} routing sizes={sizes} '
              f'include_init={include_init} teacher_urls={urls}', flush=True)

    def subset_requests(t_idx):
        return [requests[i] for i in routing[t_idx]]

    def client_for(t_idx):
        return teacher_clients[t_idx] if t_idx < len(teacher_clients) else None

    # Phase A: gathers — every routed teacher subset + (collective, ALL ranks) the full
    # init-student set when include_init. Serial collectives, identical order on all ranks.
    teacher_handles = [gather_fn(subset_requests(t_idx)) for t_idx in range(num_teachers)]
    init_handle = gather_fn(requests) if include_init else None
    if is_main_process:
        handle_sizes = [
            len(h.get('flat_global', h)) if isinstance(h, dict) else len(h) for h in teacher_handles
        ]
        print(f'[routed-fetch] gathered handle sizes={handle_sizes} '
              f'init={len(init_handle.get("flat_global", init_handle)) if include_init else 0}',
              flush=True)

    # Phase B: concurrent HTTP infer on the main process (topk=0 -> sampled token).
    parsed_teacher_globals: List[Any] = [None] * num_teachers
    parsed_init_global = None
    if is_main_process:

        def _handle_requests(handle):
            if isinstance(handle, dict):
                return handle.get('all_requests', handle)
            return handle

        def _infer_or_empty(handle, client):
            if not _handle_requests(handle):
                return []
            return infer_fn(handle, client)

        from concurrent.futures import ThreadPoolExecutor
        n_workers = num_teachers + (1 if include_init else 0)
        with ThreadPoolExecutor(max_workers=max(n_workers, 1)) as pool:
            futures = {}
            for t in range(num_teachers):
                if _handle_requests(teacher_handles[t]):
                    futures[pool.submit(_infer_or_empty, teacher_handles[t], client_for(t))] = ('t', t)
            if include_init:
                futures[pool.submit(_infer_or_empty, init_handle, init_client)] = ('i', None)
            # Empty subsets need an explicit [] so Phase C can scatter (collective) for them.
            for t in range(num_teachers):
                if not _handle_requests(teacher_handles[t]):
                    parsed_teacher_globals[t] = []
            if include_init and init_handle is not None and not _handle_requests(init_handle):
                parsed_init_global = []
            for fut, (kind, t) in futures.items():
                if kind == 't':
                    parsed_teacher_globals[t] = fut.result()
                else:
                    parsed_init_global = fut.result()

    # Phase C: scatters, same order on all ranks (serial collectives).
    parsed_teacher: List[Any] = [None] * len(requests)

    def scatter_back(t_idx, subset):
        for local_i, s_idx in enumerate(routing[t_idx]):
            parsed_teacher[s_idx] = subset[local_i]

    for t_idx in range(num_teachers):
        scatter_back(t_idx, scatter_fn(teacher_handles[t_idx], parsed_teacher_globals[t_idx]))
    parsed_init = scatter_fn(init_handle, parsed_init_global) if include_init else [None] * len(requests)
    return parsed_teacher, parsed_init


def fuse_geodesic_parsed(
    parsed_s: List[Tuple],
    parsed_t: List[Tuple],
    mgeo_lambda: float,
    topk: int,
    floor_eps: float = 1e-13,
) -> List[Tuple]:
    """Fuse init-student + teacher per-position top-k into an m-geodesic mixture.

    The m-geodesic mixture is ``m_λ = (1−λ)·p_s + λ·p_t`` (probability-space
    linear mixture). Given each endpoint's top-k logprobs, the mixture over the
    *union* of the two top-k token-id sets is::

        log m_λ(id) = logaddexp(log p_s(id) + log(1−λ), log p_t(id) + log(λ))

    A token absent from one endpoint's top-k contributes 0 from that endpoint
    (``exp(-inf) = 0``), so the union is a principled approximation: the mixture
    mass on union tokens is exact; mass on doubly-absent tokens is 0 and dropped.
    The result is re-truncated to ``topk`` highest-mixture-prob tokens per position
    so it drops into the standard ``assemble_teacher_topk_logprobs`` path.

    This implements the *static* geodesic probe endpoints: ``parsed_s`` comes from
    the frozen init-student server and ``parsed_t`` from the frozen teacher server,
    neither of which drifts during training — unlike the previous in-loss approach
    that mixed the *live* student logits.

    ``parsed_s``/``parsed_t`` follow :func:`parse_prompt_logprobs` structure:
    ``parsed[i] = (lps, ixs)`` for sequence ``i``, where ``lps[pos]`` is a list
    of ``topk`` logprobs and ``ixs[pos]`` the matching token ids.

    Args:
        parsed_s: init-student parsed logprobs (one entry per sequence).
        parsed_t: teacher parsed logprobs (one entry per sequence).
        mgeo_lambda: mixture ratio λ in (0, 2]; 0 → pure init-student, 1 → pure teacher.
            λ > 1 enables probability-space extrapolation (1−λ)·p_s + λ·p_t where (1−λ) < 0,
            computed directly in probability space with clamping (individual tokens whose
            mixture value is ≤ 0 get clamped via ``floor_eps``).
        topk: top-k width (each position's endpoints have this many entries).
        floor_eps: probability floor ε for the extrapolation branch. When λ > 1 and the
            mixture value ``val ≤ 0`` (i.e. ``p_teacher < (λ−1)/λ · p_init``), the fused
            logp is set to ``log(ε)`` instead of a hard ``−30``. A larger ε (e.g. 1e-3)
            yields a softer floor: the per-token advantage ``mixed_logp − student_logp``
            stays moderate (≈ ``log(ε) − student_logp``) and shrinks as the student lowers
            the token probability, giving a convergent negative feedback. The legacy hard
            floor corresponds to ``floor_eps=1e-13`` (``log(1e-13)≈−30``).

    Returns:
        Fused parsed logprobs in the same ``[(lps, ixs), ...]`` structure, with
        each position holding the ``topk`` highest-mixture tokens.
    """
    assert len(parsed_s) == len(parsed_t), \
        f'init-student/teacher sequence count mismatch: {len(parsed_s)} vs {len(parsed_t)}'
    log_lam = math.log(mgeo_lambda)
    # λ > 1: probability-space extrapolation (1−λ)·p_s + λ·p_t where (1−λ) < 0.
    #   log(1−λ) is undefined, so switch to direct probability-space computation.
    #   Individual tokens whose mixture value ≤ 0 are clamped to a very small
    #   finite logprob (−30 ≈ 1e-13 probability) rather than −inf, because the
    #   fused logp flows into the advantage as (mixed_logp − student_logp); an
    #   −inf there produces +inf loss and NaN gradients in the backward pass.
    # λ ≤ 1: standard logaddexp path (numerically stable, no negative probabilities).
    use_extrapolation = mgeo_lambda > 1.0
    if use_extrapolation:
        lam = mgeo_lambda
        one_minus_lam = 1.0 - mgeo_lambda
    else:
        # log(1-λ): log1p(-1.0) raises ValueError, so guard the endpoint.
        log_1m_lam = float('-inf') if mgeo_lambda >= 1.0 else math.log1p(-mgeo_lambda)
    ninf = float('-inf')
    # Soft probability floor for the extrapolation branch. log(floor_eps) replaces the
    # legacy hard FLOOR_LOGP=−30: when val ≤ 0, the fused logp becomes log(ε) so the
    # downstream advantage (mixed_logp − student_logp) stays moderate and shrinks as the
    # student lowers the token probability, giving convergent negative feedback.
    FLOOR_LOGP = math.log(floor_eps) if floor_eps > 0.0 else -30.0
    fused: List[Tuple] = []
    for (lps_s, ixs_s), (lps_t, ixs_t) in zip(parsed_s, parsed_t):
        n_pos = len(lps_s)
        out_lps: List[List[float]] = []
        out_ixs: List[List[int]] = []
        for pos in range(n_pos):
            s_row = lps_s[pos]
            t_row = lps_t[pos]
            si_row = ixs_s[pos]
            ti_row = ixs_t[pos]
            s_map = {int(tid): float(lp) for tid, lp in zip(si_row, s_row)}
            t_map = {int(tid): float(lp) for tid, lp in zip(ti_row, t_row)}
            union_ids = set(s_map) | set(t_map)
            mixed: List[Tuple[float, int]] = []
            for tid in union_ids:
                if use_extrapolation:
                    p_s = math.exp(s_map[tid]) if tid in s_map else 0.0
                    p_t = math.exp(t_map[tid]) if tid in t_map else 0.0
                    val = one_minus_lam * p_s + lam * p_t
                    log_m = math.log(val) if val > 0.0 else FLOOR_LOGP
                else:
                    a = s_map.get(tid, ninf) + log_1m_lam
                    b = t_map.get(tid, ninf) + log_lam
                    log_m = _logaddexp(a, b)
                mixed.append((log_m, tid))
            mixed.sort(key=lambda x: -x[0])
            mixed = mixed[:topk]
            out_lps.append([lp for lp, _ in mixed])
            out_ixs.append([tid for _, tid in mixed])
        fused.append((out_lps, out_ixs))
    return fused


def _logaddexp(a: float, b: float) -> float:
    """Numerically stable logaddexp for Python floats (handles -inf)."""
    if a == float('-inf'):
        return b
    if b == float('-inf'):
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def fuse_egeodesic_parsed(
    parsed_s: List[Tuple],
    parsed_t: List[Tuple],
    ego_lambda: float,
    topk: int,
    vocab_size: int,
) -> List[Tuple]:
    """Fuse init-student + teacher per-position top-k into an e-geodesic mixture.

    The e-geodesic (exponential / logit-space) mixture is::

        q_λ(id) ∝ p_s(id)^{1−λ} · p_t(id)^λ

    so in log-space::

        log q_λ(id) = (1−λ)·log p_s(id) + λ·log p_t(id) + const

    The normalisation constant (const) is absorbed by a later ``log_softmax`` in
    :func:`gkd_loss`, so we only need the unnormalised log-mixture.

    **Top-k truncation with residual-mass fill.**  Unlike m-geo (probability-space
    addition, where a missing token contributes 0 and the union is exact), e-geo
    uses multiplication.  Treating a missing token's logprob as ``-inf`` would kill
    it (``(1−λ)·x + λ·(-inf) = -inf``), collapsing the mixture to the
    *intersection* and losing ~75% of the mass (verified on real data).  Instead we
    estimate each endpoint's residual mass — the probability mass outside its top-k —
    and distribute it uniformly over the ``(V − k)`` absent tokens::

        residual(id) = (1 − Σ topk_probs) / (V − k)    →  log residual = log((1−mass)/(V−k))

    A token absent from one endpoint's top-k then gets that endpoint's residual logprob
    rather than ``-inf``, allowing union tokens to survive the e-geo multiplication.

    **Why this is a reasonable approximation.**  Real-data validation on 8 SFT
    samples (16 557 positions, Qwen3.5-9B raw-student vs SFT-teacher, V=248 320):
    K=1024 captures median 99.94% / mean 98.93% of the full-vocab e-geo mass.  The
    worst-case positions (~54%) occur at sharp student↔teacher disagreements where
    the e-geo mixture is bimodal and any finite K must trade off between the two
    peaks — these are inherently hard, not a K-sufficiency failure.

    Args:
        parsed_s: init-student parsed logprobs, ``parsed[i] = (lps, ixs)``.
        parsed_t: teacher parsed logprobs, same structure.
        ego_lambda: mixture ratio λ in (0, 2]; 0 → pure init-student, 1 → pure teacher,
            λ>1 → extrapolation past the teacher (same range as ``mgeo_lambda``).
        topk: top-k width of each endpoint.
        vocab_size: full vocabulary size V (e.g. 248 320 for Qwen3.5-9B).

    Returns:
        Fused parsed logprobs ``[(lps, ixs), ...]``, each position holding the
        ``topk`` highest-mixture tokens.
    """
    assert len(parsed_s) == len(parsed_t), \
        f'init-student/teacher sequence count mismatch: {len(parsed_s)} vs {len(parsed_t)}'
    one_minus_lam = 1.0 - ego_lambda
    fused: List[Tuple] = []
    for (lps_s, ixs_s), (lps_t, ixs_t) in zip(parsed_s, parsed_t):
        n_pos = len(lps_s)
        out_lps: List[List[float]] = []
        out_ixs: List[List[int]] = []
        for pos in range(n_pos):
            s_row = lps_s[pos]
            t_row = lps_t[pos]
            si_row = ixs_s[pos]
            ti_row = ixs_t[pos]
            s_map = {int(tid): float(lp) for tid, lp in zip(si_row, s_row)}
            t_map = {int(tid): float(lp) for tid, lp in zip(ti_row, t_row)}

            # Residual logprob for tokens outside each endpoint's top-k.
            s_mass = math.fsum(math.exp(lp) for lp in s_row) if s_row else 0.0
            t_mass = math.fsum(math.exp(lp) for lp in t_row) if t_row else 0.0
            s_n = len(s_map)
            t_n = len(t_map)
            s_resid = math.log(max(1.0 - s_mass, 1e-30) / max(vocab_size - s_n, 1))
            t_resid = math.log(max(1.0 - t_mass, 1e-30) / max(vocab_size - t_n, 1))

            union_ids = set(s_map) | set(t_map)
            mixed: List[Tuple[float, int]] = []
            for tid in union_ids:
                a = s_map.get(tid, s_resid)
                b = t_map.get(tid, t_resid)
                log_m = one_minus_lam * a + ego_lambda * b
                mixed.append((log_m, tid))
            mixed.sort(key=lambda x: -x[0])
            mixed = mixed[:topk]
            out_lps.append([lp for lp, _ in mixed])
            out_ixs.append([tid for _, tid in mixed])
        fused.append((out_lps, out_ixs))
    return fused


def fuse_egeodesic_parsed_sampled(
    parsed_s: List[Tuple],
    parsed_t: List[Tuple],
    ego_lambda: float,
    topk: int,
) -> List[Tuple]:
    """Fuse init-student + teacher *sampled-token* (topk=0) logps into an e-geodesic mixture.

    OPD-RL (grpo) variant of :func:`fuse_egeodesic_parsed` for the sampled-token path.
    Both endpoints are queried with ``prompt_logprobs=0``, so every position holds the
    *actually-present* (student-sampled) token — one ``(logp, token_id)`` pair per position,
    identical token id across the two endpoints (same request). The e-geodesic
    (exponential / logit-space) mixture on the sampled token ``y`` is::

        log q_λ(y) = (1−λ)·log p_s(y) + λ·log p_t(y) − log Z_λ

    where ``Z_λ = Σ_{v∈V} p_s(v)^{1−λ}·p_t(v)^λ`` is the full-vocab normalisation constant.

    **Why the normalisation constant is dropped.** ``Z_λ`` requires the full vocabulary, which
    sampled-token mode does not return. Because both endpoints are static (frozen init-student
    + frozen teacher) and neither is the live student, ``−log Z_λ`` is a position-dependent
    constant with respect to the student's parameters — it only shifts the per-token advantage
    ``adv_t = base_adv + coef·(egeo_logp − student_logp.detach())`` by an additive offset
    ``−coef·log Z_λ`` that is constant across the group mean subtraction *within* an accuracy
    group only if taken over the whole response; across the completion it acts as a soft,
    token-position-dependent reweighting. This is the same unnormalised log-space interpolation
    used by logit-blending / classifier-free-guidance-style mixtures. The GKD ``top-k`` path
    (``fuse_egeodesic_parsed``) cannot drop it because the KL needs a normalised distribution;
    the grpo advantage is a *log-density ratio* where the shared ``−log Z_λ`` in ``egeo_logp −
    student_logp`` partially cancels against the teacher term's own normalisation, so the
    unnormalised form is the principled choice here.

    Since both endpoints return the identical sampled token, there is no missing-token /
    residual-mass problem (unlike top-k e-geo): the union is exactly ``{y}`` and there is
    nothing to fill. ``topk`` must be 1 when called from the sampled-token path.

    Args:
        parsed_s: init-student parsed logprobs, ``parsed[i] = (lps, ixs)`` (topk=0 → 1/pos).
        parsed_t: teacher parsed logprobs, same structure.
        ego_lambda: mixture ratio λ in (0, 2]; 0 → pure init-student, 1 → pure teacher,
            λ>1 → extrapolation past the teacher (same range as ``mgeo_lambda``).
            λ is attached to the **teacher** endpoint (consistent with ``fuse_egeodesic_parsed``
            and ``mgeo_lambda``/``ego_lambda`` elsewhere): ``(1−λ)·p_s + λ·p_t``.
        topk: top-k width to keep per position (1 in the sampled-token path).

    Returns:
        Fused parsed logprobs ``[(lps, ixs), ...]``, each position holding the ``topk``
        highest-mixture logp tokens.
    """
    assert len(parsed_s) == len(parsed_t), \
        f'init-student/teacher sequence count mismatch: {len(parsed_s)} vs {len(parsed_t)}'
    one_minus_lam = 1.0 - ego_lambda
    fused: List[Tuple] = []
    for (lps_s, ixs_s), (lps_t, ixs_t) in zip(parsed_s, parsed_t):
        n_pos = len(lps_s)
        out_lps: List[List[float]] = []
        out_ixs: List[List[int]] = []
        for pos in range(n_pos):
            s_row = lps_s[pos]
            t_row = lps_t[pos]
            si_row = ixs_s[pos]
            ti_row = ixs_t[pos]
            s_map = {int(tid): float(lp) for tid, lp in zip(si_row, s_row)}
            t_map = {int(tid): float(lp) for tid, lp in zip(ti_row, t_row)}
            # Sampled-token mode: both endpoints serve the same actually-present token, so
            # the union is exactly {y} and log q_λ(y) = (1−λ)·logp_s(y) + λ·logp_t(y).
            union_ids = set(s_map) | set(t_map)
            mixed: List[Tuple[float, int]] = []
            for tid in union_ids:
                a = s_map.get(tid)
                b = t_map.get(tid)
                # A token present on only one endpoint (shouldn't happen with identical
                # requests) is treated via the other endpoint's value with 0 weight from the
                # missing side — log-space, no residual-mass fill needed.
                if a is None:
                    log_m = 0.0 * one_minus_lam + ego_lambda * b
                elif b is None:
                    log_m = one_minus_lam * a + 0.0 * ego_lambda
                else:
                    log_m = one_minus_lam * a + ego_lambda * b
                mixed.append((log_m, tid))
            mixed.sort(key=lambda x: -x[0])
            mixed = mixed[:topk]
            out_lps.append([lp for lp, _ in mixed])
            out_ixs.append([tid for _, tid in mixed])
        fused.append((out_lps, out_ixs))
    return fused


def fuse_egeodesic_parsed_sampled_two_teachers(
    parsed_s: List[Tuple],
    parsed_m: List[Tuple],
    parsed_c: List[Tuple],
    ego_lambda: float,
    mix_weight: float,
    topk: int,
) -> List[Tuple]:
    """Two-teacher e-geo OPD-RL: fuse init-student + a **log-mix teacher pair** (sampled-token).

    Non-routed generalisation of :func:`fuse_egeodesic_parsed_sampled` (which see for the
    dropped-``log Z_λ`` rationale). The teacher side is a probability-space mixture of TWO
    frozen teachers that both score **every** token (no per-sample ``opd_teacher`` routing;
    verl C-arm log-mix semantics ported to the swift e-geo framework)::

        log p_mix(y) = logaddexp(log p_math(y) + log(1−w), log p_code(y) + log w)
        log q_λ(y)   = (1−λ)·log p_init(y) + λ·log p_mix(y)          [− log Z_λ dropped]

    All three endpoints are queried with ``prompt_logprobs=0`` on the **same** request (the
    on-policy student view), so every position holds the same sampled token ``y`` on every
    endpoint — the union is exactly ``{y}`` and there is no residual-mass fill. ``w`` is
    ``mix_weight`` (the *second/code* teacher's weight; ``w→0`` degenerates to the pure
    math-teacher e-geo, ``w=1`` to the pure code-teacher e-geo, ``w=0.5`` symmetric).
    At ``λ=1`` the target reduces to the normalised mixture ``log[(1−w)·p_math + w·p_code]``.

    Args:
        parsed_s: init-student parsed logprobs, ``parsed[i] = (lps, ixs)`` (topk=0 → 1/pos).
        parsed_m: first (math) teacher parsed logprobs, same structure.
        parsed_c: second (code) teacher parsed logprobs, same structure.
        ego_lambda: mixture ratio λ in (0, 2]; attached to the **teacher-mix** endpoint:
            ``(1−λ)·p_init + λ·p_mix`` (λ>1 extrapolates past the teacher mixture).
        mix_weight: w ∈ (0, 1), the second (code) teacher's weight in ``p_mix``.
        topk: top-k width to keep per position (1 in the sampled-token path).

    Returns:
        Fused parsed logprobs ``[(lps, ixs), ...]``, each position holding the ``topk``
        highest-mixture logp tokens.
    """
    assert len(parsed_s) == len(parsed_m) == len(parsed_c), \
        f'init/math/code sequence count mismatch: {len(parsed_s)} vs {len(parsed_m)} vs {len(parsed_c)}'
    assert 0.0 < mix_weight < 1.0, f'mix_weight must be in (0, 1), got {mix_weight}'
    one_minus_lam = 1.0 - ego_lambda
    log_w = math.log(mix_weight)
    log_1mw = math.log1p(-mix_weight)
    ninf = float('-inf')
    fused: List[Tuple] = []
    for (lps_s, ixs_s), (lps_m, ixs_m), (lps_c, ixs_c) in zip(parsed_s, parsed_m, parsed_c):
        assert len(lps_s) == len(lps_m) == len(lps_c), \
            f'init/math/code position count mismatch: {len(lps_s)} vs {len(lps_m)} vs {len(lps_c)}'
        n_pos = len(lps_s)
        out_lps: List[List[float]] = []
        out_ixs: List[List[int]] = []
        for pos in range(n_pos):
            s_map = {int(tid): float(lp) for tid, lp in zip(ixs_s[pos], lps_s[pos])}
            m_map = {int(tid): float(lp) for tid, lp in zip(ixs_m[pos], lps_m[pos])}
            c_map = {int(tid): float(lp) for tid, lp in zip(ixs_c[pos], lps_c[pos])}
            # Sampled-token mode: all three endpoints serve the same actually-present token,
            # so the union is exactly {y} and log q_λ(y) = (1−λ)·logp_s(y) + λ·log p_mix(y).
            union_ids = set(s_map) | set(m_map) | set(c_map)
            mixed: List[Tuple[float, int]] = []
            for tid in union_ids:
                a = s_map.get(tid)
                bm = m_map.get(tid)
                bc = c_map.get(tid)
                # Teacher side: probability-space mixture (1−w)·p_math + w·p_code. A token
                # absent from one teacher (shouldn't happen with identical requests) gets 0
                # from that teacher: its weighted term drops out exactly (log-space -inf).
                if bm is None and bc is None:
                    log_mix_t = None  # no teacher mass on this token at all
                elif bm is None:
                    log_mix_t = bc + log_w
                elif bc is None:
                    log_mix_t = bm + log_1mw
                else:
                    log_mix_t = _logaddexp(bm + log_1mw, bc + log_w)
                # E-geo interpolation towards the teacher mix (same convention as the
                # single-teacher variant: a missing endpoint contributes 0 from its side).
                if log_mix_t is None:
                    log_m = one_minus_lam * a if a is not None else 0.0
                elif a is None:
                    log_m = ego_lambda * log_mix_t
                else:
                    log_m = one_minus_lam * a + ego_lambda * log_mix_t
                mixed.append((log_m if log_m != ninf else ninf, tid))
            mixed.sort(key=lambda x: -x[0])
            mixed = mixed[:topk]
            out_lps.append([lp for lp, _ in mixed])
            out_ixs.append([tid for _, tid in mixed])
        fused.append((out_lps, out_ixs))
    return fused


def fuse_logmix_two_teachers_parsed_sampled(
    parsed_m: List[Tuple],
    parsed_c: List[Tuple],
    mix_weight: float,
    topk: int,
) -> List[Tuple]:
    """Two-teacher log-mix OPD-RL (no extrapolation): the target IS the teacher average.

    The per-token advantage target is the equal-weight log-space average of the two frozen
    teachers (no init-student endpoint, no λ interpolation)::

        log q(y) = (1−w)·log p_math(y) + w·log p_code(y)

    With the default ``w=0.5`` this is the arithmetic mean ``0.5·logp_math + 0.5·logp_code``
    (an unnormalised geometric mixture — e-geo semantics). The reverse-KL advantage is then
    ``adv_t = coef·(q_logp − student_logp.detach())``.

    Both endpoints are queried with ``prompt_logprobs=0`` on the **same** request (the
    on-policy student view), so every position holds the same sampled token ``y`` on both
    endpoints — the union is exactly ``{y}`` and there is no residual-mass fill. ``w`` is
    ``mix_weight`` (the code/second teacher's weight; ``w=0.5`` symmetric, ``w→0`` pure
    math, ``w=1`` pure code).

    Note this is NOT the probability-space mixture of :func:`fuse_egeodesic_parsed_sampled_two_teachers`
    (``logaddexp``); it is the plain log-space average.

    Args:
        parsed_m: first (math) teacher parsed logprobs, ``parsed[i] = (lps, ixs)`` (topk=0 → 1/pos).
        parsed_c: second (code) teacher parsed logprobs, same structure.
        mix_weight: w ∈ [0, 1], the second (code) teacher's log-space weight.
        topk: top-k width to keep per position (1 in the sampled-token path).

    Returns:
        Fused parsed logprobs ``[(lps, ixs), ...]``, each position holding the ``topk``
        highest-mixture logp tokens.
    """
    assert len(parsed_m) == len(parsed_c), \
        f'math/code sequence count mismatch: {len(parsed_m)} vs {len(parsed_c)}'
    one_minus_w = 1.0 - mix_weight
    ninf = float('-inf')
    fused: List[Tuple] = []
    for (lps_m, ixs_m), (lps_c, ixs_c) in zip(parsed_m, parsed_c):
        assert len(lps_m) == len(lps_c), \
            f'math/code position count mismatch: {len(lps_m)} vs {len(lps_c)}'
        n_pos = len(lps_m)
        out_lps: List[List[float]] = []
        out_ixs: List[List[int]] = []
        for pos in range(n_pos):
            m_map = {int(tid): float(lp) for tid, lp in zip(ixs_m[pos], lps_m[pos])}
            c_map = {int(tid): float(lp) for tid, lp in zip(ixs_c[pos], lps_c[pos])}
            # Sampled-token mode: both endpoints serve the same actually-present token, so
            # the union is exactly {y} and log q(y) = (1−w)·logp_m(y) + w·logp_c(y).
            union_ids = set(m_map) | set(c_map)
            mixed: List[Tuple[float, int]] = []
            for tid in union_ids:
                bm = m_map.get(tid)
                bc = c_map.get(tid)
                # A token present on only one endpoint (shouldn't happen with identical
                # requests) uses that endpoint's weighted logp alone.
                if bm is None:
                    log_q = mix_weight * bc if bc is not None else ninf
                elif bc is None:
                    log_q = one_minus_w * bm
                else:
                    log_q = one_minus_w * bm + mix_weight * bc
                mixed.append((log_q, tid))
            mixed.sort(key=lambda x: -x[0])
            mixed = mixed[:topk]
            out_lps.append([lp for lp, _ in mixed])
            out_ixs.append([tid for _, tid in mixed])
        fused.append((out_lps, out_ixs))
    return fused


def resolve_dynamic_opd_self_distillation(
    *,
    has_teacher_explicit: bool,
    is_self_distillation: bool,
) -> bool:
    if has_teacher_explicit or not is_self_distillation:
        return False
    return True


def should_compute_local_teacher_logps(
    *,
    has_teacher_explicit: bool,
    is_dynamic_self_distillation: bool,
    use_teacher_api: bool,
    has_opsd_batch: bool,
) -> bool:
    """Per-step gate for a local (non-API) teacher forward in OPD-RL."""
    if use_teacher_api:
        return False
    if has_teacher_explicit:
        return True
    return is_dynamic_self_distillation and has_opsd_batch


def build_opsd_samples(samples: List[OnPolicySample]) -> bool:
    """Build each sample's OPSD teacher view; return True if ANY sample is OPSD.

    ``build_teacher_view`` must run for every sample (not short-circuited by ``any()``)
    so ``teacher_messages`` is populated wherever ``teacher_prompt`` is set.
    """
    has_opsd = False
    for s in samples:
        if s.build_teacher_view():
            has_opsd = True
    return has_opsd


def remap_teacher_logps_to_student_frame(
    teacher_logps: torch.Tensor,
    teacher_completion_mask: torch.Tensor,
    student_completion_mask: torch.Tensor,
) -> torch.Tensor:
    """Move per-token teacher logps from the OPSD teacher frame to the student frame.

    OPSD teacher and student share the *same* response tokens (same ids, same order)
    but different prompts, so their completion regions sit at different positions and
    the sequences differ in length. The OPD-RL advantage compares teacher vs. student
    logps position-by-position on the student ``completion_mask`` frame, so the teacher
    logps (returned aligned to the teacher frame) must be scattered onto the student
    frame: for each sample, the ``count`` valid teacher-completion values are placed at
    the student-completion positions in order. Returns ``[B, T_student]``.
    """
    out = torch.zeros_like(student_completion_mask, dtype=teacher_logps.dtype)
    for i in range(student_completion_mask.shape[0]):
        s_idx = student_completion_mask[i].nonzero(as_tuple=True)[0]
        t_idx = teacher_completion_mask[i].nonzero(as_tuple=True)[0]
        assert s_idx.numel() == t_idx.numel(), (
            f'OPSD response length mismatch at sample {i}: student={s_idx.numel()} teacher={t_idx.numel()}. '
            'Teacher and student must share the same response tokens.')
        out[i, s_idx] = teacher_logps[i, t_idx]
    return out
