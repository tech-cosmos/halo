"""Inkling 2's block and message attention residuals in one kernel per direction: each query's softmax over the
RMS-normalized block states and partial state, and the weighted sum of the normalized states, one program per
position. The backward recomputes the norms and weights from the inputs, so nothing else is saved."""

import torch
import triton
import triton.language as tl

_CHUNK = 256
# The states a position stacks (its block states and the partial one): Inkling-2-Small's 48 layers in blocks of 6
# stack at most 9.
_MAX_STATES = 16
_MAX_QUERIES = 4
_DTYPES = (torch.bfloat16, torch.float32)


@triton.jit
def _load_state(b_ptr, p_ptr, row, s, states, b_row, b_state, p_row, col, mask):
    if s < states - 1:
        x = tl.load(b_ptr + row * b_row + s.to(tl.int64) * b_state + col, mask, 0.0).to(tl.float32)
    else:
        x = tl.load(p_ptr + row * p_row + col, mask, 0.0).to(tl.float32)
    return x


@triton.jit
def _pick(values, s_idx, s):
    """Row ``s`` of a ``[S_PAD, ...]`` tile."""
    return tl.sum(tl.where((s_idx == s)[:, None], values, 0.0), 0)


@triton.jit(
    do_not_specialize=["states", "b_row", "b_state", "p_row"],
    do_not_specialize_on_alignment=["b_ptr", "p_ptr", "q_ptr", "g_ptr", "y_ptr", "db_ptr", "dp_ptr", "c_ptr"],
)
def _residual(
    b_ptr,
    p_ptr,
    q_ptr,
    g_ptr,
    y_ptr,
    db_ptr,
    dp_ptr,
    c_ptr,
    states,
    b_row,
    b_state,
    p_row,
    eps,
    scale,
    WIDTH: tl.constexpr,
    QUERIES: tl.constexpr,
    Q_PAD: tl.constexpr,
    S_PAD: tl.constexpr,
    CHUNK: tl.constexpr,
):
    """Forward when ``g_ptr`` is None, else backward; ``c_ptr`` takes each state's coefficient in the query gradient."""
    row = tl.program_id(0).to(tl.int64)
    s_idx = tl.arange(0, S_PAD)
    q_idx = tl.arange(0, Q_PAD)
    q_mask = q_idx < QUERIES
    tile = row * QUERIES * WIDTH + q_idx[:, None] * WIDTH
    sumsq = tl.zeros([S_PAD], tl.float32)
    dots = tl.zeros([S_PAD, Q_PAD], tl.float32)
    gx = tl.zeros([S_PAD, Q_PAD], tl.float32)
    for c in range(0, WIDTH, CHUNK):
        col = c + tl.arange(0, CHUNK)
        mask = col < WIDTH
        tile_mask = q_mask[:, None] & mask[None, :]
        u = tl.load(q_ptr + q_idx[:, None] * WIDTH + col[None, :], tile_mask, 0.0)
        if g_ptr is not None:
            g = tl.load(g_ptr + tile + col[None, :], tile_mask, 0.0)
        for s in range(0, states):
            x = _load_state(b_ptr, p_ptr, row, s, states, b_row, b_state, p_row, col, mask)
            here = s_idx == s
            sumsq = tl.where(here, sumsq + tl.sum(x * x, 0), sumsq)
            dots = tl.where(here[:, None], dots + tl.sum(x[None, :] * u, 1)[None, :], dots)
            if g_ptr is not None:
                gx = tl.where(here[:, None], gx + tl.sum(x[None, :] * g, 1)[None, :], gx)

    valid = s_idx < states
    r = tl.where(valid, tl.rsqrt(sumsq / WIDTH + eps), 0.0)
    logits = tl.where(valid[:, None], dots * r[:, None] * scale, float("-inf"))
    e = tl.exp(logits - tl.max(logits, 0)[None, :])
    w = e / tl.sum(e, 0)[None, :]

    if g_ptr is None:
        coef = w * r[:, None]
        for c in range(0, WIDTH, CHUNK):
            col = c + tl.arange(0, CHUNK)
            mask = col < WIDTH
            acc = tl.zeros([Q_PAD, CHUNK], tl.float32)
            for s in range(0, states):
                x = _load_state(b_ptr, p_ptr, row, s, states, b_row, b_state, p_row, col, mask)
                acc += _pick(coef, s_idx, s)[:, None] * x[None, :]
            tl.store(y_ptr + tile + col[None, :], acc, q_mask[:, None] & mask[None, :])
    else:
        # out_q = sum_s w_sq n_s with n_s = r_s x_s and logits a_sq = scale * r_s (x_s . u_q).
        dw = gx * r[:, None]
        da = w * (dw - tl.sum(w * dw, 0)[None, :])
        # x_s . dn_s, where dn_s = sum_q w_sq g_q + scale * sum_q da_sq u_q
        xdn = tl.sum(w * gx + scale * da * dots, 1)
        k = r * r * r * xdn / WIDTH
        if c_ptr is not None:
            tl.store(c_ptr + row * S_PAD * Q_PAD + s_idx[:, None] * Q_PAD + q_idx[None, :], scale * da * r[:, None])
        for c in range(0, WIDTH, CHUNK):
            col = c + tl.arange(0, CHUNK)
            mask = col < WIDTH
            tile_mask = q_mask[:, None] & mask[None, :]
            u = tl.load(q_ptr + q_idx[:, None] * WIDTH + col[None, :], tile_mask, 0.0)
            g = tl.load(g_ptr + tile + col[None, :], tile_mask, 0.0)
            for s in range(0, states):
                x = _load_state(b_ptr, p_ptr, row, s, states, b_row, b_state, p_row, col, mask)
                dn = tl.sum(_pick(w, s_idx, s)[:, None] * g + scale * _pick(da, s_idx, s)[:, None] * u, 0)
                r_s = tl.sum(tl.where(s_idx == s, r, 0.0), 0)
                k_s = tl.sum(tl.where(s_idx == s, k, 0.0), 0)
                dx = r_s * dn - x * k_s
                if s < states - 1:
                    tl.store(db_ptr + (row * (states - 1) + s) * WIDTH + col, dx.to(db_ptr.dtype.element_ty), mask)
                else:
                    tl.store(dp_ptr + row * WIDTH + col, dx.to(dp_ptr.dtype.element_ty), mask)


def supports_block_residual_layout(block_states, partial, queries) -> bool:
    """Rows of ``block_states`` ``[..., K, H]`` and ``partial`` ``[..., H]`` contiguous, leading dims that flatten
    without a copy, fp32 ``[Q, H]`` queries."""
    width = partial.shape[-1]
    lead = partial.shape[:-1]
    if not (
        partial.is_cuda
        and block_states.device == partial.device == queries.device
        and block_states.dtype in _DTYPES
        and partial.dtype in _DTYPES
        and queries.dtype == torch.float32
        and queries.dim() == 2
        and queries.shape[-1] == width
        and 1 <= queries.shape[0] <= _MAX_QUERIES
        and queries.is_contiguous()
        and block_states.shape[:-2] == lead
        and block_states.shape[-1] == width
        and block_states.shape[-2] < _MAX_STATES
        and partial.numel() > 0
        and partial.stride(-1) == 1
        and block_states.stride(-1) == 1
    ):
        return False
    try:
        partial.view(-1, width)
        block_states.view(-1, *block_states.shape[-2:])
    except RuntimeError:
        return False
    return True


def _query_tile(queries) -> int:
    return 1 if queries.shape[0] == 1 else _MAX_QUERIES


def _layout(b, p, queries, eps) -> tuple:
    width = p.shape[-1]
    return (
        b.shape[1] + 1,
        b.stride(0),
        b.stride(1),
        p.stride(0),
        eps,
        width**-0.5,
        width,
        queries.shape[0],
        _query_tile(queries),
        _MAX_STATES,
        _CHUNK,
    )


def _reference(block_states, partial, queries, eps):
    """The kernel's result as differentiable matmuls."""
    stacked = torch.cat([block_states, partial.unsqueeze(-2)], dim=-2).float()
    normed = stacked * torch.rsqrt(stacked.square().mean(-1, keepdim=True) + eps)
    weights = (normed @ queries.T * stacked.shape[-1] ** -0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ normed


class BlockAttentionResidual(torch.autograd.Function):
    """``[..., Q, H]`` fp32: query ``q`` of ``queries`` attends over the RMS-normalized ``[block_states, partial]``,
    scaled by ``H ** -0.5``, and returns the softmax-weighted sum of the normalized states."""

    @staticmethod
    def forward(ctx, block_states, partial, queries, eps):
        width = partial.shape[-1]
        b = block_states.view(-1, *block_states.shape[-2:])
        p = partial.view(-1, width)
        out = torch.empty(*partial.shape[:-1], queries.shape[0], width, dtype=torch.float32, device=partial.device)
        ctx.save_for_backward(block_states, partial, queries)
        ctx.eps = eps
        with torch.cuda.device(partial.device):
            _residual[(p.shape[0],)](
                b, p, queries, None, out, None, None, None, *_layout(b, p, queries, eps), num_warps=4
            )
        return out

    @staticmethod
    def backward(ctx, grad):
        saved = block_states, partial, queries = ctx.saved_tensors
        # A double backward differentiates the matmuls; saved-tensor hooks can hand back a repacked input.
        if (
            torch.is_grad_enabled()
            or torch.compiler.is_compiling()
            or grad.dtype != torch.float32
            or grad.device != partial.device
            or not supports_block_residual_layout(block_states, partial, queries)
        ):
            inputs = [t for t, needed in zip(saved, ctx.needs_input_grad, strict=False) if needed]
            create_graph = torch.is_grad_enabled()
            with torch.enable_grad():
                out = _reference(block_states, partial, queries, ctx.eps)
                grads = iter(torch.autograd.grad(out, inputs, grad, create_graph=create_graph))
            return (*(next(grads) if needed else None for needed in ctx.needs_input_grad[:3]), None)
        width = partial.shape[-1]
        b = block_states.view(-1, *block_states.shape[-2:])
        p = partial.view(-1, width)
        db = torch.empty(b.shape, dtype=b.dtype, device=b.device)
        dp = torch.empty_like(p)
        coef = None
        if ctx.needs_input_grad[2]:
            coef = torch.empty(p.shape[0], _MAX_STATES, _query_tile(queries), dtype=torch.float32, device=p.device)
        with torch.cuda.device(partial.device):
            _residual[(p.shape[0],)](
                b, p, queries, grad.contiguous(), None, db, dp, coef, *_layout(b, p, queries, ctx.eps), num_warps=4
            )
        dqueries = None
        if coef is not None:
            # State by state, so no fp32 copy of the whole stack is held.
            count = queries.shape[0]
            dqueries = sum(coef[:, s, :count].T @ x.float() for s, x in enumerate((*b.unbind(1), p)))
        return (
            db.view(block_states.shape) if ctx.needs_input_grad[0] else None,
            dp.view(partial.shape) if ctx.needs_input_grad[1] else None,
            dqueries,
            None,
        )


def warm_block_residual(width: int, queries: int, device: torch.device) -> None:
    """Compile both directions for every input dtype pair, with and without a query gradient."""
    with torch.cuda.device(device), torch.inference_mode(False), torch.enable_grad():
        for state_dtype in _DTYPES:
            for partial_dtype in _DTYPES:
                for trains_queries in (False, True):
                    b = torch.zeros(1, 2, 1, width, dtype=state_dtype, device=device, requires_grad=True)
                    p = torch.zeros(1, 2, width, dtype=partial_dtype, device=device, requires_grad=True)
                    q = torch.zeros(queries, width, device=device, requires_grad=trains_queries)
                    out = BlockAttentionResidual.apply(b, p, q, 1e-6)
                    torch.autograd.grad(out, [b, p, q] if trains_queries else [b, p], torch.ones_like(out))
