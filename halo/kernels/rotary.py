"""Single-tensor ``rotate_half`` rotary, bitwise to transformers' eager ``x * cos + rotate_half(x) * sin``: one Triton
launch each way, where eager runs five forward and about nine backward. Each product and sum is rounded to the input
dtype exactly where eager's ops round it, and the backward reproduces autograd's accumulation of the three slices."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# Leading dims a launch indexes ``cos``/``sin`` through; eager's ``[B, S, H, D]`` and ``[B, H, S, D]`` layouts fit.
_MAX_NDIM = 4
_ROWS_PER_PROGRAM = 4


@triton.jit
def _broadcast_row_offset(row, size1, size2, stride0, stride1, stride2):
    """Offset of ``row`` of the ``[n0, size1, size2]`` leading dims into a tensor broadcast with these strides."""
    i2 = row % size2
    rest = row // size2
    return (rest // size1) * stride0 + (rest % size1) * stride1 + i2 * stride2


@triton.jit(do_not_specialize=["n_rows", "size1", "size2", "cs0", "cs1", "cs2", "cs3"])
def _rotary_fwd_kernel(
    x_ptr,
    cos_ptr,
    sin_ptr,
    out_ptr,
    n_rows,
    size1,
    size2,
    cs0,
    cs1,
    cs2,
    cs3,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ROWS: tl.constexpr,
):
    dtype = out_ptr.dtype.element_ty
    cols = tl.arange(0, BLOCK_D)
    first_half = cols < HEAD_DIM // 2
    partner = tl.where(first_half, cols + HEAD_DIM // 2, cols - HEAD_DIM // 2)
    for r in tl.static_range(ROWS):
        row = (tl.program_id(0) * ROWS + r).to(tl.int64)
        mask = (cols < HEAD_DIM) & (row < n_rows)
        trig = _broadcast_row_offset(row, size1, size2, cs0, cs1, cs2) + cols * cs3
        x = tl.load(x_ptr + row * HEAD_DIM + cols, mask=mask).to(tl.float32)
        x_partner = tl.load(x_ptr + row * HEAD_DIM + partner, mask=mask).to(tl.float32)
        # Triton's unary minus is ``0 - x``, which leaves +0 at +0; a multiply by -1 flips the sign bit as eager's neg.
        rotated = x_partner * tl.where(first_half, -1.0, 1.0)
        cos = tl.load(cos_ptr + trig, mask=mask).to(tl.float32)
        sin = tl.load(sin_ptr + trig, mask=mask).to(tl.float32)
        # Eager rounds both products to the input dtype before the sum.
        out = (x * cos).to(dtype).to(tl.float32) + (rotated * sin).to(dtype).to(tl.float32)
        tl.store(out_ptr + row * HEAD_DIM + cols, out.to(dtype), mask=mask)


@triton.jit(do_not_specialize=["n_rows", "size1", "size2", "cs0", "cs1", "cs2", "cs3"])
def _rotary_bwd_kernel(
    grad_ptr,
    cos_ptr,
    sin_ptr,
    dx_ptr,
    n_rows,
    size1,
    size2,
    cs0,
    cs1,
    cs2,
    cs3,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ROWS: tl.constexpr,
):
    dtype = dx_ptr.dtype.element_ty
    cols = tl.arange(0, BLOCK_D)
    first_half = cols < HEAD_DIM // 2
    partner = tl.where(first_half, cols + HEAD_DIM // 2, cols - HEAD_DIM // 2)
    for r in tl.static_range(ROWS):
        row = (tl.program_id(0) * ROWS + r).to(tl.int64)
        mask = (cols < HEAD_DIM) & (row < n_rows)
        trig_row = _broadcast_row_offset(row, size1, size2, cs0, cs1, cs2)
        grad = tl.load(grad_ptr + row * HEAD_DIM + cols, mask=mask).to(tl.float32)
        grad_partner = tl.load(grad_ptr + row * HEAD_DIM + partner, mask=mask).to(tl.float32)
        cos = tl.load(cos_ptr + trig_row + cols * cs3, mask=mask).to(tl.float32)
        sin_partner = tl.load(sin_ptr + trig_row + partner * cs3, mask=mask).to(tl.float32)
        through_cos = (grad * cos).to(dtype).to(tl.float32)
        through_sin = (grad_partner * sin_partner).to(dtype).to(tl.float32)
        through_sin = through_sin * tl.where(first_half, 1.0, -1.0)
        dx = (through_cos + through_sin).to(dtype).to(tl.float32)
        # Autograd also adds the other slice's zero padding, which turns a -0 sum into +0.
        dx = tl.where(dx == 0.0, 0.0, dx)
        tl.store(dx_ptr + row * HEAD_DIM + cols, dx.to(dtype), mask=mask)


def _launch(kernel, src: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, dst: torch.Tensor) -> None:
    """Run ``kernel`` over the rows of contiguous ``src`` into ``dst``; ``cos``/``sin`` are expanded to its shape."""
    head_dim = src.shape[-1]
    leading = (1,) * (_MAX_NDIM - src.dim()) + tuple(src.shape[:-1])
    strides = (0,) * (_MAX_NDIM - src.dim()) + cos.stride()
    n_rows = src.numel() // head_dim
    if n_rows == 0:
        return
    grid = (triton.cdiv(n_rows, _ROWS_PER_PROGRAM),)
    kernel[grid](
        src,
        cos,
        sin,
        dst,
        n_rows,
        leading[1],
        leading[2],
        *strides,
        HEAD_DIM=head_dim,
        BLOCK_D=triton.next_power_of_2(head_dim),
        ROWS=_ROWS_PER_PROGRAM,
        # A contracted multiply-add would skip the rounding eager applies between them (it matters in fp32).
        enable_fp_fusion=False,
    )


def _expanded_trig(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int):
    """``cos`` and ``sin`` unsqueezed and expanded to ``x``'s shape (stride-0 views), refusing what eager would
    compute differently."""
    cos, sin = cos.unsqueeze(unsqueeze_dim), sin.unsqueeze(unsqueeze_dim)
    if torch.broadcast_shapes(x.shape, cos.shape, sin.shape) != x.shape:
        raise ValueError(
            f"Fused rotary: cos {tuple(cos.shape)} / sin {tuple(sin.shape)} broadcast beyond x {tuple(x.shape)}, "
            f"where eager would grow the output. Pass cos and sin that broadcast to x."
        )
    if not (x.dtype == cos.dtype == sin.dtype):
        raise ValueError(
            f"Fused rotary: x is {x.dtype} but cos/sin are {cos.dtype}/{sin.dtype}; eager would promote, which the "
            f"kernel's per-product rounding does not reproduce. Cast cos and sin to x's dtype."
        )
    if x.dim() > _MAX_NDIM or x.shape[-1] % 2:
        raise ValueError(
            f"Fused rotary takes x of at most {_MAX_NDIM} dims with an even head dim, got {tuple(x.shape)}"
        )
    if cos.requires_grad or sin.requires_grad:
        raise ValueError("Fused rotary computes no gradient for cos/sin; detach them or run the eager rotary.")
    return cos.expand(x.shape), sin.expand(x.shape)


class _RotateHalfRotary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        _launch(_rotary_fwd_kernel, x, cos, sin, out)
        ctx.save_for_backward(cos, sin)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        cos, sin = ctx.saved_tensors
        grad_out = grad_out.contiguous()
        dx = torch.empty_like(grad_out)
        _launch(_rotary_bwd_kernel, grad_out, cos, sin, dx)
        return dx, None, None


def rotate_half_rotary_eager(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1):
    """transformers' single-tensor ``apply_rotary_pos_emb``, the function the kernel reproduces."""
    cos, sin = cos.unsqueeze(unsqueeze_dim), sin.unsqueeze(unsqueeze_dim)
    half = x.shape[-1] // 2
    return x * cos + torch.cat((-x[..., half:], x[..., :half]), dim=-1) * sin


def apply_rotate_half_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1):
    """Drop-in for a family's single-tensor ``apply_rotary_pos_emb(x, cos, sin, unsqueeze_dim)``: the fused kernel on
    CUDA, the eager function elsewhere. Raises where eager's broadcast or dtype promotion would differ."""
    if not x.is_cuda:
        return rotate_half_rotary_eager(x, cos, sin, unsqueeze_dim)
    cos, sin = _expanded_trig(x, cos, sin, unsqueeze_dim)
    return _RotateHalfRotary.apply(x, cos, sin)
