"""An RMS norm with no weight over rows a multiple of 128 wide, one kernel per direction: Inkling 2's per-head query
and value norm, and Inkling-2-Mini's message-gate input, two such norms concatenated in the gate's dtype. Both
directions sum each row in the order ATen's inner-dimension reduction does and round every step as the eager graph
does, so outputs and input gradients match ``x * rsqrt(x.square().mean(-1) + eps)`` bit for bit."""

import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

_HEAD_WIDTH = 128
_CHUNK = 128  # columns per pass: 32 lanes of 4 contiguous values
_DTYPES = (torch.bfloat16, torch.float32)


@triton.jit
def _row_sum(p, ROWS: tl.constexpr):
    """``[ROWS, 128]`` lane partials -> ``[ROWS]`` in ATen's order: each lane sums its 4 contiguous values in sequence,
    then the 32 lanes pair up halves first."""
    lo, hi = tl.split(tl.reshape(p, (ROWS, 32, 2, 2)))
    p0, p2 = tl.split(lo)
    p1, p3 = tl.split(hi)
    v = ((p0 + p1) + p2) + p3
    for level in tl.static_range(5):
        a, b = tl.split(tl.permute(tl.reshape(v, (ROWS, 2, 16 >> level)), (0, 2, 1)))
        v = a + b
    return tl.reshape(v, (ROWS,))


@triton.jit(do_not_specialize=["rows"])
def _norm(
    x_ptr,
    x_stride,
    g_ptr,
    g_stride,
    y_ptr,
    t_ptr,
    y_stride,
    r_ptr,
    rows,
    eps,
    scale,
    WIDTH: tl.constexpr,
    ROWS: tl.constexpr,
):
    """Forward when ``g_ptr`` is None (writes ``y`` and the per-row ``rsqrt``), else backward: ``dx`` into ``y``, or,
    given ``t_ptr``, its two terms apart (the scaled gradient into ``y``, the square's into ``t``). Each lane sums
    the 4 contiguous values it owns in each 128-wide chunk, in chunk order, as ATen's vector loads do."""
    row = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    live = row[:, None] < rows
    col = tl.arange(0, 128)[None, :]
    x_row = x_ptr + row[:, None] * x_stride + col
    y_row = y_ptr + row[:, None] * y_stride + col
    acc = tl.zeros((ROWS, 128), tl.float32)
    if g_ptr is None:
        for k in tl.static_range(0, WIDTH, 128):
            x = tl.load(x_row + k, live, 0.0).to(tl.float32)
            acc += x * x
        r = libdevice.rsqrt(_row_sum(acc, ROWS) * scale + eps)
        tl.store(r_ptr + row, r, row < rows)
        for k in tl.static_range(0, WIDTH, 128):
            x = tl.load(x_row + k, live, 0.0).to(tl.float32)
            tl.store(y_row + k, (x * r[:, None]).to(y_ptr.dtype.element_ty), live)
    else:
        g_row = g_ptr + row[:, None] * g_stride + col
        r = tl.load(r_ptr + row, row < rows, 1.0)
        for k in tl.static_range(0, WIDTH, 128):
            x = tl.load(x_row + k, live, 0.0).to(tl.float32)
            acc += tl.load(g_row + k, live, 0.0).to(tl.float32) * x
        # The eager graph's backward: rsqrt's -0.5 * grad * r**3, the mean's 1/width, square's 2 * x.
        dr = ((_row_sum(acc, ROWS) * -0.5) * ((r * r) * r)) * scale
        for k in tl.static_range(0, WIDTH, 128):
            x = tl.load(x_row + k, live, 0.0).to(tl.float32)
            g = tl.load(g_row + k, live, 0.0).to(tl.float32)
            scaled, square = g * r[:, None], dr[:, None] * (x * 2.0)
            if t_ptr is None:
                tl.store(y_row + k, (scaled + square).to(y_ptr.dtype.element_ty), live)
            else:
                tl.store(y_row + k, scaled, live)
                tl.store(t_ptr + row[:, None] * y_stride + col + k, square, live)


def _row_stride(x: torch.Tensor) -> int | None:
    """The one stride between ``x``'s rows, or ``None`` when its leading dimensions do not flatten into one."""
    leading = [(size, stride) for size, stride in zip(x.shape[:-1], x.stride()[:-1], strict=True) if size != 1]
    if any(outer != size * inner for (_, outer), (size, inner) in zip(leading, leading[1:], strict=False)):
        return None
    return leading[-1][1] if leading else x.shape[-1]


def _has_rows(x: torch.Tensor, width: int) -> bool:
    """A plain non-empty CUDA tensor of bf16 or fp32 rows of ``width``, 16-byte aligned at a stride of whole 16s (the
    specialization the warmed variants assume)."""
    if not (
        type(x) is torch.Tensor
        and x.is_cuda
        and x.dtype in _DTYPES
        and x.dim() > 0
        and x.shape[-1] == width
        and x.numel() > 0
        and x.stride(-1) == 1
        and x.data_ptr() % 16 == 0
    ):
        return False
    stride = _row_stride(x)
    return stride is not None and stride % 16 == 0


def supports_unweighted_rms_norm(x: torch.Tensor) -> bool:
    """A contiguous head-norm input: bf16 or fp32 rows of 128."""
    return _has_rows(x, _HEAD_WIDTH) and x.is_contiguous()


def supports_concat_unweighted_rms_norm(x: torch.Tensor, m: torch.Tensor, dtype: torch.dtype) -> bool:
    """Two fp32 inputs of one shape on one device, rows a multiple of 128 wide, normalized into bf16 or fp32."""
    width = x.shape[-1] if x.dim() > 0 else 0
    return (
        dtype in _DTYPES
        and width % _CHUNK == 0
        and x.shape == m.shape
        and x.device == m.device
        and x.dtype == m.dtype == torch.float32
        and _has_rows(x, width)
        and _has_rows(m, width)
    )


def _reference(x: torch.Tensor, eps: float) -> torch.Tensor:
    h = x.float()
    return (h * torch.rsqrt(h.square().mean(-1, keepdim=True) + eps)).to(x.dtype)


def _concat_reference(x: torch.Tensor, m: torch.Tensor, eps: float, dtype: torch.dtype) -> torch.Tensor:
    return torch.cat([_reference(x, eps), _reference(m, eps)], dim=-1).to(dtype)


def _launch(x, grad, out, inv_rms, eps, square_term=None) -> None:
    width = x.shape[-1]
    rows = x.numel() // width
    # Rows per program: 16 head rows; one wide row, whose chunks already keep every lane busy.
    block = max(1, 2048 // width)
    grad_stride = 0 if grad is None else _row_stride(grad)
    # ATen's mean scales by outputs / inputs, each rounded to fp32; its backward divides by the width as a reciprocal.
    scale = np.float32(rows) / np.float32(rows * width) if grad is None else np.float32(1) / np.float32(width)
    with torch.cuda.device(x.device):
        _norm[(triton.cdiv(rows, block),)](
            x,
            _row_stride(x),
            grad,
            grad_stride,
            out,
            square_term,
            _row_stride(out),
            inv_rms,
            rows,
            eps,
            float(scale),
            WIDTH=width,
            ROWS=block,
            enable_fp_fusion=False,
        )


class UnweightedRMSNorm(torch.autograd.Function):
    """``x * rsqrt(mean(x ** 2, -1) + eps)`` in fp32, returned in ``x``'s dtype; saves ``x`` and one fp32 per row."""

    @staticmethod
    def forward(ctx, x, eps):
        out = torch.empty_like(x)
        inv_rms = torch.empty(x.shape[:-1], dtype=torch.float32, device=x.device)
        _launch(x, None, out, inv_rms, eps)
        ctx.save_for_backward(x, inv_rms)
        ctx.eps = eps
        return out

    @staticmethod
    def backward(ctx, grad):
        x, inv_rms = ctx.saved_tensors
        grad = grad.contiguous()
        # A double backward differentiates the eager graph; saved-tensor hooks can hand back a repacked input.
        if (
            torch.is_grad_enabled()
            or torch.compiler.is_compiling()
            or grad.dtype != x.dtype
            or not supports_unweighted_rms_norm(x)
            or not supports_unweighted_rms_norm(grad)
        ):
            create_graph = torch.is_grad_enabled()
            with torch.enable_grad():
                (dx,) = torch.autograd.grad(_reference(x, ctx.eps), x, grad, create_graph=create_graph)
            return dx, None
        dx = torch.empty_like(x)
        _launch(x, grad, dx, inv_rms, ctx.eps)
        return dx, None


class ConcatUnweightedRMSNorm(torch.autograd.Function):
    """``cat([norm(x), norm(m)], -1).to(dtype)`` for two fp32 inputs, each passed twice; saves both inputs and one fp32
    per row each. Each input's gradient returns as the eager graph's two terms, one per slot, which autograd adds to
    the input's other gradients in slot order, as it adds the eager norm's multiply and then its square."""

    @staticmethod
    def forward(ctx, x, x_again, m, m_again, eps, dtype):
        width = x.shape[-1]
        out = torch.empty(*x.shape[:-1], 2 * width, dtype=dtype, device=x.device)
        inv_rms = torch.empty(2, *x.shape[:-1], dtype=torch.float32, device=x.device)
        for inputs, half, rows_rms in zip((x, m), out.split(width, dim=-1), inv_rms, strict=True):
            _launch(inputs, None, half, rows_rms, eps)
        ctx.save_for_backward(x, m, inv_rms)
        ctx.eps = eps
        return out

    @staticmethod
    def backward(ctx, grad):
        x, m, inv_rms = ctx.saved_tensors
        grad = grad.contiguous()
        if (
            torch.is_grad_enabled()
            or torch.compiler.is_compiling()
            or not supports_concat_unweighted_rms_norm(x, m, grad.dtype)
            or grad.shape[:-1] != x.shape[:-1]
            or not _has_rows(grad, 2 * x.shape[-1])
        ):
            create_graph = torch.is_grad_enabled()
            with torch.enable_grad():
                out = _concat_reference(x, m, ctx.eps, grad.dtype)
                dx, dm = torch.autograd.grad(out, (x, m), grad, create_graph=create_graph)
            return dx, None, dm, None, None, None
        grads = []
        for inputs, half, rows_rms in zip((x, m), grad.split(x.shape[-1], dim=-1), inv_rms, strict=True):
            # Contiguous like the eager graph's, whatever the message's stride.
            scaled, square = (torch.empty(inputs.shape, dtype=inputs.dtype, device=inputs.device) for _ in range(2))
            _launch(inputs, half, scaled, rows_rms, ctx.eps, square)
            grads += [scaled, square]
        return *grads, None, None


def concat_unweighted_rms_norm(x: torch.Tensor, m: torch.Tensor, eps: float, dtype: torch.dtype) -> torch.Tensor:
    """:class:`ConcatUnweightedRMSNorm` with each input in both of its slots."""
    return ConcatUnweightedRMSNorm.apply(x, x, m, m, eps, dtype)


def warm_unweighted_rms_norm(device: torch.device) -> None:
    """Compile both head-norm directions for every input dtype."""
    with torch.cuda.device(device), torch.inference_mode(False), torch.enable_grad():
        for dtype in _DTYPES:
            x = torch.ones(3, _HEAD_WIDTH, dtype=dtype, device=device, requires_grad=True)
            out = UnweightedRMSNorm.apply(x, 1e-6)
            torch.autograd.grad(out, x, torch.ones_like(out))


def warm_concat_unweighted_rms_norm(width: int, device: torch.device) -> None:
    """Compile both concatenated directions at ``width`` for every output dtype; a width the kernel cannot run compiles
    nothing."""
    if width % _CHUNK:
        return
    with torch.cuda.device(device), torch.inference_mode(False), torch.enable_grad():
        x = torch.ones(3, width, dtype=torch.float32, device=device, requires_grad=True)
        for dtype in _DTYPES:
            out = concat_unweighted_rms_norm(x, x, 1e-6, dtype)
            torch.autograd.grad(out, x, torch.ones_like(out))
