"""Mix an fp32 residual with one message from a stack using two bf16 gate projections."""

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import add_rn, fma_rn, tanh

_TILE = 512


@triton.jit(do_not_specialize_on_alignment=["x_ptr", "m_ptr", "f_ptr", "g_ptr", "dy_ptr"])
def _mix(
    x_ptr,
    m_ptr,
    f_ptr,
    g_ptr,
    y_ptr,
    dy_ptr,
    dx_ptr,
    dm_ptr,
    df_ptr,
    dg_ptr,
    WIDTH: tl.constexpr,
    STRIDE: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    index = row * WIDTH + col
    mask = col < WIDTH
    x = tl.load(x_ptr + index, mask, 0.0)
    m = tl.load(m_ptr + row * STRIDE + col, mask, 0.0)
    f = tanh(tl.load(f_ptr + index, mask, 0.0).to(tl.float32))
    g = tanh(tl.load(g_ptr + index, mask, 0.0).to(tl.float32))
    if dy_ptr is None:
        tl.store(y_ptr + index, add_rn((1.0 - f) * x, g * m), mask)
    else:
        dy = tl.load(dy_ptr + index, mask, 0.0)
        tl.store(dx_ptr + index, dy * (1.0 - f), mask)
        tl.store(dm_ptr + index, dy * g, mask)
        # Subtracting from zero loses the sign of ATen's negation at +0.
        neg_bits = (dy * x).to(tl.int32, bitcast=True) ^ (-2147483648)
        tl.store(df_ptr + index, neg_bits.to(tl.float32, bitcast=True) * fma_rn(-f, f, 1.0), mask)
        tl.store(dg_ptr + index, (dy * m) * fma_rn(-g, g, 1.0), mask)


class MessageGateMix(torch.autograd.Function):
    """The projection outputs stay in bf16 until the kernel computes both gates in fp32."""

    @staticmethod
    def forward(ctx, x, m, f, g):
        y = torch.empty_like(x)
        width = x.shape[-1]
        ctx.grid = (x.numel() // width, triton.cdiv(width, _TILE))
        ctx.layout = (width, m.stride(-2), _TILE)
        ctx.save_for_backward(x, m, f, g)
        _mix[ctx.grid](x, m, f, g, y, None, None, None, None, None, *ctx.layout, enable_fp_fusion=False)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, m, f, g = ctx.saved_tensors
        if torch.is_grad_enabled():
            u, v = f.float().tanh(), g.float().tanh()
            return (
                dy * (1 - u),
                dy * v,
                torch.ops.aten.tanh_backward(-(dy * x), u).to(f.dtype),
                torch.ops.aten.tanh_backward(dy * m, v).to(g.dtype),
            )
        grads = torch.empty_like(x), torch.empty_like(x), torch.empty_like(f), torch.empty_like(g)
        _mix[ctx.grid](x, m, f, g, None, dy.contiguous(), *grads, *ctx.layout, enable_fp_fusion=False)
        return grads


def warm_message_gate(width: int, device: torch.device) -> None:
    """Compile both directions for a contiguous message and a view into the four messages."""
    x = torch.zeros(1, 2, width, dtype=torch.float32, device=device, requires_grad=True)
    f = torch.zeros_like(x, dtype=torch.bfloat16)
    for stride in (width, 4 * width):
        m = torch.zeros(1, 2, stride, dtype=x.dtype, device=device)[..., :width]
        y = MessageGateMix.apply(x, m, f, f)
        torch.autograd.grad(y, x, torch.ones_like(y))
