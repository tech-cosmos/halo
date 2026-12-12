"""Unweighted fp32 RMSNorm for residual stacks with a single use of the input.

Both reductions stay in ATen. The final gradient combines two terms before returning to autograd, so an
input with another consumer could accumulate its gradients in a different order.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import add_rn

_TILE = 256


@triton.jit(do_not_specialize_on_alignment=["x_ptr", "grad_ptr"])
def _input_gradient_kernel(x_ptr, grad_ptr, inv_ptr, dmean_ptr, out_ptr, WIDTH: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * TILE + tl.arange(0, TILE)
    offsets = row * WIDTH + cols
    x = tl.load(x_ptr + offsets, cols < WIDTH, 0.0)
    grad = tl.load(grad_ptr + offsets, cols < WIDTH, 0.0)
    inv = tl.load(inv_ptr + row)
    # ATen divides by a scalar via multiplication by the rounded reciprocal.
    dsquare = tl.load(dmean_ptr + row) * (1.0 / WIDTH)
    dx = add_rn(grad * inv, dsquare * (2.0 * x))
    tl.store(out_ptr + offsets, dx, cols < WIDTH)


def _input_gradient(x, grad, inv, dmean):
    width = x.shape[-1]
    out = torch.empty_like(x)
    grid = (x.numel() // width, triton.cdiv(width, _TILE))
    _input_gradient_kernel[grid](x, grad.contiguous(), inv, dmean, out, width, _TILE, enable_fp_fusion=False)
    return out


def warm_residual_rms_norm(width: int, device: torch.device) -> None:
    """Compile the input gradient for this width. Row count changes only the grid."""
    x = torch.ones(1, width, device=device, dtype=torch.float32)
    _input_gradient(x, x, x, x)


class ResidualRMSNorm(torch.autograd.Function):
    """Normalize a contiguous fp32 residual stack after its width has been warmed."""

    @staticmethod
    def forward(ctx, x, eps):
        inv = torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
        ctx.save_for_backward(x, inv)
        ctx.eps = eps
        return x * inv

    @staticmethod
    def backward(ctx, grad):
        x, inv = ctx.saved_tensors
        if torch.is_grad_enabled():
            # Rebuild the graph for higher derivatives, including the dependence of inv on x.
            y = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + ctx.eps)
            return torch.autograd.grad(y, x, grad, create_graph=True)[0], None
        dinv = (grad * x).sum(-1, keepdim=True)
        dmean = dinv * -0.5 * inv.pow(3)
        return _input_gradient(x, grad, inv, dmean), None
