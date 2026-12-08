#!/usr/bin/env python
"""The fused single-tensor rotary is bitwise to transformers' eager Gemma 4 ``apply_rotary_pos_emb``, forward and
gradient, signed zeros included, over the text, head-major and split vision layouts."""

import torch
import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling

from halo.kernels import rotary
from halo.kernels.rotary import apply_rotate_half_rotary
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

# The patch rebinds this module global; the reference is the function transformers ships.
EAGER_ROTARY = gemma4_modeling.apply_rotary_pos_emb
BIT_VIEWS = {torch.bfloat16: torch.int16, torch.float16: torch.int16, torch.float32: torch.int32}


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(BIT_VIEWS[t.dtype])


def _fwd_bwd(fn, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, grad: torch.Tensor, unsqueeze_dim: int):
    x = x.clone().requires_grad_(True)
    out = fn(x, cos, sin, unsqueeze_dim=unsqueeze_dim)
    out.backward(grad)
    return out.detach(), x.grad


def _assert_bitwise(name, x, cos, sin, unsqueeze_dim):
    generator = torch.Generator(device="cuda").manual_seed(x.numel() % 9973)
    grad = torch.randn(x.shape, generator=generator, device="cuda", dtype=torch.float32).to(x.dtype)
    # Exact zeros of both signs in the gradient and the trig tables, where autograd's slice accumulation turns -0
    # into +0.
    grad[..., ::7] = 0.0
    grad[..., 3::11] = -0.0
    eager_out, eager_dx = _fwd_bwd(EAGER_ROTARY, x, cos, sin, grad, unsqueeze_dim)
    fused_out, fused_dx = _fwd_bwd(apply_rotate_half_rotary, x, cos, sin, grad, unsqueeze_dim)
    assert torch.equal(_bits(fused_out), _bits(eager_out)), f"{name}: forward differs"
    assert torch.equal(_bits(fused_dx), _bits(eager_dx)), f"{name}: gradient differs"
    log(f"  {name}: forward and gradient bitwise")


def _trig(shape, dtype, generator):
    cos = torch.randn(shape, generator=generator, device="cuda", dtype=torch.float32).to(dtype)
    sin = torch.randn(shape, generator=generator, device="cuda", dtype=torch.float32).to(dtype)
    cos[..., 5::13] = 0.0
    sin[..., 2::17] = -0.0
    return cos, sin


def test_text_layout_is_bitwise(dtype: torch.dtype, head_dim: int, seq: int):
    """``[B, S, H, D]`` with ``unsqueeze_dim=2``, as Gemma 4's attention calls it on q and k."""
    generator = torch.Generator(device="cuda").manual_seed(head_dim + seq)
    x = torch.randn(2, seq, 3, head_dim, generator=generator, device="cuda", dtype=torch.float32).to(dtype) * 4
    x[..., ::9] = -0.0
    # Pairs of -0 and its +0 partner, where a minus that computes ``0 - x`` loses the sign eager's neg keeps.
    x[..., 1 : head_dim // 2 : 7] = -0.0
    x[..., head_dim // 2 + 1 :: 7] = 0.0
    cos, sin = _trig((2, seq, head_dim), dtype, generator)
    _assert_bitwise(f"text[{dtype}-D{head_dim}-S{seq}]", x, cos, sin, unsqueeze_dim=2)


def test_head_major_layout_is_bitwise():
    """``[B, H, S, D]`` with ``unsqueeze_dim=1``, the other layout the signature serves, from a transposed view."""
    generator = torch.Generator(device="cuda").manual_seed(1)
    x = torch.randn(1, 40, 4, 128, generator=generator, device="cuda").to(torch.bfloat16).transpose(1, 2)
    cos, sin = _trig((1, 40, 128), torch.bfloat16, generator)
    _assert_bitwise("head_major[bf16]", x, cos, sin, unsqueeze_dim=1)


def test_split_vision_parts_are_bitwise():
    """Gemma 4's vision rotary feeds each split of the channels with the matching split of the tables: strided x, cos
    and sin."""
    generator = torch.Generator(device="cuda").manual_seed(2)
    x = torch.randn(1, 64, 2, 72, generator=generator, device="cuda").to(torch.bfloat16)
    cos, sin = _trig((1, 64, 72), torch.bfloat16, generator)
    parts = zip(x.split(36, -1), cos.split(36, -1), sin.split(36, -1), strict=True)
    for part, (x_part, cos_part, sin_part) in enumerate(parts):
        _assert_bitwise(f"vision_part{part}[bf16]", x_part, cos_part, sin_part, unsqueeze_dim=2)


def test_one_compile_serves_every_length():
    """Sequence length and batch change per step and must not select a new binary."""
    kernels = (rotary._rotary_fwd_kernel, rotary._rotary_bwd_kernel)

    def run(seq: int) -> None:
        x = torch.randn(1, seq, 4, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        cos, sin = torch.randn(2, 1, seq, 256, device="cuda", dtype=torch.bfloat16).unbind(0)
        apply_rotate_half_rotary(x, cos, sin, unsqueeze_dim=2).sum().backward()

    run(16)
    warm = [len(kernel.device_caches[torch.cuda.current_device()][0]) for kernel in kernels]
    for seq in (1, 17, 32, 1000, 1024):
        run(seq)
    assert [len(kernel.device_caches[torch.cuda.current_device()][0]) for kernel in kernels] == warm, (
        "a sequence length compiled a new binary"
    )


def test_mismatched_dtypes_are_refused():
    """Eager would promote fp32 tables against bf16 activations, which the kernel's per-product rounding does not
    reproduce."""
    x = torch.randn(1, 8, 2, 64, device="cuda", dtype=torch.bfloat16)
    cos, sin = torch.randn(2, 1, 8, 64, device="cuda").unbind(0)
    try:
        apply_rotate_half_rotary(x, cos, sin, unsqueeze_dim=2)
    except ValueError:
        return
    raise AssertionError("fp32 cos/sin against bf16 x were accepted")


@gpu_test_main(exact_world_size=1, prefix="rotate_half_rotary", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        for head_dim in (256, 512):
            for seq in (1, 1024):
                record_check(
                    checks,
                    f"text_layout_is_bitwise[{dtype}-{head_dim}-{seq}]",
                    lambda: test_text_layout_is_bitwise(dtype, head_dim, seq),
                )
    record_check(checks, "head_major_layout_is_bitwise", test_head_major_layout_is_bitwise)
    record_check(checks, "split_vision_parts_are_bitwise", test_split_vision_parts_are_bitwise)
    record_check(checks, "one_compile_serves_every_length", test_one_compile_serves_every_length)
    record_check(checks, "mismatched_dtypes_are_refused", test_mismatched_dtypes_are_refused)
    return {"checks": checks}


if __name__ == "__main__":
    run()
