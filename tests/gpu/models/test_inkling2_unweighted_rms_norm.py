#!/usr/bin/env python
"""Inkling 2's unweighted RMS norms: once warmed, the per-head kernel matches upstream's eager forward and its autograd
gradient bit for bit at the query and value shapes, in fp32 and bf16, on heavy-tailed rows, compiles no new variant,
and gives way to the eager graph where it cannot run (double backward, strided input, other widths, compile). The
message gate's input, two norms concatenated in the gate's dtype, does the same at Inkling-2-Mini's width."""

from types import SimpleNamespace
from unittest import mock

import torch
from torch.utils.checkpoint import checkpoint
from transformers.models.inkling2.modeling_inkling2 import Inkling2UnweightedRMSNorm
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopMessageGate,
    Inkling2LoopUnweightedRMSNorm,
)

from halo.kernels.unweighted_rms_norm import _norm, concat_unweighted_rms_norm, warm_concat_unweighted_rms_norm
from halo.models.families.inkling2 import _warm_unweighted_rms_norms, apply_inkling2_patches
from halo.models.kernel_warmups import warm_registered_kernels
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"


def _variants() -> int:
    return sum(len(caches[0]) for caches in _norm.device_caches.values())


def _rows(shape, dtype, seed: int) -> torch.Tensor:
    generator = torch.Generator(device=DEV).manual_seed(seed)
    x = torch.randn(*shape, device=DEV, generator=generator)
    x = x * torch.exp(2 * torch.randn(*shape, device=DEV, generator=generator))
    return x.to(dtype).requires_grad_()


def _forward_backward(forward, x, probe):
    out = forward(x)
    (dx,) = torch.autograd.grad(out.transpose(1, 2), x, probe)
    return out, dx


def check_bitwise(norm_class, shape, dtype) -> None:
    """Output and input gradient equal upstream's bit for bit; the warmed norm compiles nothing new."""
    norm = norm_class(eps=1e-6).to(DEV)
    upstream = type(norm).forward.__wrapped__
    x = _rows(shape, dtype, sum(shape))
    probe = torch.randn(shape[0], shape[2], shape[1], shape[3], device=DEV).to(dtype)
    norm.unweighted_rms_device = None
    expected = _forward_backward(lambda t: upstream(norm, t), x, probe)
    _warm_unweighted_rms_norms(norm)
    variants = _variants()
    out = norm(x)
    assert "UnweightedRMSNormBackward" in type(out.grad_fn).__name__, type(out.grad_fn).__name__
    actual = _forward_backward(norm, x, probe)
    assert _variants() == variants, "a warmed norm compiled a new kernel variant"
    for got, want in zip(actual, expected, strict=True):
        assert got.dtype == want.dtype
        mismatched = int((got != want).sum())
        assert mismatched == 0, f"{mismatched} of {got.numel()} values differ from upstream's"
    log(f"  {norm_class.__name__} {tuple(shape)} {dtype}: output and gradient bitwise")


def check_fallbacks() -> None:
    """A double backward, a strided input, another width and a compiled forward take the eager graph; a reentrant
    checkpoint recomputes the kernel to the same gradient. The double backward's first order is bitwise; its second
    order sums more terms, in the order the engine meets them."""
    norm = Inkling2UnweightedRMSNorm(eps=1e-6).to(DEV)
    upstream = type(norm).forward.__wrapped__
    _warm_unweighted_rms_norms(norm)
    generator = torch.Generator(device=DEV).manual_seed(7)
    x = torch.randn(2, 67, 8, 128, device=DEV, generator=generator).requires_grad_()
    probe = torch.randn(2, 67, 8, 128, device=DEV, generator=generator)

    def derivatives(forward):
        (first,) = torch.autograd.grad(forward(x), x, probe, create_graph=True)
        (second,) = torch.autograd.grad((first * first).sum(), x)
        return first, second

    (first, second), (first_eager, second_eager) = derivatives(norm), derivatives(lambda t: upstream(norm, t))
    assert torch.equal(first, first_eager)
    torch.testing.assert_close(second, second_eager, rtol=1e-4, atol=1e-4)

    for inputs in (x.transpose(1, 2), _rows((2, 67, 8, 64), torch.float32, 8)):
        assert "UnweightedRMSNormBackward" not in type(norm(inputs).grad_fn).__name__
    with mock.patch.object(torch.compiler, "is_compiling", return_value=True):
        assert "UnweightedRMSNormBackward" not in type(norm(x).grad_fn).__name__

    def gradient(out):
        x.grad = None
        out.backward(probe)
        return x.grad

    plain = gradient(norm(x))
    assert torch.equal(gradient(checkpoint(norm, x, use_reentrant=True)), plain)


def _same_bits(actual, expected) -> None:
    for got, want in zip(actual, expected, strict=True):
        assert got.dtype == want.dtype and got.shape == want.shape
        # An equality comparison alone misses a lost sign bit on a zero.
        mismatched = int((got.contiguous().view(torch.uint8) != want.contiguous().view(torch.uint8)).sum())
        assert mismatched == 0, f"{mismatched} bytes of {got.numel()} values differ from upstream's"


def check_concat_bitwise(shape, dtype) -> None:
    """Two norms concatenated in ``dtype``, the second input one message of a four-message stack: output and both
    gradients equal upstream's bit for bit, and the warmed kernel compiles nothing new."""
    norm = Inkling2LoopUnweightedRMSNorm(eps=1e-6).to(DEV)
    upstream = type(norm).forward.__wrapped__
    width = shape[-1]
    x = _rows(shape, torch.float32, 1)
    stack = _rows((*shape[:-1], 4, width), torch.float32, 2)
    stack.data[..., ::2] = -0.0
    probe = torch.randn(*shape[:-1], 2 * width, device=DEV).to(dtype)
    probe[..., ::3] = 0.0

    def run(concat):
        out = concat(x, stack[..., 3, :])
        return (out, *torch.autograd.grad(out, (x, stack), probe))

    expected = run(lambda h, m: torch.cat([upstream(norm, h), upstream(norm, m)], dim=-1).to(dtype))
    warm_concat_unweighted_rms_norm(width, torch.device(DEV))
    variants = _variants()
    actual = run(lambda h, m: concat_unweighted_rms_norm(h, m, 1e-6, dtype))
    assert _variants() == variants, "a warmed concatenated norm compiled a new kernel variant"
    _same_bits(actual, expected)
    log(f"  concatenated {tuple(shape)} -> {dtype}: output and both gradients bitwise")


def _graph_names(out: torch.Tensor) -> set[str]:
    seen, stack = set(), [out.grad_fn]
    while stack:
        node = stack.pop()
        if node is not None and node not in seen:
            seen.add(node)
            stack.extend(next_node for next_node, _ in node.next_functions)
    return {type(node).__name__ for node in seen}


def check_message_gate_input(width: int) -> None:
    """The warmed message gate normalizes its input through the concatenated kernel and matches its eager self bit for
    bit; under compile it keeps the eager graph."""
    config = SimpleNamespace(hidden_size=width, loop_gate_rank=64, rms_norm_eps=1e-6)
    gate = Inkling2LoopMessageGate(config).to(DEV, torch.bfloat16)
    x = _rows((2, 67, width), torch.float32, 3)
    stack = _rows((2, 67, 4, width), torch.float32, 4)
    probe = torch.randn(2, 67, width, device=DEV)

    def run():
        y = gate(x, stack[:, :, 1])
        return y, (y, *torch.autograd.grad(y, (x, stack, *gate.parameters()), probe))

    eager_out, expected = run()
    assert "ConcatUnweightedRMSNormBackward" not in _graph_names(eager_out)
    warm_registered_kernels(gate)
    fused_out, actual = run()
    assert "ConcatUnweightedRMSNormBackward" in _graph_names(fused_out)
    _same_bits(actual, expected)
    with mock.patch.object(torch.compiler, "is_compiling", return_value=True):
        assert "ConcatUnweightedRMSNormBackward" not in _graph_names(gate(x, stack[:, :, 1]))


@gpu_test_main(exact_world_size=1, prefix="inkling2_unweighted_rms_norm", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    checks: dict[str, bool] = {}
    bf16, fp32 = torch.bfloat16, torch.float32
    record_check(checks, "query_fp32", lambda: check_bitwise(Inkling2UnweightedRMSNorm, (16, 1024, 24, 128), fp32))
    record_check(checks, "value_fp32", lambda: check_bitwise(Inkling2UnweightedRMSNorm, (5, 4096, 8, 128), fp32))
    record_check(checks, "ragged_bf16", lambda: check_bitwise(Inkling2UnweightedRMSNorm, (3, 77, 24, 128), bf16))
    record_check(checks, "loop_fp32", lambda: check_bitwise(Inkling2LoopUnweightedRMSNorm, (1, 1031, 24, 128), fp32))
    record_check(checks, "fallbacks", check_fallbacks)
    record_check(checks, "concat_mini_bf16", lambda: check_concat_bitwise((16, 1024, 2304), bf16))
    record_check(checks, "concat_ragged_fp32", lambda: check_concat_bitwise((3, 77, 2304), fp32))
    record_check(checks, "message_gate_input", lambda: check_message_gate_input(2304))
    return {"checks": checks}


if __name__ == "__main__":
    run()
