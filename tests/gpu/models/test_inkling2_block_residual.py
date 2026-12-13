#!/usr/bin/env python
"""Inkling 2's block attention residual at Inkling-2-Small's width (4608), over the eight finished blocks of the final
residual, 8,192 tokens, one and three queries: the toolkit's matmul forward matches upstream's residual, which
transformers 5.24 runs as the eager attention, and peaks no higher in its forward and backward. The warmed residual
kernel matches the matmuls, Inkling-2-Mini's message slices included, and gives way to them where it cannot run."""

import time
from types import SimpleNamespace
from unittest import mock

import torch
from torch.utils.checkpoint import checkpoint
from transformers.models.inkling2.modeling_inkling2 import Inkling2BlockAttentionResidual
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopMessageGate

from halo.kernels.block_attention_residual import _residual, supports_block_residual_layout
from halo.kernels.message_gate import MessageGateMix, supports_message_gate_layout, warm_message_gate
from halo.models.families.inkling2 import (
    UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD,
    _attend_blocks,
    _block_attention_residual_forward,
    _warm_block_residuals,
    apply_inkling2_patches,
)
from halo.models.kernel_warmups import warm_registered_kernels
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"
HIDDEN, BLOCKS, TOKENS = 4608, 8, 8192


def _scored(forward, module, block_states, partial, probe):
    """``(outputs, input gradients, seconds, peak GiB above the inputs)`` of one forward and backward."""
    block_states.grad = partial.grad = None
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    start = time.perf_counter()
    outputs = torch.stack(forward(module, block_states, partial))
    (outputs * probe).sum().backward()
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    peak = (torch.cuda.max_memory_allocated() - base) / 2**30
    return outputs.detach(), (block_states.grad.float(), partial.grad.clone()), seconds, peak


def check_matches_upstream_in_no_more_memory(num_queries: int) -> None:
    config = SimpleNamespace(hidden_size=HIDDEN, _attn_implementation="eager")
    module = Inkling2BlockAttentionResidual(config, num_queries=num_queries).to(DEV)
    generator = torch.Generator(device=DEV).manual_seed(num_queries)
    torch.nn.init.normal_(module.query, std=1.0, generator=generator)
    # The decoder hands the finished blocks in the run dtype and the partial block in fp32.
    block_states = torch.randn(
        1, TOKENS, BLOCKS, HIDDEN, device=DEV, dtype=torch.bfloat16, generator=generator
    ).requires_grad_()
    partial = torch.randn(1, TOKENS, HIDDEN, device=DEV, generator=generator).requires_grad_()
    probe = torch.randn(num_queries, 1, TOKENS, HIDDEN, device=DEV, generator=generator)
    runs = {}
    for name, forward in (
        ("upstream", UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD),
        ("toolkit", _block_attention_residual_forward),
    ):
        _scored(forward, module, block_states, partial, probe)
        runs[name] = _scored(forward, module, block_states, partial, probe)
    upstream, toolkit = runs["upstream"], runs["toolkit"]
    log(
        f"  {num_queries} queries, {TOKENS:,} tokens fwd+bwd: upstream {upstream[2] * 1e3:.1f} ms / {upstream[3]:.2f} "
        f"GiB peak, toolkit {toolkit[2] * 1e3:.1f} ms / {toolkit[3]:.2f} GiB peak"
    )
    torch.testing.assert_close(toolkit[0], upstream[0], rtol=1e-4, atol=1e-4)
    # The block states' gradient is bf16: the two fp32 sums round to neighbouring values.
    torch.testing.assert_close(toolkit[1][0], upstream[1][0], rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(toolkit[1][1], upstream[1][1], rtol=1e-4, atol=1e-4)
    assert toolkit[3] <= upstream[3], f"the toolkit residual peaks at {toolkit[3]:.2f} GiB, upstream {upstream[3]:.2f}"


def _residual_variants() -> int:
    return sum(len(caches[0]) for caches in _residual.device_caches.values())


def check_kernel_matches_matmuls(width: int, blocks: int, num_queries: int, state_dtype, partial_dtype) -> None:
    """The kernel against the matmul path on the same inputs: outputs, the gradients of the block states, the partial
    state and, when they train, the queries, over a strided slice of a larger stack as the message residual reads it.
    The warmed module compiles no new variant."""
    config = SimpleNamespace(hidden_size=width, _attn_implementation="eager")
    module = Inkling2BlockAttentionResidual(config, num_queries=num_queries).to(DEV)
    generator = torch.Generator(device=DEV).manual_seed(width + blocks + num_queries)
    stack = 3 * torch.randn(2, 1031, blocks + 2, width, device=DEV, generator=generator)
    block_states = stack.to(state_dtype)[:, :, 2:].detach().requires_grad_()
    partial = (3 * torch.randn(2, 1031, width, device=DEV, generator=generator)).to(partial_dtype).requires_grad_()
    queries = torch.randn(num_queries, width, device=DEV, generator=generator)
    probe = torch.randn(2, 1031, num_queries, width, device=DEV, generator=generator)
    assert supports_block_residual_layout(block_states, partial, queries)
    assert not supports_block_residual_layout(block_states, partial, queries.bfloat16())
    assert not supports_block_residual_layout(block_states.cpu(), partial.cpu(), queries.cpu())

    def values(kernel: bool, trains_queries: bool):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        inputs = (block_states, partial, queries.requires_grad_(trains_queries))
        out = _attend_blocks(module, *inputs)
        assert ("BlockAttentionResidualBackward" in type(out.grad_fn).__name__) == kernel
        grads = torch.autograd.grad(out, inputs if trains_queries else inputs[:2], probe)
        peak = (torch.cuda.max_memory_allocated() - base) / 2**30
        return out.detach(), *grads, peak

    def close(actual, expected):
        assert actual.dtype == expected.dtype, f"the kernel returns {actual.dtype}, the matmuls {expected.dtype}"
        # Two fp32 sums rounded to bf16 land at most an ulp or two apart.
        tolerance = (8e-3, 1e-3) if actual.dtype == torch.bfloat16 else (1e-4, 1e-4)
        torch.testing.assert_close(actual.float(), expected.float(), rtol=tolerance[0], atol=tolerance[1])

    for trains_queries in (True, False):
        module.block_residual_layout = None
        eager = values(False, trains_queries)
        _warm_block_residuals(module)
        variants = _residual_variants()
        fused = values(True, trains_queries)
        assert _residual_variants() == variants, "a warmed residual compiled a new kernel variant"
        log(
            f"  width {width}, {blocks} blocks, {num_queries} queries, queries train {trains_queries}: peak "
            f"{fused[-1]:.3f} GiB vs {eager[-1]:.3f}"
        )
        for actual, expected in zip(fused[:-1], eager[:-1], strict=True):
            close(actual, expected)
        assert fused[-1] <= eager[-1], f"the kernel peaks at {fused[-1]:.3f} GiB, the matmuls at {eager[-1]:.3f}"
    with mock.patch.object(torch.compiler, "is_compiling", return_value=True):
        values(False, False)


def check_kernel_fallbacks(width: int) -> None:
    """A double backward through the kernel matches the matmuls' to second order; autocast, no finished block and
    sixteen take the matmuls; a reentrant checkpoint recomputes the kernel to the same gradients."""
    config = SimpleNamespace(hidden_size=width, _attn_implementation="eager")
    module = Inkling2BlockAttentionResidual(config, num_queries=4).to(DEV)
    generator = torch.Generator(device=DEV).manual_seed(width)
    block_states = (3 * torch.randn(2, 67, 3, width, device=DEV, generator=generator)).bfloat16().requires_grad_()
    partial = (3 * torch.randn(2, 67, width, device=DEV, generator=generator)).requires_grad_()
    queries = torch.randn(4, width, device=DEV, generator=generator).requires_grad_()
    probe = torch.randn(2, 67, 4, width, device=DEV, generator=generator)
    inputs = (block_states, partial, queries)

    def derivatives(kernel: bool):
        module.block_residual_layout = None
        if kernel:
            _warm_block_residuals(module)
        out = _attend_blocks(module, *inputs)
        assert ("BlockAttentionResidualBackward" in type(out.grad_fn).__name__) == kernel
        first = torch.autograd.grad(out, inputs, probe, create_graph=True)
        second = torch.autograd.grad(sum((g.float() * g.float()).sum() for g in first), inputs)
        return *first, *second

    for actual, expected in zip(derivatives(True), derivatives(False), strict=True):
        assert actual.dtype == expected.dtype
        torch.testing.assert_close(actual.float(), expected.float(), rtol=2e-2, atol=2e-3)

    with torch.autocast(DEV, dtype=torch.bfloat16):
        out = _attend_blocks(module, *inputs)
    assert "BlockAttentionResidualBackward" not in type(out.grad_fn).__name__
    for states in (block_states[:, :, :0], torch.zeros(2, 67, 16, width, device=DEV, requires_grad=True)):
        out = _attend_blocks(module, states, partial, queries)
        assert "BlockAttentionResidualBackward" not in type(out.grad_fn).__name__

    def attend(states, part):
        return _attend_blocks(module, states, part, queries)

    def gradients(out):
        for tensor in inputs:
            tensor.grad = None
        out.backward(probe)
        return [tensor.grad for tensor in inputs]

    plain = gradients(attend(block_states, partial))
    recomputed = gradients(checkpoint(attend, block_states, partial, use_reentrant=True))
    for actual, expected in zip(recomputed, plain, strict=True):
        assert torch.equal(actual, expected)


def check_message_gate(width: int) -> None:
    """Compare both warmed strides, a skipped layout and repacked saved tensors against eager."""
    apply_inkling2_patches()
    config = SimpleNamespace(hidden_size=width, loop_gate_rank=64, rms_norm_eps=1e-6)
    gate = Inkling2LoopMessageGate(config).to(DEV, torch.bfloat16)
    x = torch.randn(2, 31, width, device=DEV)
    x[..., ::2] = 0.0
    x.requires_grad_()
    stack = torch.randn(2, 31, 4, width, device=DEV)
    stack[..., ::2] = -0.0
    message = stack[:, :, 1]
    probe = torch.randn(2, width, 31, device=DEV).transpose(1, 2)
    probe[..., ::3] = 0.0
    # The projection backward can erase a signed zero, so check both incoming gradients.
    projections = []
    for projection in (gate.forget_gate_proj, gate.message_gate_proj):
        projection.register_forward_hook(lambda module, args, out: projections.append(out))

    def values(m, fused):
        y = gate(x, m)
        assert ("MessageGateMixBackward" in type(y.grad_fn).__name__) == fused
        inputs = (x, m, *projections, *gate.parameters())
        projections.clear()
        return (y, *torch.autograd.grad(y, inputs, probe))

    def compare(reference, actual):
        for expected, result in zip(reference, actual, strict=True):
            # An equality comparison alone misses a lost sign bit on a zero gradient.
            assert torch.equal(expected.contiguous().view(torch.uint8), result.contiguous().view(torch.uint8))

    messages = (message, message.contiguous(), stack[:, :, :2].flatten(2)[..., ::2])
    eager = [values(m.requires_grad_(), False) for m in messages]
    with torch.inference_mode():
        warm_message_gate(width, x.device)
    warm_registered_kernels(gate)
    with mock.patch.object(torch.compiler, "is_compiling", return_value=True):
        compare(eager[0], values(message, False))
    for m, reference in zip(messages, eager, strict=True):
        compare(reference, values(m, m.stride(-1) == 1))
    with torch.autograd.graph.saved_tensors_hooks(torch.Tensor.contiguous, lambda t: t):
        compare(eager[0], values(message, True))

    f, g = (torch.randn_like(x, dtype=torch.bfloat16, requires_grad=True) for _ in range(2))
    inputs = (x, message, f, g)
    assert supports_message_gate_layout(*inputs)
    assert not supports_message_gate_layout(x.bfloat16(), message, f, g)
    assert not supports_message_gate_layout(x, message.bfloat16(), f, g)
    assert not supports_message_gate_layout(x, message, f.cpu(), g)
    assert not supports_message_gate_layout(*(t.cpu() for t in inputs))

    def derivatives(y):
        first = torch.autograd.grad(y, inputs, probe, create_graph=True)
        # The PyTorch backward keeps the dependence of the residual gradients on the gates.
        second = torch.autograd.grad(first[:2], (f, g), (probe, probe))
        return (*first, *second)

    reference = (1 - f.float().tanh()) * x + g.float().tanh() * message
    for dy in (probe.bfloat16(), probe[:1]):
        expected = torch.autograd.grad(reference, inputs, dy.float().expand_as(x), retain_graph=True)
        with torch.no_grad():
            compare(expected, MessageGateMix.backward(SimpleNamespace(saved_tensors=inputs), dy))
    compare(derivatives(reference), derivatives(MessageGateMix.apply(*inputs)))


@gpu_test_main(exact_world_size=1, prefix="inkling2_block_residual", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "one_query", lambda: check_matches_upstream_in_no_more_memory(1))
    record_check(checks, "three_queries", lambda: check_matches_upstream_in_no_more_memory(3))
    bf16, fp32 = torch.bfloat16, torch.float32
    record_check(checks, "kernel_mini", lambda: check_kernel_matches_matmuls(2304, 4, 1, bf16, fp32))
    record_check(checks, "kernel_mini_message", lambda: check_kernel_matches_matmuls(2304, 1, 4, bf16, bf16))
    record_check(checks, "kernel_small", lambda: check_kernel_matches_matmuls(4608, 8, 3, bf16, bf16))
    record_check(checks, "kernel_fp32", lambda: check_kernel_matches_matmuls(2304, 3, 1, fp32, fp32))
    record_check(checks, "kernel_odd_width", lambda: check_kernel_matches_matmuls(257, 2, 1, fp32, bf16))
    record_check(checks, "kernel_sixteen_states", lambda: check_kernel_matches_matmuls(2304, 15, 1, bf16, fp32))
    record_check(checks, "kernel_fallbacks", lambda: check_kernel_fallbacks(2304))
    record_check(checks, "message_gate", lambda: check_message_gate(2304))
    record_check(checks, "message_gate_odd_width", lambda: check_message_gate(257))
    return {"checks": checks}


if __name__ == "__main__":
    run()
