#!/usr/bin/env python
"""Inkling 2's block attention residual at Inkling-2-Small's width (4608), over the eight finished blocks of the final
residual, 8,192 tokens, one and three queries: the toolkit's matmul forward matches upstream's residual, which
transformers 5.24 runs as the eager attention, and peaks no higher in its forward and backward."""

import time
from types import SimpleNamespace
from unittest import mock

import torch
from transformers.models.inkling2.modeling_inkling2 import Inkling2BlockAttentionResidual
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopMessageGate

from halo.kernels.message_gate import MessageGateMix, supports_message_gate_layout, warm_message_gate
from halo.models.families.inkling2 import (
    UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD,
    _block_attention_residual_forward,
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
    record_check(checks, "message_gate", lambda: check_message_gate(2304))
    record_check(checks, "message_gate_odd_width", lambda: check_message_gate(257))
    return {"checks": checks}


if __name__ == "__main__":
    run()
