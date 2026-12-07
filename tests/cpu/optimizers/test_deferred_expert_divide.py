"""The single-group expert sweep hands a power-of-two divide to AdamWBF16's step instead of a pass over every expert
grad. The weights, the moments and the clip norm must stay bit for bit what ``grad.div_`` then the step gives; any
other divisor, or another optimizer, keeps the in-place divide."""

from types import MethodType, SimpleNamespace

import pytest
import torch
import torch.nn as nn

from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.distributed_trainer import DistributedTrainerMixin


def _named(params: list[nn.Parameter]) -> list[tuple[str, nn.Parameter]]:
    return [(f"p{i}", p) for i, p in enumerate(params)]


def _steps(dtype: torch.dtype, divisor: int, scale: float | None, *, deferred: bool):
    """Three steps over three params, the first two divided (as expert grads) and the third not. 0.3 is inexact in
    bf16, so a scale rounded differently from the in-place path shows."""
    generator = torch.Generator().manual_seed(0)
    base = [torch.randn(33, 65, generator=generator).to(dtype) for _ in range(3)]
    grads = [[torch.randn(33, 65, generator=generator).to(dtype) for _ in range(3)] for _ in range(3)]
    params = [nn.Parameter(t.clone()) for t in base]
    optimizer = AdamWBF16(_named(params), lr=1e-2, weight_decay=0.1, use_triton=False)
    for step_grads in grads:
        for p, g in zip(params, step_grads, strict=True):
            p.grad = g.clone()
        if deferred:
            optimizer.defer_grad_divide(params[:2], divisor)
        else:
            for p in params[:2]:
                p.grad.div_(divisor)
        if scale is not None:
            optimizer.defer_grad_scale(torch.tensor(scale))
        optimizer.step()
    moments = [optimizer.state[p][key] for p in params for key in ("exp_avg", "exp_avg_sq")]
    return [p.detach() for p in params] + moments


@pytest.mark.parametrize("scale", (None, 0.3), ids=("unclipped", "clipped"))
@pytest.mark.parametrize("divisor", (2, 4))
@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float32), ids=("bf16", "fp32"))
def test_a_deferred_divide_steps_as_the_in_place_divide(dtype, divisor, scale):
    in_place = _steps(dtype, divisor, scale, deferred=False)
    deferred = _steps(dtype, divisor, scale, deferred=True)
    for a, b in zip(in_place, deferred, strict=True):
        assert torch.equal(a, b), "the deferred divide changed the step"


def test_a_deferred_divide_applies_once_and_zero_grad_drops_it():
    p = nn.Parameter(torch.zeros(4, dtype=torch.bfloat16))
    optimizer = AdamWBF16([("p", p)], use_triton=False)
    p.grad = torch.ones_like(p)
    optimizer.defer_grad_divide([p], 2)
    optimizer.step()
    assert optimizer._grad_divisors == {}
    optimizer.defer_grad_divide([p], 2)
    optimizer.zero_grad()
    assert optimizer._grad_divisors == {}


def test_a_divide_the_step_cannot_fold_exactly_or_would_lose_is_refused():
    p, stranger = nn.Parameter(torch.zeros(4)), nn.Parameter(torch.zeros(4))
    optimizer = AdamWBF16([("p", p)], use_triton=False)
    with pytest.raises(ValueError, match="power-of-two"):
        optimizer.defer_grad_divide([p], 3)
    with pytest.raises(ValueError, match="does not step"):
        optimizer.defer_grad_divide([stranger], 2)


def _single_group_host(expert: nn.Parameter, *, stage_world_size: int, optimizer) -> SimpleNamespace:
    model = nn.Module()
    model.expert = expert
    host = SimpleNamespace(
        _ep_config=SimpleNamespace(
            sweep_reduces_across_replicas=False,
            runs_post_backward_sweep=True,
            expert_replica_group=None,
            stage_world_size=stage_world_size,
            expert_tp_size=1,
            fp32_grad_reduce=False,
            dispatch_ep_group=None,
        ),
        optimizer=optimizer,
        state=SimpleNamespace(global_step=0),
        _get_sharded_expert_param_ids=lambda: {id(expert)},
        _get_ep_param_ids=lambda: {id(expert)},
        _tp_sharded_plain_param_ids=set,
        _top_level_model=lambda: model,
        _device_mesh=None,
        _fsdp_wrapped=False,
        _pp_chain_group=None,
    )
    host._classify_deferred_params = MethodType(DistributedTrainerMixin._classify_deferred_params, host)
    host._bucket_grad_shards = MethodType(DistributedTrainerMixin._bucket_grad_shards, host)
    return host


def _expert(seed: int = 0) -> nn.Parameter:
    generator = torch.Generator().manual_seed(seed)
    expert = nn.Parameter(torch.zeros(8, 16, dtype=torch.bfloat16))
    expert.grad = torch.randn(8, 16, generator=generator).to(torch.bfloat16)
    return expert


def test_the_sweep_hands_a_power_of_two_divide_to_adamw_bf16_and_the_norm_matches_the_divided_grads():
    expert = _expert()
    undivided = expert.grad.clone()
    optimizer = AdamWBF16([("expert", expert)], use_triton=False)
    host = _single_group_host(expert, stage_world_size=2, optimizer=SimpleNamespace(optimizer=optimizer))

    DistributedTrainerMixin._run_deferred_grad_sweep(host)

    assert torch.equal(expert.grad, undivided), "the folded divide must leave the grad for the step"
    assert optimizer._grad_divisors == {id(expert): 2}
    deferred_norm = DistributedTrainerMixin._compute_global_grad_norm(host, [expert])

    divided = _expert()
    divided_host = _single_group_host(divided, stage_world_size=2, optimizer=None)
    DistributedTrainerMixin._run_deferred_grad_sweep(divided_host)
    assert torch.equal(divided.grad, undivided / 2)
    assert torch.equal(deferred_norm, DistributedTrainerMixin._compute_global_grad_norm(divided_host, [divided]))


def test_a_divisor_that_is_not_a_power_of_two_keeps_the_in_place_divide():
    expert = _expert()
    expected = expert.grad.clone().div_(6)
    optimizer = AdamWBF16([("expert", expert)], use_triton=False)
    host = _single_group_host(expert, stage_world_size=6, optimizer=optimizer)

    DistributedTrainerMixin._run_deferred_grad_sweep(host)

    assert torch.equal(expert.grad, expected)
    assert optimizer._grad_divisors == {}
    assert host._pending_expert_grad_divisor == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
