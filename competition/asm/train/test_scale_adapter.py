"""scale_adapter: PEFT loads the copy with every LoRA module's scaling times the factor and the same weights.

Runs in the Halo image (torch, transformers, peft).
"""

import json
import sys
from pathlib import Path

import pytest
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import LlamaConfig, LlamaForCausalLM

sys.path.insert(0, str(Path(__file__).parent))

from scale_adapter import scale_adapter  # noqa: E402


def _tiny():
    torch.manual_seed(0)
    config = LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                         num_attention_heads=2, num_key_value_heads=2)  # fmt: skip
    return LlamaForCausalLM(config)


@pytest.fixture
def adapter(tmp_path):
    model = get_peft_model(_tiny(), LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"]))
    for name, param in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(param)
    model.save_pretrained(tmp_path / "src")
    return tmp_path / "src"


def _lora_modules(path):
    model = PeftModel.from_pretrained(_tiny(), path)
    return {
        name: m
        for name, m in model.named_modules()
        if isinstance(getattr(m, "scaling", None), dict) and "default" in m.scaling
    }


@pytest.mark.parametrize("factor", [0.5, 0.75])
def test_copy_scales_every_lora_update_and_keeps_the_weights(adapter, tmp_path, factor):
    assert scale_adapter(adapter, tmp_path / "dst", factor) == 8 * factor
    source, scaled = _lora_modules(adapter), _lora_modules(tmp_path / "dst")
    assert sorted(source) == sorted(scaled) and len(source) == 2
    for name, module in source.items():
        assert scaled[name].scaling["default"] == pytest.approx(module.scaling["default"] * factor)
        assert torch.equal(scaled[name].lora_B["default"].weight, module.lora_B["default"].weight)
        x = torch.randn(3, 16)
        delta = scaled[name](x) - scaled[name].base_layer(x)
        torch.testing.assert_close(delta, (module(x) - module.base_layer(x)) * factor)


@pytest.mark.parametrize("change", [{"use_rslora": True}, {"use_dora": True}, {"alpha_pattern": {"q_proj": 4}}])
def test_refuses_configs_not_scaled_by_lora_alpha_over_r(adapter, tmp_path, change):
    config = json.loads((adapter / "adapter_config.json").read_text())
    (adapter / "adapter_config.json").write_text(json.dumps(config | change))
    with pytest.raises(ValueError):
        scale_adapter(adapter, tmp_path / "dst", 0.5)
    assert not (tmp_path / "dst").exists()
