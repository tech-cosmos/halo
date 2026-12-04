"""The generator loads an image-text composite through its own auto class, and the pinned chat template renders a row
alike on any day, with the hub's date lines only when a date is passed."""

import pytest
from sample import CHAT_TEMPLATE
from textgen import model_class
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, Mistral3Config, Qwen3Config
from transformers.utils.chat_template_utils import _compile_jinja_template

ROW = [{"role": "user", "content": "Draw a red circle."}, {"role": "assistant", "content": "<svg/>"}]


def _render(day: str, **variables) -> str:
    template = _compile_jinja_template(CHAT_TEMPLATE.read_text())
    template.globals["strftime_now"] = lambda fmt: day
    return template.render(messages=ROW, bos_token="<s>", eos_token="</s>", add_generation_prompt=False, **variables)


@pytest.mark.parametrize(
    ("config", "auto_class"), [(Qwen3Config(), AutoModelForCausalLM), (Mistral3Config(), AutoModelForImageTextToText)]
)
def test_a_composite_loads_as_image_text_and_a_causal_lm_as_causal(config, auto_class):
    assert model_class(config) is auto_class


def test_a_row_renders_alike_on_any_day_without_a_date():
    first, second = _render("2026-12-04"), _render("2027-03-01")
    assert first == second
    assert "current date" not in first and "yesterday" not in first
    assert first.endswith("[INST]Draw a red circle.[/INST]<svg/></s>")


def test_a_passed_date_renders_the_hub_date_lines():
    text = _render("2026-12-04", current_date="2027-03-01")
    assert "The current date is 2027-03-01.\n" in text
    assert 'resolve dates (e.g. "yesterday" is 2027-02-28) and' in text
