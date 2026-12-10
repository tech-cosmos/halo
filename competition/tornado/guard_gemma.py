"""The ASM entry's general-capability guard on a Gemma 4 tornado adapter: its code and item lists unchanged, with
Gemma 4 (eval.py's model and revision, the hub chat template) loaded as eval.py loads it and its tool calls read.

Run by guard.sh, which puts the pinned guard code on the path:
    guard_gemma.py run <out> <adapter> [batch] [area,...]     guard_gemma.py compare <out>     guard_gemma.py areas <out>
"""

import sys
from pathlib import Path

import general_tasks
import guard
import torch
from eval import DEVICE, MODEL, REVISION
from gemma_calls import as_json_calls
from huggingface_hub import hf_hub_download
from peft import PeftModel
from peft.utils import get_peft_model_state_dict
from safetensors.torch import load_file
from textgen import ChatGenerator
from transformers import AutoModelForImageTextToText, AutoTokenizer

from halo.model_loading.finalization import finalize_loaded_model


def _verify_adapter(model, adapter: str) -> None:
    """Raise unless every tensor of the adapter file is live in `model`, key for key and value for value."""
    saved = load_file(str(Path(adapter) / "adapter_model.safetensors"))
    live = get_peft_model_state_dict(model)
    if saved.keys() != live.keys():
        missing, extra = sorted(saved.keys() - live.keys()), sorted(live.keys() - saved.keys())
        raise SystemExit(f"adapter {adapter} does not map onto the model: missing {missing[:3]}, extra {extra[:3]}")
    if differ := [k for k in saved if not torch.equal(saved[k], live[k].to(saved[k].device, saved[k].dtype))]:
        raise SystemExit(f"adapter {adapter}: {len(differ)} tensors load with other values, first {differ[0]}")
    print(f"ADAPTER {adapter}: {len(saved)} tensors live, equal to the file", flush=True)  # noqa: T201


class GemmaChatGenerator(ChatGenerator):
    """ChatGenerator with eval.py's load: the image-text class in bf16 on the GPU, finalize_loaded_model, then the
    adapter, checked against its file."""

    def __init__(self, model_id, adapter=None, *, revision=None, chat_template=None):
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        self.tokenizer.padding_side = "left"
        if chat_template is not None:
            self.tokenizer.chat_template = chat_template.read_text()
        model = AutoModelForImageTextToText.from_pretrained(
            model_id, revision=revision, dtype=torch.bfloat16, device_map=DEVICE
        )
        finalize_loaded_model(model)
        if adapter is not None:
            model = PeftModel.from_pretrained(model, adapter)
            _verify_adapter(model, adapter)
        self.model = model.eval()
        self.has_adapter = adapter is not None
        stop_ids = self.model.generation_config.eos_token_id
        self.stop_ids = {stop_ids} if isinstance(stop_ids, int) else set(stop_ids)


def score(item, text, finished=True):
    """The guard's scorer, with a tools reply's Gemma 4 calls rewritten into the JSON calls it reads."""
    return general_tasks.score(item, as_json_calls(text) if item.area == "tools" else text, finished)


def port_to_gemma() -> None:
    guard.MODEL, guard.REVISION = MODEL, REVISION
    guard.CHAT_TEMPLATE = Path(hf_hub_download(MODEL, "chat_template.jinja", revision=REVISION))
    guard.ChatGenerator = GemmaChatGenerator
    guard.score = score


if __name__ == "__main__":
    mode, target = sys.argv[1], Path(sys.argv[2])
    if mode == "run":
        port_to_gemma()
        target.mkdir(parents=True, exist_ok=True)
        areas = sys.argv[5].split(",") if len(sys.argv) > 5 else list(guard.ITEM_IDS)
        if unknown := set(areas) - set(guard.ITEM_IDS):
            raise SystemExit(f"unknown guard areas {sorted(unknown)}: pick from {list(guard.ITEM_IDS)}")
        guard.run(target, sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 32, areas)
        sys.exit(0)
    sys.exit({"compare": guard.summarize, "areas": guard.scored_areas}[mode](target))
