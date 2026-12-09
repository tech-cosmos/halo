"""Batched chat generation with transformers for the assembly entry's evals: one model, an optional LoRA adapter.

Runs in the Halo image as is (torch, transformers, peft, halo), on one GPU, with no server.
"""

import contextlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer
from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING

from halo.model_loading.model_preparation import apply_family_patches


@dataclass(frozen=True)
class Completion:
    text: str
    finish: str  # "stop" when the model ended its turn, "length" when it hit max_new_tokens
    tokens: int


@dataclass(frozen=True)
class Chat:
    messages: list[dict]
    tools: list[dict] | None = None


def model_class(config):
    """The auto class that loads `config`: a causal LM, or an image-text composite (such as Ministral 3) whose text
    tower answers text-only chats."""
    return AutoModelForCausalLM if type(config) in MODEL_FOR_CAUSAL_LM_MAPPING else AutoModelForImageTextToText


class ChatGenerator:
    """A chat model in bf16 on one GPU, optionally wrapped in a PEFT adapter that `base_only()` turns off.

    `chat_template` is a jinja file that replaces the tokenizer's own template, as training's force_chat_template does.
    """

    def __init__(
        self,
        model_id: str,
        adapter: str | None = None,
        *,
        revision: str | None = None,
        chat_template: Path | None = None,
    ):
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            raise ValueError(f"{model_id} has no pad token: batched generation needs one to left-pad prompts")
        if chat_template is not None:
            self.tokenizer.chat_template = chat_template.read_text()
        config = AutoConfig.from_pretrained(model_id, revision=revision)
        # Before the build, as training's loader: the model then computes what Halo trained (Nemotron-H's Mamba
        # time-step limit is set at construction), and PEFT admits the adapters Halo trains (Nemotron-H's out_proj).
        apply_family_patches(config, None)
        model = model_class(config).from_pretrained(model_id, revision=revision, dtype=torch.bfloat16)
        if adapter is not None:
            model = PeftModel.from_pretrained(model, adapter)
        self.model = model.to("cuda").eval()
        self.has_adapter = adapter is not None
        stop_ids = self.model.generation_config.eos_token_id
        self.stop_ids = {stop_ids} if isinstance(stop_ids, int) else set(stop_ids)

    def base_only(self):
        """Context in which the adapter, if any, is off and the base model answers."""
        return self.model.disable_adapter() if self.has_adapter else contextlib.nullcontext()

    def render(self, chat: Chat) -> str:
        return self.tokenizer.apply_chat_template(
            chat.messages, tools=chat.tools, add_generation_prompt=True, tokenize=False
        )

    @torch.inference_mode()
    def generate(
        self,
        chats: list[Chat],
        *,
        max_new_tokens: int,
        batch_size: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        num_samples: int = 1,
        seed: int = 0,
        skip_special_tokens: bool = True,
        batch_dir: Path | None = None,
    ) -> list[list[Completion]]:
        """Return `num_samples` completions per chat, in input order; temperature 0 decodes greedily.

        `skip_special_tokens` False keeps markers such as Mistral's `[TOOL_CALLS]` in the text (the stop token never).
        `batch_dir` (greedy only) keeps each finished batch there and reuses it on a later call over the same chats, so
        a cut run resumes with the batches an uncut one decodes; raises if a kept batch holds other prompts.
        """
        if temperature == 0.0 and num_samples != 1:
            raise ValueError("greedy decoding gives one completion per chat: set temperature > 0 for num_samples > 1")
        if batch_dir is not None and temperature > 0:
            raise ValueError("batch_dir resumes greedy decoding only: a skipped batch would move the sampling seed")
        prompts = [self.render(chat) for chat in chats]
        lengths = [len(ids) for ids in self.tokenizer(prompts, add_special_tokens=False)["input_ids"]]
        order = sorted(range(len(prompts)), key=lambda i: lengths[i])
        # top_k 0 turns off the model's own top-k default, so a sample is drawn from the full (top-p) distribution.
        sampling = (
            {"do_sample": True, "temperature": temperature, "top_p": top_p, "top_k": 0}
            if temperature > 0
            else {"do_sample": False}
        )
        out: list[list[Completion]] = [[] for _ in prompts]
        torch.manual_seed(seed)
        for start in range(0, len(order), batch_size):
            rows = order[start : start + batch_size]
            batch_prompts = [prompts[i] for i in rows]
            kept = None if batch_dir is None else batch_dir / f"{start // batch_size:05d}.json"
            if kept is not None and kept.is_file():
                saved = json.loads(kept.read_text())
                if saved["prompts"] != batch_prompts:
                    raise ValueError(f"{kept} holds another batch than this call's: give a new batch_dir")
                completions = [Completion(**c) for c in saved["completions"]]
            else:
                batch = self.tokenizer(batch_prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(
                    "cuda"
                )
                generated = self.model.generate(
                    **batch,
                    max_new_tokens=max_new_tokens,
                    num_return_sequences=num_samples,
                    pad_token_id=self.tokenizer.pad_token_id,
                    **sampling,
                )
                new = generated[:, batch["input_ids"].shape[1] :].tolist()
                completions = [self._completion(ids, skip_special_tokens) for ids in new]
                if kept is not None:
                    batch_dir.mkdir(parents=True, exist_ok=True)
                    part = kept.with_suffix(".tmp")
                    part.write_text(
                        json.dumps({"prompts": batch_prompts, "completions": [asdict(c) for c in completions]})
                    )
                    part.rename(kept)
            for k, completion in enumerate(completions):
                out[rows[k // num_samples]].append(completion)
        return out

    def _completion(self, ids: list[int], skip_special_tokens: bool) -> Completion:
        end = next((i for i, t in enumerate(ids) if t in self.stop_ids), None)
        if end is None:
            return Completion(self.tokenizer.decode(ids, skip_special_tokens=skip_special_tokens), "length", len(ids))
        return Completion(self.tokenizer.decode(ids[:end], skip_special_tokens=skip_special_tokens), "stop", end + 1)
