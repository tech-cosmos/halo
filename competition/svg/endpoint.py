"""Chat generation against a running vLLM server's /v1/completions, for evals given VLLM_SERVER_URL.

The prompt is rendered here with the model's own chat template, as `ChatGenerator` renders it, and sent as text
with no special tokens added, so the server sees the in-image prompt. One request per answer keeps finish_reason and
completion_tokens per answer; sampling knobs are sent explicitly so the server's generation_config adds none.
"""

import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from textgen import Chat, ChatGenerator, Completion


class ServerGenerator:
    """`ChatGenerator.generate` over HTTP: `model` is the served name (the base id, or a --lora-modules name)."""

    render = ChatGenerator.render

    def __init__(self, url: str, model: str, tokenizer, *, timeout: float = 600.0):
        """`url` is the server's root, with or without the OpenAI-style /v1 suffix."""
        self.url = url.rstrip("/").removesuffix("/v1") + "/v1/completions"
        self.model = model
        self.tokenizer = tokenizer
        self.timeout = timeout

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
    ) -> list[list[Completion]]:
        """Return `num_samples` completions per chat, in input order; `batch_size` requests are in flight at once."""
        if temperature == 0.0 and num_samples != 1:
            raise ValueError("greedy decoding gives one completion per chat: set temperature > 0 for num_samples > 1")
        base = {
            "model": self.model,
            "max_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": top_p if temperature > 0 else 1.0,
            "top_k": 0,
            "min_p": 0.0,
            "repetition_penalty": 1.0,
            "n": 1,
            "add_special_tokens": False,
        }
        jobs = [
            {**base, "prompt": self.render(chat), **({"seed": seed + k} if temperature > 0 else {})}
            for chat in chats
            for k in range(num_samples)
        ]
        with ThreadPoolExecutor(max_workers=batch_size) as pool:
            answers = list(pool.map(self._request, jobs))
        return [answers[i : i + num_samples] for i in range(0, len(answers), num_samples)]

    def _request(self, body: dict) -> Completion:
        request = urllib.request.Request(
            self.url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            reply = json.load(response)
        (choice,) = reply["choices"]
        if choice["finish_reason"] not in ("stop", "length"):
            raise ValueError(f"server finished an answer with {choice['finish_reason']!r}, expected stop or length")
        return Completion(choice["text"], choice["finish_reason"], reply["usage"]["completion_tokens"])
