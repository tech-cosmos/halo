"""ServerGenerator sends the in-image prompt with every sampling knob pinned and keeps each answer's finish and length."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from endpoint import ServerGenerator
from textgen import Chat, Completion


class _Tokenizer:
    def apply_chat_template(self, messages, tools, add_generation_prompt, tokenize):
        assert add_generation_prompt and not tokenize and tools is None
        return "<user>" + messages[0]["content"] + "<assistant>"


class _Server(BaseHTTPRequestHandler):
    bodies: list[dict] = []
    reason = None

    def do_POST(self):  # noqa: N802
        assert self.path == "/v1/completions"
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).bodies.append(body)
        prompt = body["prompt"]
        long = "long" in prompt
        reason = type(self).reason or ("length" if long else "stop")
        text = f"{prompt}|{body.get('seed')}"
        reply = {"choices": [{"text": text, "finish_reason": reason}], "usage": {"completion_tokens": len(prompt)}}
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    _Server.bodies, _Server.reason = [], None
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Server)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/v1/"
    httpd.shutdown()


def _chats(*texts):
    return [Chat([{"role": "user", "content": t}]) for t in texts]


def test_greedy_answers_keep_input_order_finish_and_length(server):
    generator = ServerGenerator(server, "svg", _Tokenizer())
    out = generator.generate(_chats("a", "long b", "c"), max_new_tokens=7, batch_size=2)
    assert out == [
        [Completion("<user>a<assistant>|None", "stop", 18)],
        [Completion("<user>long b<assistant>|None", "length", 23)],
        [Completion("<user>c<assistant>|None", "stop", 18)],
    ]
    pinned = {"model": "svg", "max_tokens": 7, "temperature": 0.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0}
    pinned |= {"repetition_penalty": 1.0, "n": 1, "add_special_tokens": False}
    assert sorted(b.pop("prompt") for b in _Server.bodies) == [
        "<user>a<assistant>",
        "<user>c<assistant>",
        "<user>long b<assistant>",
    ]
    assert all(b == pinned for b in _Server.bodies)


def test_samples_take_one_request_each_with_their_own_seed(server):
    generator = ServerGenerator(server.removesuffix("/v1/"), "base", _Tokenizer())
    out = generator.generate(
        _chats("a", "b"), max_new_tokens=4, batch_size=8, temperature=1.0, top_p=0.9, num_samples=3, seed=10
    )
    assert [[c.text for c in group] for group in out] == [
        [f"<user>{t}<assistant>|{s}" for s in (10, 11, 12)] for t in "ab"
    ]
    assert {(b["temperature"], b["top_p"], b["n"]) for b in _Server.bodies} == {(1.0, 0.9, 1)}


def test_greedy_refuses_several_samples_and_an_unknown_finish_fails_loud(server):
    generator = ServerGenerator(server, "svg", _Tokenizer())
    with pytest.raises(ValueError, match="greedy decoding"):
        generator.generate(_chats("a"), max_new_tokens=4, batch_size=1, num_samples=2)
    _Server.reason = "abort"
    with pytest.raises(ValueError, match="'abort'"):
        generator.generate(_chats("a"), max_new_tokens=4, batch_size=1)
