"""Experiment A (Pope 2026-12-13 18:58Z): base and entry at top_p 0.9, three reads each (unseeded, seed 1, seed 2),
one H200 container per read. Same image, serve flags and eval.py as modal_run.py time_eval; scratch copy, Dean s765.

  modal run decode_p09.py
"""
import json
import os
import subprocess
import time
import urllib.request

import modal

HALO_COMMIT = "b83f48e1af56386e15018f8d3f797fb7ac3f48d7"  # tag v1.3.1, the images' release
BASE_MODEL = "unsloth/gpt-oss-20b-BF16"
ENTRY_MODEL = "tech-cosmos-halo/genz-slang-gptoss-20b"
SERVE_GPU = "H200:1"
TOP_P = 0.9
HERE = os.path.dirname(os.path.abspath(__file__))
IGNORE = ["replay/raw", "**/__pycache__", ".git", "replay/*.log", "results", "v2", "data/stage*", "data/labeled.jsonl"]

app = modal.App("genz-decode-p09")
secrets = [modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})]
vllm_image = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1").entrypoint([])
              .env({"PYTHONUNBUFFERED": "1", "HF_HOME": "/tmp/hf-cold"}).add_local_dir(HERE, "/genz", ignore=IGNORE))
W = "/tmp/w"


def serve(model, log):
    """modal_run.serve verbatim (W local to the container)."""
    template = f"{W}/gpt-oss-harmony.jinja"
    urllib.request.urlretrieve(f"https://raw.githubusercontent.com/whitecircle/halo/{HALO_COMMIT}/jinja-templates/gpt-oss/gpt-oss-harmony.jinja", template)
    args = ["vllm", "serve", model, "--served-model-name", "gpt-oss", "--port", "8000", "--tensor-parallel-size", "1",
            "--moe-backend", "triton", "--chat-template", template, "--max-model-len", "16384",
            "--enable-auto-tool-choice", "--tool-parser-plugin", "/opt/gpt_oss_text_tool_parser.py", "--tool-call-parser", "gpt_oss_text",
            "--reasoning-parser-plugin", "/opt/gpt_oss_reasoning_parser.py", "--reasoning-parser", "openai_gptoss"]
    proc = subprocess.Popen(args, stdout=open(log, "a"), stderr=subprocess.STDOUT)
    for _ in range(180):
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM exited {proc.returncode}; see {log}")
        try:
            urllib.request.urlopen("http://localhost:8000/health", timeout=5)
            return proc
        except Exception:  # noqa: BLE001 - not up yet
            time.sleep(10)
    proc.kill()
    raise RuntimeError(f"vLLM not healthy after 30 min; see {log}")


@app.function(image=vllm_image, gpu=SERVE_GPU, cpu=8, memory=96 * 1024, timeout=2700, secrets=secrets)
def read(name: str, model: str, seed: int | None):
    """One eval.py read at TOP_P; returns (out name, eval json text, minutes, tail of the eval log)."""
    os.makedirs(W, exist_ok=True)
    out = f"eval_{name}_p{TOP_P}{'' if seed is None else f'_s{seed}'}.json"
    env = {**os.environ, "OSS_TOP_P": str(TOP_P)}
    if seed is not None:
        env["OSS_SEED"] = str(seed)
    t0 = time.time()
    proc = serve(model, f"{W}/vllm.log")
    try:
        r = subprocess.run(["python3", "eval.py", "--base-url", "http://localhost:8000/v1", "--model", "gpt-oss", "--out", f"{W}/{out}"],
                           cwd="/genz/replay", env=env, capture_output=True, text=True)
    finally:
        proc.terminate()
        proc.wait()
    if r.returncode:
        raise RuntimeError(f"{out}: eval.py exit {r.returncode}: {r.stderr[-3000:]}")
    return out, open(f"{W}/{out}").read(), round((time.time() - t0) / 60, 1), (r.stdout + r.stderr)[-2000:]


@app.local_entrypoint()
def main(outdir: str = "decode-p09"):
    os.makedirs(outdir, exist_ok=True)
    jobs = [(n, m, s) for n, m in (("base", BASE_MODEL), ("entry", ENTRY_MODEL)) for s in (None, 1, 2)]
    for res in read.starmap(jobs, return_exceptions=True):
        if isinstance(res, BaseException):
            print("FAILED", repr(res)[:3000], flush=True)
            continue
        out, text, minutes, tail = res
        with open(f"{outdir}/{out}", "w") as f:
            f.write(text)
        print(json.dumps({"out": out, "minutes": minutes}), "\n", tail, flush=True)
