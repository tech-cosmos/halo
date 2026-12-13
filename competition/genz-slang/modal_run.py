"""The whole genz-slang run on Modal (training 2x B200, serving 1x H200), pinned to public Halo v1.3.1 and its images.

  cd competition/genz-slang && uv run --python 3.12 --with modal modal run --detach modal_run.py [--smoke]

Cost at Modal's Dec 13 rates: about $5.50/h for generation and eval (1x H200), about $17/h for training (2x B200).

gen: serve gpt-oss-20b (bf16) on vLLM, add its own reasoning to every row, eval the base model.
train: stage 1 SFT, merge, stage 2 DPO on the merged model, merge (EP2 over the 2 GPUs).
evaluate: serve each merged stage and eval it.
Everything lands on the `genz-slang` Volume; each step skips work whose output exists, so a rerun resumes.
--smoke runs every path on a few rows with 2 optimizer steps, into separate smoke outputs."""
import os
import subprocess
import time
import urllib.request

import modal

HALO_COMMIT = "b83f48e1af56386e15018f8d3f797fb7ac3f48d7"  # tag v1.3.1, the images' release
BASE_MODEL = "unsloth/gpt-oss-20b-BF16"
GPU = "B200:2"         # training: EP2 over both; FA4 carries the live attention sinks
SERVE_GPU = "H200:1"   # gpt-oss-20b in bf16 fits one H200: half the price for generation and eval
HERE = os.path.dirname(os.path.abspath(__file__))
IGNORE = ["replay/raw", "**/__pycache__", ".git", "replay/*.log"]

app = modal.App("genz-slang")
vol = modal.Volume.from_name("genz-slang", create_if_missing=True)
secrets = [modal.Secret.from_name("huggingface-secret")]
train_image = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.1").entrypoint([])
               .env({"PYTHONUNBUFFERED": "1", "HF_HOME": "/vol/hf"}).add_local_dir(HERE, "/genz", ignore=IGNORE))
vllm_image = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1").entrypoint([])
              .env({"PYTHONUNBUFFERED": "1", "HF_HOME": "/vol/hf"}).add_local_dir(HERE, "/genz", ignore=IGNORE))

W = "/vol/genz-slang"  # working copy: code and data from the local repo, plus caches and outputs that persist
CK = "/vol/checkpoints"


def sh(cmd, log):
    """Run cmd in bash, teeing to a log on the Volume; raise on failure."""
    print(f"== {cmd}", flush=True)
    full = f"set -o pipefail; ({cmd}) 2>&1 | tee -a {log}"
    subprocess.run(["bash", "-c", full], check=True)


def latest_checkpoint(out_dir):
    """The run's last checkpoint directory: Halo writes adapters into checkpoint-N, not the output root."""
    found = sorted((d for d in os.listdir(out_dir) if d.startswith("checkpoint-")), key=lambda d: int(d.split("-")[1]))
    if not found:
        raise RuntimeError(f"no checkpoint in {out_dir}")
    return f"{out_dir}/{found[-1]}"


def sync():
    vol.reload()
    subprocess.run(["bash", "-c", f"mkdir -p {W} {CK} && cp -r /genz/. {W}/"], check=True)


def tag(smoke):
    return "-smoke" if smoke else ""


def serve(model, log):
    """vLLM with Halo's gpt-oss reasoning and tool parsers on one GPU; returns the process once healthy."""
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


@app.function(image=vllm_image, gpu=SERVE_GPU, cpu=8, memory=96 * 1024, timeout=3 * 3600, volumes={"/vol": vol}, secrets=secrets)
def gen(smoke: bool):
    sync()
    t, log = tag(smoke), f"{W}/logs/gen{tag(smoke)}.log"
    os.makedirs(f"{W}/logs", exist_ok=True)
    limit = "--limit 3" if smoke else ""
    if not os.path.exists(f"{W}/data/stage{t}/sft.jsonl") or not os.path.exists(f"{W}/replay/eval_base{t}.json"):
        proc = serve(BASE_MODEL, f"{W}/logs/vllm-base{t}.log")
        try:
            sh(f"cd {W}/replay && python3 generate.py --base-url http://localhost:8000/v1 --model gpt-oss --outdir ../data/stage{t} {limit}", log)
            vol.commit()
            sh(f"cd {W}/replay && python3 eval.py --base-url http://localhost:8000/v1 --model gpt-oss --out eval_base{t}.json {limit}", log)
        finally:
            proc.terminate()
    vol.commit()


@app.function(image=train_image, gpu=GPU, cpu=16, memory=192 * 1024, timeout=5 * 3600, volumes={"/vol": vol}, secrets=secrets)
def train(smoke: bool):
    sync()
    t, log = tag(smoke), f"{W}/logs/train{tag(smoke)}.log"
    # Modal starts the ephemeral port range at 16000, which Halo's free_port refuses.
    sh("echo '32768 60999' > /proc/sys/net/ipv4/ip_local_port_range", log)
    sh(f"rm -rf /tmp/halo && git clone -q https://github.com/whitecircle/halo.git /tmp/halo && cd /tmp/halo && git checkout -q {HALO_COMMIT}"
       f" && mkdir -p competition && ln -s {W} competition/genz-slang && ln -s {CK} checkpoints", log)
    two_gpu = "--expert_parallel_size=2 --gradient_accumulation_steps=8"
    quick = "--max_steps=2 --save_strategy=steps --save_steps=2 --eval_strategy=no" if smoke else ""
    s1, s2 = f"stage1-sft-gptoss-20b-genz-slang{t}", f"stage2-dpo-gptoss-20b-genz-slang{t}"
    cfg1, cfg2 = f"competition/genz-slang/configs/stage1-sft-gptoss-20b-genz-slang.yaml", f"competition/genz-slang/configs/stage2-dpo-gptoss-20b-genz-slang.yaml"
    if smoke:  # the dataset path is a YAML-only field: point smoke copies at the smoke data
        for cfg in (cfg1, cfg2):
            sh(f"cd /tmp/halo && sed 's|competition/genz-slang/data/stage/|competition/genz-slang/data/stage-smoke/|' {cfg} > {cfg.replace('.yaml', '-smoke.yaml')}", log)
        cfg1, cfg2 = cfg1.replace(".yaml", "-smoke.yaml"), cfg2.replace(".yaml", "-smoke.yaml")
    env = "cd /tmp/halo && export PYTHONPATH=/tmp/halo &&"

    def resume(out):  # Modal can preempt and rerun the function: continue from the last saved checkpoint
        d = f"{CK}/{out}"
        return "--resume_from_checkpoint=true" if os.path.isdir(d) and any(x.startswith("checkpoint-") for x in os.listdir(d)) else ""
    if not os.path.exists(f"{CK}/{s1}-merged/config.json"):
        sh(f"{env} torchrun --nproc_per_node=2 scripts/training/sft.py {cfg1} {two_gpu} {quick} {resume(s1)} --output_dir=checkpoints/{s1}", log)
        sh(f"{env} python scripts/after_training/merge_peft_adapters.py --adapter_dir {latest_checkpoint(CK + '/' + s1)} --output_dir checkpoints/{s1}-merged", log)
        vol.commit()
    if not os.path.exists(f"{CK}/{s2}-merged/config.json"):
        sh(f"{env} torchrun --nproc_per_node=2 scripts/training/preference/dpo.py {cfg2} {two_gpu} {quick}"
           f" {resume(s2)} --model_name_or_path=checkpoints/{s1}-merged --output_dir=checkpoints/{s2}", log)
        sh(f"{env} python scripts/after_training/merge_peft_adapters.py --adapter_dir {latest_checkpoint(CK + '/' + s2)} --output_dir checkpoints/{s2}-merged", log)
    vol.commit()


@app.function(image=vllm_image, gpu=SERVE_GPU, cpu=8, memory=96 * 1024, timeout=2 * 3600, volumes={"/vol": vol}, secrets=secrets)
def evaluate(smoke: bool, top_p: float = 1.0, with_base: bool = False, seeds: tuple = (None,)):
    """Scores each merged stage (and the base with with_base) at one top_p, once per seed; top_p < 1 adds _p, a seed adds _s."""
    sync()
    t, limit = tag(smoke), "--limit 3" if smoke else ""
    sfx = "" if top_p == 1.0 else f"_p{top_p}"
    models = {stage: f"{CK}/{stage}-gptoss-20b-genz-slang{t}-merged" for stage in ("stage1-sft", "stage2-dpo")}
    if with_base:
        models = {"base": BASE_MODEL, **models}
    for stage, model in models.items():
        todo = [sd for sd in seeds if not os.path.exists(f"{W}/replay/eval_{stage}{t}{sfx}{'' if sd is None else f'_s{sd}'}.json")]
        if not todo:
            continue
        proc = serve(model, f"{W}/logs/vllm-{stage}{t}{sfx}.log")
        try:
            for sd in todo:
                name, seed_env = f"eval_{stage}{t}{sfx}{'' if sd is None else f'_s{sd}'}.json", "" if sd is None else f"OSS_SEED={sd}"
                sh(f"cd {W}/replay && OSS_TOP_P={top_p} {seed_env} python3 eval.py --base-url http://localhost:8000/v1 --model gpt-oss --out {name} {limit}", f"{W}/logs/eval{t}.log")
        finally:
            proc.terminate()
        vol.commit()


STRENGTHS = (0.8, 0.9)  # m86: read at top_p 0.9
DEV_ARGS = "--math-file dev_math.jsonl --slang-file ../data/dev_slang.jsonl --no-tools"
DEV_TOP_P = 0.9


def strength_name(s):
    return f"{CK}/stage2-dpo-gptoss-20b-genz-slang-s{s}-merged"


@app.function(image=train_image, cpu=8, memory=96 * 1024, timeout=3600, volumes={"/vol": vol}, secrets=secrets)
def blend(s: float):
    """v1 at strength s: base + s * (v1 - base) per tensor, i.e. both LoRA adapters (SFT and DPO) scaled by s."""
    import glob, shutil, torch
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from safetensors.torch import save_file
    vol.reload()
    v1, out = f"{CK}/stage2-dpo-gptoss-20b-genz-slang-merged", strength_name(s)
    if os.path.exists(f"{out}/config.json"):
        return
    base = {}
    for f in glob.glob(f"{snapshot_download(BASE_MODEL, allow_patterns=['*.safetensors', '*.json'])}/*.safetensors"):
        with safe_open(f, "pt") as h:
            base.update({k: f for k in h.keys()})
    tmp, changed = out + ".tmp", set()
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(v1, tmp, ignore=shutil.ignore_patterns("*.safetensors"))
    for f in sorted(glob.glob(f"{v1}/*.safetensors")):
        tensors = {}
        with safe_open(f, "pt") as h:
            for k in h.keys():
                m = h.get_tensor(k)
                with safe_open(base[k], "pt") as hb:
                    b = hb.get_tensor(k)
                if m.dtype.is_floating_point and not torch.equal(m, b):
                    changed.add(k.split(".")[-2])
                    md, bd = m.double(), b.double()  # float64: s=1 gives v1 back exactly for bf16 and fp32 weights
                    assert torch.equal((bd + (md - bd)).to(m.dtype), m), k
                    blended = bd + s * (md - bd)
                    m = blended.to(m.dtype)
                tensors[k] = m.contiguous()
        save_file(tensors, f"{tmp}/{os.path.basename(f)}", metadata={"format": "pt"})
    print(f"strength {s}: changed tensor kinds {sorted(changed)}", flush=True)
    assert changed and changed <= {"q_proj", "k_proj", "v_proj", "o_proj"}, changed  # attention-only adapters
    os.rename(tmp, out)
    vol.commit()


def dev_models():
    return {"base": BASE_MODEL, "v1": f"{CK}/stage2-dpo-gptoss-20b-genz-slang-merged", **{f"s{s}": strength_name(s) for s in STRENGTHS}}


@app.function(image=vllm_image, gpu=SERVE_GPU, cpu=8, memory=96 * 1024, timeout=4 * 3600, volumes={"/vol": vol}, secrets=secrets)
def dev_reads(labels: tuple, top_ps: tuple, seeds: tuple = (None, 1, 2)):
    """Dev reads (60 dev math, 50 dev slang) of each labelled model at each top_p, once per seed; one server per model."""
    sync()
    for label in labels:
        name = lambda p, sd: f"dev_{label}_p{p}{'' if sd is None else f'_s{sd}'}.json"
        todo = [(p, sd) for p in top_ps for sd in seeds if not os.path.exists(f"{W}/replay/{name(p, sd)}")]
        if not todo:
            continue
        proc = serve(dev_models()[label], f"{W}/logs/vllm-dev-{label}.log")
        try:
            for p, sd in todo:
                seed_env = "" if sd is None else f"OSS_SEED={sd}"
                sh(f"cd {W}/replay && OSS_TOP_P={p} {seed_env} python3 eval.py --base-url http://localhost:8000/v1 --model gpt-oss --out {name(p, sd)} {DEV_ARGS}", f"{W}/logs/dev.log")
        finally:
            proc.terminate()
        vol.commit()


@app.function(timeout=6 * 3600)
def strength_all():
    list(blend.map(STRENGTHS))
    dev_reads.remote(("base", *(f"s{s}" for s in STRENGTHS)), (DEV_TOP_P,))
    return "done"


@app.local_entrypoint()
def strength_run():
    print(strength_all.remote())


@app.local_entrypoint()
def decode_run():
    """Tighter sampling on dev: v1 at top_p 0.9 down to 0.5, base at the settings B's run does not read."""
    calls = [dev_reads.spawn(("v1",), (0.9, 0.8, 0.7, 0.5)), dev_reads.spawn(("base",), (0.8, 0.7, 0.5))]
    print([c.get() for c in calls])


@app.function(image=vllm_image, gpu=SERVE_GPU, cpu=8, memory=96 * 1024, timeout=2 * 3600, volumes={"/vol": vol}, secrets=secrets)
def time_eval(entry: str = "tech-cosmos-halo/genz-slang-gptoss-20b"):
    """Times run.command without docker: eval.sh's two calls (base, then entry) on one GPU with an empty HF cache, the same
    image, serve flags and eval.py. The image pull that docker would add on a fresh host is not counted."""
    os.environ["HF_HOME"] = "/tmp/hf-cold"
    os.makedirs(f"{W}/logs", exist_ok=True)
    os.makedirs(f"{W}/results/rerun", exist_ok=True)
    minutes, t0 = {}, time.time()
    for name, model in (("base", BASE_MODEL), ("entry", entry)):
        start = time.time()
        proc = serve(model, f"{W}/logs/vllm-time-{name}.log")
        try:
            sh(f"cd /genz/replay && python3 eval.py --base-url http://localhost:8000/v1 --model gpt-oss --out {W}/results/rerun/{name}.json",
               f"{W}/logs/time-eval.log")
        finally:
            proc.terminate()
            proc.wait()
        minutes[name] = round((time.time() - start) / 60, 1)
    minutes["total"] = round((time.time() - t0) / 60, 1)
    vol.commit()
    print("minutes", minutes, flush=True)
    return minutes


@app.function(timeout=11 * 3600)
def pipeline(smoke: bool):
    gen.remote(smoke)
    train.remote(smoke)
    evaluate.remote(smoke)
    return "done"


@app.local_entrypoint()
def main(smoke: bool = False):
    print(pipeline.remote(smoke))


@app.local_entrypoint()
def reeval(top_p: float = 0.9, seeds: str = ""):
    evaluate.remote(False, top_p, True, tuple(int(x) for x in seeds.split(",")) if seeds else (None,))


@app.function(image=vllm_image, gpu=SERVE_GPU, cpu=8, memory=96 * 1024, timeout=1800, volumes={"/vol": vol}, secrets=secrets)
def probe_tools(n: int = 4):
    """Debug: raw server replies to a few tool rows, with and without special tokens, to see how calls come back."""
    import json
    sync()
    proc = serve(BASE_MODEL, f"{W}/logs/vllm-probe.log")
    try:
        from openai import OpenAI
        client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
        rows = [json.loads(l) for l in open(f"{W}/replay/tool_train.jsonl")][:3]
        for r in rows:
            for i in range(n):
                extra = {"skip_special_tokens": False} if i == 0 else {}
                m = client.chat.completions.create(model="gpt-oss", messages=[{"role": "user", "content": r["user"]}],
                                                   tools=r["tools"], max_tokens=2048, temperature=1.0, extra_body=extra).choices[0].message
                print(json.dumps({"id": r["id"], "kind": r["kind"], "sample": i, "content": m.content, "tool_calls": [c.model_dump() for c in m.tool_calls or []],
                                  "reasoning": (m.model_extra or {}).get("reasoning") or getattr(m, "reasoning_content", None)})[:1500], flush=True)
    finally:
        proc.terminate()


@app.function(image=train_image, cpu=8, memory=64 * 1024, timeout=1800, volumes={"/vol": vol}, secrets=secrets)
def inspect_merged(name: str = "stage1-sft-gptoss-20b-genz-slang-merged"):
    """Debug: which tensors the merge changed against the base, by relative norm; an attention-only adapter moves q/k/v/o only."""
    import glob, json, torch
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    def index(d):
        out = {}
        for f in glob.glob(f"{d}/*.safetensors"):
            with safe_open(f, "pt") as h:
                out.update({k: (f, h.get_slice(k).get_shape(), h.get_slice(k).get_dtype()) for k in h.keys()})
        return out
    base = index(snapshot_download(BASE_MODEL, allow_patterns=["*.safetensors", "*.json"]))
    merged = index(f"{CK}/{name}")
    print("only base:", sorted(set(base) - set(merged))[:10], "only merged:", sorted(set(merged) - set(base))[:10])
    print(json.load(open(f"{CK}/{name}/config.json")).get("torch_dtype"), "| base dtype sample", next(iter(base.values()))[2])
    for k in sorted(set(base) & set(merged)):
        if ".layers.0." not in k and ".layers.12." not in k and "layers" in k:
            continue
        with safe_open(base[k][0], "pt") as hb, safe_open(merged[k][0], "pt") as hm:
            a, b = hb.get_tensor(k).float(), hm.get_tensor(k).float()
        rel = ((a - b).norm() / (a.norm() + 1e-12)).item() if a.shape == b.shape else float("nan")
        print(f"{k:70s} {str(tuple(a.shape)):>20s} {str(tuple(b.shape)):>20s} {base[k][2]:>6s} {merged[k][2]:>6s} rel={rel:.4g}")
