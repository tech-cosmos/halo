"""Gradio demo for the writeup: one generated layout spec, drawn by the base model and the trained one side by side.

The browser renders each answer as an image, so no script inside it runs; the verifier's verdict per constraint
sits under each picture. Needs gradio (not in the Halo image) and one GPU. Not deployed.
Run: python competition/svg/demo.py --model <trained LoRA adapter directory>
"""

import argparse
import base64
import json
import re

import gradio as gr
from eval import resolve_model
from generator import FAMILIES, build_spec
from sample import CHAT_TEMPLATE, MODEL, REVISION
from textgen import Chat, ChatGenerator
from verifier import score

SVG_ELEMENT = re.compile(r"<svg\b.*?</svg>", re.DOTALL)
VERDICT_HEADERS = ["constraint", "on", "passed", "error (px)"]
GRADED = ("type", "err", "passed", "soft")


def _picture(text):
    found = SVG_ELEMENT.search(text)
    if found is None:
        return "<p>The answer holds no &lt;svg&gt; element.</p>"
    data = base64.b64encode(found.group(0).encode()).decode()
    return f'<img alt="answer" src="data:image/svg+xml;base64,{data}" style="max-width:100%;border:1px solid #bbb">'


def _verdict(spec, completion):
    """(summary line, one table row per constraint) of the verifier's score of one answer."""
    reward, details = score(spec, completion.text, completion.finish == "stop")
    summary = (
        f"reward {reward:.3f} · passes: {details.get('all_passed', False)} · stray shapes: {details.get('strays')}"
    )
    if details.get("gate"):
        summary += f" · gated: {details['gate']}"
    rows = [
        [
            c["type"],
            json.dumps({k: v for k, v in c.items() if k not in GRADED}),
            c["passed"],
            None if c["err"] is None else round(c["err"], 1),
        ]
        for c in details.get("constraints", [])
    ]
    return summary, rows


def build_app(generator, max_new_tokens):
    def draw(family, seed):
        spec = build_spec("eval", int(seed), family)
        chat = [Chat([{"role": "user", "content": spec["prompt"]}])]
        with generator.base_only():
            base = generator.generate(chat, max_new_tokens=max_new_tokens, batch_size=1)[0][0]
        trained = generator.generate(chat, max_new_tokens=max_new_tokens, batch_size=1)[0][0]
        side = "held out from training" if spec["held_out"] else "trained"
        header = f"{family} ({side}), canvas {spec['canvas'][0]}x{spec['canvas'][1]}, eval seed {int(seed)}"
        shown = [header, spec["prompt"]]
        for completion in (base, trained):
            shown += [_picture(completion.text), *_verdict(spec, completion)]
        return shown

    with gr.Blocks(title="SVG from a layout spec") as app:
        with gr.Row():
            family = gr.Dropdown(list(FAMILIES), value=FAMILIES[0], label="family")
            seed = gr.Number(value=0, precision=0, label="eval seed")
            go = gr.Button("Draw")
        header = gr.Markdown()
        prompt = gr.Textbox(label="spec (the model's prompt)", lines=6)
        outputs = [header, prompt]
        with gr.Row():
            for name in ("base model", "trained model"):
                with gr.Column():
                    gr.Markdown(f"**{name}**")
                    outputs += [gr.HTML(), gr.Markdown(), gr.Dataframe(headers=VERDICT_HEADERS)]
        go.click(draw, [family, seed], outputs)
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="trained LoRA adapter directory; its base answers beside it")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    args = parser.parse_args()
    base, adapter = resolve_model(args.model)
    if adapter is None:
        raise SystemExit(f"{args.model} holds no adapter_config.json: the demo compares an adapter with its base")
    pinned = base == MODEL
    generator = ChatGenerator(
        base, adapter, revision=REVISION if pinned else None, chat_template=CHAT_TEMPLATE if pinned else None
    )
    build_app(generator, args.max_new_tokens).launch()


if __name__ == "__main__":
    main()
