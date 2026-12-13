"""Renders sample rows through Halo's gpt-oss harmony template and asserts the analysis channel and final marker survive."""
import datetime
import sys

import jinja2

TEMPLATE = sys.argv[1]  # path to halo-private/jinja-templates/gpt-oss/gpt-oss-harmony.jinja
MARKER = "<|start|>assistant<|channel|>final<|message|>"


def raise_exception(msg):
    raise jinja2.TemplateError(msg)


env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
env.globals.update(raise_exception=raise_exception, strftime_now=lambda f: datetime.date.today().strftime(f))
t = env.from_string(open(TEMPLATE).read())

chat = [{"role": "user", "content": "2+2?"}, {"role": "assistant", "thinking": "Add them: 4.", "content": "ngl it's 4 fr"}]
out = t.render(messages=chat, add_generation_prompt=False)
assert out.endswith("<|start|>assistant<|channel|>analysis<|message|>Add them: 4.<|end|>" + MARKER + "ngl it's 4 fr<|return|>"), out[-200:]

tools = [{"type": "function", "function": {"name": "get_x", "description": "d", "parameters": {"type": "object", "properties": {"a": {"type": "string"}}}}}]
tool_chat = [{"role": "user", "content": "x for a?"},
             {"role": "assistant", "content": "Need tool.", "tool_calls": [{"type": "function", "function": {"name": "get_x", "arguments": "{\"a\": \"b\"}"}}]},
             {"role": "tool", "content": "{\"x\": 3}"},
             {"role": "assistant", "thinking": "Tool says 3.", "content": "its 3 no cap"}]
out = t.render(messages=tool_chat, tools=tools, add_generation_prompt=False)
assert "to=functions.get_x<|channel|>commentary json<|message|>{\"a\": \"b\"}<|call|>" in out, out[-400:]
assert out.endswith("analysis<|message|>Tool says 3.<|end|>" + MARKER + "its 3 no cap<|return|>"), out[-200:]

plain = t.render(messages=[chat[0], {"role": "assistant", "content": "ngl it's 4 fr"}], add_generation_prompt=False)
assert plain.endswith("<|start|>assistant<|message|>ngl it's 4 fr<|return|>")  # the f7288eb shape: no channel at all
print("render ok: thinking renders as analysis, final marker present, tool call verbatim; a row without thinking renders channel-less")
