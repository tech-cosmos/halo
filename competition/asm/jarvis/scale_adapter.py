"""Write a copy of a LoRA adapter whose update is scaled by a factor at inference: lora_alpha times the factor.

PEFT applies each LoRA update as B A x * lora_alpha / r, so the copy's update is the source's times the factor, with
the same weights. Refuses configs where the scaling is not lora_alpha / r for every module.
    python competition/asm/jarvis/scale_adapter.py SRC DST FACTOR
"""

import json
import shutil
import sys
from pathlib import Path

WEIGHTS = "adapter_model.safetensors"


def scale_adapter(src, dst, factor):
    """Write DST = SRC with lora_alpha times `factor`; raises on a non-LoRA, rsLoRA, DoRA or per-module-alpha config."""
    src, dst = Path(src), Path(dst)
    config = json.loads((src / "adapter_config.json").read_text())
    if config.get("peft_type") != "LORA" or config.get("use_rslora") or config.get("use_dora"):
        raise ValueError(f"{src}: only plain LoRA scales by lora_alpha / r (peft_type, use_rslora, use_dora)")
    if config.get("alpha_pattern") or config.get("rank_pattern"):
        raise ValueError(f"{src}: alpha_pattern or rank_pattern sets a per-module scaling this copy would not scale")
    if not factor > 0:
        raise ValueError(f"factor must be positive, got {factor}")
    alpha = config["lora_alpha"] * factor
    config["lora_alpha"] = int(alpha) if float(alpha).is_integer() else alpha
    dst.mkdir(parents=True, exist_ok=False)
    shutil.copy2(src / WEIGHTS, dst / WEIGHTS)
    (dst / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")
    return config["lora_alpha"]


if __name__ == "__main__":
    source, target, scale = sys.argv[1], sys.argv[2], float(sys.argv[3])
    print(f"SCALED {source} x{scale} -> {target}: lora_alpha {scale_adapter(source, target, scale)}")  # noqa: T201
