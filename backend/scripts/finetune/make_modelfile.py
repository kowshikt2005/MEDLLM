"""Write an Ollama Modelfile for a fine-tuned GGUF, reusing the base model's template.

Run from backend/ after downloading the GGUF from Colab:
    python -m scripts.finetune.make_modelfile --base qwen2.5:1.5b-instruct \
        --gguf finetune/medllm-reader-1.5b-Q4_K_M.gguf --out finetune/Modelfile.1.5b
    ollama create medllm-reader-1.5b -f finetune/Modelfile.1.5b

Why reuse the base Modelfile:
    A Modelfile tells Ollama how to turn chat messages into the exact token text the
    model expects (the TEMPLATE, here Qwen's ChatML: <|im_start|>role ... <|im_end|>).
    The fine-tune was trained on that same layout, and the base model was evaluated
    through it, so copying it verbatim keeps training, serving and the before/after
    comparison consistent. A wrong template is the classic cause of a fine-tune that
    "works in Colab but talks nonsense in Ollama".

Only three things change: FROM points at our GGUF (relative to the Modelfile), and temperature 0 / num_ctx 4096
become defaults (the app's normal chat does not pass these options itself).
"""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

OUR_PARAMETERS = ["PARAMETER temperature 0", "PARAMETER num_ctx 4096"]
_REPLACED_PARAMETERS = ("temperature", "num_ctx")


def make_modelfile(base_modelfile: str, gguf_path: str) -> str:
    """
    Copy the base Modelfile, pointing FROM at gguf_path.

    Multi-line blocks (TEMPLATE \"\"\"...\"\"\", LICENSE \"\"\"...\"\"\") are copied untouched,
    even if a line inside them happens to start with "FROM". Outside blocks: the
    generated "# ..." hint comments are dropped, FROM is replaced once, and any
    existing temperature/num_ctx PARAMETER is replaced by ours.
    """
    out: list[str] = []
    in_block = False
    wrote_from = False
    for line in base_modelfile.splitlines():
        if in_block:
            out.append(line)
            if line.count('"""') % 2 == 1:
                in_block = False
            continue

        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        if stripped.startswith("FROM "):
            if not wrote_from:
                out.append(f"FROM {gguf_path}")
                wrote_from = True
            continue
        parts = stripped.split()
        if len(parts) >= 2 and parts[0] == "PARAMETER" and parts[1] in _REPLACED_PARAMETERS:
            continue

        out.append(line)
        if line.count('"""') % 2 == 1:
            in_block = True

    if not wrote_from:
        out.insert(0, f"FROM {gguf_path}")
    out.extend(OUR_PARAMETERS)
    return "\n".join(out) + "\n"


def relative_from(gguf: Path, modelfile: Path) -> str:
    """
    The GGUF path as Ollama should see it from the Modelfile's folder ("./x.gguf").

    Ollama resolves a relative FROM against the Modelfile's directory, so a relative
    path keeps the committed Modelfile portable (no machine-specific absolute path).
    """
    rel = Path(os.path.relpath(Path(gguf).resolve(), Path(modelfile).resolve().parent)).as_posix()
    return rel if rel.startswith("../") else f"./{rel}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write a Modelfile for a fine-tuned GGUF")
    parser.add_argument("--base", required=True, help="base Ollama model, e.g. qwen2.5:1.5b-instruct")
    parser.add_argument("--gguf", required=True, help="path to the fine-tuned .gguf file")
    parser.add_argument("--out", required=True, help="where to write the Modelfile")
    args = parser.parse_args(argv)

    gguf = Path(args.gguf).resolve()
    if not gguf.exists():
        print(f"GGUF not found: {gguf}")
        return 1
    base = subprocess.run(
        ["ollama", "show", args.base, "--modelfile"],
        capture_output=True, text=True, encoding="utf-8", check=True,
    ).stdout
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    from_path = relative_from(gguf, out_path)
    out_path.write_text(make_modelfile(base, from_path), encoding="utf-8")
    print(f"Wrote {out_path}  (FROM {from_path})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
