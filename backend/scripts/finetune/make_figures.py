"""Render the evaluation figures from saved summary JSON (never from re-running models).

Run from backend/:
    python -m scripts.finetune.make_figures

Reads  data/eval_results/<model>.summary.json   (full 500-question runs)
       data/eval_results/subset150-comparison.json (all models on the first 150 questions,
                                                    the subset the 7B reference ran on)
Writes docs/figures/*.png

Colour rules (dataviz method): categorical slots in fixed order, one colour per model
in every model-comparison chart; palette validated colourblind-safe (validate_palette.js);
lighter slots sit below 3:1 contrast, so every bar carries a visible value label.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[2]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

RESULTS_DIR = BACKEND_DIR / "data" / "eval_results"
FIGURES_DIR = BACKEND_DIR.parent / "docs" / "figures"

# key -> (summary file stem, display label). Order = colour slot order.
MODELS = {
    "base_1.5b": ("qwen2.5_1.5b-instruct", "Base 1.5B"),
    "tuned_1.5b": ("medllm-reader-1.5b", "Fine-tuned 1.5B"),
    "base_3b": ("qwen2.5_3b-instruct", "Base 3B"),
    "tuned_3b": ("medllm-reader-3b", "Fine-tuned 3B"),
    "mistral_7b": ("mistral_latest", "Mistral 7B (untuned)"),
}
FULL_RUN_MODELS = ["base_1.5b", "tuned_1.5b", "base_3b", "tuned_3b"]  # 500 questions each

# Validated categorical slots 1-5 (light surface).
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
MODEL_COLOURS = dict(zip(MODELS, SLOTS))
TEXT, TEXT_2, GRID, SURFACE = "#191919", "#666666", "#e5e5e5", "#ffffff"

CONDITIONS = [("no_rag", "No RAG\n(question only)"),
              ("retrieved", "RAG: real retrieval"),
              ("oracle", "RAG: correct abstract\ngiven")]

FIGURE_NAMES = [
    "decision-accuracy.png",
    "refusal-behaviour.png",
    "citation-validity.png",
    "finetune-gain-by-size.png",
    "yes-no-recall.png",
    "seven-b-reference.png",
]


def load_summaries(directory: Path) -> dict[str, dict]:
    """Summaries for the known models that exist in directory, keyed by model key."""
    found = {}
    for key, (stem, _label) in MODELS.items():
        path = Path(directory) / f"{stem}.summary.json"
        if path.exists():
            found[key] = json.loads(path.read_text(encoding="utf-8"))
    return found


def finetune_gain(summaries: dict, base: str, tuned: str) -> dict[str, float]:
    """Tuned minus base decision accuracy per condition (fractions, 2 decimals of a percent)."""
    return {cond: round(summaries[tuned][cond]["decision_accuracy"] - summaries[base][cond]["decision_accuracy"], 4)
            for cond, _ in CONDITIONS}


# ── Drawing ──────────────────────────────────────────────────────────────────

def _axes(title: str, subtitle: str, ylabel: str, width: float = 9.0):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(width, 5.2), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    import textwrap

    fig.suptitle(title, x=0.06, y=0.97, ha="left", fontsize=13, fontweight="bold", color=TEXT)
    ax.set_title(textwrap.fill(subtitle, width=int(width * 13)), loc="left", fontsize=9.5, color=TEXT_2, pad=10)
    ax.set_ylabel(ylabel, color=TEXT_2, fontsize=9.5)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    return fig, ax


def _grouped_bars(ax, groups: list[str], series: list[tuple[str, str, list[float]]], percent: bool = True,
                  signed: bool = False):
    """series = [(label, colour, values-per-group)]. Draws bars with a surface gap and value labels."""
    import numpy as np

    n = len(series)
    width = 0.8 / n
    x = np.arange(len(groups))
    for s, (label, colour, values) in enumerate(series):
        # Scale BEFORE drawing so matplotlib's automatic axis limits use the plotted units.
        shown = [v * 100 if percent else v for v in values]
        positions = x - 0.4 + width * (s + 0.5)
        bars = ax.bar(positions, shown, width=width, color=colour, label=label,
                      edgecolor=SURFACE, linewidth=1.5)  # 2px surface gap between adjacent bars
        for bar, value in zip(bars, shown):
            text = f"{value:+.1f}" if signed else f"{value:.1f}"
            ax.annotate(text, (bar.get_x() + bar.get_width() / 2, value),
                        xytext=(0, 2 if value >= 0 else -2), textcoords="offset points",
                        ha="center", va="bottom" if value >= 0 else "top", fontsize=7.5, color=TEXT)
    ax.set_xticks(x, groups)
    ax.tick_params(axis="x", colors=TEXT, labelsize=9)


def _baseline(ax, value: float, label: str):
    """Dashed reference line, named in the legend (an in-plot label collides with bar values)."""
    ax.axhline(value * 100, color=TEXT_2, linewidth=1.2, linestyle=(0, (4, 3)), label=label)


def _legend(ax, ncol: int):
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.13), ncol=ncol, frameon=False,
              fontsize=8.5, labelcolor=TEXT, handlelength=1.2)


def _save(fig, out_dir: Path, name: str) -> Path:
    import matplotlib.pyplot as plt

    path = Path(out_dir) / name
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return path


def render_all(summaries: dict, out_dir: Path, subset: dict | None = None,
               baseline: float = 0.584, subset_baseline: float = 0.547) -> list[Path]:
    """Render every figure. summaries: full 500-question runs; subset: all models on 150 questions."""
    import matplotlib

    matplotlib.use("Agg")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    full = [k for k in FULL_RUN_MODELS if k in summaries]
    label = {k: MODELS[k][1] for k in MODELS}
    paths: list[Path] = []

    # 1. Decision accuracy by condition
    fig, ax = _axes("Fine-tuning made retrieved evidence useful",
                    "Decision accuracy (yes / no / mixed vs expert label), 500 held-out PubMedQA questions",
                    "Accuracy (%)")
    _grouped_bars(ax, [c[1] for c in CONDITIONS],
                  [(label[k], MODEL_COLOURS[k], [summaries[k][c]["decision_accuracy"] for c, _ in CONDITIONS])
                   for k in full])
    ax.set_ylim(0, 100)
    _baseline(ax, baseline, f'always answering "yes" = {baseline * 100:.1f}%')
    _legend(ax, len(full) + 1)
    paths.append(_save(fig, out_dir, FIGURE_NAMES[0]))

    # 2. Refusal behaviour
    groups = ["Refuses unrelated\nexcerpts (higher = better)", "Refuses look-alike study\n(higher = better)",
              "Refuses although correct\nabstract given (lower = better)"]
    fig, ax = _axes("Refusing when the evidence doesn't fit",
                    "Share of answers that are the exact refusal sentence, 500 questions per condition",
                    "Refusal rate (%)")
    _grouped_bars(ax, groups, [(label[k], MODEL_COLOURS[k],
                                [summaries[k]["unanswerable"]["random"]["correct_refusal_rate"],
                                 summaries[k]["unanswerable"]["hard"]["correct_refusal_rate"],
                                 summaries[k]["oracle"]["false_refusal_rate"]]) for k in full])
    ax.set_ylim(0, 105)
    _legend(ax, len(full))
    paths.append(_save(fig, out_dir, FIGURE_NAMES[1]))

    # 3. Citations
    fig, ax = _axes("Citing the retrieved excerpts",
                    "Correct abstract given. Validity = cited [Source N] numbers all belong to the correct abstract "
                    "(easy layout: correct excerpts are [Source 1, 2] in 495/500 items)",
                    "Share of answers (%)")
    _grouped_bars(ax, ["Cites [Source N] at all", "Citations point only at\nthe correct abstract"],
                  [(label[k], MODEL_COLOURS[k], [summaries[k]["oracle"]["citation_rate"],
                                                 summaries[k]["oracle"]["citation_validity"]]) for k in full])
    ax.set_ylim(0, 105)
    _legend(ax, len(full))
    paths.append(_save(fig, out_dir, FIGURE_NAMES[2]))

    # 4. Fine-tuning gain by size
    sizes = [("1.5B", "base_1.5b", "tuned_1.5b"), ("3B", "base_3b", "tuned_3b")]
    fig, ax = _axes("Fine-tuning gain at each model size",
                    "Accuracy change, fine-tuned minus its own base model (percentage points). "
                    "The base 3B almost never gave a verdict, so its gain is mostly format.",
                    "Change in accuracy (points)")
    _grouped_bars(ax, [c[1] for c in CONDITIONS],
                  [(f"{name} model", SLOTS[i], list(finetune_gain(summaries, b, t).values()))
                   for i, (name, b, t) in enumerate(sizes) if b in summaries and t in summaries],
                  signed=True)
    ax.axhline(0, color=TEXT_2, linewidth=0.8)
    _legend(ax, 2)
    paths.append(_save(fig, out_dir, FIGURE_NAMES[3]))

    # 5. Yes / no recall (the bias story)
    fig, ax = _axes("From a \"yes machine\" to reading the evidence",
                    "Correct abstract given: share of true-yes and true-no questions answered correctly "
                    "(500 questions: 292 yes, 168 no)",
                    "Recall (%)")
    _grouped_bars(ax, [label[k] for k in full],
                  [('True answer "yes"', SLOTS[0], [summaries[k]["oracle"]["recall"]["yes"] for k in full]),
                   ('True answer "no"', SLOTS[1], [summaries[k]["oracle"]["recall"]["no"] for k in full])])
    ax.set_ylim(0, 105)
    _legend(ax, 2)
    paths.append(_save(fig, out_dir, FIGURE_NAMES[4]))

    # 6. 7B reference on the shared 150-question subset
    sub = subset or {}
    keys = [k for k in MODELS if k in sub]
    fig, ax = _axes("Fine-tuned small models vs an untuned 7B model",
                    "Decision accuracy on the first 150 test questions (the subset the 7B ran on; "
                    "small-sample: differences of a few points are noise)",
                    "Accuracy (%)", width=10.0)
    _grouped_bars(ax, ["RAG: real retrieval", "RAG: correct abstract given"],
                  [(label[k], MODEL_COLOURS[k], [sub[k]["retrieved"]["decision_accuracy"],
                                                 sub[k]["oracle"]["decision_accuracy"]]) for k in keys])
    ax.set_ylim(0, 100)
    _baseline(ax, subset_baseline, f'always "yes" on these 150 = {subset_baseline * 100:.1f}%')
    _legend(ax, 3)
    paths.append(_save(fig, out_dir, FIGURE_NAMES[5]))

    return paths


def main() -> int:
    summaries = load_summaries(RESULTS_DIR)
    subset_path = RESULTS_DIR / "subset150-comparison.json"
    subset_raw = json.loads(subset_path.read_text(encoding="utf-8")) if subset_path.exists() else {}
    subset = {key: subset_raw[stem] for key, (stem, _) in MODELS.items() if stem in subset_raw}

    test_path = BACKEND_DIR / "data" / "finetune" / "test.jsonl"
    labels = [json.loads(line)["label"] for line in test_path.open(encoding="utf-8")]
    baseline = labels.count("yes") / len(labels)
    subset_baseline = labels[:150].count("yes") / 150

    for path in render_all(summaries, FIGURES_DIR, subset=subset, baseline=baseline, subset_baseline=subset_baseline):
        print("wrote", path.relative_to(BACKEND_DIR.parent))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
