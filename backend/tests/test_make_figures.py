"""Figures are rendered from saved summary JSON only - never from re-running models."""

import json

from scripts.finetune.make_figures import (
    FIGURE_NAMES,
    MODELS,
    finetune_gain,
    load_summaries,
    render_all,
)


def _summary(oracle: float, retrieved: float, no_rag: float) -> dict:
    labels = {"recall": {"yes": 0.5, "no": 0.5, "maybe": 0.0}}
    return {
        "n_items": 500,
        "no_rag": {"decision_accuracy": no_rag, **labels},
        "retrieved": {"decision_accuracy": retrieved, **labels},
        "oracle": {"decision_accuracy": oracle, "citation_rate": 0.5, "citation_validity": 0.9,
                   "false_refusal_rate": 0.01, **labels},
        "unanswerable": {"random": {"correct_refusal_rate": 0.9}, "hard": {"correct_refusal_rate": 0.4}},
    }


def test_finetune_gain_is_tuned_minus_base():
    g = finetune_gain({"b": _summary(0.40, 0.30, 0.50), "t": _summary(0.55, 0.40, 0.52)}, "b", "t")
    assert g == {"no_rag": 0.02, "retrieved": 0.10, "oracle": 0.15}


def test_load_summaries_reads_only_known_models(tmp_path):
    for key, (file_stem, _label) in MODELS.items():
        (tmp_path / f"{file_stem}.summary.json").write_text(json.dumps(_summary(0.5, 0.5, 0.5)))
    (tmp_path / "threshold-calibration.json").write_text("{}")
    assert set(load_summaries(tmp_path)) == set(MODELS)


def test_render_all_writes_every_figure(tmp_path):
    full = {key: _summary(0.5, 0.45, 0.5) for key in MODELS}
    paths = render_all(full, tmp_path, subset=full, baseline=0.584, subset_baseline=0.547)
    assert sorted(p.name for p in paths) == sorted(FIGURE_NAMES)
    assert all(p.stat().st_size > 10_000 for p in paths)
