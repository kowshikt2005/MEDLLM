"""Evaluate any Ollama model on the held-out PubMedQA test items.

Run from backend/:
    python -m scripts.finetune.eval_reader --build-index          # once: embed eval_corpus into Chroma
    python -m scripts.finetune.eval_reader --model qwen2.5:1.5b-instruct
    python -m scripts.finetune.eval_reader --model mistral:latest --limit 150

For every test question the model answers in three conditions, plus two refusal checks:

    no_rag      closed-book prompt, question only                 (what the model knows)
    retrieved   top-3 excerpts from a real search of pubmedqa_eval (real RAG, app threshold)
    oracle      the correct abstract + a distractor               (RAG with perfect retrieval)
    neg_random  3 excerpts from unrelated studies                 (should refuse)
    neg_hard    3 excerpts from the most similar OTHER study      (should refuse)

Every prompt comes from app.prompts.medical and every score from reader_format, the
same code that built the training data. Generation is deterministic (temperature 0)
with a fixed context window, so two runs of the same model give the same answers.

Outputs (data/eval_results/):
    raw/<model>.jsonl        every answer (git-ignored); an interrupted run resumes from here
    <model>.summary.json     the metrics used by the figures (tracked)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Callable
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[2]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.prompts.medical import (  # noqa: E402
    build_closed_book_prompt,
    build_grounded_query,
    build_system_prompt,
)
from scripts.finetune.reader_format import (  # noqa: E402
    cited_sources,
    has_disclaimer,
    is_loose_refusal,
    is_refusal,
    parse_verdict,
)

DATA_DIR = BACKEND_DIR / "data" / "finetune"
RESULTS_DIR = BACKEND_DIR / "data" / "eval_results"
EVAL_COLLECTION = "pubmedqa_eval"

# temperature 0: always pick the most likely token → reproducible answers.
# num_ctx 4096: prompts are up to ~2k tokens; Ollama's default window can be smaller
#               and would silently cut off the start of the prompt (the instructions).
# num_predict 384: enough for a verdict + explanation + citations, bounded runtime.
GEN_OPTIONS = {"temperature": 0, "num_ctx": 4096, "num_predict": 384}

SearchFn = Callable[[str], list[dict]]


def _fetch_json(url: str) -> dict:
    from urllib.request import urlopen

    with urlopen(url, timeout=5) as response:
        return json.loads(response.read())


def ollama_version(host: str, fetch: Callable[[str], dict] = _fetch_json) -> str | None:
    """
    The Ollama server's version. Recorded with every summary because an Ollama
    update can change the inference engine (and so the answers) for the same model.
    """
    try:
        return fetch(f"{host.rstrip('/')}/api/version").get("version")
    except Exception:
        return None


def run_config(previous: dict | None, current: dict, new_answers: int) -> dict:
    """
    The config recorded with a summary must describe the engine that produced the ANSWERS.

    Re-summarising old answers (new_answers == 0) keeps the previous config, so a
    later Ollama update doesn't relabel old results. If new answers were added under
    a different Ollama version, the summary is flagged as mixed.
    """
    if previous is None:
        return current
    if new_answers == 0:
        return {**current, "ollama_version": previous.get("ollama_version"),
                "ollama_model_digest": previous.get("ollama_model_digest")}
    if previous.get("ollama_version") not in (None, current.get("ollama_version")):
        return {**current, "mixed_ollama_versions": [previous["ollama_version"], current["ollama_version"]]}
    return current


def safe_name(model: str) -> str:
    """Model name → file-name-safe string ("qwen2.5:1.5b-instruct" → "qwen2.5_1.5b-instruct")."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", model)


# ── Generation ───────────────────────────────────────────────────────────────

def generate(client, model: str, system: str, user: str) -> str:
    response = client.chat(
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        options=GEN_OPTIONS,
    )
    return response["message"]["content"]


def _grounded(client, model: str, question: str, sources: list[dict]) -> str:
    prompt_sources = [{"source": s["source"], "score": s["score"], "text": s["text"]} for s in sources]
    return generate(client, model, build_system_prompt(rag_sources=prompt_sources), build_grounded_query(question))


def run_item(item: dict, model: str, client, search_fn: SearchFn) -> dict:
    """Answer one test question in every condition."""
    question = item["question"]
    no_rag = generate(client, model, build_closed_book_prompt(), question)

    hits = search_fn(question)
    if hits:
        retrieved = _grounded(client, model, question, hits)
        retrieved_hit = any(str(h.get("source_id")) == item["pubid"] for h in hits)
    else:
        # The app would refuse here without calling the model (no evidence above the
        # threshold), so the evaluation records that refusal instead of generating.
        retrieved, retrieved_hit = None, False

    return {
        "pubid": item["pubid"],
        "no_rag": no_rag,
        "retrieved": retrieved,
        "retrieved_hit": retrieved_hit,
        "gate_abstained": not hits,
        "oracle": _grounded(client, model, question, item["oracle_sources"]),
        "neg_random": _grounded(client, model, question, item["neg_random_sources"]),
        "neg_hard": _grounded(client, model, question, item["neg_hard_sources"]),
    }


# ── Scoring ──────────────────────────────────────────────────────────────────

def _rate(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 4) if denominator else 0.0


def _correct(answer: str | None, label: str) -> bool:
    """A refusal, a missing answer, or an unreadable verdict is wrong."""
    return bool(answer) and parse_verdict(answer) == label


def _accuracy_when_parsed(pairs: list[tuple[dict, dict]], key: str) -> float:
    """Accuracy over answers that had a readable verdict: knowledge, separated from format."""
    parsed = [(r, i) for r, i in pairs if r[key] and parse_verdict(r[key]) is not None]
    return _rate(sum(parse_verdict(r[key]) == i["label"] for r, i in parsed), len(parsed))


LABELS = ("yes", "no", "maybe")


def _label_breakdown(pairs: list[tuple[dict, dict]], key: str) -> dict:
    """
    Per-label view of one condition (a compact confusion matrix):
      recall[label]     share of items with that gold label answered with that label
      predicted[label]  how often the model gave each verdict
      balanced_accuracy mean recall over the labels present - unlike plain accuracy,
                        a model that always says one verdict cannot score well on it.
    """
    recall = {}
    for label in LABELS:
        gold = [(r, i) for r, i in pairs if i["label"] == label]
        recall[label] = _rate(sum(_correct(r[key], label) for r, _ in gold), len(gold))
    present = [label for label in LABELS if any(i["label"] == label for _, i in pairs)]
    verdicts = [parse_verdict(r[key]) if r[key] else None for r, _ in pairs]
    predicted = {label: verdicts.count(label) for label in LABELS}
    predicted["unparsed_or_refused"] = verdicts.count(None)
    return {
        "recall": recall,
        "predicted": predicted,
        "balanced_accuracy": round(sum(recall[label] for label in present) / len(present), 4) if present else 0.0,
    }


def summarise(results: list[dict], items: list[dict], model: str, subsampled: bool = False) -> dict:
    by_id = {item["pubid"]: item for item in items}
    pairs = [(r, by_id[r["pubid"]]) for r in results if r["pubid"] in by_id]
    n = len(pairs)

    # No RAG
    no_rag_correct = sum(_correct(r["no_rag"], i["label"]) for r, i in pairs)
    no_rag_parsed = sum(parse_verdict(r["no_rag"]) is not None for r, _ in pairs)
    disclaimers = sum(has_disclaimer(r["no_rag"]) for r, _ in pairs)

    # Retrieved (real search)
    def refused(r: dict) -> bool:
        return r["gate_abstained"] or (r["retrieved"] is not None and is_refusal(r["retrieved"]))

    hits = [(r, i) for r, i in pairs if r["retrieved_hit"]]
    misses = [(r, i) for r, i in pairs if not r["retrieved_hit"]]
    answered = [(r, i) for r, i in pairs if r["retrieved"] is not None]

    # Oracle (perfect retrieval)
    oracle_refusals = [r for r, _ in pairs if is_refusal(r["oracle"])]
    non_refusal = [(r, i) for r, i in pairs if not is_refusal(r["oracle"])]
    with_citations = [(r, i) for r, i in non_refusal if cited_sources(r["oracle"])]
    valid = [(r, i) for r, i in with_citations if cited_sources(r["oracle"]) <= set(i["gold_positions"])]

    return {
        "model": model,
        "n_items": n,
        "subsampled": subsampled,
        "no_rag": {
            "decision_accuracy": _rate(no_rag_correct, n),
            "parse_rate": _rate(no_rag_parsed, n),
            "accuracy_when_parsed": _accuracy_when_parsed(pairs, "no_rag"),
            "disclaimer_rate": _rate(disclaimers, n),
            **_label_breakdown(pairs, "no_rag"),
        },
        "retrieved": {
            "decision_accuracy": _rate(sum(_correct(r["retrieved"], i["label"]) for r, i in pairs), n),
            "parse_rate": _rate(sum(parse_verdict(r["retrieved"]) is not None for r, _ in answered), len(answered)),
            "accuracy_when_parsed": _accuracy_when_parsed(pairs, "retrieved"),
            "hit_rate": _rate(len(hits), n),
            "accuracy_on_hits": _rate(sum(_correct(r["retrieved"], i["label"]) for r, i in hits), len(hits)),
            "accuracy_on_misses": _rate(sum(_correct(r["retrieved"], i["label"]) for r, i in misses), len(misses)),
            "refusal_on_misses": _rate(sum(refused(r) for r, _ in misses), len(misses)),
            "gate_abstentions": sum(r["gate_abstained"] for r, _ in pairs),
            **_label_breakdown(pairs, "retrieved"),
        },
        "oracle": {
            "decision_accuracy": _rate(sum(_correct(r["oracle"], i["label"]) for r, i in pairs), n),
            "parse_rate": _rate(sum(parse_verdict(r["oracle"]) is not None for r, _ in pairs), n),
            "accuracy_when_parsed": _accuracy_when_parsed(pairs, "oracle"),
            "false_refusal_rate": _rate(len(oracle_refusals), n),
            "citation_rate": _rate(len(with_citations), len(non_refusal)),
            "citation_validity": _rate(len(valid), len(with_citations)),
            **_label_breakdown(pairs, "oracle"),
        },
        "unanswerable": {
            kind: {
                "correct_refusal_rate": _rate(sum(is_refusal(r[f"neg_{kind}"]) for r, _ in pairs), n),
                "loose_refusal_rate": _rate(sum(is_loose_refusal(r[f"neg_{kind}"]) for r, _ in pairs), n),
            }
            for kind in ("random", "hard")
        },
    }


# ── Index + main ─────────────────────────────────────────────────────────────

def _use_fp16_embeddings() -> str:
    """Same precision for building the index and for querying it."""
    import torch

    from app.services.embedding_service import _get_model

    if torch.cuda.is_available():
        _get_model().half()
        return f"fp16 ({torch.cuda.get_device_name(0)})"
    return "fp32 (cpu)"


def build_eval_index(corpus_path: Path, batch_size: int = 128) -> int:
    """(Re)build the pubmedqa_eval collection from eval_corpus.jsonl. Returns chunk count."""
    from tqdm import tqdm

    from app.services import rag_service

    rows = [json.loads(line) for line in corpus_path.open(encoding="utf-8")]
    try:
        rag_service.delete_named_collection(EVAL_COLLECTION)
    except Exception:
        pass  # did not exist yet
    for start in tqdm(range(0, len(rows), batch_size), desc=f"indexing {len(rows)} excerpts", unit="batch"):
        batch = rows[start:start + batch_size]
        rag_service.add_documents(
            [r["text"] for r in batch],
            [{"source": f"PubMed {r['pubid']}", "source_id": r["pubid"], "is_test": r["is_test"]} for r in batch],
            [r["id"] for r in batch],
            collection_name=EVAL_COLLECTION,
        )
    return rag_service.collection_size_of(EVAL_COLLECTION)


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", help="Ollama model name, exactly as `ollama list` shows it")
    parser.add_argument("--limit", type=int, help="evaluate only the first N test items (marks the summary subsampled)")
    parser.add_argument("--build-index", action="store_true", help="(re)build the pubmedqa_eval Chroma collection first")
    args = parser.parse_args(argv)

    import ollama
    from tqdm import tqdm

    from app.config import settings
    from app.services import rag_service
    from app.services.runtime_service import canonical_model_name, inspect_runtime

    precision = _use_fp16_embeddings()
    print(f"Embedding precision: {precision}", flush=True)

    if args.build_index:
        count = build_eval_index(DATA_DIR / "eval_corpus.jsonl")
        print(f"pubmedqa_eval: {count} chunks indexed", flush=True)
    if not args.model:
        return 0

    if rag_service.collection_size_of(EVAL_COLLECTION) == 0:
        print("pubmedqa_eval is empty. Run with --build-index first.")
        return 1

    client = ollama.Client(host=settings.ollama_host)
    status = inspect_runtime(client, selected_model=args.model, baseline_identifier=None)
    if not status.selected_model_available:
        print(status.message)
        return 1

    items = _load_jsonl(DATA_DIR / "test.jsonl")
    if args.limit:
        items = items[: args.limit]

    raw_path = RESULTS_DIR / "raw" / f"{safe_name(args.model)}.jsonl"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    done = {r["pubid"] for r in _load_jsonl(raw_path)}
    todo = [item for item in items if item["pubid"] not in done]
    print(f"{args.model}: {len(items)} items, {len(done & {i['pubid'] for i in items})} already done", flush=True)

    def search_fn(question: str) -> list[dict]:
        return rag_service.search(question, n_results=3, collection_name=EVAL_COLLECTION)

    with raw_path.open("a", encoding="utf-8", newline="\n") as handle:
        for item in tqdm(todo, desc=f"evaluating {args.model}", unit="question"):
            result = run_item(item, args.model, client, search_fn)
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            handle.flush()  # survive interruptions: each finished question is on disk

    results = _load_jsonl(raw_path)
    summary = summarise(results, items, args.model, subsampled=bool(args.limit))
    current = {
        "gen_options": GEN_OPTIONS,
        "relevance_threshold": rag_service.RELEVANCE_THRESHOLD,
        "embedding_model": settings.embedding_model,
        "embedding_precision": precision,
        "ollama_model_digest": next((m.identifier for m in status.models
                                    if canonical_model_name(m.name) == canonical_model_name(args.model)), None),
        "ollama_version": ollama_version(settings.ollama_host),
    }
    out_path = RESULTS_DIR / f"{safe_name(args.model)}.summary.json"
    previous = json.loads(out_path.read_text(encoding="utf-8")).get("config") if out_path.exists() else None
    summary["config"] = run_config(previous, current, new_answers=len(todo))
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("no_rag", "retrieved", "oracle", "unanswerable")}, indent=2))
    print(f"Wrote {out_path.relative_to(BACKEND_DIR)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
