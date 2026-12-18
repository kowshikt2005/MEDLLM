"""Build the grounded-reader + closed-book fine-tuning dataset from PubMedQA.

Run from backend/ (downloads PubMedQA into the Hugging Face cache on first run):
    python -m scripts.finetune.build_reader_dataset

Outputs in data/finetune/ (the .jsonl files are git-ignored; the manifest is tracked):
    train.jsonl         chat-format training examples          (Colab training)
    val.jsonl           chat-format validation examples        (eval loss during training)
    test.jsonl          one item per held-out question, with sources for every condition (eval)
    eval_corpus.jsonl   abstract sections for the retrieval eval index
    dataset-manifest.json   seed, counts, dataset revision, SHA-256 of every file

Where each split comes from (so nothing the model is tested on is ever trained on):
    pqa_labeled (1000, expert labels)  → 500 test + the rest validation   (seed-42 split)
    pqa_artificial (~211k, auto labels) → training rows + training distractor pool
    pqa_unlabeled (~61k)               → test/eval-index distractors only

Shortcut guards (found by inspecting the first build):
    - pqa_artificial is ~89% "yes", so training rows with a verdict are drawn 50/50 yes/no
      (take_balanced); otherwise "always say Yes" would look like a good strategy.
    - excerpts sorted best-first put the right abstract at [Source 1, 2] almost always, so
      one third of grounded examples get a shuffled order; the model must read to cite.

Pipeline: PLAN every example (all random choices) → EMBED every text once, in large
batches → RENDER the examples from the cached vectors.

Every prompt is produced by the app's own functions (app.prompts.medical) and every
target by scripts.finetune.reader_format, so training text == serving text.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Literal

BACKEND_DIR = Path(__file__).resolve().parents[2]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.prompts.medical import (  # noqa: E402
    NO_RETRIEVED_EVIDENCE_MESSAGE,
    OPEN_FORM_TEMPLATE,
    build_closed_book_prompt,
    build_grounded_query,
    build_system_prompt,
)
from scripts.finetune.reader_format import closed_book_target, grounded_target  # noqa: E402

OUT_DIR = BACKEND_DIR / "data" / "finetune"
DATASET_REPO = "qiaojin/PubMedQA"

# Prompts longer than this (~2.2k tokens) risk being cut off by a 2048-4096 token
# context window, which would silently drop instructions. Such rows are dropped.
MAX_PROMPT_CHARS = 9000

# The correct abstract fills at most 2 of the 3 excerpt slots, so every grounded
# prompt also contains at least one excerpt the model must learn to ignore.
GOLD_MAX_SOURCES = 2
TOTAL_SOURCES = 3

# Every SHUFFLE_EVERY-th answerable example gets a shuffled excerpt order.
SHUFFLE_EVERY = 3

MIX = {
    "grounded_verdict": 0.225,
    "grounded_open": 0.225,
    "unanswerable_random": 0.15,
    "unanswerable_hard": 0.15,
    "closed_book": 0.25,
}

Scorer = Callable[[str, list[str]], list[float]]
Item = dict  # {"pubid": str, "text": str}


# ── Rows and sources ─────────────────────────────────────────────────────────

def normalise_row(raw: dict) -> dict:
    """PubMedQA record → the flat shape used everywhere below."""
    label = raw.get("final_decision")
    return {
        "pubid": str(raw["pubid"]),
        "question": raw["question"],
        "contexts": list(raw["context"]["contexts"]),
        "long_answer": raw.get("long_answer") or "",
        "label": label.lower() if isinstance(label, str) else None,
    }


def source_label(pubid: str) -> str:
    return f"PubMed {pubid}"


def section_sources(sections: list[str], max_sources: int = GOLD_MAX_SOURCES) -> list[str]:
    """Merge adjacent abstract sections into at most max_sources excerpts (order kept)."""
    k = max(1, min(max_sources, len(sections)))
    base, extra = divmod(len(sections), k)
    groups, start = [], 0
    for i in range(k):
        size = base + (1 if i < extra else 0)
        groups.append("\n".join(sections[start:start + size]))
        start += size
    return groups


def rank_sources(question: str, items: list[Item], scorer: Scorer) -> list[dict]:
    """
    Score items against the question and order them best-first, exactly as the
    app's retriever hands excerpts to the model. (Stable sort: ties keep order.)
    """
    scores = scorer(question, [item["text"] for item in items])
    ranked = sorted(zip(items, scores), key=lambda pair: -pair[1])
    return [
        {"source": source_label(item["pubid"]), "score": round(float(score), 3),
         "text": item["text"], "pubid": item["pubid"]}
        for item, score in ranked
    ]


def _prompt_sources(ranked: list[dict]) -> list[dict]:
    """Drop the internal pubid; the prompt sees only label, score, text."""
    return [{"source": r["source"], "score": r["score"], "text": r["text"]} for r in ranked]


def _gold_positions(ranked: list[dict], pubid: str) -> list[int]:
    return [i + 1 for i, r in enumerate(ranked) if r["pubid"] == pubid]


def _gold_items(row: dict) -> list[Item]:
    return [{"pubid": row["pubid"], "text": t} for t in section_sources(row["contexts"])]


def _grounded_items(row: dict, distractors: list[Item]) -> list[Item]:
    gold = _gold_items(row)
    return gold + distractors[: max(0, TOTAL_SOURCES - len(gold))]


def _example(system: str, user: str, assistant: str, meta: dict) -> dict:
    return {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        "meta": meta,
    }


# ── Example builders ─────────────────────────────────────────────────────────

def make_grounded_example(
    row: dict,
    distractors: list[Item],
    form: Literal["verdict", "open"],
    scorer: Scorer,
    shuffle_rng: random.Random | None = None,
) -> dict:
    """
    Right abstract present among distractors → cited answer.

    With shuffle_rng the excerpts are put in random order instead of best-first,
    and the target cites wherever the right excerpts ended up.
    """
    ranked = rank_sources(row["question"], _grounded_items(row, distractors), scorer)
    if shuffle_rng is not None:
        ranked = list(ranked)
        shuffle_rng.shuffle(ranked)
    positions = _gold_positions(ranked, row["pubid"])
    question = row["question"] if form == "verdict" else OPEN_FORM_TEMPLATE.format(question=row["question"])
    return _example(
        build_system_prompt(rag_sources=_prompt_sources(ranked)),
        build_grounded_query(question),
        grounded_target(row["label"], row["long_answer"], positions, form),
        {"type": f"grounded_{form}", "pubid": row["pubid"], "label": row["label"],
         "gold_positions": positions, "order": "shuffled" if shuffle_rng is not None else "ranked"},
    )


def make_unanswerable_example(
    question: str,
    pubid: str,
    distractors: list[Item],
    negative: Literal["random", "hard"],
    scorer: Scorer,
) -> dict:
    """Only other abstracts present → the exact refusal."""
    ranked = rank_sources(question, distractors[:TOTAL_SOURCES], scorer)
    return _example(
        build_system_prompt(rag_sources=_prompt_sources(ranked)),
        build_grounded_query(question),
        NO_RETRIEVED_EVIDENCE_MESSAGE,
        {"type": f"unanswerable_{negative}", "pubid": pubid, "label": None, "gold_positions": []},
    )


def make_closed_book_example(row: dict) -> dict:
    """No sources → verdict + neutral explanation + disclaimer (model-only mode)."""
    return _example(
        build_closed_book_prompt(),
        row["question"],
        closed_book_target(row["label"], row["long_answer"]),
        {"type": "closed_book", "pubid": row["pubid"], "label": row["label"], "gold_positions": []},
    )


def make_test_item(
    row: dict,
    oracle_distractors: list[Item],
    random_negatives: list[Item],
    hard_negatives: list[Item],
    scorer: Scorer,
) -> dict:
    """One held-out question with the sources for every evaluation condition."""
    oracle = rank_sources(row["question"], _grounded_items(row, oracle_distractors), scorer)
    return {
        "pubid": row["pubid"],
        "question": row["question"],
        "label": row["label"],
        "long_answer": row["long_answer"],
        "oracle_sources": _prompt_sources(oracle),
        "gold_positions": _gold_positions(oracle, row["pubid"]),
        "neg_random_sources": _prompt_sources(rank_sources(row["question"], random_negatives[:TOTAL_SOURCES], scorer)),
        "neg_hard_sources": _prompt_sources(rank_sources(row["question"], hard_negatives[:TOTAL_SOURCES], scorer)),
    }


# ── Splits, leakage, sizing, balance ─────────────────────────────────────────

def split_labelled(rows: list[dict], seed: int = 42, test_size: int = 500) -> tuple[list[dict], list[dict]]:
    """Deterministic shuffle → (test, validation). Same seed, same split."""
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    return shuffled[:test_size], shuffled[test_size:]


def exclude_pubids(rows: list[dict], pubids: set[str]) -> list[dict]:
    """Leakage guard: drop any row whose study appears in validation or test."""
    return [row for row in rows if row["pubid"] not in pubids]


def take_balanced(pools: dict[str, list[dict]], n: int) -> list[dict]:
    """
    Take n rows, half "yes" and half "no", removing them from the pools.
    If one label runs out, the rest comes from the other so the count is still n.
    """
    want = {"yes": n - n // 2, "no": n // 2}
    taken: dict[str, list[dict]] = {}
    for label in ("yes", "no"):
        taken[label] = pools[label][: want[label]]
        del pools[label][: len(taken[label])]
    shortfall = n - len(taken["yes"]) - len(taken["no"])
    for label in ("yes", "no"):
        if shortfall <= 0:
            break
        extra = pools[label][:shortfall]
        del pools[label][: len(extra)]
        taken[label] += extra
        shortfall -= len(extra)
    return taken["yes"] + taken["no"]


def _example_chars(row: dict) -> int:
    return sum(len(message["content"]) for message in row["messages"])


def drop_overlong(rows: list[dict], max_chars: int = MAX_PROMPT_CHARS) -> tuple[list[dict], int]:
    kept = [row for row in rows if _example_chars(row) <= max_chars]
    return kept, len(rows) - len(kept)


def mix_counts(total: int, mix: dict[str, float] = MIX) -> dict[str, int]:
    """Split total by the mix fractions; leftover units go to the largest remainders."""
    exact = {name: total * share for name, share in mix.items()}
    counts = {name: int(value) for name, value in exact.items()}
    leftover = total - sum(counts.values())
    by_remainder = sorted(mix, key=lambda name: -(exact[name] - counts[name]))
    for name in by_remainder[:leftover]:
        counts[name] += 1
    return counts


def nearest_other(
    query_vecs: list[list[float]],
    query_pubids: list[str],
    pool_vecs: list[list[float]],
    pool_pubids: list[str],
) -> list[int]:
    """For each query, index of the most similar pool abstract from a DIFFERENT study."""
    import numpy as np

    q = np.asarray(query_vecs, dtype=np.float32)
    p = np.asarray(pool_vecs, dtype=np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-12
    p /= np.linalg.norm(p, axis=1, keepdims=True) + 1e-12
    sims = q @ p.T
    pool_ids = np.asarray(pool_pubids)
    for i, pubid in enumerate(query_pubids):
        sims[i, pool_ids == pubid] = -np.inf
    return sims.argmax(axis=1).tolist()


# ── Embedding-backed scorer ──────────────────────────────────────────────────

class CachedScorer:
    """
    Cosine relevance with the project embedding model; each text embedded once.

    prime() embeds many texts in large batches (fast on a GPU: per-call overhead is
    paid once per batch, not once per example). After priming, scoring is just
    dot products on cached vectors.
    """

    def __init__(
        self,
        embed_fn: Callable[[list[str]], list[list[float]]],
        batch_size: int = 64,
        show_progress: bool = True,
    ):
        self.embed_fn = embed_fn
        self.batch_size = batch_size
        self.show_progress = show_progress
        self.cache: dict[str, object] = {}

    def prime(self, texts: list[str], label: str = "texts") -> None:
        import numpy as np

        missing = list(dict.fromkeys(t for t in texts if t not in self.cache))
        if not missing:
            return
        batches = range(0, len(missing), self.batch_size)
        if self.show_progress:
            from tqdm import tqdm

            batches = tqdm(batches, desc=f"embedding {len(missing)} {label}", unit="batch")
        for start in batches:
            batch = missing[start:start + self.batch_size]
            for text, vec in zip(batch, self.embed_fn(batch)):
                v = np.asarray(vec, dtype=np.float32)
                self.cache[text] = v / (np.linalg.norm(v) + 1e-12)

    def vectors(self, texts: list[str], label: str = "texts") -> list:
        self.prime(texts, label)
        return [self.cache[t] for t in texts]

    def __call__(self, question: str, texts: list[str]) -> list[float]:
        self.prime([question, *texts])
        q = self.cache[question]
        return [float(q @ self.cache[t]) for t in texts]


# ── Main pipeline ────────────────────────────────────────────────────────────

def _abstract_text(row: dict) -> str:
    return " ".join(row["contexts"])[:2000]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _label_counts(rows: list[dict]) -> dict[str, int]:
    result: dict[str, int] = {}
    for row in rows:
        label = row["meta"].get("label")
        if label:
            result[label] = result.get(label, 0) + 1
    return dict(sorted(result.items()))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-size", type=int, default=6500)
    parser.add_argument("--hard-pool", type=int, default=8000, help="pqa_artificial abstracts used as training distractors")
    parser.add_argument("--eval-distractors", type=int, default=5000, help="pqa_unlabeled abstracts for test negatives + eval index")
    parser.add_argument("--keep-maybe-in-val", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args(argv)

    import torch
    from datasets import load_dataset
    from huggingface_hub import HfApi

    from app.services.embedding_service import _get_model, embed_texts

    rng = random.Random(args.seed)
    order_rng = random.Random(args.seed + 1)  # only used to shuffle excerpt order

    precision = "fp32 (cpu)"
    if torch.cuda.is_available():
        _get_model().half()  # fp16 on GPU: ~2x faster, embeddings differ only in late decimals
        precision = f"fp16 ({torch.cuda.get_device_name(0)})"
    print(f"Embedding precision: {precision}", flush=True)

    revision = HfApi().dataset_info(DATASET_REPO).sha
    print(f"PubMedQA revision {revision}", flush=True)

    def load(config: str) -> list[dict]:
        rows = [normalise_row(r) for r in load_dataset(DATASET_REPO, config, split="train", revision=revision)]
        print(f"  {config}: {len(rows)} rows", flush=True)
        return rows

    labelled, artificial, unlabelled = load("pqa_labeled"), load("pqa_artificial"), load("pqa_unlabeled")

    # 1. Held-out splits and leakage guard.
    test_rows, val_rows = split_labelled(labelled, seed=args.seed)
    held_out = {r["pubid"] for r in labelled}
    artificial = exclude_pubids(artificial, held_out)
    unlabelled = exclude_pubids(unlabelled, held_out)
    rng.shuffle(artificial)
    rng.shuffle(unlabelled)

    # 2. "maybe" coverage: pqa_artificial has none, so borrow labelled ones.
    moved_maybe: list[dict] = []
    if not any(r["label"] == "maybe" for r in artificial):
        maybe_val = [r for r in val_rows if r["label"] == "maybe"]
        moved_maybe = maybe_val[args.keep_maybe_in_val:]
        moved_ids = {r["pubid"] for r in moved_maybe}
        val_rows = [r for r in val_rows if r["pubid"] not in moved_ids]
        print(f"  pqa_artificial has no 'maybe'; moved {len(moved_maybe)} labelled maybe rows into training", flush=True)

    # 3. Row budgets. Rows that teach a verdict are drawn 50/50 yes/no.
    counts = mix_counts(args.train_size)
    pools = {"yes": [r for r in artificial if r["label"] == "yes"],
             "no": [r for r in artificial if r["label"] == "no"]}
    print(f"  pqa_artificial labels: yes={len(pools['yes'])} no={len(pools['no'])} → drawing verdict rows 50/50", flush=True)
    typed = {name: take_balanced(pools, counts[name]) for name in ("grounded_verdict", "grounded_open", "closed_book")}
    leftovers = pools["yes"] + pools["no"]
    rng.shuffle(leftovers)
    start = 0
    for name in ("unanswerable_random", "unanswerable_hard"):
        typed[name] = leftovers[start:start + counts[name]]
        start += counts[name]
    train_pool = leftovers[start:start + args.hard_pool]
    eval_pool = unlabelled[:args.eval_distractors]

    scorer = CachedScorer(embed_texts, batch_size=args.batch_size)

    def pool_sections(pool: list[dict]) -> list[list[Item]]:
        return [[{"pubid": r["pubid"], "text": t} for t in section_sources(r["contexts"])] for r in pool]

    train_pool_items, eval_pool_items = pool_sections(train_pool), pool_sections(eval_pool)

    def random_items(pool_items: list[list[Item]], exclude: str, n: int) -> list[Item]:
        chosen: list[Item] = []
        while len(chosen) < n:
            candidates = rng.choice(pool_items)
            if candidates[0]["pubid"] != exclude:
                chosen.append(rng.choice(candidates))
        return chosen

    def hard_items(rows: list[dict], pool: list[dict], pool_items: list[list[Item]], label: str) -> list[list[Item]]:
        """Sections of the nearest other abstract, topped up with random ones to 3."""
        if not rows:
            return []
        q_vecs = scorer.vectors([r["question"] for r in rows], f"{label} questions")
        p_vecs = scorer.vectors([_abstract_text(r) for r in pool], f"{label} pool abstracts")
        nearest = nearest_other(q_vecs, [r["pubid"] for r in rows], p_vecs, [r["pubid"] for r in pool])
        result = []
        for row, idx in zip(rows, nearest):
            items = list(pool_items[idx])
            items += random_items(pool_items, row["pubid"], TOTAL_SOURCES - len(items))
            result.append(items)
        return result

    # 4. PLAN: every example and its excerpts, with all random choices made here.
    print("Planning examples (mining hard negatives)...", flush=True)
    plans: list[dict] = []  # {"split", "kind", ...builder args}

    answerable = typed["grounded_verdict"] + typed["grounded_open"] + moved_maybe
    open_ids = {r["pubid"] for r in typed["grounded_open"]}
    # Shuffle before halving so hard distractors are spread over both forms.
    rng.shuffle(answerable)
    half = len(answerable) // 2  # half get a hard (nearest-study) distractor
    answerable_hard = hard_items(answerable[:half], train_pool, train_pool_items, "train")
    for i, row in enumerate(answerable):
        distractors = [answerable_hard[i][0]] if i < half else random_items(train_pool_items, row["pubid"], 1)
        plans.append({"split": "train", "kind": "grounded", "row": row, "distractors": distractors,
                      "form": "open" if row["pubid"] in open_ids else "verdict",
                      "shuffle": i % SHUFFLE_EVERY == SHUFFLE_EVERY - 1})
    for row in typed["unanswerable_random"]:
        plans.append({"split": "train", "kind": "unanswerable", "row": row, "negative": "random",
                      "distractors": random_items(train_pool_items, row["pubid"], TOTAL_SOURCES)})
    for row, items in zip(typed["unanswerable_hard"],
                          hard_items(typed["unanswerable_hard"], train_pool, train_pool_items, "train")):
        plans.append({"split": "train", "kind": "unanswerable", "row": row, "negative": "hard", "distractors": items})
    for row in typed["closed_book"] + moved_maybe:
        plans.append({"split": "train", "kind": "closed_book", "row": row})

    # Validation keeps the natural label distribution (it mirrors the test set).
    val_counts = mix_counts(len(val_rows))
    start = 0
    for name in MIX:
        rows = val_rows[start:start + val_counts[name]]
        start += val_counts[name]
        if name.startswith("grounded"):
            for r in rows:
                plans.append({"split": "val", "kind": "grounded", "row": r, "form": name.split("_")[1],
                              "distractors": random_items(train_pool_items, r["pubid"], 1), "shuffle": False})
        elif name == "unanswerable_random":
            for r in rows:
                plans.append({"split": "val", "kind": "unanswerable", "row": r, "negative": "random",
                              "distractors": random_items(train_pool_items, r["pubid"], TOTAL_SOURCES)})
        elif name == "unanswerable_hard":
            for r, items in zip(rows, hard_items(rows, train_pool, train_pool_items, "val")):
                plans.append({"split": "val", "kind": "unanswerable", "row": r, "negative": "hard", "distractors": items})
        else:
            for r in rows:
                plans.append({"split": "val", "kind": "closed_book", "row": r})

    # Test items: distractors only from pqa_unlabeled, never seen in training.
    for row, hard in zip(test_rows, hard_items(test_rows, eval_pool, eval_pool_items, "test")):
        plans.append({"split": "test", "kind": "test_item", "row": row,
                      "oracle": random_items(eval_pool_items, row["pubid"], 1),
                      "neg_random": random_items(eval_pool_items, row["pubid"], TOTAL_SOURCES),
                      "neg_hard": hard})

    # 5. EMBED: every text a scorer will see, once, in large batches.
    texts: list[str] = []
    for plan in plans:
        row = plan["row"]
        if plan["kind"] == "closed_book":
            continue
        texts.append(row["question"])
        if plan["kind"] == "grounded":
            texts += [item["text"] for item in _grounded_items(row, plan["distractors"])]
        elif plan["kind"] == "unanswerable":
            texts += [item["text"] for item in plan["distractors"][:TOTAL_SOURCES]]
        else:
            texts += [item["text"] for item in _grounded_items(row, plan["oracle"])]
            texts += [item["text"] for item in plan["neg_random"] + plan["neg_hard"]]
    scorer.prime(texts, "prompt excerpts + questions")

    # 6. RENDER: build every example from cached vectors (no more embedding).
    print("Rendering examples...", flush=True)
    out: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for plan in plans:
        row = plan["row"]
        if plan["kind"] == "grounded":
            out[plan["split"]].append(make_grounded_example(
                row, plan["distractors"], plan["form"], scorer,
                shuffle_rng=order_rng if plan["shuffle"] else None))
        elif plan["kind"] == "unanswerable":
            out[plan["split"]].append(make_unanswerable_example(
                row["question"], row["pubid"], plan["distractors"], plan["negative"], scorer))
        elif plan["kind"] == "closed_book":
            out[plan["split"]].append(make_closed_book_example(row))
        else:
            out["test"].append(make_test_item(row, plan["oracle"], plan["neg_random"], plan["neg_hard"], scorer))
    rng.shuffle(out["train"])

    # 7. Retrieval index corpus: test abstracts + distractor abstracts, as excerpts.
    corpus = []
    for rows, is_test in ((test_rows, True), (eval_pool, False)):
        for row in rows:
            for i, text in enumerate(section_sources(row["contexts"])):
                corpus.append({"id": f"{row['pubid']}_{i}", "text": text, "pubid": row["pubid"], "is_test": is_test})

    # 8. Length guard, write, manifest.
    train, dropped_train = drop_overlong(out["train"])
    val, dropped_val = drop_overlong(out["val"])
    test = out["test"]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    files = {"train.jsonl": train, "val.jsonl": val, "test.jsonl": test, "eval_corpus.jsonl": corpus}
    for name, rows in files.items():
        _write_jsonl(OUT_DIR / name, rows)

    def type_counts(rows: list[dict]) -> dict[str, int]:
        result: dict[str, int] = {}
        for row in rows:
            result[row["meta"]["type"]] = result.get(row["meta"]["type"], 0) + 1
        return dict(sorted(result.items()))

    manifest = {
        "schema_version": 2,
        "dataset": DATASET_REPO,
        "dataset_revision": revision,
        "licence_note": "PubMedQA is MIT-licensed per its repository; verify before redistribution.",
        "test_split_note": "Seed-based split of pqa_labeled, not the official PubMedQA leaderboard split.",
        "args": vars(args),
        "embedding_precision": precision,
        "counts": {
            "train": type_counts(train),
            "val": type_counts(val),
            "test_items": len(test),
            "eval_corpus_chunks": len(corpus),
        },
        "labels": {
            "train": _label_counts(train),
            "val": _label_counts(val),
            "test": dict(sorted({lab: sum(t["label"] == lab for t in test) for lab in ("yes", "no", "maybe")}.items())),
        },
        "shuffled_order_examples": sum(r["meta"].get("order") == "shuffled" for r in train),
        "dropped_overlong": {"train": dropped_train, "val": dropped_val},
        "maybe_rows_moved": len(moved_maybe),
        "max_prompt_chars": MAX_PROMPT_CHARS,
        "files": {name: {"sha256": _sha256(OUT_DIR / name), "rows": len(rows)} for name, rows in files.items()},
    }
    (OUT_DIR / "dataset-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("counts", "labels", "shuffled_order_examples")}, indent=2))
    print(f"dropped_overlong: {manifest['dropped_overlong']}  maybe_rows_moved: {len(moved_maybe)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
