"""Dataset builder: turns PubMedQA rows into chat-format training/eval examples.

Everything here runs without network or a real embedding model: rows are tiny
in-memory dicts and the relevance scorer is a fake.
"""

from app.prompts.medical import (
    NO_RETRIEVED_EVIDENCE_MESSAGE,
    OPEN_FORM_TEMPLATE,
    build_closed_book_prompt,
    build_grounded_query,
    build_system_prompt,
)
from scripts.finetune.build_reader_dataset import (
    MIX,
    CachedScorer,
    drop_overlong,
    exclude_pubids,
    make_closed_book_example,
    make_grounded_example,
    make_test_item,
    make_unanswerable_example,
    mix_counts,
    nearest_other,
    normalise_row,
    rank_sources,
    section_sources,
    split_labelled,
    take_balanced,
)
from scripts.finetune.reader_format import closed_book_target

FAKE_ROW = {
    "pubid": "1",
    "question": "Does X help?",
    "contexts": ["A1", "A2", "A3"],
    "long_answer": "X helps.",
    "label": "yes",
}
DISTRACTOR = {"pubid": "9", "text": "D1"}


def fake_scorer(question, texts):
    # Gold abstract text (starts with "A") scores high, everything else low.
    return [0.9 if t.startswith("A") else 0.5 for t in texts]


# ── Sources ──────────────────────────────────────────────────────────────────

def test_section_sources_merges_adjacent_sections_down_to_max():
    assert section_sources(["a", "b", "c"], max_sources=2) == ["a\nb", "c"]
    assert section_sources(["a"], max_sources=2) == ["a"]


def test_rank_sources_orders_by_score_like_the_app():
    ranked = rank_sources("q", [{"pubid": "9", "text": "D"}, {"pubid": "1", "text": "A"}], fake_scorer)
    assert [r["text"] for r in ranked] == ["A", "D"]
    assert ranked[0] == {"source": "PubMed 1", "score": 0.9, "text": "A", "pubid": "1"}


# ── Example builders ─────────────────────────────────────────────────────────

def test_grounded_example_uses_app_prompt_code():
    row = make_grounded_example(FAKE_ROW, [DISTRACTOR], "verdict", fake_scorer)
    system, user, assistant = (m["content"] for m in row["messages"])
    expected_sources = [
        {"source": "PubMed 1", "score": 0.9, "text": "A1\nA2"},
        {"source": "PubMed 1", "score": 0.9, "text": "A3"},
        {"source": "PubMed 9", "score": 0.5, "text": "D1"},
    ]
    assert system == build_system_prompt(rag_sources=expected_sources)
    assert user == build_grounded_query("Does X help?")
    assert assistant == "Yes. X helps. [Source 1, 2]"
    assert row["meta"] == {"type": "grounded_verdict", "pubid": "1", "label": "yes",
                           "gold_positions": [1, 2], "order": "ranked"}


class ReverseRng:
    """Deterministic stand-in for random.Random: 'shuffle' reverses the list."""

    def shuffle(self, items):
        items.reverse()


def test_shuffled_order_moves_citations_to_match():
    # Fix for the position shortcut: the target must cite wherever the gold excerpts landed.
    row = make_grounded_example(FAKE_ROW, [DISTRACTOR], "verdict", fake_scorer, shuffle_rng=ReverseRng())
    assert "[Source 1: PubMed 9 | relevance: 0.5]" in row["messages"][0]["content"]
    assert row["messages"][2]["content"] == "Yes. X helps. [Source 2, 3]"
    assert row["meta"]["gold_positions"] == [2, 3] and row["meta"]["order"] == "shuffled"


def test_open_form_rephrases_question_and_has_no_verdict():
    row = make_grounded_example(FAKE_ROW, [DISTRACTOR], "open", fake_scorer)
    assert row["messages"][1]["content"] == build_grounded_query(OPEN_FORM_TEMPLATE.format(question="Does X help?"))
    assert row["messages"][2]["content"] == "X helps. [Source 1, 2]"
    assert row["meta"]["type"] == "grounded_open"


def test_unanswerable_target_is_exact_refusal():
    row = make_unanswerable_example(
        "q?", "1", [{"pubid": "7", "text": "d1"}, {"pubid": "8", "text": "d2"}], "hard", fake_scorer
    )
    assert row["messages"][2]["content"] == NO_RETRIEVED_EVIDENCE_MESSAGE
    assert row["meta"] == {"type": "unanswerable_hard", "pubid": "1", "label": None, "gold_positions": []}


def test_closed_book_example_matches_model_only_mode():
    row = make_closed_book_example(FAKE_ROW)
    system, user, assistant = (m["content"] for m in row["messages"])
    assert system == build_closed_book_prompt()
    assert user == "Does X help?"  # model_only mode sends the raw question
    assert assistant == closed_book_target("yes", "X helps.")


def test_test_item_carries_all_three_conditions():
    item = make_test_item(FAKE_ROW, [DISTRACTOR], [{"pubid": "7", "text": "r"}], [{"pubid": "8", "text": "h"}], fake_scorer)
    assert item["gold_positions"] == [1, 2]
    assert [s["text"] for s in item["oracle_sources"]] == ["A1\nA2", "A3", "D1"]
    assert item["neg_random_sources"][0]["source"] == "PubMed 7"
    assert item["neg_hard_sources"][0]["source"] == "PubMed 8"
    assert item["label"] == "yes" and item["question"] == "Does X help?"


# ── Splits, leakage, sizing ──────────────────────────────────────────────────

def test_split_is_deterministic_and_has_no_pubid_leakage():
    rows = [{"pubid": str(i)} for i in range(1000)]
    test, val = split_labelled(rows)
    assert len(test) == 500 and len(val) == 500
    assert not ({r["pubid"] for r in test} & {r["pubid"] for r in val})
    assert split_labelled(rows) == (test, val)


def test_training_excludes_val_and_test_pubids():
    rows = [{"pubid": "1"}, {"pubid": "2"}, {"pubid": "3"}]
    assert exclude_pubids(rows, {"2"}) == [{"pubid": "1"}, {"pubid": "3"}]


def test_drop_overlong_counts_dropped_rows():
    long_row = {"messages": [{"role": "user", "content": "x" * 200}]}
    short_row = {"messages": [{"role": "user", "content": "x" * 10}]}
    kept, dropped = drop_overlong([long_row, short_row], max_chars=100)
    assert kept == [short_row] and dropped == 1


def test_take_balanced_splits_yes_and_no_evenly():
    # Fix for the label shortcut: verdict examples must not be ~89% "yes".
    pools = {"yes": [{"id": f"y{i}"} for i in range(10)], "no": [{"id": f"n{i}"} for i in range(10)]}
    taken = take_balanced(pools, 6)
    assert [r["id"][0] for r in taken].count("y") == 3 and len(taken) == 6
    assert len(pools["yes"]) == 7 and len(pools["no"]) == 7  # taken rows are removed from the pools


def test_take_balanced_fills_from_the_other_label_when_one_runs_out():
    pools = {"yes": [{"id": f"y{i}"} for i in range(10)], "no": [{"id": "n0"}]}
    taken = take_balanced(pools, 4)
    assert len(taken) == 4 and sum(r["id"] == "n0" for r in taken) == 1


def test_cached_scorer_embeds_in_big_batches_once():
    # Fix for the slow run: texts are embedded in batches, never one example at a time.
    batch_sizes = []

    def fake_embed(texts):
        batch_sizes.append(len(texts))
        return [[1.0, float(len(t))] for t in texts]

    scorer = CachedScorer(fake_embed, batch_size=32, show_progress=False)
    scorer.prime([f"t{i}" for i in range(70)])
    assert batch_sizes == [32, 32, 6]
    scorer("t0", ["t1", "t2"])          # everything already cached
    assert batch_sizes == [32, 32, 6]


def test_mix_counts_sum_to_total():
    counts = mix_counts(6500)
    assert sum(counts.values()) == 6500 and set(counts) == set(MIX)
    assert counts["closed_book"] == 1625


def test_nearest_other_skips_same_pubid():
    idx = nearest_other([[1.0, 0.0]], ["a"], [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]], ["a", "b", "c"])
    assert idx == [1]


def test_normalise_row_reads_pubmedqa_shape():
    raw = {"pubid": 21645374, "question": "Q?", "context": {"contexts": ["c1", "c2"], "labels": ["B", "R"]},
           "long_answer": "LA", "final_decision": "maybe"}
    assert normalise_row(raw) == {"pubid": "21645374", "question": "Q?", "contexts": ["c1", "c2"],
                                  "long_answer": "LA", "label": "maybe"}
