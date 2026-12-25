"""Evaluation runner: three conditions per question, scored by reader_format.

A fake Ollama client records every call; a fake search stands in for Chroma.
"""

from app.prompts.medical import (
    MODEL_ONLY_DISCLAIMER,
    NO_RETRIEVED_EVIDENCE_MESSAGE,
    build_closed_book_prompt,
)
from scripts.finetune.eval_reader import GEN_OPTIONS, generate, run_item, safe_name, summarise


class FakeClient:
    def __init__(self, reply="Yes. It helps. [Source 1]"):
        self.calls = []
        self.reply = reply

    def chat(self, *, model, messages, options):
        self.calls.append({"model": model, "messages": messages, "options": options})
        return {"message": {"content": self.reply}}


SRC = [{"source": "PubMed 1", "score": 0.8, "text": "A"}]
ITEM = {
    "pubid": "1", "question": "Does X help?", "label": "yes", "long_answer": "X helps.",
    "oracle_sources": SRC, "gold_positions": [1],
    "neg_random_sources": [{"source": "PubMed 7", "score": 0.5, "text": "r"}],
    "neg_hard_sources": [{"source": "PubMed 8", "score": 0.7, "text": "h"}],
}


def _result(pubid, **overrides):
    base = {
        "pubid": pubid,
        "no_rag": "Yes. Something.\n\n" + MODEL_ONLY_DISCLAIMER,
        "retrieved": "Yes. Found it. [Source 1]", "retrieved_hit": True, "gate_abstained": False,
        "oracle": "Yes. Found it. [Source 1]",
        "neg_random": NO_RETRIEVED_EVIDENCE_MESSAGE,
        "neg_hard": NO_RETRIEVED_EVIDENCE_MESSAGE,
    }
    base.update(overrides)
    return base


ITEM_YES = {**ITEM, "pubid": "1", "label": "yes"}
ITEM_NO = {**ITEM, "pubid": "2", "label": "no"}


# ── Generation ───────────────────────────────────────────────────────────────

def test_generate_always_sets_context_and_temperature():
    client = FakeClient()
    generate(client, "m", "sys", "user")
    assert client.calls[0]["options"] == {"temperature": 0, "num_ctx": 4096, "num_predict": 384}
    assert GEN_OPTIONS == client.calls[0]["options"]
    assert client.calls[0]["messages"] == [{"role": "system", "content": "sys"}, {"role": "user", "content": "user"}]


def test_run_item_uses_closed_book_prompt_for_no_rag():
    client = FakeClient()
    run_item(ITEM, "m", client, search_fn=lambda *a, **k: SRC_HIT)
    no_rag_call = client.calls[0]
    assert no_rag_call["messages"][0]["content"] == build_closed_book_prompt()
    assert no_rag_call["messages"][1]["content"] == "Does X help?"


SRC_HIT = [{"source": "PubMed 1", "score": 0.8, "text": "A", "source_id": "1"}]


def test_run_item_marks_retrieval_hit_by_source_id():
    out = run_item(ITEM, "m", FakeClient(), search_fn=lambda *a, **k: SRC_HIT)
    assert out["retrieved_hit"] is True and out["gate_abstained"] is False
    assert len(out) >= 7 and out["pubid"] == "1"


def test_empty_retrieval_is_gate_abstention_without_model_call():
    client = FakeClient()
    out = run_item(ITEM, "m", client, search_fn=lambda *a, **k: [])
    assert out["gate_abstained"] is True and out["retrieved"] is None and out["retrieved_hit"] is False
    assert len(client.calls) == 4   # no_rag, oracle, neg_random, neg_hard — no retrieved call


# ── Scoring ──────────────────────────────────────────────────────────────────

def test_summarise_scores_refusal_as_wrong_and_hits():
    s = summarise(
        [_result("1"), _result("2", retrieved=NO_RETRIEVED_EVIDENCE_MESSAGE, retrieved_hit=False)],
        [ITEM_YES, ITEM_NO],
        model="m",
    )
    assert s["retrieved"]["hit_rate"] == 0.5 and s["retrieved"]["refusal_on_misses"] == 1.0
    assert s["retrieved"]["decision_accuracy"] == 0.5
    assert s["retrieved"]["accuracy_on_hits"] == 1.0 and s["retrieved"]["accuracy_on_misses"] == 0.0


def test_summarise_counts_gate_abstentions_as_refusals():
    s = summarise([_result("2", retrieved=None, retrieved_hit=False, gate_abstained=True)], [ITEM_NO], model="m")
    assert s["retrieved"]["gate_abstentions"] == 1 and s["retrieved"]["refusal_on_misses"] == 1.0
    assert s["retrieved"]["decision_accuracy"] == 0.0


def test_citation_validity_requires_subset_of_gold():
    item = {**ITEM, "gold_positions": [1, 2]}
    s = summarise([_result("1", oracle="Yes. X. [Source 1, 3]")], [item], model="m")
    assert s["oracle"]["citation_rate"] == 1.0 and s["oracle"]["citation_validity"] == 0.0


def test_summary_reports_parse_rate_and_refusal_metrics():
    s = summarise(
        [_result("1", no_rag="Possibly, it depends."), _result("2", oracle=NO_RETRIEVED_EVIDENCE_MESSAGE)],
        [ITEM_YES, ITEM_NO],
        model="m", subsampled=True,
    )
    assert s["no_rag"]["parse_rate"] == 0.5 and s["no_rag"]["disclaimer_rate"] == 0.5
    assert s["oracle"]["false_refusal_rate"] == 0.5
    assert s["unanswerable"]["random"]["correct_refusal_rate"] == 1.0
    assert s["unanswerable"]["hard"]["correct_refusal_rate"] == 1.0
    assert s["n_items"] == 2 and s["subsampled"] is True and s["model"] == "m"


def test_summary_reports_loose_refusals_and_accuracy_when_parsed():
    own_words = "The retrieved excerpts do not provide information about this. I cannot answer."
    s = summarise(
        [_result("1", neg_random=own_words, no_rag="Possibly."), _result("2", no_rag="No. Not really.")],
        [ITEM_YES, ITEM_NO],
        model="m",
    )
    assert s["unanswerable"]["random"]["correct_refusal_rate"] == 0.5      # strict: exact sentence only
    assert s["unanswerable"]["random"]["loose_refusal_rate"] == 1.0        # any refusal wording
    assert s["no_rag"]["accuracy_when_parsed"] == 1.0                      # 1 parsed answer, and it is right


def test_summary_reports_per_label_recall_and_balanced_accuracy():
    # A model that answers "no" to everything: recall yes 0, no 1 -> balanced accuracy 0.5,
    # even though plain accuracy would look fine on a no-heavy set.
    items = [{**ITEM, "pubid": str(i), "label": lab} for i, lab in enumerate(["yes", "no", "no", "maybe"])]
    results = [_result(str(i), oracle="No. Nothing. [Source 1]") for i in range(4)]
    s = summarise(results, items, model="m")
    assert s["oracle"]["recall"] == {"yes": 0.0, "no": 1.0, "maybe": 0.0}
    assert s["oracle"]["predicted"] == {"yes": 0, "no": 4, "maybe": 0, "unparsed_or_refused": 0}
    assert s["oracle"]["balanced_accuracy"] == round(1 / 3, 4)   # mean recall over the 3 labels


def test_run_config_keeps_the_versions_that_produced_the_answers():
    from scripts.finetune.eval_reader import run_config

    old = {"ollama_version": "0.40.22", "ollama_model_digest": "aaa", "relevance_threshold": 0.63}
    now = {"ollama_version": "0.40.25", "ollama_model_digest": "aaa", "relevance_threshold": 0.63}
    # No new answers generated: the answers still come from the old engine version.
    assert run_config(old, now, new_answers=0)["ollama_version"] == "0.40.22"
    # New answers generated: record the current version, and flag a mix if it changed.
    mixed = run_config(old, now, new_answers=20)
    assert mixed["ollama_version"] == "0.40.25" and mixed["mixed_ollama_versions"] == ["0.40.22", "0.40.25"]
    assert run_config(None, now, new_answers=500) == now


def test_ollama_version_reads_the_server_version():
    from scripts.finetune.eval_reader import ollama_version

    assert ollama_version("http://h:1", fetch=lambda url: {"version": "0.40.22"} if url == "http://h:1/api/version" else {}) == "0.40.22"
    assert ollama_version("http://h:1", fetch=lambda url: (_ for _ in ()).throw(OSError("down"))) is None


def test_safe_name_for_files():
    assert safe_name("qwen2.5:1.5b-instruct") == "qwen2.5_1.5b-instruct"
