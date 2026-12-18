"""Shared prompt module: the app, the dataset builder and the evaluator all use these.

If any of these strings drift, the fine-tuned model would be trained on one prompt
layout and served another (train/serve skew), so they are pinned by tests.
"""

from pathlib import Path

from app.prompts.medical import (
    MODEL_ONLY_DISCLAIMER,
    VERDICT_PREFIXES,
    build_closed_book_prompt,
    build_grounded_query,
    build_system_prompt,
)


def test_grounded_query_keeps_question_and_boundary():
    q = build_grounded_query("Is metformin first-line?")
    assert q.startswith("Question: Is metformin first-line?")
    assert "If they do not support the question, abstain." in q


def test_closed_book_prompt_has_disclaimer_and_no_sources():
    p = build_closed_book_prompt()
    assert MODEL_ONLY_DISCLAIMER in p
    assert "RETRIEVED SOURCE EXCERPTS" not in p


def test_grounded_prompt_uses_numbered_citations_and_verdicts():
    p = build_system_prompt(rag_sources=[{"source": "PubMed 1", "score": 0.8, "text": "x"}])
    assert "[Source N]" in p and "[Source 1: PubMed 1 | relevance: 0.8]" in p
    for prefix in VERDICT_PREFIXES.values():
        assert prefix in p


def test_grounded_prompt_states_the_exact_refusal_sentence():
    # Fairness: a model can only be graded on the exact refusal if the prompt tells it the sentence.
    from app.prompts.medical import NO_RETRIEVED_EVIDENCE_MESSAGE

    p = build_system_prompt(rag_sources=[{"source": "PubMed 1", "score": 0.8, "text": "x"}])
    assert f'"{NO_RETRIEVED_EVIDENCE_MESSAGE}"' in p


def test_chat_router_uses_shared_grounded_query():
    src = (Path(__file__).resolve().parents[1] / "app" / "routers" / "chat.py").read_text(encoding="utf-8")
    assert "build_grounded_query" in src and "def _build_grounded_query" not in src
