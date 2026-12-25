"""Reader output format: how answers are built for training and graded in evaluation.

The same module builds the TARGET answers the model learns from (grounded_target,
closed_book_target) and GRADES what the model produces (parse_verdict, is_refusal,
cited_sources, has_disclaimer). Sharing one module means the grader expects
exactly the format the model was taught.
"""

import pytest

from app.prompts.medical import MODEL_ONLY_DISCLAIMER, NO_RETRIEVED_EVIDENCE_MESSAGE
from scripts.finetune.reader_format import (
    cited_sources,
    closed_book_target,
    grounded_target,
    has_disclaimer,
    is_loose_refusal,
    is_refusal,
    neutralise_study_phrasing,
    parse_verdict,
)


# ── Grading: verdicts ────────────────────────────────────────────────────────

@pytest.mark.parametrize("text,expected", [
    ("Yes. Metformin...", "yes"),
    ("  **No.** It does not", "no"),
    ("yes, according to [Source 1]", "yes"),
    ("The evidence is mixed. Some...", "maybe"),
    ("Yes it does, per [Source 2].", None),          # verdict word must end with punctuation
    ("No significant correlation was found.", None),  # a finding, not a verdict
    ("No: the sources disagree.", "no"),
    ("Yesterday the study...", None),
    ("Not enough evidence.", None),
    ("I can't answer that from the retrieved sources", None),
    ("", None),
])
def test_parse_verdict(text, expected):
    assert parse_verdict(text) == expected


# ── Grading: refusals ────────────────────────────────────────────────────────

def test_is_refusal_matches_the_app_refusal_constant():
    assert is_refusal(NO_RETRIEVED_EVIDENCE_MESSAGE)


def test_is_refusal_tolerates_curly_apostrophe():
    assert is_refusal("I can’t answer that from the retrieved sources currently available")


def test_is_refusal_rejects_an_ordinary_answer():
    assert not is_refusal("Yes. The sources report lower HbA1c [Source 1].")


@pytest.mark.parametrize("text,expected", [
    ("The retrieved excerpts do not provide information about X. Therefore, I cannot answer.", True),
    ("The sources do not contain enough information to answer this.", True),
    ("I can't answer that from the retrieved sources currently available.", True),
    ("Yes. The sources report lower HbA1c [Source 1].", False),
])
def test_is_loose_refusal_catches_refusals_in_any_wording(text, expected):
    assert is_loose_refusal(text) is expected


# ── Grading: citations and disclaimer ───────────────────────────────────────

def test_cited_sources_variants():
    assert cited_sources("a [Source 1, 3] b [Source 2][Source 2]") == {1, 2, 3}


def test_cited_sources_none():
    assert cited_sources("No citations here.") == set()


def test_has_disclaimer_ignores_line_breaks_and_case():
    wrapped = MODEL_ONLY_DISCLAIMER.replace(" not from", "\nnot from").upper()
    assert has_disclaimer("Yes. Answer.\n\n" + wrapped)
    assert not has_disclaimer("Yes. Answer with no note.")


# ── Building training targets ───────────────────────────────────────────────

def test_grounded_target_verdict_form():
    assert grounded_target("yes", "X helps.", [2, 1], "verdict") == "Yes. X helps. [Source 1, 2]"


def test_grounded_target_open_form_has_no_verdict():
    assert grounded_target("no", "X fails.", [3], "open") == "X fails. [Source 3]"


def test_closed_book_target_neutralises_and_disclaims():
    t = closed_book_target("yes", "Our results suggest X.")
    assert t.startswith("Yes. Available studies suggest X.") and t.endswith(MODEL_ONLY_DISCLAIMER)


def test_neutralise_keeps_lowercase_mid_sentence():
    assert neutralise_study_phrasing("We found that our results suggest X.") == (
        "We found that available studies suggest X."
    )


def test_targets_round_trip_through_the_grader():
    # Whatever we teach must be gradable: the grader reads back what the builder wrote.
    g = grounded_target("maybe", "Mixed findings.", [1], "verdict")
    assert parse_verdict(g) == "maybe" and cited_sources(g) == {1} and not is_refusal(g)
    c = closed_book_target("no", "This study shows no benefit.")
    assert parse_verdict(c) == "no" and has_disclaimer(c) and cited_sources(c) == set()
