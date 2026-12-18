"""Choose the retrieval relevance threshold from a recorded check set.

The threshold decides when normal chat refuses before ever calling the model
("no qualifying evidence"). Instead of guessing a number, we measure: for each
hand-written question we record the BEST cosine score any curated chunk gets,
then pick the cut-off that best separates answerable from unanswerable questions.

Run from backend/:
    python scripts/calibrate_threshold.py

Writes data/eval_results/threshold-calibration.json. Copy the chosen value into
RELEVANCE_THRESHOLD in app/services/rag_service.py.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
CHECK_SET_PATH = BACKEND_DIR / "data" / "threshold_check_set.json"
OUTPUT_PATH = BACKEND_DIR / "data" / "eval_results" / "threshold-calibration.json"


def has_overlap(scores: list[tuple[float, bool]]) -> bool:
    """True when some out-of-scope question scores at least as high as some in-scope one."""
    lowest_in = min(score for score, in_scope in scores if in_scope)
    highest_out = max(score for score, in_scope in scores if not in_scope)
    return lowest_in <= highest_out


def pick_threshold(scores: list[tuple[float, bool]]) -> float:
    """
    Pick a cut-off (questions scoring >= it are treated as answerable).

    Separable groups: the midpoint of the gap, which leaves the most margin on
    both sides for questions we have not seen.
    Overlapping groups: the observed score that classifies the most questions
    correctly; ties go to the higher (stricter) cut-off.
    """
    if not has_overlap(scores):
        lowest_in = min(score for score, in_scope in scores if in_scope)
        highest_out = max(score for score, in_scope in scores if not in_scope)
        return round((lowest_in + highest_out) / 2, 2)

    def correct(cutoff: float) -> int:
        return sum((score >= cutoff) == in_scope for score, in_scope in scores)

    candidates = sorted({score for score, _ in scores})
    best = max(candidates, key=lambda cutoff: (correct(cutoff), cutoff))
    return round(best, 2)


def main() -> int:
    sys.path.insert(0, str(BACKEND_DIR))
    from app.config import settings
    from app.services import rag_service

    questions = json.loads(CHECK_SET_PATH.read_text(encoding="utf-8"))["questions"]
    rows = []
    for item in questions:
        # min_score=0.0: we want the raw best score, not the filtered result.
        # user_id=None: curated corpus only, which is what the check set targets.
        hits = rag_service.search(item["question"], n_results=1, min_score=0.0)
        top = hits[0] if hits else None
        rows.append({
            "question": item["question"],
            "in_scope": item["in_scope"],
            "top_score": top["score"] if top else 0.0,
            "top_source": top["source"] if top else None,
        })

    scores = [(row["top_score"], row["in_scope"]) for row in rows]
    threshold = pick_threshold(scores)
    overlap = has_overlap(scores)

    print(f"{'in_scope':<9} {'top':>6}  question")
    for row in sorted(rows, key=lambda r: -r["top_score"]):
        print(f"{str(row['in_scope']):<9} {row['top_score']:>6.3f}  {row['question']}")
    print(f"\nChosen threshold: {threshold}  (overlap: {overlap})")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps({
        "embedding_model": settings.embedding_model,
        "score": "true cosine similarity (1 - Chroma cosine distance)",
        "check_set": str(CHECK_SET_PATH.relative_to(BACKEND_DIR)).replace("\\", "/"),
        "rows": rows,
        "threshold": threshold,
        "overlap": overlap,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT_PATH.relative_to(BACKEND_DIR)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
