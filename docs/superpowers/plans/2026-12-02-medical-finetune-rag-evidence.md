# Medical Fine-Tune + RAG Evidence Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fine-tune small instruct models (~1.5B, then ~3B) on PubMedQA-derived examples for two skills (grounded reader and closed-book answerer), wire them into MedLLM, and produce reproducible evaluation figures comparing base vs fine-tuned models with and without RAG.

**Architecture:** One shared prompt module (`app/prompts/medical.py`) feeds the app, the dataset builder and the evaluator, so training and serving prompts are identical. A local dataset script writes hashed JSONL files. A Colab notebook trains with QLoRA (Unsloth) and exports GGUF. A local eval script runs Ollama models over a three-condition test matrix (no RAG / retrieved / correct abstract) and writes summary JSON. A figures script renders charts from that JSON only.

**Tech Stack:** Python 3.11, FastAPI, ChromaDB, sentence-transformers (`BAAI/bge-large-en-v1.5`), Ollama, Hugging Face `datasets` (PubMedQA), Unsloth + TRL on Colab T4, matplotlib, React (Vite).

**Spec:** `docs/superpowers/specs/2026-12-02-grounded-reader-finetune-design.md`

## Global Constraints

- Claude does not run `git commit`, `push`, or any publishing; each task ends with a suggested commit for the **user** to run.
- Steps marked **🧑 USER STEP** are run by the user (Colab training, `ollama pull` downloads, `ollama create`). Claude explains each command (what it does, what it doesn't touch, what the output looks like) before the user runs it.
- No paid APIs; Groq is not used for data or evaluation.
- Never select, restore, or recommend `medllama:latest`.
- No medical-accuracy or clinical-reliability claim in any file.
- Local venv torch is CPU-only (`2.11.0+cpu`): embedding-heavy scripts run on CPU; size defaults accordingly.
- Run backend commands from `backend/` with `..\.venv\Scripts\python.exe`.
- Long runs (dataset build, eval) go in the background; report progress, don't poll in a loop.
- Generated data never committed: `backend/data/finetune/*.jsonl`, `backend/data/eval_results/raw/`, `*.gguf`, adapters. Tracked: manifests, summary JSON, figures, Modelfiles.
- PubMedQA test split is a deterministic seed-42 split of `pqa_labeled` (not the official leaderboard split); README must say so.
- Ollama model names: `medllm-reader-1.5b`, `medllm-reader-3b` (refines the spec's `medllm-reader`).

## Review Focus

1. Two users upload a file with the same name and content → chunk IDs collide and `upsert` silently transfers ownership. Expect each user's chunks to stay theirs. (Test in Task 2.)
2. In the "retrieved" eval condition, search returns nothing above the threshold → the app would abstain without calling the model. Expect the eval to record a gate abstention (counted as refusal) and not call Ollama. (Test in Task 7.)
3. A model answers "yes, ..." / "**Yes.**" / leading whitespace instead of exactly `Yes.` → verdict parsing must still score it, while "Yesterday…" must not count. (Test in Task 5.)
4. A training/eval prompt exceeds the context window → Ollama silently truncates and drops instructions. Expect over-long examples to be dropped and counted, and every eval call to set `num_ctx` 4096. (Tests in Tasks 6 and 7.)
5. Model-only mode with an unavailable model, or a client sending an unknown mode → expect a runtime error event / a 422, never a crash, and model-only answers never carry sources. (Test in Task 4.)

---

### Task 0: Test tooling baseline

**Files:**
- Modify: `backend/requirements-dev.txt` (add `matplotlib>=3.9`)
- Modify: `.gitignore` (add the generated-data patterns from Global Constraints)

- [ ] **Step 1:** Explain to the user, then run `..\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt` (installs pytest, pytest-asyncio, httpx, matplotlib into `.venv` only).
- [ ] **Step 2:** Run `..\.venv\Scripts\python.exe -m pytest -q`. Expected: all existing tests pass. If any fail, stop and report them before changing code.
- [ ] **Step 3:** Suggest commit: `chore: dev deps for eval figures; ignore generated fine-tune data`.

---

### Task 1: Shared prompt module (grounded + closed-book)

**Files:**
- Modify: `backend/app/prompts/medical.py`
- Modify: `backend/app/routers/chat.py` (import `build_grounded_query`, delete `_build_grounded_query`)
- Test: `backend/tests/test_prompts_shared.py`; update `backend/tests/test_grounded_prompt.py` only if a string it asserts moves

**Interfaces:**
- Produces: `build_grounded_query(user_query: str) -> str` (same text as the old `_build_grounded_query`); `build_closed_book_prompt() -> str`; constants `VERDICT_PREFIXES: dict[str, str]`, `MODEL_ONLY_DISCLAIMER: str`, `OPEN_FORM_TEMPLATE: str`, `CLOSED_BOOK_SYSTEM_PROMPT: str`. `build_system_prompt` keeps its signature.

Exact copy fixed by this plan:

```python
VERDICT_PREFIXES = {"yes": "Yes.", "no": "No.", "maybe": "The evidence is mixed."}
MODEL_ONLY_DISCLAIMER = (
    "Note: this answer comes from the model's own training data, not from retrieved sources. "
    "Check it with a health professional."
)
OPEN_FORM_TEMPLATE = "What do the sources report about this question: {question}"
CLOSED_BOOK_SYSTEM_PROMPT = """You are MedLLM running in model-only comparison mode. No source excerpts are provided.

Rules:
- Answer the question from your own medical knowledge, concisely.
- For yes/no research questions, start with exactly one of: "Yes.", "No.", or "The evidence is mixed."
- Do not invent citations, studies, or source names.
- Encourage professional medical care for diagnosis and treatment decisions.
- End every answer with this sentence on its own line: {disclaimer}"""
```

Grounded prompt edits: in `BASE_SYSTEM_PROMPT` replace the citation rule with `- Cite the supplied sources inline as [Source N] when making claims from them.` and add `- For yes/no research questions, start with exactly one of: "Yes.", "No.", or "The evidence is mixed."`. In `RAG_CONTEXT_TEMPLATE` replace the citation line with `- Cite sources inline as [Source N], using the excerpt numbers above, for each supported claim.` Keep every string the existing tests assert.

- [ ] **Step 1: Write failing tests**

```python
from app.prompts.medical import (
    MODEL_ONLY_DISCLAIMER, VERDICT_PREFIXES, build_closed_book_prompt,
    build_grounded_query, build_system_prompt,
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

def test_chat_router_uses_shared_grounded_query():
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1] / "app" / "routers" / "chat.py").read_text(encoding="utf-8")
    assert "build_grounded_query" in src and "def _build_grounded_query" not in src
```

- [ ] **Step 2:** Run `..\.venv\Scripts\python.exe -m pytest tests/test_prompts_shared.py -v`. Expected: FAIL (ImportError).
- [ ] **Step 3:** Implement the constants and functions above; `build_closed_book_prompt()` returns `CLOSED_BOOK_SYSTEM_PROMPT.format(disclaimer=MODEL_ONLY_DISCLAIMER)`. Update `chat.py` imports.
- [ ] **Step 4:** Run `..\.venv\Scripts\python.exe -m pytest -q`. Expected: all pass.
- [ ] **Step 5:** Suggest commit: `feat: shared grounded and closed-book prompts`.

---

### Task 2: Retrieval correctness and per-user uploads

**Files:**
- Modify: `backend/app/services/rag_service.py`
- Modify: `backend/app/routers/upload.py`, `backend/app/routers/chat.py:102`, `backend/app/services/reasoning_service.py:230,374`
- Test: `backend/tests/test_rag_search.py`, `backend/tests/test_upload_scoping.py`; update `backend/tests/test_grounded_prompt.py` (asserted search call string changes)

**Interfaces:**
- Produces:
  - `RELEVANCE_THRESHOLD: float = 0.30` (true cosine; numerically equals today's `0.65` on the old `1 - d/2` scale, so behaviour is unchanged until Task 3)
  - `search(query: str, n_results: int = 3, *, user_id: str | None = None, collection_name: str = COLLECTION_NAME, min_score: float | None = None) -> list[dict]` (`min_score=None` means `RELEVANCE_THRESHOLD`; score is `1 - distance`; the scope filter applies only when `collection_name == COLLECTION_NAME`)
  - `_scope_filter(user_id: str | None) -> dict`
  - `add_documents(texts, metadatas, ids, *, collection_name: str = COLLECTION_NAME) -> None`
  - `delete_named_collection(name: str) -> None`
  - `_get_collection(name: str = COLLECTION_NAME)` (cached per name)
  - in `upload.py`: `tag_upload_chunks(metadatas: list[dict], ids: list[str], user_id: str) -> tuple[list[dict], list[str]]`
  - `reason_stream(..., user_id: str | None = None)` passes `user_id` to its search call

- [ ] **Step 1: Write failing tests** (fake collection via `monkeypatch.setattr(rag_service, "_get_collection", ...)` and `monkeypatch.setattr(rag_service, "embed_query", lambda q: [0.0])`)

```python
def test_score_is_true_cosine_similarity(fake_collection):   # distances [0.5]
    hits = rag_service.search("q", min_score=0.0)
    assert hits[0]["score"] == 0.5

def test_threshold_filters_on_true_cosine(fake_collection):  # distances [0.69, 0.71]
    hits = rag_service.search("q")                             # default 0.30
    assert [h["score"] for h in hits] == [0.31]

def test_scope_filter_without_user_is_curated_only():
    assert rag_service._scope_filter(None) == {"corpus": "curated"}

def test_scope_filter_with_user_includes_only_their_uploads():
    assert rag_service._scope_filter("u1") == {"$or": [
        {"corpus": "curated"},
        {"$and": [{"corpus": "upload"}, {"user_id": "u1"}]},
    ]}

def test_search_passes_scope_filter_to_app_collection(fake_collection):
    rag_service.search("q", user_id="u1")
    assert fake_collection.last_query["where"] == rag_service._scope_filter("u1")

def test_search_on_eval_collection_has_no_scope_filter(fake_collection):
    rag_service.search("q", collection_name="pubmedqa_eval")
    assert "where" not in fake_collection.last_query

# test_upload_scoping.py
def test_tag_upload_chunks_sets_owner_and_corpus():
    metas, ids = tag_upload_chunks([{"source": "a.pdf"}], ["a.pdf_chunk_0_abc"], "u1")
    assert metas[0]["user_id"] == "u1" and metas[0]["corpus"] == "upload"

def test_same_file_from_two_users_gets_distinct_ids():   # Review Focus 1
    _, ids1 = tag_upload_chunks([{}], ["a.pdf_chunk_0_abc"], "u1")
    _, ids2 = tag_upload_chunks([{}], ["a.pdf_chunk_0_abc"], "u2")
    assert ids1 != ids2
```

- [ ] **Step 2:** Run `..\.venv\Scripts\python.exe -m pytest tests/test_rag_search.py tests/test_upload_scoping.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement the interfaces; `tag_upload_chunks` prefixes IDs with `f"{user_id}_"`. `chat.py` calls `rag_service.search(request.message, n_results=3, user_id=current_user.id)` and passes `user_id=current_user.id` to `reason_stream`. Update the search docstring (true cosine, threshold meaning, the scope rule; legacy untagged chunks are no longer searchable).
- [ ] **Step 4:** Run `..\.venv\Scripts\python.exe -m pytest -q`. Expected: all pass.
- [ ] **Step 5:** Suggest commit: `fix: true cosine relevance; scope uploads to their owner`.

---

### Task 3: Calibrate the relevance threshold

**Files:**
- Create: `backend/data/threshold_check_set.json` (20 questions: 10 answerable from the three CDC cards, 10 out of scope, e.g. asthma or fractures; each `{"question": str, "in_scope": bool}`)
- Create: `backend/scripts/calibrate_threshold.py`
- Create (output, tracked): `backend/data/eval_results/threshold-calibration.json`
- Modify: `backend/app/services/rag_service.py` (`RELEVANCE_THRESHOLD`)

**Interfaces:**
- Consumes: `rag_service.search(..., min_score=0.0)`.
- Produces: `pick_threshold(scores: list[tuple[float, bool]]) -> float`, the midpoint between the lowest in-scope top score and the highest out-of-scope top score, rounded to 2 decimals. If the two groups overlap, return the value that maximises correct classifications and set `"overlap": true` in the output.

- [ ] **Step 1: Write failing test** in `backend/tests/test_calibrate_threshold.py`:

```python
def test_pick_threshold_midpoint_when_separable():
    assert pick_threshold([(0.80, True), (0.70, True), (0.50, False), (0.40, False)]) == 0.60
```

- [ ] **Step 2:** Run it. Expected: FAIL.
- [ ] **Step 3:** Implement. The script prints a per-question table (question, in_scope, top score) and writes the JSON (embedding model, per-question scores, chosen threshold, overlap flag).
- [ ] **Step 4:** Confirm the curated index exists: run `..\.venv\Scripts\python.exe scripts/build_curated_index.py --verify-only`, and if the app collection has no `corpus=curated` chunks, explain and then run `--replace-curated`. Run `..\.venv\Scripts\python.exe scripts/calibrate_threshold.py`. Set `RELEVANCE_THRESHOLD` to the chosen value. Report the table to the user.
- [ ] **Step 5:** Run `..\.venv\Scripts\python.exe -m pytest -q`. Expected: pass. Suggest commit: `feat: calibrated relevance threshold with recorded check set`.

---

### Task 4: Model-only comparison mode

**Files:**
- Modify: `backend/app/models/schemas.py:58` (`mode: Literal["normal", "reasoning", "model_only"] = "normal"`)
- Modify: `backend/app/routers/chat.py`
- Modify: `frontend/src/components/ChatView.jsx` (mode control, model dropdown, answer badge)
- Test: `backend/tests/test_model_only_mode.py`

**Interfaces:**
- Consumes: `build_closed_book_prompt()` (Task 1), `inspect_runtime`, `llm_service.chat_stream(messages, system_prompt, model=...)`.
- Produces: SSE `done` event for model-only carries `"sources": []` and `"model_only": true`. The frontend stores `modelOnly: true` on that assistant message.

Backend behaviour: `model_only` runs the same runtime check as normal mode (unavailable model → `{"type": "error"}`, return). It skips retrieval, streams with `system_prompt=build_closed_book_prompt()` and `messages=[{"role": "user", "content": request.message}]`, saves messages like normal mode, and never attaches sources. Normal and reasoning paths are unchanged.

Frontend: replace the two-state brain toggle with a three-option `<select aria-label="Chat mode">` (Normal / Reasoning / Model only (comparison)). Show the model dropdown when the mode is not `reasoning`. Send `model` when the mode is not `reasoning`. Render the badge `No sources used — model knowledge only` above any message with `modelOnly`.

- [ ] **Step 1: Write failing tests** (monkeypatch `inspect_runtime`, `llm_service.chat_stream`, and `rag_service.search`; drive the router's event generator with a fake DB/user, following `tests/test_runtime_router.py`)

```python
def test_model_only_rejects_unknown_mode():
    with pytest.raises(ValidationError):
        ChatRequest(message="hi", mode="banana")

async def test_model_only_skips_retrieval_and_returns_no_sources(...):
    events = await collect(chat_events(mode="model_only"))
    assert search_calls == []
    done = [e for e in events if e["type"] == "done"][0]
    assert done["sources"] == [] and done["model_only"] is True
    assert captured_system_prompt == build_closed_book_prompt()

async def test_model_only_with_unavailable_model_emits_error(...):   # Review Focus 5
    events = await collect(chat_events(mode="model_only", model_available=False))
    assert events[-1]["type"] == "error"
```

- [ ] **Step 2:** Run `..\.venv\Scripts\python.exe -m pytest tests/test_model_only_mode.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement backend and frontend.
- [ ] **Step 4:** Run `..\.venv\Scripts\python.exe -m pytest -q`, then in `frontend/` run `npm run build` (user step if they prefer). Expected: tests pass; build succeeds.
- [ ] **Step 5:** Suggest commit: `feat: model-only comparison mode`.

---

### Task 5: Reader output format helpers

**Files:**
- Create: `backend/scripts/__init__.py`, `backend/scripts/finetune/__init__.py` (empty)
- Create: `backend/scripts/finetune/reader_format.py`
- Test: `backend/tests/test_reader_format.py`

**Interfaces:**
- Consumes: `VERDICT_PREFIXES`, `MODEL_ONLY_DISCLAIMER`, `NO_RETRIEVED_EVIDENCE_MESSAGE` from `app.prompts.medical`.
- Produces:
  - `parse_verdict(text: str) -> str | None` returns `"yes"`/`"no"`/`"maybe"`. It strips leading whitespace and markdown `*`/`_`, is case-insensitive, and accepts a prefix followed by `.`/`,`/`:`/end of text; whole word only.
  - `is_refusal(text: str) -> bool`: true if the casefolded text, with curly apostrophes normalised, contains `"can't answer that from the retrieved sources"` or `"cannot answer that from the retrieved sources"`.
  - `cited_sources(text: str) -> set[int]` parses `[Source N]`, including `[Source 1, 3]` and `[Source 1][Source 2]`.
  - `has_disclaimer(text: str) -> bool`
  - `grounded_target(label: str, long_answer: str, gold_positions: list[int], form: Literal["verdict", "open"]) -> str`: the verdict prefix (verdict form only), then `long_answer`, then ` [Source a, b]` for the gold positions (1-based, sorted).
  - `closed_book_target(label: str, long_answer: str) -> str`: verdict prefix + `neutralise_study_phrasing(long_answer)` + `"\n\n"` + `MODEL_ONLY_DISCLAIMER`.
  - `neutralise_study_phrasing(text: str) -> str`: case-insensitive replacements `our results`/`these results`/`our findings`/`our data` → `available studies`, and `this study`/`our study`/`the present study` → `research`, re-capitalising a sentence start.

- [ ] **Step 1: Write failing tests**

```python
@pytest.mark.parametrize("text,expected", [
    ("Yes. Metformin...", "yes"), ("  **No.** It does not", "no"),
    ("yes, according to [Source 1]", "yes"), ("The evidence is mixed. Some...", "maybe"),
    ("Yesterday the study...", None), ("I can't answer that from the retrieved sources", None),
])
def test_parse_verdict(text, expected):                     # Review Focus 3
    assert parse_verdict(text) == expected

def test_is_refusal_tolerates_curly_apostrophe():
    assert is_refusal("I can\u2019t answer that from the retrieved sources currently available")

def test_cited_sources_variants():
    assert cited_sources("a [Source 1, 3] b [Source 2][Source 2]") == {1, 2, 3}

def test_grounded_target_verdict_form():
    assert grounded_target("yes", "X helps.", [2, 1], "verdict") == "Yes. X helps. [Source 1, 2]"

def test_grounded_target_open_form_has_no_verdict():
    assert grounded_target("no", "X fails.", [3], "open") == "X fails. [Source 3]"

def test_closed_book_target_neutralises_and_disclaims():
    t = closed_book_target("yes", "Our results suggest X.")
    assert t.startswith("Yes. Available studies suggest X.") and t.endswith(MODEL_ONLY_DISCLAIMER)
```

- [ ] **Step 2:** Run `..\.venv\Scripts\python.exe -m pytest tests/test_reader_format.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the tests again. Expected: PASS.
- [ ] **Step 5:** Suggest commit: `feat: reader output format helpers`.

---

### Task 6: Dataset builder

**Files:**
- Create: `backend/scripts/finetune/build_reader_dataset.py`
- Create (outputs): `backend/data/finetune/{train,val,test}.jsonl` and `eval_corpus.jsonl` (ignored); `backend/data/finetune/dataset-manifest.json` (tracked)
- Test: `backend/tests/test_build_reader_dataset.py`

**Interfaces:**
- Consumes: `build_system_prompt`, `build_grounded_query`, `build_closed_book_prompt`, `OPEN_FORM_TEMPLATE`, `NO_RETRIEVED_EVIDENCE_MESSAGE` (Task 1); `grounded_target`, `closed_book_target` (Task 5); `embed_texts` from `app.services.embedding_service`.
- Produces:
  - Training/val rows: `{"messages": [{"role": "system"|"user"|"assistant", "content": str}], "meta": {"type": "grounded_verdict"|"grounded_open"|"unanswerable_random"|"unanswerable_hard"|"closed_book", "pubid": str, "label": str|None, "gold_positions": list[int]}}`
  - Test rows (`test.jsonl`), one per labelled test question: `{"pubid", "question", "label", "oracle_sources": [{"source": str, "score": float, "text": str}], "gold_positions": list[int], "neg_random_sources": [...], "neg_hard_sources": [...]}`
  - `eval_corpus.jsonl`: one row per abstract section, `{"id", "text", "pubid", "is_test": bool}`
  - Functions: `section_sources(pubid: str, sections: list[str], max_sources: int = 3) -> list[str]` (merges adjacent sections down to ≤ max); `assemble_sources(gold: list[str], distractors: list[str], rng: random.Random, total: int = 3) -> tuple[list[str], list[int]]` (gold positions, 1-based); `make_grounded_example(row: dict, distractors: list[str], rng: random.Random, form: Literal["verdict", "open"], scorer: Callable[[str, list[str]], list[float]]) -> dict`, `make_unanswerable_example(question: str, distractors: list[str], negative: Literal["random", "hard"], scorer) -> dict`, `make_closed_book_example(row: dict) -> dict`, all returning the row shape above (`scorer(question, texts)` returns relevance scores; production uses the embedding model, tests use a fake); `split_labelled(rows, seed: int = 42) -> tuple[list, list]` (first 500 after shuffle = test); `drop_overlong(rows, max_chars: int = MAX_PROMPT_CHARS) -> tuple[list, int]` with `MAX_PROMPT_CHARS = 9000`.
- Source labels are `f"PubMed {pubid}"`. Relevance scores are the cosine similarity between question and excerpt, computed with the project embedding model and rounded to 3 decimals.

Data sources: test and val from `qiaojin/PubMedQA` `pqa_labeled`; training from `pqa_artificial`; test distractors and eval-corpus distractors from `pqa_unlabeled` (so test distractors never appear in training). Verify config names and licence when loading; record the dataset revision in the manifest.

CLI defaults: `--seed 42 --train-size 6500 --hard-pool 8000 --eval-distractors 5000`. Mix: grounded_verdict 22.5%, grounded_open 22.5%, unanswerable_random 15%, unanswerable_hard 15%, closed_book 25%. Val uses the same mix, built from the non-test labelled rows. Hard negatives: the nearest abstract by embedding, excluding the same pubid. If `pqa_artificial` has no `maybe` labels, move all val `maybe` rows except 15 into training (as grounded_verdict plus closed_book) and record `maybe_rows_moved` in the manifest.

Manifest: seed, CLI args, counts per type per split, `dropped_overlong`, `maybe_rows_moved`, dataset revisions, SHA-256 per output file.

- [ ] **Step 1: Write failing tests** (tiny in-memory rows, no network, a fake `embed_texts`)

```python
def test_assemble_sources_records_gold_positions():
    srcs, gold = assemble_sources(["g1", "g2"], ["d1", "d2"], random.Random(0))
    assert len(srcs) == 3 and sorted(srcs[i - 1] for i in gold) == ["g1", "g2"]

def test_grounded_example_uses_app_prompt_code():
    row = make_grounded_example(FAKE_ROW, ["d1"], random.Random(0), form="verdict", scorer=fake_scorer)
    system, user, assistant = (m["content"] for m in row["messages"])
    assert system == build_system_prompt(rag_sources=EXPECTED_SOURCES)
    assert user == build_grounded_query(FAKE_ROW["question"])
    assert assistant.startswith("Yes.")

def test_open_form_rephrases_question():
    row = make_grounded_example(FAKE_ROW, ["d1"], random.Random(0), form="open", scorer=fake_scorer)
    assert OPEN_FORM_TEMPLATE.format(question=FAKE_ROW["question"]) in row["messages"][1]["content"]

def test_unanswerable_target_is_exact_refusal():
    row = make_unanswerable_example("q?", ["d1", "d2", "d3"], "hard", scorer=fake_scorer)
    assert row["messages"][2]["content"] == NO_RETRIEVED_EVIDENCE_MESSAGE

def test_split_has_no_pubid_leakage():
    test, val = split_labelled(FAKE_LABELLED_1000)
    assert len(test) == 500 and not ({r["pubid"] for r in test} & {r["pubid"] for r in val})

def test_drop_overlong_counts_dropped_rows():              # Review Focus 4
    kept, dropped = drop_overlong([LONG_ROW, SHORT_ROW], max_chars=100)
    assert kept == [SHORT_ROW] and dropped == 1

def test_training_excludes_val_and_test_pubids():
    assert not (set(TRAIN_PUBIDS) & (set(VAL_PUBIDS) | set(TEST_PUBIDS)))   # via the builder's filter function
```

- [ ] **Step 2:** Run `..\.venv\Scripts\python.exe -m pytest tests/test_build_reader_dataset.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the tests. Expected: PASS. Then explain and run in the background: `..\.venv\Scripts\python.exe -m scripts.finetune.build_reader_dataset` (downloads PubMedQA into the HF cache; CPU embedding takes a while). Report the manifest counts and `dropped_overlong`. If more than 5% of rows are dropped, stop and ask.
- [ ] **Step 5:** Suggest commit: `feat: PubMedQA reader dataset builder + manifest`.

---

### Task 7: Eval index and runner

**Files:**
- Create: `backend/scripts/finetune/eval_reader.py`
- Create (outputs): `backend/data/eval_results/raw/<model>.jsonl` (ignored), `backend/data/eval_results/<model>.summary.json` (tracked)
- Test: `backend/tests/test_eval_reader.py`

**Interfaces:**
- Consumes: Task 5 helpers; Task 1 prompts; `rag_service.add_documents/search/delete_named_collection` with `collection_name="pubmedqa_eval"` (Task 2); `test.jsonl` and `eval_corpus.jsonl` (Task 6).
- Produces:
  - `build_eval_index(corpus_path: Path) -> int` (rebuilds the `pubmedqa_eval` collection; metadata `{"source": f"PubMed {pubid}", "source_id": pubid}`)
  - `generate(client, model: str, system: str, user: str) -> str` (calls `client.chat(model=..., messages=[...], options=GEN_OPTIONS)` with `GEN_OPTIONS = {"temperature": 0, "num_ctx": 4096, "num_predict": 384}`)
  - `run_item(item: dict, model: str, client, search_fn) -> dict` returning per-condition outputs `{"no_rag": str, "retrieved": str | None, "retrieved_hit": bool, "gate_abstained": bool, "oracle": str, "neg_random": str, "neg_hard": str}`
  - `summarise(results: list[dict], items: list[dict]) -> dict` with exactly this schema:

```json
{"model": "str", "n_items": 0, "subsampled": false,
 "no_rag":    {"decision_accuracy": 0.0, "disclaimer_rate": 0.0},
 "retrieved": {"decision_accuracy": 0.0, "hit_rate": 0.0, "accuracy_on_hits": 0.0,
               "accuracy_on_misses": 0.0, "refusal_on_misses": 0.0, "gate_abstentions": 0},
 "oracle":    {"decision_accuracy": 0.0, "false_refusal_rate": 0.0,
               "citation_rate": 0.0, "citation_validity": 0.0},
 "unanswerable": {"random": {"correct_refusal_rate": 0.0}, "hard": {"correct_refusal_rate": 0.0}}}
```

Rules: a refusal or unparsable verdict counts as wrong for decision accuracy. `hit` means the gold pubid is among the retrieved `source_id`s. `citation_rate` = answers with ≥ 1 citation ÷ non-refusal oracle answers. `citation_validity` = answers whose cited set ⊆ gold positions ÷ answers with citations. CLI: `--model NAME --limit N` (`--limit` sets `subsampled: true`) and `--build-index`. Each finished item is appended to the raw file so an interrupted run resumes.

- [ ] **Step 1: Write failing tests** (fake Ollama client that records calls, fake `search_fn`)

```python
def test_generate_always_sets_context_and_temperature():   # Review Focus 4
    generate(fake_client, "m", "sys", "user")
    assert fake_client.calls[0]["options"] == {"temperature": 0, "num_ctx": 4096, "num_predict": 384}

def test_empty_retrieval_is_gate_abstention_without_model_call():   # Review Focus 2
    out = run_item(ITEM, "m", fake_client, search_fn=lambda *a, **k: [])
    assert out["gate_abstained"] is True and out["retrieved"] is None
    assert len(fake_client.calls) == 4   # no_rag, oracle, neg_random, neg_hard — no retrieved call

def test_summarise_scores_refusal_as_wrong_and_hits():
    s = summarise([RESULT_HIT_CORRECT, RESULT_MISS_REFUSED], [ITEM_YES, ITEM_NO])
    assert s["retrieved"]["hit_rate"] == 0.5 and s["retrieved"]["refusal_on_misses"] == 1.0
    assert s["retrieved"]["decision_accuracy"] == 0.5

def test_citation_validity_requires_subset_of_gold():
    s = summarise([RESULT_CITES_1_AND_3], [ITEM_GOLD_1_2])
    assert s["oracle"]["citation_rate"] == 1.0 and s["oracle"]["citation_validity"] == 0.0
```

- [ ] **Step 2:** Run `..\.venv\Scripts\python.exe -m pytest tests/test_eval_reader.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5: 🧑 USER STEP** `ollama pull qwen2.5:1.5b-instruct` (downloads about 1 GB into Ollama's model store; touches nothing else; prints download progress, then `success`). Claude confirms the pulled tag's quantization with `ollama show qwen2.5:1.5b-instruct` and records it; it must be Q4_K_M, or else pull the explicit `-q4_K_M` tag.
- [ ] **Step 6:** Explain, then run in the background: `..\.venv\Scripts\python.exe -m scripts.finetune.eval_reader --build-index --model qwen2.5:1.5b-instruct`. Report the "before" summary to the user.
- [ ] **Step 7:** Suggest commit: `feat: three-condition reader evaluation + base 1.5B results`.

---

### Task 8: Training notebook, Modelfile, fine-tuned 1.5B results

**Files:**
- Create: `notebooks/grounded_reader_qlora.ipynb`
- Create: `backend/scripts/finetune/make_modelfile.py`
- Create (outputs, tracked): `backend/finetune/Modelfile.1.5b`, `backend/finetune/train-summary-1.5b.json`
- Test: `backend/tests/test_finetune_packaging.py`

**Interfaces:**
- Consumes: `train.jsonl`, `val.jsonl`, `dataset-manifest.json` (Task 6).
- Produces:
  - Notebook first code cell is the config: `MODEL_NAME`, `RUN_TAG` (`"1.5b"`/`"3b"`), `MAX_SEQ_LEN = 2048`, plus the LoRA and training hyperparameters (implementer picks values, e.g. rank 16, lr 2e-4, 1 epoch, eval every 50 steps, early-stopping patience 3).
  - Notebook steps:
    1. verify JSONL SHA-256 against the manifest (fail loudly on mismatch)
    2. load in 4-bit with Unsloth
    3. apply the model's own chat template to `messages`
    4. train on responses only (Unsloth `train_on_responses_only` or an equivalent TRL completion-only collator)
    5. save the adapter to `medllm-reader-{RUN_TAG}-adapter`
    6. export GGUF `q4_k_m` to `medllm-reader-{RUN_TAG}-Q4_K_M.gguf`
    7. print and save `train-summary-{RUN_TAG}.json` (base model, steps, best val loss, final train loss, runtime seconds, all config values, manifest hash)
  - `make_modelfile(base_modelfile: str, gguf_path: str) -> str`: keeps the base model's `TEMPLATE` and stop `PARAMETER`s exactly, replaces `FROM` with `gguf_path`, and sets `PARAMETER temperature 0` and `PARAMETER num_ctx 4096`. CLI: `--base qwen2.5:1.5b-instruct --gguf <path> --out backend/finetune/Modelfile.1.5b` reads the base text via `ollama show --modelfile`.

- [ ] **Step 1: Write failing tests**

```python
def test_make_modelfile_keeps_template_and_replaces_from():
    out = make_modelfile(BASE_MODELFILE_TEXT, "C:/m/medllm-reader-1.5b-Q4_K_M.gguf")
    assert "FROM C:/m/medllm-reader-1.5b-Q4_K_M.gguf" in out
    assert BASE_TEMPLATE_BLOCK in out
    assert "PARAMETER temperature 0" in out and "PARAMETER num_ctx 4096" in out
    assert out.count("FROM ") == 1

def test_notebook_config_and_hash_check_present():
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    src = "\n".join("".join(c["source"]) for c in nb["cells"])
    for marker in ("MODEL_NAME", "RUN_TAG", "MAX_SEQ_LEN = 2048", "sha256", "train_on_responses_only", "q4_k_m"):
        assert marker in src
```

- [ ] **Step 2:** Run `..\.venv\Scripts\python.exe -m pytest tests/test_finetune_packaging.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement the notebook and `make_modelfile.py`. Check current Unsloth APIs for responses-only training and GGUF export before writing those cells.
- [ ] **Step 4:** Run the tests. Expected: PASS. Suggest commit: `feat: QLoRA notebook and Modelfile generator`.
- [ ] **Step 5: 🧑 USER STEP** In Colab (T4): upload `train.jsonl`, `val.jsonl` and `dataset-manifest.json`, set `RUN_TAG = "1.5b"`, run all cells, then download the GGUF and `train-summary-1.5b.json`. Claude walks through it cell by cell. Put the GGUF in `backend/finetune/` (gitignored) and the summary JSON in `backend/finetune/`.
- [ ] **Step 6:** Claude runs `make_modelfile.py`. **🧑 USER STEP:** `ollama create medllm-reader-1.5b -f backend/finetune/Modelfile.1.5b` (registers a new local model; changes no other model; prints `success`).
- [ ] **Step 7:** Claude runs `eval_reader --model medllm-reader-1.5b` in the background and reports the before/after comparison.
- [ ] **Step 8: Gate.** If the fine-tune misses a success criterion from spec §5, or shows format problems (e.g. a low parse rate), stop. Diagnose with the user (data mix, template, learning rate) and fix before Task 9; re-run Steps 5–7 if needed. Suggest commit: `results: fine-tuned 1.5B evaluation`.

---

### Task 9: 3B run and 7B reference

**Files:**
- Create (outputs, tracked): `backend/finetune/Modelfile.3b`, `backend/finetune/train-summary-3b.json`, the remaining `*.summary.json`
- Modify: `README.md` licence note if the chosen 3B licence is non-commercial

- [ ] **Step 1:** Pick the 3B base. Check current Unsloth and Ollama availability and the licence for a ~3B instruct model (candidates: Qwen2.5-3B-Instruct, Llama-3.2-3B-Instruct). Present the choice and licence to the user in one message.
- [ ] **Step 2: 🧑 USER STEP** `ollama pull <chosen 3B tag>` (Q4_K_M); Claude explains first.
- [ ] **Step 3:** Claude runs `eval_reader --model <3B base>` in the background.
- [ ] **Step 4: 🧑 USER STEP** Colab with `MODEL_NAME` set to the 3B base and `RUN_TAG = "3b"`, same data files. Download the artifacts as in Task 8.
- [ ] **Step 5:** Claude runs `make_modelfile.py --out backend/finetune/Modelfile.3b`. **🧑 USER STEP:** `ollama create medllm-reader-3b -f backend/finetune/Modelfile.3b`.
- [ ] **Step 6:** Claude runs `eval_reader --model medllm-reader-3b`, then `eval_reader --model mistral:latest --limit 150` (7B reference, subsampled, flagged in its summary).
- [ ] **Step 7:** Suggest commit: `results: 3B pair and 7B reference evaluations`.

---

### Task 10: Figures

**Files:**
- Create: `backend/scripts/finetune/make_figures.py`
- Create (outputs, tracked): `docs/figures/decision-accuracy.png`, `refusal-behaviour.png`, `citation-validity.png`, `finetune-gain-by-size.png`
- Test: `backend/tests/test_make_figures.py`

**Interfaces:**
- Consumes: `backend/data/eval_results/*.summary.json` only (Task 7 schema).
- Produces:
  - `load_summaries(dir: Path) -> dict[str, dict]`
  - `finetune_gain(summaries, base: str, tuned: str) -> dict[str, float]`: tuned minus base decision accuracy for `no_rag`, `retrieved`, `oracle`
  - `render_all(summaries, out_dir: Path) -> list[Path]`
  - Subsampled models are labelled `(n=150)` in legends.

- [ ] **Step 1:** Load the `dataviz` skill before writing chart code.
- [ ] **Step 2: Write failing tests**

```python
def test_finetune_gain_is_tuned_minus_base():
    g = finetune_gain({"b": SUMMARY_B, "t": SUMMARY_T}, "b", "t")
    assert g == {"no_rag": 0.02, "retrieved": 0.10, "oracle": 0.15}

def test_render_all_writes_four_pngs(tmp_path):
    paths = render_all(FIVE_SUMMARIES, tmp_path)
    assert sorted(p.name for p in paths) == sorted([
        "decision-accuracy.png", "refusal-behaviour.png",
        "citation-validity.png", "finetune-gain-by-size.png"])
```

- [ ] **Step 3:** Run `..\.venv\Scripts\python.exe -m pytest tests/test_make_figures.py -v`. Expected: FAIL. Then implement, run the tests (expect PASS), and run the script on the real summaries. Show the user the four PNGs.
- [ ] **Step 4:** Suggest commit: `docs: evaluation figures`.

---

### Task 11: Provenance, README, interview notes, demo smoke test

**Files:**
- Modify: `backend/model-provenance.json`: add `"fine_tuned"`, a list of entries `{ollama_model, base_model, base_licence, dataset_manifest_sha256, train_summary_path, gguf_sha256, eval_summary_path}`; keep the existing baseline and retired entries unchanged.
- Modify: `README.md`
  - replace the line "does not include a trained adapter, GGUF export…" with an accurate description
  - add: the four figures, a results table generated from the summaries, rebuild commands (dataset → eval index → Colab → Modelfile → eval → figures), the model-only mode, and the non-official test-split note
- Modify: `PLAN.md` (current state)
- Create: `docs/interview-notes.md`: the spec §7 topic list, each topic tied to its file path in this repo, with the project's real numbers quoted from the summaries
- Test: extend `backend/tests/test_model_provenance.py`

- [ ] **Step 1: Write failing test**

```python
def test_fine_tuned_entries_reference_existing_files():
    prov = json.loads(PROVENANCE.read_text(encoding="utf-8"))
    for entry in prov["fine_tuned"]:
        assert (BACKEND_DIR / entry["eval_summary_path"]).exists()
        assert entry["ollama_model"].startswith("medllm-reader-")
    assert "medllama:latest" in prov["retired_models"]
```

- [ ] **Step 2:** Run it. Expected: FAIL. Then implement the docs and provenance, run the full suite `..\.venv\Scripts\python.exe -m pytest -q` (expect all pass), and check that `tests/test_public_copy.py` still passes, since the README wording must make no accuracy claim.
- [ ] **Step 3: Demo smoke test**, done with the user in the running app, with results recorded in the README "Next checks":
  1. a CDC diabetes question in normal mode with `medllm-reader-<best>` → cited answer
  2. an out-of-scope question → abstention
  3. the same question in model-only mode → answer with the disclaimer and badge
  4. a PDF upload question → cited answer, and a second account cannot retrieve it
  5. voice input → transcript
  6. switching models in the dropdown
- [ ] **Step 4:** Suggest commit: `docs: provenance, results, interview notes`. Then run `/wrap-up` to update the vault, whose MEDLLM index still says Phase 2.
