# MedLLM Build Journal — Fine-Tuning + RAG, Step by Step

A record of **what** was built, **why** each decision was made, and the **concepts**
behind it, written so you can study it later and explain it in an interview.
One section per plan task. Added to after every task.

- Design (the "what and why"): `docs/superpowers/specs/2026-12-02-grounded-reader-finetune-design.md`
- Plan (the "how", task by task): `docs/superpowers/plans/2026-12-02-medical-finetune-rag-evidence.md`

---

## 0. The big picture (read this first)

### The goal
Show — with numbers — that MedLLM contains **a small LLM fine-tuned on medical data that works inside a RAG system**, and be able to explain every part.

### The system after this project

```
                    ┌──────────────────────── app (FastAPI) ────────────────────────┐
 question ──► mode? │ normal:     retrieve (Chroma) ─► evidence? ─no─► refuse        │
                    │                                   │yes                         │
                    │                                   ▼                            │
                    │             grounded prompt + 3 excerpts ─► fine-tuned model   │──► answer + [Source N]
                    │ model_only: closed-book prompt (no excerpts) ─► same model     │──► answer + disclaimer
                    │ reasoning:  Groq plans/synthesises (unchanged)                 │
                    └───────────────────────────────────────────────────────────────┘
```

### The two skills the model learns
1. **Grounded reader** (excerpts present): answer only from them, cite `[Source N]`, refuse if they don't support an answer.
2. **Closed-book** (no excerpts): answer from its own knowledge, verdict first, end with a disclaimer.

### The evidence you'll show (figures)
Same 500 held-out PubMedQA questions, for base vs fine-tuned models (1.5B and 3B) and mistral 7B:

| Condition | What the model gets |
|---|---|
| No RAG | question only |
| RAG (retrieved) | 3 excerpts found by real search |
| RAG (correct abstract) | the right abstract — retrieval upper bound |

### Glossary (come back to this)
| Term | Meaning |
|---|---|
| **RAG** | Retrieval-Augmented Generation: find relevant text first, then let the LLM answer *from* it. |
| **Embedding** | A list of numbers (here 1024) representing a text's meaning. Similar meaning → similar direction. |
| **Cosine similarity** | Cosine of the angle between two embeddings. 1 = same meaning direction, 0 = unrelated. |
| **Chroma** | The vector database storing chunk embeddings and finding nearest ones. |
| **Chunk** | A slice of a document small enough to retrieve and put in a prompt. |
| **Threshold / abstention gate** | Minimum similarity for a chunk to count as evidence; below it the app refuses. |
| **Fine-tuning** | Continuing a model's training on your own examples to change its behaviour. |
| **LoRA** | Fine-tuning by training small extra matrices instead of all the model's weights. |
| **QLoRA** | LoRA on a model loaded in 4-bit precision, so it fits on a small GPU. |
| **Train/serve skew** | Training on one prompt format, serving another → quiet quality loss. |
| **Held-out / test set** | Data the model never trains on, used only to measure it. |
| **Leakage** | Test data sneaking into training → inflated, untrustworthy scores. |
| **TDD** | Test-Driven Development: write a failing test, then the code that makes it pass. |

---

## Task 0 — Test tooling baseline

**What:** Installed `pytest`, `pytest-asyncio`, `httpx`, `matplotlib` into `.venv` from `backend/requirements-dev.txt`; ran the existing suite (21 passed); added `.gitignore` rules for generated files (`*.jsonl`, `*.gguf`, adapters, raw eval output).

**Why:**
- **Baseline first.** If everything passes before you touch anything, any later failure is caused by your change. Without a baseline you can't tell "I broke it" from "it was already broken".
- **Ignore generated artefacts.** A GGUF model is ~1 GB; GitHub rejects it and it can be rebuilt from scripts. Committing data you can regenerate makes the repo heavy and the history noisy.

**Interview question:** *"How did you make sure your changes didn't break existing behaviour?"* → Baseline suite run before changes, full suite after every task.

---

## Task 1 — One shared prompt module

**What:** `backend/app/prompts/medical.py` became the **single source** of every prompt string:
`build_grounded_query()`, `build_closed_book_prompt()`, `MODEL_ONLY_DISCLAIMER`,
`VERDICT_PREFIXES` (`"Yes."`, `"No."`, `"The evidence is mixed."`), `OPEN_FORM_TEMPLATE`.
Citations changed from `[source_name]` to `[Source N]`.

**Why — train/serve skew:**
A fine-tuned model learns the *exact layout* of its training prompts. If training uses one wording and the app another, quality drops silently. The old notebook did exactly this: it trained on `[INST] You are an experienced physician…` exam prompts while the app sent a completely different system prompt. Now the app, the dataset builder and the evaluator all **import** the same functions — they cannot disagree.

```python
def build_grounded_query(user_query: str) -> str:
    return (f"Question: {user_query}\n\n"
            "Answer only from the retrieved excerpts. If they do not support the question, abstain.")
```

**Why `[Source N]` instead of names:** a number is easy for a small model to copy and easy for code to verify ("did it cite 1 and 3, and were those the right excerpts?"). Names vary and are hard to check.

**Why fixed verdict openings:** PubMedQA's gold labels are yes/no/maybe. A fixed first word lets code score answers without needing another LLM as a judge. The base model gets the same instruction, so the comparison is fair.

**Concept — why tests that pin strings:** after training, the model *depends* on these strings. A test like `assert MODEL_ONLY_DISCLAIMER in prompt` fails if someone edits the wording, reminding them the model would need retraining. Tests can protect agreements, not just logic.

**Interview question:** *"What is train/serve skew and how did you prevent it?"*

---

## Task 2 — Correct retrieval scores + private uploads

### 2a. The cosine bug
**How retrieval works:** every chunk was embedded by `BAAI/bge-large-en-v1.5` into a 1024-number vector. Your question is embedded the same way. Chroma returns the chunks whose vectors point most nearly the same way.

Chroma (with `hnsw:space="cosine"`) reports **distance = 1 − cosine**. So:

```python
cosine_similarity = 1 - dist        # correct (new)
cosine_similarity = 1 - (dist / 2)  # old: really (1 + cos) / 2 — a stretched scale
```

**The test caught it:** distance 0.69 = true cosine **0.31** (weak), but the old formula gave **0.655** — passing the "0.65 = high confidence" cut. The gate was far looser than its comment said.

**Why the threshold was first set to 0.30 (not something stricter):** 0.30 on the true scale equals the old 0.65 on the stretched scale, so Task 2 fixed the code *without changing behaviour*. Behaviour changed only in Task 3, on purpose, from measurements. **Refactor and behaviour change in separate steps** → if something breaks, you know which one caused it.

### 2b. Private uploads
**Before:** all uploads shared one collection with no filter — user A's blood test could appear in user B's answers.

**After:**
```python
def _scope_filter(user_id):
    if user_id is None:
        return {"corpus": "curated"}
    return {"$or": [{"corpus": "curated"},
                    {"$and": [{"corpus": "upload"}, {"user_id": user_id}]}]}
```
Upload chunks are tagged `corpus="upload"` and `user_id` (in `upload.py`, `tag_upload_chunks`).

**The ID collision bug:** chunk IDs were `filename + chunk number + content hash`. Two users uploading the same `report.pdf` → identical IDs → Chroma's `upsert` ("insert, or **overwrite** if the ID exists") silently replaced user 1's chunk *and its owner tag*. Fix: prefix IDs with the user id.

**Concept — filter inside the search, not after:** Chroma applies `where` while finding nearest neighbours. Filtering *after* taking the top 10 could leave a user with nothing if their chunks ranked 11th+.

**Also:** `search()`/`add_documents()` gained `collection_name`, so evaluation uses a separate `pubmedqa_eval` collection and never pollutes the app's knowledge base.

**Interview questions:** *"What's the difference between cosine distance and similarity?"* · *"How do you isolate users' documents in a shared vector store?"*

---

## Task 3 — Calibrating the threshold from data

**What happened first:** the index had **399 old chunks and 0 tagged `curated`** (leftovers from earlier MedMCQA experiments). With Task 2's filter, every question would have been refused. The CDC card hashes were verified and the cards indexed: 6 chunks.

**The measurement:** 20 hand-written questions (10 answerable from the CDC cards, 10 not). For each, the best chunk's cosine score:

```
True   0.780  What are common symptoms of diabetes?
...
True   0.708  How does high blood pressure affect the body over time?   ← lowest answerable
          ── gap ──  threshold = (0.708 + 0.556) / 2 ≈ 0.63
False  0.556  What are early signs of Parkinson's disease?              ← highest unanswerable
...
False  0.467  How do I treat a sunburn?
```

**Finding:** with the old effective gate (0.30), **all 20 passed** — even sunburn. The app would have answered a sunburn question from diabetes text.

**Why the midpoint:** it leaves equal margin on both sides for questions we haven't seen. If the groups overlapped, the script picks the cut-off with the most correct classifications, breaking ties toward the **stricter** value — refusing a borderline question is safer than answering from weak evidence.

**Why unrelated text still scores ~0.5:** embedding models rarely give 0 for different topics; all medical sentences share vocabulary and style. So a threshold must be **measured for each model and corpus**, never copied from a tutorial.

**Honest limitation:** 20 questions is small. Task 7's retrieval hit rate over 500 questions is the stronger evidence.

**Files:** `backend/scripts/calibrate_threshold.py`, `backend/data/threshold_check_set.json`, `backend/data/eval_results/threshold-calibration.json`.

**Interview question:** *"How did you choose your similarity threshold?"* → "Calibrated on a labelled check set, recorded the scores, picked the midpoint of the gap."

---

## Task 4 — Model-only comparison mode

**What:** a third chat mode. `ChatRequest.mode` is now `Literal["normal", "reasoning", "model_only"]`.

```
normal      → check model → retrieve → (no evidence? refuse) → grounded prompt → answer + sources
model_only  → check model → ───── skip retrieval ──────────── → closed-book prompt → answer, no sources
reasoning   → Groq plan → research → synthesise (unchanged)
```
UI: a mode dropdown, the model picker in both local modes, and an amber badge "No sources used — model knowledge only".

**Why a separate mode:** grounded and closed-book answers make different promises ("this is from these sources" vs "this is what the model believes"). Separate prompts, labels and an explicit flag keep them from being confused — in the UI and in your figures. It's also the **live demo** of your "No RAG" column.

**Why `Literal`:** before, `mode` was any string — a typo silently became normal mode. Now FastAPI rejects unknown values with a **422** before your code runs.

**Concept — monkeypatching in tests:** the tests swap the real search, model and database for tiny fakes that *record* what happened, then assert "search was never called" and "the model received exactly `build_closed_book_prompt()`". No GPU or Ollama needed.

**Concept — a test that passed before the code:** the "unavailable model → error" test passed immediately because the existing check already covered all non-reasoning modes. Kept as a **regression guard**.

**Known gap (logged for later):** `api.js` ignores `{"type":"error"}` events, so an uninstalled model shows an empty answer in every mode.

---

## Task 5 — The answer format: builder and grader

**What:** `backend/scripts/finetune/reader_format.py`:

```
BUILD (training targets)        GRADE (evaluation)
grounded_target()               parse_verdict()
closed_book_target()            is_refusal()
neutralise_study_phrasing()     cited_sources()
                                has_disclaimer()
```

**Why one file:** if training taught `"Yes, …"` but the grader only accepted `"Yes."`, the fine-tuned model would follow its training and still be marked wrong. One file + a **round-trip test** (build an answer, grade it, expect full marks) rules that out.

### `parse_verdict` — whole words only
```python
cleaned = re.sub(r"^[\s*_]+", "", text or "").casefold()   # strip spaces/markdown, lowercase
if cleaned.startswith(phrase) and _WORD_END.match(cleaned, len(phrase)):
    return label
```
| Output | Verdict | Why |
|---|---|---|
| `**No.** It does not` | no | markdown stripped |
| `Yes it does …` | yes | followed by a space |
| `Yesterday …` | None | followed by a letter |
| `Not enough …` | None | followed by a letter |

Longest phrase first, so "the evidence is mixed" is tried before short words.

### `is_refusal` — normalise first
Curly apostrophes (`’`) are straightened and whitespace collapsed, so "I can’t answer…" still matches. Otherwise a perfect refusal could be graded as a failure.

### `cited_sources` — regex
`\[\s*source\s+([\d\s,]+)\]` → captures `1, 3` inside `[Source 1, 3]`; returns a **set** (`{1, 2, 3}`), so citation validity is "is this set inside the correct set?".

### `grounded_target`
```
grounded_target("yes", "X helps.", [2, 1], "verdict") → "Yes. X helps. [Source 1, 2]"
grounded_target("no",  "X fails.", [3],    "open")    → "X fails. [Source 3]"
```
The **open form** (no verdict word) exists so the model doesn't learn to start *every* answer with "Yes." — your app's CDC questions are open questions.

### `closed_book_target` + `neutralise_study_phrasing`
PubMedQA answers say "Our results suggest…". With no study in the prompt, that would teach the model to talk about research it was never shown. So: "Our results suggest X." → "Yes. Available studies suggest X." + disclaimer.

### Concept — how this connects to QLoRA training
During training the model sees the prompt, then the target string. For each token of the **answer**, it predicts the next token and is penalised by how unlikely it found the correct one (**cross-entropy loss**). Loss is computed **only on answer tokens** — we teach how to answer, not how to write prompts. So these target strings are literally what the model is optimised to reproduce.

### Concept — format vs knowledge
A model that knows the answer but writes "Maybe," instead of "The evidence is mixed." scores wrong. Task 7 will therefore also report a **parse rate**, separating "wrong answer" from "didn't follow the format". Interview question: *"Is your accuracy gain real knowledge or just better formatting?"* — the parse rate lets you answer with data.

**Decisions beyond the plan (logged):** verdicts may be followed by a space ("Yes it does"); extra tests for wrapping, mid-sentence wording and the round trip.

---

## Task 6 — Building the training dataset from PubMedQA

**What:** `backend/scripts/finetune/build_reader_dataset.py` turns PubMedQA into chat-format examples.

### What PubMedQA is
Each record is a real research question (often a paper title turned into a question), the paper's **abstract split into sections** (background, methods, results — the *conclusion is removed*), a `long_answer` (the conclusion), and a `final_decision`: yes / no / maybe.

| Subset | Size | Labels | Used for |
|---|---|---|---|
| `pqa_labeled` | 1,000 | **expert** yes/no/maybe | test (500) + validation |
| `pqa_artificial` | ~211k | **auto-generated** from conclusions | training rows + training distractors |
| `pqa_unlabeled` | ~61k | none | test distractors + retrieval index only |

**Why this split:** the model is *tested* on expert labels it never trained on, *trained* on the big auto-labelled set, and the distractors in test prompts come from a third subset, so not even the "wrong" excerpts in a test question were seen during training.

### The five example types

| Type | Prompt contains | Target answer | Teaches |
|---|---|---|---|
| `grounded_verdict` | right abstract (≤2 excerpts) + 1 distractor | `Yes. <conclusion> [Source 1, 2]` | answer from sources, cite correctly |
| `grounded_open` | same, question phrased "What do the sources report about…" | `<conclusion> [Source 1]` | open answers (like your CDC questions) |
| `unanswerable_random` | 3 excerpts from unrelated studies | exact refusal text | refuse when nothing fits |
| `unanswerable_hard` | 3 excerpts from the **most similar other study** | exact refusal text | refuse even when it *looks* relevant |
| `closed_book` | no excerpts (closed-book prompt) | verdict + neutral explanation + disclaimer | the model-only skill |

Default mix: 22.5% / 22.5% / 15% / 15% / 25% of ~6,500 examples.

### What one training example looks like
```json
{"messages": [
   {"role": "system",    "content": "You are MedLLM ... RETRIEVED SOURCE EXCERPTS ... [Source 1: PubMed 123 | relevance: 0.71] ..."},
   {"role": "user",      "content": "Question: Does X reduce Y?\n\nAnswer only from the retrieved excerpts. ..."},
   {"role": "assistant", "content": "Yes. X reduced Y in ... [Source 1, 2]"}],
 "meta": {"type": "grounded_verdict", "pubid": "123", "label": "yes", "gold_positions": [1, 2]}}
```
`messages` is the standard **chat format**; in Colab the base model's own chat template turns it into the exact token sequence the model is trained on. `meta` is never shown to the model — it's bookkeeping for analysis.

### Key decisions and why

1. **Prompts come from the app's own functions** (`build_system_prompt`, `build_grounded_query`, `build_closed_book_prompt`) → no train/serve skew. A test asserts the system message *equals* what the app would build.
2. **Excerpts ordered by relevance, best first** — because that's how the app's retriever hands them over. Training order should match serving order.
3. **The correct abstract fills at most 2 of 3 slots** → every grounded example contains something to ignore.
4. **Hard negatives** (nearest *other* study by embedding): real retrievers fail by returning *similar-looking* text, not random text. Training refusal only on random junk would make refusal look easy and fail in practice. Half the answerable examples also get a hard distractor, so the model learns to *pick* the right excerpt among look-alikes.
5. **Leakage guard** `exclude_pubids`: any training row whose study ID appears in test or validation is removed. A test checks it.
6. **"maybe" coverage:** if the auto-labelled set has no "maybe" answers (likely — they're generated from conclusions), some labelled "maybe" rows are moved into training (15 stay in validation) so the model can learn "The evidence is mixed." Recorded in the manifest.
7. **Length guard** `drop_overlong` (9,000 characters ≈ 2,200 tokens): an over-long example would be cut off at training time and lose its instructions or answer. Dropped rows are counted, not hidden.
8. **Manifest with SHA-256 hashes:** the Colab notebook checks the uploaded files' hashes against it, proving training used exactly these files.

### Concept — embeddings for hard-negative mining
```python
sims = q @ p.T                                 # cosine (vectors pre-normalised) of every question vs every abstract
sims[i, pool_ids == pubid] = -np.inf           # never pick the question's own study
nearest = sims.argmax(axis=1)                  # most similar OTHER study per question
```
Matrix multiplication of normalised vectors gives all cosine similarities at once — the same maths Chroma does, done in bulk with NumPy.

### Concept — why a fixed seed
`random.Random(42)` makes every shuffle and pick reproducible: same seed → byte-identical files → same SHA-256. "Re-run the script and you get my exact dataset" is a strong reproducibility claim.

**Interview questions:** *"How did you build your fine-tuning data?"* · *"How did you prevent test leakage?"* · *"What are hard negatives and why do they matter?"* · *"Why not use the conclusion as an excerpt?"* (it would hand the model the answer).

### Vocabulary for this step
| What the script does | Standard name |
|---|---|
| Reading records into one clean shape | data cleaning / normalisation (preprocessing) |
| Turning records into system/user/assistant messages | formatting into instruction (chat) format → an **SFT dataset** |
| Building target answers | label / target construction |
| 500 test / validation / training | train/validation/test split (held-out test set) |
| Removing training rows whose study is in test/val | decontamination / leakage prevention |
| Turning texts into vectors | embedding / encoding / vectorisation |
| Finding the most similar *wrong* study | hard negative mining |
| Adding wrong excerpts and refusal examples | negative sampling (data augmentation) |
| Setting the 22.5/22.5/15/15/25 proportions | data mixing / task mixture |
| Drawing yes/no 50/50 | class balancing (stratified sampling) |
| Dropping over-long examples | filtering |
| Hashes + manifest | data versioning / provenance |

### What happened when it ran (a real iteration loop)

**First build** — inspected the output and found two **shortcuts** the model could exploit:

| Problem | Evidence | Why it matters |
|---|---|---|
| Label imbalance | training verdicts ~89% "yes"; pqa_artificial is 196,144 yes vs 15,125 no (92.8%) | "always say Yes" would score well without reading |
| Position shortcut | correct abstract at `[Source 1, 2]` in 88% of grounded examples | "always cite 1, 2" would look like good citing |

**Fixes:**
1. `take_balanced()` draws verdict-teaching rows **50/50 yes/no** (validation keeps the natural distribution, because it mirrors the test set).
2. Every 3rd grounded example gets a **shuffled excerpt order**; the target cites wherever the right excerpts landed.
3. **Performance:** the first version embedded 3–4 texts per GPU call (~5,000 tiny calls). Restructured to **plan → embed (batches of 64, fp16) → render**: ~4× faster. Also moved embedding from CPU (`torch +cpu`) to the RTX 4050 (`torch 2.11.0+cu128`): ~2 → ~43 abstracts/second overall.

**Concept — shortcut learning:** a model learns the *cheapest rule that fits the training data*. If "say Yes" lowers the loss, it learns that instead of reading. You guard against it by removing the shortcut from the data, then checking the metric can't be gamed (e.g. compare against a "majority class" baseline).

**Concept — batching:** every GPU call has fixed overhead (copy in, launch, copy out). Many small calls waste time on overhead; few large calls spend it on maths. Same idea as database bulk queries and LLM request batching.

**Concept — embeddings are scaffolding here:** bge-large's vectors are used to *decide* (which hard negative, what score, what order) and then thrown away. `train.jsonl` contains only text. Embeddings are *stored* only where something must be searched later (the app's Chroma collection, Task 7's eval index).

### Results of the final build

| Split | Rows | Breakdown |
|---|---|---|
| train | 6,610 | verdict 1,518 · open 1,462 · refuse-hard 975 · refuse-random 975 · closed-book 1,680 |
| val | 445 | verdict 100 · open 100 · refuse-hard 67 · refuse-random 67 · closed-book 111 |
| test | 500 | one item per question, sources for every condition |
| eval corpus | 11,000 | excerpts of 500 test + 5,000 distractor abstracts |

| Labels | yes | no | maybe |
|---|---|---|---|
| train | 2,276 | 2,274 | 110 (55 rows used for verdict + closed-book) |
| val | 177 | 119 | 15 |
| test | 292 (58%) | 168 (34%) | 40 (8%) |

- Excerpt order: ranked examples have the right abstract at (1,2) 84% of the time; the 993 shuffled ones spread evenly — (1,2) 339, (1,3) 332, (2,3) 317.
- Leakage check: **0** shared studies between train/val/test. All four SHA-256 hashes match the manifest.
- Dropped for length: 0 (longest example 7,522 characters of a 9,000 limit).
- **Majority baseline to beat on test:** always answering "yes" scores **58.4%** (292/500). Any model claiming improvement must clear this.

---

## Task 7 — The evaluation runner and the "before" numbers *(in progress)*

**What:** `backend/scripts/finetune/eval_reader.py` runs any Ollama model over the 500 held-out questions and writes a summary JSON. Plus a separate Chroma collection `pubmedqa_eval` (11,000 excerpts) for real retrieval.

### The five answers per question
| Key | Prompt | Measures |
|---|---|---|
| `no_rag` | closed-book prompt, question only | what the model knows by itself |
| `retrieved` | top-3 from a **real search** of `pubmedqa_eval`, app threshold 0.63 | real RAG end to end |
| `oracle` | the correct abstract + 1 distractor | RAG with perfect retrieval (upper bound) |
| `neg_random` | 3 unrelated excerpts | should refuse |
| `neg_hard` | 3 excerpts from the most similar other study | should refuse |

If the search returns nothing above the threshold, the app would refuse **without calling the model** — the eval records that as a "gate abstention" (counted as a refusal) instead of generating.

### The metrics
| Metric | Meaning |
|---|---|
| `decision_accuracy` | verdict matches the expert label (refusal or unreadable = wrong) |
| `parse_rate` | share of answers with a readable verdict — **format** |
| `accuracy_when_parsed` | accuracy over readable answers only — **knowledge**, separated from format |
| `hit_rate` | the right study was among the 3 retrieved — **retriever** quality, model-independent |
| `accuracy_on_hits / on_misses`, `refusal_on_misses` | does the model use good retrieval, and refuse when retrieval fails? |
| `false_refusal_rate` | refused although the right abstract was there |
| `citation_rate`, `citation_validity` | cites at all; cites only the right excerpts |
| `correct_refusal_rate` (strict) | exact refusal sentence |
| `loose_refusal_rate` | refused in any wording (secondary) |
| `disclaimer_rate` | closed-book answer ends with the disclaimer |

### Reproducibility settings (`GEN_OPTIONS`)
- `temperature 0` — always the most likely token → same question, same answer, every run.
- `num_ctx 4096` — prompts are ~2k tokens; a smaller default window would cut the **start** of the prompt (the instructions).
- `num_predict 384` — enough for verdict + explanation + citations; bounds the runtime.
- Each finished question is appended to `raw/<model>.jsonl` and flushed → an interrupted run **resumes**.

### Pilot first (20 questions) — and what it caught
**Pilot v1** showed the base model at **0% correct refusal**. Reading the answers: it refused in its own words 38/40 times ("The retrieved excerpts do not provide information… I cannot answer"). The prompt never *stated* the exact refusal sentence, so strict grading was unfair to the base model and would have inflated the fine-tune's gain. This is **measurement bias**.

**Fix:** the grounded prompt now says *"reply with exactly this sentence and nothing else: "I can't answer that…""*; added `loose_refusal_rate` and `accuracy_when_parsed`; rebuilt the dataset (the prompt text is inside every training example). Old pilot kept as `*.pilot-v1-old-prompt.*`.

**Rule:** every model in a comparison must be given the instructions it is graded on.

### Pilot v2 (20 questions, base `qwen2.5:1.5b-instruct`, 5.04 s/question)
| Metric | Old prompt | New prompt |
|---|---|---|
| strict refusal — random / hard | 0% / 0% | **70% / 20%** |
| loose refusal — random / hard | — | 85% / 90% |
| oracle accuracy · parse rate · accuracy when parsed | 35% · 50% · — | 35% · 55% · **64%** |
| no-RAG accuracy | 50% | 50% (always-"yes" baseline = 58%) |
| hit rate | 95% | 95% |
| citation rate | 10% | 10% |

**Reading the base model (direction only — 20 questions):**
1. **Format is its biggest weakness**: right 64% of the time *when* it gives a verdict, but it gives one only ~half the time.
2. **Hard negatives fool it**: 20% vs 70% strict refusal.
3. **It rarely cites** (10%).
4. **RAG doesn't help it yet** (oracle 35% < no-RAG 50%): untrained, extra context partly confuses a 1.5B model.

### One more consistency fix: the Ollama version
Between the pilot and the full run, **Ollama auto-updated** (to 0.40.22) — the first full-run attempt failed with `Ollama is unavailable` while the installer was running. An engine update can change answers even at temperature 0, so the pilot's 20 answers (old version) were moved aside and re-answered; all 500 now come from one version, and every summary records `config.ollama_version`. (The mixed and clean runs differed only in the third decimal — but now it's provable.)

### The official "before" numbers — base `qwen2.5:1.5b-instruct` (Q4_K_M, Apache-2.0), n = 500

| Condition | Decision accuracy | Parse rate | Accuracy when parsed |
|---|---|---|---|
| No RAG | **50.2%** | 86% | 58.4% |
| RAG (retrieved) | **45.8%** | 76% | 60.3% |
| RAG (correct abstract) | **47.0%** | 77% | 61.0% |
| *Always "yes" baseline* | *58.4%* | — | — |

| Other metrics | Value |
|---|---|
| Retrieval hit rate | **98.4%** (492/500) |
| Correct refusal — random / hard (strict) | 89.2% / **34.2%** |
| Correct refusal — random / hard (loose) | 96.2% / 73.8% |
| Citation rate / validity (oracle) | **9.5%** / 70.2% |
| False refusal with correct abstract | 1% |
| Disclaimer in model-only answers | 5.4% |

**What the base model actually does** (gold label → its verdict):

| Gold | n | No RAG says "yes" | With correct abstract says "yes" | Says "no" (either) |
|---|---|---|---|---|
| yes | 292 | 240 | 224 | ~10–13 |
| **no** | 168 | **134** | **114** | **11** |
| maybe | 40 | 29 | 25 | 0–1 ("mixed": 0) |

### Reading the "before" story
1. **It is a "yes machine."** For questions whose answer is "no", it says "yes" 114 of 168 times *even with the paper that says no in front of it*. It correctly says "no" only 11 times (6.5%), and never says "The evidence is mixed." That's why it scores **below** the always-"yes" baseline.
2. **The retriever is not the bottleneck — the reader is.** Search finds the right study 98.4% of the time, yet accuracy with the correct abstract (47%) is no better than without any (50%). The model isn't *using* the evidence. This is exactly the step our fine-tune targets ("fine-tune the reader").
3. **Format is a second weakness:** ~1 in 4 grounded answers has no readable verdict; it cites `[Source N]` in under 10% of answers; it almost never ends model-only answers with the disclaimer.
4. **Hard negatives fool it:** strict refusal falls from 89% (unrelated excerpts) to 34% (look-alike excerpts).

**What a successful fine-tune should show:** "no" recall rising from 6.5%, accuracy with the correct abstract clearly above no-RAG and above 58.4%, citation rate far above 10%, hard-negative refusal far above 34% — without false refusals climbing past ~6% (spec: ≤ +5 points over the base's 1%).

**Interview questions:** *"How did you make your evaluation fair?"* · *"How do you separate format errors from knowledge errors?"* · *"What does retrieval hit rate tell you that accuracy doesn't?"* · *"Why did your base model score below a constant baseline?"* (yes-bias: it ignores evidence on "no" questions).

### Why is the base model a "yes machine"? (is it just too small?)
Size is only one of four stacked causes:

| Cause | Size-related? | Can fine-tuning fix it? |
|---|---|---|
| **Acquiescence bias** — chat models are tuned to agree; "Does X improve Y?" pulls toward "Yes" | no (large models have it too) | largely — balanced 50/50 training removes the reward for "yes" |
| **Publication-bias prior** — published papers mostly report positive findings (pqa_artificial is 92.8% "yes"); pre-training absorbed the same prior | no | largely, same reason |
| **"No" is harder to read** — often hidden in statistics ("not significant, p = 0.34") | **yes, partly** | partly — examples help, but capacity sets a ceiling |
| **Unfamiliar task format** — long prompt, verdict, citations, refusal rule | no | yes — format is the easiest thing to teach |

How the project tests this instead of guessing: mistral 7B (is a bigger model also a yes machine?), 3B vs 1.5B, and fine-tuned vs base "no" recall (6.5% before).

---

## Concept — QLoRA vs full vs partial fine-tuning

| Approach | What is trained | 1.5B on a 15 GB T4 |
|---|---|---|
| Full fine-tuning | all ~1.5B weights | doesn't fit (~20+ GB: weights + gradients + Adam states) |
| Partial (layer freezing) | only some layers; the rest frozen | fits; frozen layers can't adapt |
| **LoRA / QLoRA (this project)** | **no original weights** — small adapter matrices added to **every** layer | fits easily |

**LoRA** (Hu et al., 2021) freezes each weight matrix `W` and learns a low-rank correction:
```
W_new = W (frozen) + (alpha / r) · B · A      A: r × d_in,  B: d_out × r,  r = 16
one 1536×1536 matrix = 2,359,296 numbers   vs   A + B = 49,152 (~2%)
```
- `B` starts at zero → step 0 is exactly the base model.
- "Low rank": the *change* a new task needs is assumed simple enough for a rank-16 update.

**QLoRA** (Dettmers et al., 2023) stores the frozen base in **4-bit (NF4)**, 4× smaller; adapters stay 16-bit, so training stays accurate. The optimizer tracks only the adapters.

**Our scale (planned settings):** rank 16 on q, k, v, o, gate, up, down in all 28 layers of Qwen2.5-1.5B ≈ **18M trainable parameters ≈ 1.2%** (the notebook prints the exact number).

**After training:** adapters are **merged** (`W + B·A` computed once) and exported to GGUF for Ollama — every weight ends up slightly changed, though only ~1% of numbers were ever trained.

**Why it fits our goal:** LoRA mostly changes **behaviour** (format, citing, refusing, reading evidence instead of defaulting to "yes") and adds little new **knowledge** — exactly what this project needs.

**Interview answer:** *"QLoRA — parameter-efficient fine-tuning. Base frozen in 4-bit, rank-16 LoRA adapters on all attention and MLP projections, about 1% of parameters trainable, which made a 1.5B fine-tune fit on a free T4. Adapters merged before GGUF export."*

---

## Task 8 — Fine-tuning on Colab *(in progress)*

Notebook: `notebooks/grounded_reader_qlora.ipynb` (13 steps, each with an explanation cell). Packaging: `backend/scripts/finetune/make_modelfile.py` copies the base model's Ollama TEMPLATE verbatim and points `FROM` at our GGUF.

### Why each training setting
| Setting | Value | Why | If it were wrong |
|---|---|---|---|
| `MAX_SEQ_LEN` | 3072 | longest example ≈ 2,000 tokens + template; anything longer is cut **from the end — the answer**. Padding is per batch, so a high limit costs nothing for short examples | too low → answers silently truncated (the notebook's `too_long` check stops this) |
| `SEED` | 42 | same seed as the dataset → reproducible run | different runs not comparable |
| `LORA_R` (rank) | 16 | Unsloth/QLoRA's common default (suggested 8–128); enough capacity to learn behaviour; ≈18M trainable params | too low → can't learn the skill; too high → more memory, more overfitting on 6.6k examples |
| `LORA_ALPHA` | 16 | update is scaled by alpha/r = **1** — the standard pairing with lr 2e-4 (Unsloth's default alpha = r) | too high → effectively a larger learning rate |
| `LORA_DROPOUT` | 0 | Unsloth's optimised path ("0 is optimized"); the old notebook used 0.05–0.15 and Unsloth warned it slows training. Overfitting is guarded by 1 epoch + early stopping instead | — |
| `TARGET_MODULES` | all 7 projections | the QLoRA paper found adapters on **all** linear layers (attention + MLP) were needed to match full fine-tuning; attention-only underperforms | fewer modules → weaker learning |
| `BATCH_SIZE × GRAD_ACCUM` | 2 × 4 = **8** | 2 long examples fit a T4's memory; **gradient accumulation** adds up 4 mini-batches before one update, so each step learns from 8 examples (smoother, more stable gradients) → ~830 steps | larger batch → out of memory |
| `LEARNING_RATE` | 2e-4 | the standard LoRA/QLoRA rate — ~10× higher than full fine-tuning because adapters are small and start at zero | too high → unstable, forgets general ability; too low → learns little in 1 epoch |
| scheduler | linear | learning rate falls to 0 by the end → big steps early, fine adjustments late | — |
| `EPOCHS` | 1 | 6.6k examples teaching **behaviour**; more passes risk memorising; validation loss decides if a 2nd epoch is worth it | too many → overfitting |
| `WARMUP_STEPS` | 20 (~2.4% of steps) | ramps the learning rate up from 0 while Adam's running statistics are still empty, avoiding large random first updates | none → early instability |
| `optim` | adamw_8bit | optimizer statistics stored in 8-bit → less memory | — |
| `weight_decay` | 0.01 | mild pull of weights toward zero — light regularisation | — |
| `EVAL_EVERY` | 100 steps | ~8 validation checks per run: enough to see the trend, cheap (~1 min each); also the checkpoint interval | too often → slow; too rare → overfitting noticed late |
| `EVAL_EXAMPLES` | 200 of 445 | faster checks; the **trend** matters more than the exact value | very small → noisy |
| `EARLY_STOP_PATIENCE` | 3 | stop after 3 checks (300 steps) without improvement; tolerant of noise; the **best** checkpoint is restored | 1 → stops on noise |

**Honest note:** these are well-established starting values from the LoRA/QLoRA literature and Unsloth's recipes — **not tuned on our data**. The evaluation decides whether they're good enough. If the fine-tune misses its targets, the first knobs to try are learning rate, epochs, then rank. Systematic tuning (a hyperparameter search) is possible future work.

**Interview questions:** *"Why that learning rate for LoRA?"* · *"What does gradient accumulation do?"* · *"Why apply LoRA to MLP layers too?"* · *"How did you guard against overfitting?"*

---

### What happened on Colab
- Training: 827 steps, **62 min** on a free T4; 18,464,768 trainable parameters (1.18%) — exactly the hand calculation. Validation loss fell at all 8 checks (1.139 → **1.109**), no train/validation gap → generalised, didn't memorise; plateau ≈ irreducible wording of the conclusions.
- Masking check: in a refusal example only **31 of 939 tokens** were trained on (the answer + `<|im_end|>`, which teaches the model to stop).
- Export: Unsloth downloaded the **16-bit** base (3.09 GB) to merge `W + B·A` at full precision, then quantised once to Q4_K_M (986 MB).
- Two notebook bugs found and fixed: Colab renames repeat uploads (`train (1).jsonl`); Unsloth writes the GGUF to `<dir>_gguf/`.
- Provenance chain verified by hashes: dataset manifest ↔ training summary ↔ GGUF (`46f091dc…`) ↔ Ollama model `dad00240aa90`. `ollama create` reused the base model's template layer — byte-identical by hash.
- Local bug found: `medllm-reader-1.5b` vs Ollama's `medllm-reader-1.5b:latest` — fixed with `canonical_model_name()` in three places (incl. the retired-model guard).

### Before vs after — 1.5B, same 500 questions, same Ollama 0.40.22

| Metric | Base | Fine-tuned | Change |
|---|---|---|---|
| Accuracy — correct abstract given | 47.0% | **61.4%** | +14.4 |
| Accuracy — real retrieval | 45.8% | **57.0%** | +11.2 |
| Accuracy — no RAG | 50.2% | 50.6% | ≈ 0 (knowledge unchanged, as expected) |
| *Always-"yes" baseline* | *58.4%* | *58.4%* | |
| Readable verdict (oracle) | 77% | **96.6%** | |
| Cites `[Source N]` | 9.5% | **100%** | |
| Citation validity | 70.2% | **100%** | (easy test — see caveat) |
| Refuses unrelated excerpts | 89.2% | **99.8%** | |
| Refuses look-alike excerpts | 34.2% | **81.2%** | +47 |
| False refusal with correct abstract | 1% | 1% | unchanged |
| Disclaimer in model-only answers | 5.4% | **100%** | |
| Retrieval misses refused | 3/8 | 5/8 | |

**Success criteria from the design: all met** (accuracy up with RAG, refusals up, citation validity up, false refusals not up).

### The finding: the bias flipped from "yes" to "no"

Recall per gold label (correct abstract given):

| Gold | n | Base | Fine-tuned |
|---|---|---|---|
| yes | 292 | 76.7% | **49.3%** ↓ |
| no | 168 | 6.5% | **96.4%** ↑ |
| maybe | 40 | 0% | 2.5% |

The base was a "yes machine"; the fine-tune now says **"No" 63% of the time** although only 34% of answers are "no". The average of yes/no recall rose from **41.6% → 72.9%** — a much better reader overall — but it over-corrected. "Maybe" is still almost never chosen (only 55 training examples).

**Why accuracy alone hid this:** accuracy rose 14 points, which sounds like "it reads better". Breaking it down by label shows a *different* bias, not no bias. This is why we look at confusion matrices, not one number.

**Possible causes (hypotheses, not yet tested):** 50/50 training balance vs a 58/34 test distribution; the model learning surface cues of negative findings ("no significant difference") and over-applying them; auto-generated "no" labels in pqa_artificial being noisier than expected.

**Caveat on citations:** in the correct-abstract test the right excerpts are at `[Source 1, 2]` in 495/500 items, so 100% validity is partly the easy layout (the model cited (1,3) correctly in all 5 items where that was right — a small, encouraging signal).

**Interview framing:** *"Fine-tuning raised accuracy with retrieved evidence by 11–14 points, citations from 10% to 100%, and refusals on look-alike studies from 34% to 81%, without more false refusals. Per-label analysis showed it over-corrected the base model's yes-bias into a no-bias — which I report and treat as the next thing to fix."*

---

## Task 9 — The 3B model *(mistral 7B reference still to run)*

**Controlled comparison:** same training/validation files (hash-checked), same 500 test questions, same evaluation harness, same hyperparameters, same ChatML template (byte-identical). Only the model size changes: `Qwen2.5-3B-Instruct` (licence: **Qwen Research, non-commercial** — fine for a portfolio, stated in the README).

**Training (free Colab T4):** 827 steps in 111 min; 29,933,568 trainable parameters (0.96%); validation loss 1.093 → **1.0695**, falling at all 8 checks and **~0.04 below the 1.5B at every step** (fair to compare: same tokenizer, same validation examples).

**New metrics** (recomputed from saved answers, no re-runs): per-label recall, verdict counts, and **balanced accuracy** (mean recall over yes/no/maybe; chance = 33%) — a model that always gives one verdict can't score well on it.

### All four models — same 500 questions

| Metric | Base 1.5B | Tuned 1.5B | Base 3B | **Tuned 3B** |
|---|---|---|---|---|
| Accuracy — correct abstract | 47.0% | 61.4% | 0.2% | **69.8%** |
| Accuracy — real retrieval | 45.8% | 57.0% | 0.2% | **61.6%** |
| Accuracy — no RAG | 50.2% | 50.6% | 29.8% | **54.4%** |
| *Always-"yes" baseline* | *58.4%* | | | |
| Balanced accuracy — correct abstract | 27.8% | 49.4% | 0.8% | **51.7%** |
| Readable verdict | 77% | 96.6% | 5.6% | 94% |
| Accuracy when a verdict was given | 61.0% | 63.6% | — | **74.3%** |
| "yes" / "no" recall (correct abstract) | 77 / 7% | 49 / 96% | 0 / 0% | **71 / 84%** |
| Cites `[Source N]` | 9.5% | 100% | 90% | 100% |
| Refuses unrelated / look-alike | 89 / 34% | 99.8 / 81% | 100 / 90% | **100 / 94%** |
| False refusal (correct abstract) | 1% | 1% | 10.2% | 5.8% |
| Disclaimer (model-only) | 5% | 100% | 55% | 100% |

### What the base 3B did
It almost never gave a verdict (5.6%): it **narrated the sources** (`[Source 1] From 1998 to 2009, 79 patients…`). Checked by reading the answers — the grader was right. It was careful (cites 90%, refuses look-alikes 90%) but **over-cautious** (refused 10% even with the correct paper) and ignored the required format. Lesson: **model size ≠ instruction-following**; a bigger model can follow a specific format worse.

### What fine-tuning did to the 3B
- **Fixed the format** (5.6% → 94% readable verdicts) and kept its caution (look-alike refusal 90 → 94%) — no catastrophic forgetting.
- **Reduced over-refusal** (10.2% → 5.8%), though still above the 1.5B's 1%.
- **Best model overall:** 69.8% with the correct abstract, **61.6% with real retrieval — both above the 58.4% always-"yes" baseline** (the tuned 1.5B's 57.0% with retrieval was not).
- **Much less "no"-bias than the tuned 1.5B:** yes/no recall 71/84% vs 49/96%. Same training data, so the 1.5B's over-correction was largely a **small-model** effect.
- Even **no-RAG** improved (29.8 → 54.4%), mostly because it now answers in a gradable format.
- "Maybe" is still never chosen correctly (0/40) — only 55 training examples; future work.

### Size story (fine-tuned models)
| | Tuned 1.5B | Tuned 3B |
|---|---|---|
| Correct abstract | 61.4% | 69.8% (+8.4) |
| Real retrieval | 57.0% | 61.6% (+4.6) |
| Mean yes/no recall | 72.9% | 77.6% |

Fine-tuning gave both sizes the same **behaviour** (verdicts, citations, refusals, disclaimer); the larger model **reads** the evidence better once that behaviour is in place.

### Reproducibility check: Ollama version
The 1.5B pair ran on Ollama 0.40.22, the 3B pair on 0.40.25 (auto-update). Re-answering 20 questions (100 answers) with the tuned 1.5B on 0.40.25: **scoring decisions identical 99/100**, exact wording identical only 75–78/100 — and the wording even differed between two re-runs on the *same* version. So **temperature 0 on a GPU is not bit-exact** (parallel floating-point sums can round differently between runs), but the decisions we score are stable; the cross-size comparison holds.

**Interview questions:** *"Did the bigger model help?"* (yes, +8 points with evidence, less bias — but only after fine-tuning; the base 3B scored 0.2%) · *"Is your evaluation deterministic?"* (decisions yes 99%, exact text no — and why) · *"What's catastrophic forgetting, and did you see it?"*

---

### The 7B reference — mistral (untuned), first 150 test questions
A 7B model doesn't fit a 6 GB laptop GPU with a 4,096-token context (5.3 GB needed), so Ollama ran it **78% GPU / 22% CPU** — 33 s per question, 82 minutes for 150. To compare fairly, every model's metrics were **recomputed on the same 150 questions** from saved answers (`data/eval_results/subset150-comparison.json`). On these 150, always-"yes" scores **54.7%**.

| Same 150 questions | Base 1.5B | Tuned 1.5B | Base 3B | **Tuned 3B** | Mistral 7B |
|---|---|---|---|---|---|
| Accuracy — correct abstract | 43.3% | 56.0% | 0.7% | **69.3%** | 44.7% |
| Accuracy — real retrieval | 42.7% | 50.7% | 0.0% | **58.7%** | 40.0% |
| Accuracy — no RAG | 46.0% | 48.7% | 32.7% | **52.0%** | 36.7% |
| Balanced accuracy (oracle) | 27.1% | 45.1% | 2.4% | **52.2%** | 27.2% |
| "yes" / "no" recall (oracle) | 76 / 6% | 39 / 96% | 0 / 0% | **70 / 87%** | 82 / **0%** |
| Readable verdict | 76% | 95% | 5% | 96% | 64% |
| Refuses look-alike studies | 36% | 83% | 91% | **93%** | 73% |
| Cites `[Source N]` | 9% | 100% | 92% | 100% | 82% |

**Reading it:**
- **Mistral 7B is also a "yes machine":** it said "No" **once in 150** answers (0 of 54 "no" questions correct). Its typical non-verdict answer starts "The retrieved sources suggest…" — sometimes stating the right meaning ("may not be fully applicable") without the verdict word, which the grader counts as no answer. When it did give a verdict it was right 70% of the time, but those verdicts were almost all "yes".
- **Both fine-tuned small models beat the untuned 7B** — the tuned 3B by ~25 points with the correct abstract (69.3% vs 44.7%), at less than half the size and running fully on the laptop GPU.
- So the yes-bias isn't a small-model quirk: **untuned instruct models of all three sizes defaulted to "yes"** on research questions. Fine-tuning on balanced, grounded data is what fixed it.

**Caveat:** 150 questions is a smaller sample; differences of a few points between models on this subset are within noise. The big gaps (tuned 3B vs mistral, "no" recall 87% vs 0%) are far beyond it.

**Interview sentence:** *"A QLoRA-tuned 3B model running on a 6 GB laptop GPU beat an untuned 7B model by 25 points on evidence-grounded medical QA — the 7B, like the untuned small models, almost never answered 'no' even when the paper said no."*

---

## Task 10 — Figures

`backend/scripts/finetune/make_figures.py` renders six PNGs into `docs/figures/` **from saved summary JSON only**: decision accuracy by condition, refusal behaviour, citations, fine-tuning gain by size, yes/no recall, and the 7B reference on the shared 150 questions.

- **Colour**: one fixed colour per model in every model-comparison chart; the palette was checked with a colourblind-safety validator script. Lighter colours sit below 3:1 contrast on white, so **every bar carries its value label** (the rule for that case).
- **Looking at the output found two bugs the tests couldn't**: a baseline label colliding with a bar value (moved into the legend) and a broken axis — bar heights were changed *after* matplotlib had already scaled the axis to raw fractions. Lesson: tests check that files exist; only looking checks that a chart is readable.

## Task 11 — Provenance, README, interview notes

- `backend/model-provenance.json`: for each fine-tuned model — base model, licence, method, dataset-manifest hash, training summary, GGUF hash, Modelfile, eval summary, Ollama version. A test checks that the training summary's dataset hash equals the manifest's.
- README rewritten around the results; removed an inaccurate old claim ("cross-encoder reranking" — the reranker is disabled in `rag_service.py`).
- `docs/interview-notes.md`: the condensed version of this journal.

## Final review — what a fresh reviewer found

A separate reviewer (no memory of this conversation) read the whole ~4,100-line diff against the spec and plan. Verdict: **"ready with fixes" — 0 critical, 4 important, 8 minor.** Each important finding was fixed with a test that failed first:

| # | Finding | Fix |
|---|---|---|
| 1 | The UI ignored the backend's error events → a missing model showed a blank answer | `api.js` handles `error`, reports a stream that ends without `done`, and buffers lines split across network chunks |
| 2 | Model-only answers lost their label after reloading a conversation (the badge was only live) — contradicting the design's "never present model-only answers as source-backed" | the server appends the disclaimer to the saved answer when the model leaves it out |
| 3 | The grader counted "No significant correlation was found…" as the verdict "No." — a finding, not an answer | a verdict word must be followed by punctuation, markdown, a line break or the end — not a space |
| 4 | The app didn't send `num_ctx`/temperature, so base models in the app weren't run like the evaluation | the app now sends `num_ctx 4096`, temperature 0 (same as the eval; pinned by a test) |

**Corrected numbers after fix #3** (all models re-scored from saved answers — no new runs). Only answers beginning "No <word>…" changed, which only the 1.5B models (and one base-3B answer) produced:

| | Before | After |
|---|---|---|
| Base 1.5B — correct abstract / retrieval | 47.0 / 45.8% | **46.2 / 45.0%** |
| Fine-tuned 1.5B — correct abstract / retrieval | 61.4 / 57.0% | **60.2 / 56.2%** |
| Fine-tuned 1.5B — "no" recall | 96.4% | **92.9%** |
| Base 3B — correct abstract | 0.2% | **0.0%** |
| Fine-tuned 3B, mistral 7B | | unchanged |

The earlier sections of this journal keep the numbers as they were measured at the time; the README and interview notes use the corrected ones. All conclusions hold.

**Lesson:** a grader that is too lenient inflates results in a way that's invisible in the totals. The reviewer found it by asking "what else does this rule accept?" — the same question to ask of any metric.

## Live demo in the app (fine-tuned 3B, local test account)

| Step | What happened | Verdict |
|---|---|---|
| CDC question "What are common symptoms of diabetes?" | cited answer `[Source 1, 2]`, retrieved cards shown (78% / 65% relevance) — but the model **copied the excerpt header** ("Symptoms of Diabetes \| relevance: 0.78") and the card text almost verbatim | works; formatting gap |
| "How do I treat a sunburn?" | instant refusal by the retrieval gate (score < 0.63) — the model is never called | ✅ |
| Same question in **Model only** | amber "No sources used" badge + disclaimer | ✅ |
| Reload the conversation | disclaimer still in the saved answer (final-review fix #2) | ✅ |
| "Does high blood pressure usually cause symptoms?" | **base 3B**: copies the card's boilerplate ("This is a concise educational source card…"), no verdict · **fine-tuned 3B**: "No. High blood pressure often has no warning signs or symptoms. [Source 1]" | ✅ the project in one comparison |
| Uninstalled model selected | readable error instead of a blank answer (fix #1) | ✅ (cosmetic double period) |

**New finding — train/serve gap on source labels:** training excerpts were always labelled `PubMed 123456`; the app's CDC cards are labelled with titles, and the model sometimes repeats that label line as answer text. Fixes for later: a few CDC-style training examples, or labelling excerpts uniformly. Lesson: even with identical prompt *code*, the *data* inside the prompt can still differ between training and serving.

**Also found and fixed during the demo:** the model dropdown showed the right model only because it happened to be first in the list (the config said `medllm-reader-3b`, the list said `medllm-reader-3b:latest`). The runtime check now reports the installed name.

**Noticed, older behaviour (not changed):** gate refusals aren't saved in the conversation history; reloaded timestamps show UTC while live ones show local time. PDF upload and voice weren't part of this demo (no microphone in the browser pane).

**Minor findings left for later** (listed in the final message): cancellation-state leak on early returns, resume keyed only by model name, Modelfiles embedding an absolute local path, dataset rebuild not pinned to a dataset revision, notebook GGUF fallback could mislabel a file, context-length not recorded per eval call, `retrieved.parse_rate` denominator differs from the others.
