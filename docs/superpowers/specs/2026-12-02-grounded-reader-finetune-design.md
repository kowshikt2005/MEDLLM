# Medical Fine-Tune + RAG Evidence — Design

Status: draft for user approval (2026-12-02). Not committed; the user handles git.

## Intent

MedLLM is a portfolio project for interviews. The user needs to show, honestly and
with evidence, that the app contains **a small LLM fine-tuned on medical data that
works inside the RAG system**, plus a few working sub-features, and to be able to
explain fine-tuning and RAG in depth. Speed matters: the small model was chosen so
training and iteration are fast.

The fine-tuned model learns **two skills**, chosen by whether the prompt contains sources:

1. **Grounded reader** (sources present): answer only from the retrieved excerpts, cite
   which excerpt supports each claim, and refuse when the excerpts do not support an
   answer — even when retrieval returned something.
2. **Closed-book answerer** (no sources): answer from what the model knows, verdict first,
   and say plainly that no sources were used.

The user also needs **figures**: how good the original model was, how good the fine-tuned
model is, and how much RAG helped each — measured on the same held-out questions.

## Goals

1. A QLoRA fine-tune of a small (~1.5B) instruct model on PubMedQA-derived examples for both
   skills, exported to GGUF and runnable in local Ollama.
2. A reproducible evaluation matrix — models × context conditions — with charts the user can
   show and numbers they can quote (see §5).
3. The fine-tuned model selectable in the app's existing model dropdown for normal-mode chat
   (grounded), plus a clearly labelled **"Model only (comparison)"** mode to show the
   closed-book skill live.
4. Demo-critical fixes: correct relevance threshold math; uploads private per user.
5. Interview notes explaining the fine-tuning and RAG decisions made in this project.

## Non-goals

- Changing reasoning mode (Groq) or the multi-model routing plan.
- Wiring the health-profile `patient_context` into prompts (it is not a retrieved source and
  neither skill is trained with it). *My call.*
- Expanding the curated corpus beyond the three CDC cards (possible later).
- Deleting or rewriting `Untitled6.ipynb` (co-authored history; kept, described accurately).
- Restoring `medllama:latest`.
- Any medical-accuracy or clinical-reliability claim.
- Publishing the adapter/GGUF (user decision, see end).

## Anti-goals (failure even if it "works")

- Test data leaking into training (inflated numbers that fall apart when asked).
- Train/serve skew: the model trained on a prompt layout the app does not send.
- Numbers or charts that cannot be regenerated from the repo with documented commands.
- Weakening the existing retrieval abstention gate in normal mode.
- A fine-tune that refuses everything, or one that slips memorised facts into grounded answers.
- Presenting model-only answers as if they were source-backed.

## Constraints

- Local machine: Windows 11, RTX 4050 laptop (~6 GB VRAM), ~16 GB RAM, PowerShell.
- Training: free Google Colab T4 (~15 GB VRAM, session time limits). The user runs Colab;
  Claude writes the notebook and scripts.
- No paid APIs. Groq is not used for data or evaluation.
- The user runs git and npm; Claude does not commit, push, or publish.
- Data licence: PubMedQA (MIT, per its repository — verify at build time).

## Approaches considered

| Approach | Trade-off | Decision |
|---|---|---|
| **A. PubMedQA-derived examples** | Free, deterministic, fast; gold yes/no/maybe labels give a clean metric in every condition. Research-abstract style differs from CDC cards. | **Chosen** (user approved). |
| B. Synthetic Q&A from Groq 70B | Style closer to the app; but Groq daily token cap already hit once, every example needs checking, no gold labels. | Rejected. |
| C. Mix of A + B | Marginal gain for both costs. | Dropped. |
| MCQ fine-tune from `Untitled6.ipynb` | Teaches letter answers; conflicts with grounded chat. | Rejected by user. |
| Skills: reader only vs **reader + closed-book** | Reader only keeps one behaviour but makes the "no RAG" figure meaningless (it would just refuse). Both skills make the full comparison possible, at the risk of knowledge leaking into grounded answers — which the citation and refusal metrics measure. | **Both skills** (user approved). |

Expected result, stated up front: with a few thousand examples, fine-tuning mainly changes
*behaviour* (format, citing, refusing) and adds little *knowledge*. The likely picture is a
large fine-tune gain with RAG, a small one without, and the biggest jump from adding RAG.
Results are reported as they come out.

## Design

### 1. Prompt parity (the core rule)

All prompts come from the app's own code, not copied text:

- Grounded: `build_system_prompt(rag_sources=...)` and `_build_grounded_query(question)`
  (moved from `routers/chat.py` into `app/prompts/medical.py`). Excerpts use the app's
  format `[Source i: <label> | relevance: <score>]`. The refusal target is exactly
  `NO_RETRIEVED_EVIDENCE_MESSAGE`.
- Closed-book: a new `build_closed_book_prompt()` in `app/prompts/medical.py`, used by the
  dataset script, the evaluation, and the app's model-only mode. Its answers end with a fixed
  `MODEL_ONLY_DISCLAIMER` constant ("answered without retrieved sources…").

The chat template applied at training time must match the Ollama Modelfile template.

### 2. Dataset builder — `backend/scripts/finetune/build_reader_dataset.py`

Runs locally (it imports app code); the JSONL files are uploaded to Colab. Input: PubMedQA
from Hugging Face (`pqa_labeled` for validation/test, `pqa_artificial` for training). Each row
gives a question, its abstract split into sections, a `long_answer`, and a `final_decision`.

Example types:

- **Grounded, verdict form**: the row's abstract sections as Sources, mixed with distractor
  sections from other abstracts at shuffled positions (≤ 3 sources, matching `n_results=3`).
  Target: `Yes.` / `No.` / `The evidence is mixed.` + the `long_answer`, with `[Source N]`
  citations pointing at the correct abstract's positions.
- **Grounded, open form**: same, with the question rephrased by a fixed template
  ("What do the sources report about: …"). Target: `long_answer` with citations, no verdict
  word — so app answers don't all start with "Yes."
- **Grounded, unanswerable**: every source from other abstracts. Target: the refusal constant.
  Half random negatives, half **hard negatives** (nearest abstracts by embedding, same pubid
  excluded).
- **Closed-book**: closed-book prompt, no sources. Target: verdict word + a short explanation
  drawn from `long_answer` + `MODEL_ONLY_DISCLAIMER`.

Default mix (builder may tune on validation): ~6,000–7,000 examples; roughly 45% grounded
answerable (split between the two forms), 30% grounded unanswerable, 25% closed-book.
Relevance scores in excerpts are computed with the project's embedding model.

Builder notes (my calls): merge adjacent abstract sections when there are more than fit in 3
sources. If `pqa_artificial` has no "maybe" labels, move a slice of labelled non-test rows
into training so the mixed verdict is learned, and record it in the manifest. Closed-book
explanations may drop study-specific phrasing ("in this study") by a simple fixed rule.

Splits and leakage: test = PubMedQA's 500 labelled test rows; validation = remaining labelled
rows; training from `pqa_artificial` (plus any slice noted above), with every validation/test
pubid removed. Output: `train.jsonl`, `val.jsonl`, `test.jsonl` (gitignored) and a tracked
`dataset-manifest.json` (seed, counts per type, dataset revision, SHA-256 per file).
Same seed → same files.

### 3. Training notebook — `notebooks/grounded_reader_qlora.ipynb`

Colab T4. Verify JSONL hashes against the manifest → load base model in 4-bit with Unsloth →
LoRA adapters → supervised fine-tuning with **loss only on assistant tokens** → validation loss
during training with early stopping → save adapter → export GGUF Q4_K_M → print a training
summary (steps, final train/val loss, runtime) for the provenance record.

Base models — **two sizes, in order** (user decision):

1. **~1.5B first**: default candidate Qwen2.5-1.5B-Instruct (Apache-2.0). Fast, so pipeline,
   data, and format bugs surface cheaply.
2. **~3B second**: same notebook, same data files, one `MODEL_NAME` change. Candidates are a
   ~3B instruct model from the same family or another family (e.g. Llama-3.2-3B-Instruct);
   the builder checks current Unsloth/GGUF support and each licence at build time. If the
   chosen 3B licence is non-commercial (e.g. Qwen2.5-3B's research licence), the README says so.

The notebook is model-agnostic: model name, chat template, and output names derive from one
config cell. Whichever fine-tune scores better becomes the app's demo model. Hyperparameters
are the builder's, recorded per run; sequence length ≥ 2048 because the system prompt plus
three excerpts is long.

### 4. Ollama packaging — `backend/finetune/Modelfile`

`FROM` the GGUF, matching chat template, `temperature 0`, template stop tokens.
`ollama create medllm-reader -f Modelfile`. The base model is evaluated at the same
quantization (Q4_K_M) for a fair comparison.

### 5. Evaluation and figures

**Eval index**: a separate Chroma collection `pubmedqa_eval` (never the app's
`medical_knowledge`), holding the 500 test abstracts plus several thousand distractor
abstracts, embedded and searched with the app's own embedding and search code.

**Script** `backend/scripts/finetune/eval_reader.py` runs any Ollama model over the 500 test
questions, temperature 0, in three conditions:

| Condition | What the model gets |
|---|---|
| No RAG | closed-book prompt, question only |
| RAG (retrieved) | top-3 excerpts from `pubmedqa_eval` via the app's search path |
| RAG (correct abstract) | the gold abstract (+ distractors), i.e. perfect retrieval — the upper bound |

Plus the unanswerable test items (random and hard negatives) for refusal metrics.

Models: base 1.5B, fine-tuned 1.5B, base 3B, fine-tuned 3B, and `mistral:latest` as a 7B
reference (may be subsampled if too slow locally; the summary must say so). The 1.5B pair is
evaluated first, before the 3B run starts, so problems found there are fixed once.

**Metrics**:
- Decision accuracy (leading verdict word vs gold yes/no/maybe) — every condition.
- Retrieval hit rate: share of questions whose gold abstract is in the top 3 (model-independent).
- In "RAG (retrieved)", split accuracy by hit vs miss, and on misses report refuse vs
  answer-anyway — shows whether a model hallucinates when the retriever fails.
- Correct refusal rate on unanswerable items (random and hard reported separately).
- False refusal rate on answerable grounded items.
- Citation validity: `[Source N]` numbers point only at the correct abstract's sources.
- Disclaimer compliance in the no-RAG condition.

**Outputs**: per-example outputs (gitignored); a tracked summary JSON in
`backend/data/eval_results/`; and `backend/scripts/finetune/make_figures.py` rendering PNG
charts into `docs/figures/` from the summary JSON only:
1. Decision accuracy: grouped bars, models × the three conditions (the headline figure).
2. Refusal behaviour: correct refusal (random / hard) and false refusal per model.
3. Citation validity per model.
4. Fine-tuning gain by size: base → fine-tuned change at 1.5B vs 3B per condition, with the
   7B reference line — answers "does fine-tuning help small models more?"

**Success** (for each fine-tune): beats its own base with RAG (retrieved and correct abstract)
on decision accuracy, correct refusal, and citation validity, without raising false refusals
by more than 5 points. The no-RAG row and the size comparison are reported honestly with no
target.

### 6. Demo-critical app fixes

- **Threshold math** (`rag_service.search`): true cosine similarity `1 - distance` instead of
  `1 - distance/2`; new threshold chosen from a small hand-written check set (in-scope and
  out-of-scope questions over the CDC cards), recorded with its results.
- **Per-user uploads**: upload chunks get `user_id` and `corpus="upload"`; search filters to
  `corpus="curated"` OR the current user's uploads. Old untagged upload chunks become invisible
  to search (acceptable; documented).
- Tests for both; `requirements-dev.txt` installed so `pytest` runs.

### 7. App integration and docs

- **Model-only comparison mode**: a third chat mode `model_only` next to normal/reasoning.
  The backend skips retrieval, uses `build_closed_book_prompt()`, returns no sources; the
  frontend labels the mode and each answer "No sources used — model knowledge only".
  Normal mode and its abstention gate are unchanged. *My proposal; the user did not object.*
- The fine-tuned model appears in the existing dropdown once created in Ollama; README shows
  `OLLAMA_MODEL=medllm-reader`.
- `model-provenance.json`: fine-tuned entry with base model, dataset manifest hash, training
  settings/summary, GGUF digest, evaluation summary path.
- README: the three figures, a results table, and exact rebuild commands.
- `docs/interview-notes.md`: fine-tuning (LoRA vs full, QLoRA/4-bit, rank/alpha, prompt
  masking, overfitting/early stopping, train/serve skew, behaviour vs knowledge) and RAG
  (chunking, embeddings, cosine distance vs similarity, thresholds, the reranker story from
  the changelog, retrieval hit rate, abstention, citations, evaluation) — each tied to the file
  where it happens.
- Manual demo smoke test: CDC question answered with citations; out-of-scope question refused;
  same question in model-only mode; PDF upload answered; voice input; model switching.

## Left to the builder

Hyperparameters, exact example counts and mix, hard-negative mining model, distractor count in
the eval index, verdict-parsing and refusal-matching rules, chart styling, test layout, and the
exact threshold value (from the check set). Each choice is recorded where it is made.

## Decided by the user

- Fine-tune approach: PubMedQA-derived "answer from sources" (2026-12-02).
- Both skills — grounded reader and closed-book (2026-12-02).
- Model sizes: train ~1.5B first, then ~3B with the same pipeline; the better one is the demo
  model (2026-12-02).
- Publishing the adapter/GGUF (e.g. Hugging Face Hub): **not now — keep local** (2026-12-02).
  The README explains how to reproduce the model; the GGUF and adapter are not committed.
