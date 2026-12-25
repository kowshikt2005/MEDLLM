# MedLLM — Interview Notes

Condensed version of `docs/learning/build-journal.md`: the concepts, the decisions, the numbers, and where each lives in the repo. Read the journal for the full reasoning.

---

## 1. The 30-second pitch

> "I built a local medical Q&A app that answers from retrieved sources. The base models didn't use the evidence — the 1.5B said 'yes' to most questions even when the paper said no, and the 3B narrated sources without answering. I fine-tuned the *reader* with QLoRA on 6.6k PubMedQA examples I built: grounded answers, citations, refusals with hard negatives, and a closed-book mode. With evidence, the fine-tuned 3B went from 0.0% to 69.8% accuracy on 500 held-out questions, refused look-alike studies 94% of the time, and beat an untuned 7B model by 25 points — on a free T4 and a 6 GB laptop GPU."

---

## 2. Architecture (where things happen)

| Piece | File | Key fact |
|---|---|---|
| Prompts (all of them) | `backend/app/prompts/medical.py` | One module for app, training data and eval → no train/serve skew |
| Retrieval | `backend/app/services/rag_service.py` | bge-large embeddings, Chroma, **true cosine = 1 − distance**, threshold 0.63, per-user `where` filter |
| Chat modes | `backend/app/routers/chat.py` | normal (retrieval gate refuses before calling the model), model_only, reasoning |
| Upload privacy | `backend/app/routers/upload.py` | `tag_upload_chunks`: `user_id` + owner-prefixed chunk IDs |
| Threshold calibration | `backend/scripts/calibrate_threshold.py` | 20 labelled questions; answerable ≥ 0.708, unanswerable ≤ 0.556 → 0.63 |
| Answer format + grader | `backend/scripts/finetune/reader_format.py` | builds training targets AND grades model answers (round-trip tested) |
| Dataset | `backend/scripts/finetune/build_reader_dataset.py` | 6,610 train / 445 val / 500 test, hashed manifest |
| Training | `notebooks/grounded_reader_qlora.ipynb` | Unsloth QLoRA on Colab T4 |
| Evaluation | `backend/scripts/finetune/eval_reader.py` | 5 answers/question, 13+ metrics, resumable |
| Figures | `backend/scripts/finetune/make_figures.py` | from saved summaries only |
| Provenance | `backend/model-provenance.json` | dataset hash ↔ training summary ↔ GGUF hash ↔ eval summary |

---

## 3. RAG concepts

- **RAG**: retrieve relevant text first, then let the LLM answer *from* it. Knowledge lives in documents (update by re-indexing), behaviour lives in the model.
- **Embeddings** (bge-large, 1024 numbers): similar meaning → similar direction. **Cosine similarity** measures the angle.
- **Bug I found:** the code used `1 − distance/2`, which is `(1 + cos)/2` — a stretched scale. Its "0.65" gate really meant cosine ≥ 0.30; a sunburn question passed the gate for a diabetes corpus. Fixed to `1 − distance`, then **re-chose the threshold from measurements** (refactor first, behaviour change separately).
- **Why the threshold must be measured:** unrelated medical text still scores ~0.5 cosine with this model.
- **Metadata filtering inside the search** (`where` clause): filtering *after* top-k could leave a user with no results.
- **Retrieval hit rate** (98.4%) measures the retriever alone; accuracy with the correct abstract given is the **upper bound** for perfect retrieval. The gap between them is what imperfect retrieval costs.
- **Embeddings as scaffolding**: during dataset building they were used to pick hard negatives and compute relevance scores, then thrown away — stored only where something is searched later.

---

## 4. Fine-tuning concepts

- **Full vs partial vs LoRA**: full = all 1.5B weights (doesn't fit a T4 with Adam: ~20+ GB); partial = freeze some layers; **LoRA** = freeze everything, train small adapter matrices in every layer.
- **LoRA maths**: `W_new = W + (alpha/r)·B·A`, `A: r×d_in`, `B: d_out×r`, B starts at zero (step 0 = base model). r = 16 on q,k,v,o,gate,up,down → **18,464,768 trainable params (1.18%)** for 1.5B — matched my hand calculation exactly.
- **QLoRA**: base stored in 4-bit NF4 (4× smaller), adapters in 16-bit.
- **Responses-only loss**: prompt tokens get label −100 (ignored). In a refusal example only 31 of 939 tokens were trained on — the answer and `<|im_end|>` (which teaches the model to stop).
- **Hyperparameters** (standard starting values, not tuned): lr 2e-4 (LoRA needs ~10× full-FT rate — small adapters start at zero), effective batch 8 via gradient accumulation (2 × 4), 1 epoch, warmup 20, linear decay, adamw_8bit, early stopping patience 3.
- **Reading the loss**: validation fell at all 8 checks (1.5B: 1.139 → 1.109; 3B: 1.093 → 1.070), no train/val gap → generalised. It plateaus ~1.1 because free-text conclusions can't be predicted word for word (irreducible). Training loss bounces with batch content (refusals ≈ 0 loss, conclusions high). Judge the model by task metrics, not loss.
- **Merge then quantise**: Unsloth merged adapters into the 16-bit base (3.09 GB download), then quantised once to Q4_K_M — merging into 4-bit weights would bake in quantisation error.
- **Behaviour vs knowledge**: no-RAG accuracy barely moved for the 1.5B (50.2 → 50.6) — fine-tuning taught *how to use evidence*, not facts.

---

## 5. Data & evaluation design (the most interview-worthy part)

- **Splits & leakage**: test = 500 expert-labelled questions; training from the auto-labelled set with all test/val study IDs removed; test distractors from a third subset. Verified 0 overlap.
- **Hard negatives**: the most similar *other* study by embedding — real retriever failures look relevant, not random.
- **Shortcut learning, found by inspecting the data:**
  - pqa_artificial is **92.8% "yes"** → balanced training to 50/50, or "always yes" would win.
  - The correct excerpts sat at `[Source 1, 2]` 88% of the time → shuffled order in 1/3 of examples.
- **Measurement bias, found by a pilot:** the base model scored 0% strict refusals but refused in its own words 38/40 times — the prompt never stated the exact sentence. Fixed the prompt (every model must be told what it's graded on) and added a loose refusal metric.
- **Format vs knowledge**: `parse_rate` and `accuracy_when_parsed` separate "didn't follow the format" from "wrong answer".
- **Per-label recall + balanced accuracy**: plain accuracy hid that the fine-tuned 1.5B swapped a yes-bias for a no-bias.
- **Majority baseline**: always "yes" = 58.4% — the base 1.5B scored *below* it.
- **Controlled comparison**: same data, test set, harness, hyperparameters and chat template; only model size changes.
- **Reproducibility**: SHA-256 manifest checked in the notebook; Ollama version + model digest in every summary; temperature 0, num_ctx 4096. Re-running answers on a newer Ollama gave **99/100 identical decisions** but only ~77% identical text — temperature 0 on a GPU isn't bit-exact (floating-point sums are order-dependent), while confident decisions are stable.
- **Fair subset comparison**: mistral 7B ran 150 questions; every other model was re-scored on the same 150 from saved answers.

---

## 6. Results to quote

| | Base 1.5B | FT 1.5B | Base 3B | **FT 3B** |
|---|---|---|---|---|
| Correct abstract | 46.2% | 60.2% | 0.0% | **69.8%** |
| Real retrieval | 45.0% | 56.2% | 0.2% | **61.6%** |
| No RAG | 50.2% | 50.6% | 29.6% | **54.4%** |
| yes / no recall | 77 / 4% | 49 / 93% | 0 / 0% | **71 / 84%** |
| Look-alike refusal | 34% | 81% | 90% | **94%** |
| False refusal | 1% | 1% | 10% | 6% |

7B reference (first 150): mistral 44.7% vs fine-tuned 3B 69.3% with the correct abstract; mistral answered "no" once in 150.

---

## 7. Likely questions — short answers

- **"How do you know fine-tuning helped?"** Same 500 held-out questions, before/after, with a majority baseline and per-label recall; +14 (1.5B) and +70 (3B) points with the correct abstract.
- **"Why did the base model score below a constant baseline?"** Yes-bias: it said "yes" to 68% of "no" questions even with the contradicting paper in the prompt.
- **"Couldn't you just prompt better?"** The base models got the same explicit instructions and still failed; a few-shot prompt baseline is listed as future work.
- **"Why not fine-tune for knowledge?"** Small models can't memorise medicine; RAG supplies knowledge, fine-tuning supplies grounded behaviour; knowledge updates by re-indexing.
- **"Does a bigger model help?"** Untuned, the 3B was useless (0.0% with the correct abstract) and the 7B a yes machine; after fine-tuning the 3B beat the 1.5B by ~10 points and had much less bias.
- **"What would you do next?"** "Maybe" examples, lower false refusals, prompt baseline, evaluate on CDC-style questions, model card.
- **"What went wrong along the way?"** Cosine bug, unscoped uploads, shortcut-prone data, prompt measurement bias, Colab upload renaming, GGUF output path, Ollama `:latest` name matching, a GPU out-of-memory crash (resumed from saved answers) — each found by checking, fixed with a test.
- **"Did you use AI tools?"** Yes, as a pair programmer; I chose the approach, ran training and evaluation, inspected the data and results, and can explain every decision.
