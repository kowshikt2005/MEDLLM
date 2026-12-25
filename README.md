# MedLLM

MedLLM is a local-first FastAPI + React app for **evidence-grounded medical question answering**. It retrieves source excerpts with a vector search (RAG), and answers with a **small LLM fine-tuned with QLoRA to read those excerpts**: give a verdict, cite `[Source N]`, or refuse when the evidence doesn't fit.

> Research and portfolio project. **Not medical advice.** No clinical reliability or accuracy claim is made.

## Headline results

Fine-tuned "reader" models vs their untuned bases, on **500 held-out PubMedQA questions** (expert yes/no/maybe labels, never seen in training):

| | Base 1.5B | Fine-tuned 1.5B | Base 3B | **Fine-tuned 3B** |
|---|---|---|---|---|
| Accuracy — no RAG (question only) | 50.2% | 50.6% | 29.6% | **54.4%** |
| Accuracy — RAG, real retrieval | 45.0% | 56.2% | 0.2% | **61.6%** |
| Accuracy — RAG, correct abstract given | 46.2% | 60.2% | 0.0% | **69.8%** |
| Balanced accuracy (correct abstract; chance 33%) | 27.0% | 48.2% | 0.0% | **51.7%** |
| "yes" / "no" recall (correct abstract) | 77% / 4% | 49% / 93% | 0% / 0% | **71% / 84%** |
| Refuses a look-alike (wrong) study | 34% | 81% | 90% | **94%** |
| Refuses although the correct abstract was given | 1% | 1% | 10% | 6% |
| Cites `[Source N]` | 9.5% | 100% | 90% | 100% |

*Answering "yes" to everything scores 58.4%. Retrieval found the correct study 98.4% of the time.*

**What changed:**
- **The untuned models did not use the evidence.** The base 1.5B scored *lower* with the correct abstract (46%) than without any (50%): it said "yes" to 114 of 168 "no" questions. The base 3B almost never gave a verdict at all — it narrated the sources.
- **Fine-tuning taught the reader behaviour.** With evidence, the fine-tuned 3B reaches 69.8% (61.6% with real retrieval — the only model above the always-"yes" baseline), refuses look-alike studies 94% of the time, and cites every answer.
- **Fine-tuning changed behaviour, not knowledge.** Without RAG, the fine-tuned 1.5B is unchanged (50.6%).
- **Size helps once the behaviour is fixed.** The fine-tuned 1.5B over-corrected toward "no" (49% / 93% recall); at 3B the bias largely disappears (71% / 84%).
- **Fine-tuned small models beat an untuned 7B.** On the first 150 questions, mistral 7B (untuned) scores 44.7% with the correct abstract vs 69.3% for the fine-tuned 3B, and answered "no" once in 150 answers.

| | |
|---|---|
| ![Decision accuracy by condition](docs/figures/decision-accuracy.png) | ![Yes / no recall](docs/figures/yes-no-recall.png) |
| ![Refusal behaviour](docs/figures/refusal-behaviour.png) | ![Fine-tuned small models vs untuned 7B](docs/figures/seven-b-reference.png) |
| ![Fine-tuning gain by size](docs/figures/finetune-gain-by-size.png) | ![Citations](docs/figures/citation-validity.png) |

**Known limitations:** "maybe" is almost never answered correctly (55 training examples); the fine-tuned 3B still refuses 6% of answerable questions; the citation-validity test is easy (correct excerpts are `[Source 1, 2]` in 495/500 items); evaluation is closed-world (the correct abstract is always in the search index) and on research abstracts, not on the app's CDC cards; the test split is a seed-42 split of PubMedQA's labelled set, not the official leaderboard split.

## How it works

```text
question ──► mode?
  normal      → embed (bge-large) → Chroma search (curated corpus + your own uploads)
                → best cosine < 0.63? → refuse without calling the model
                → grounded prompt with 3 excerpts → fine-tuned reader → answer + [Source N]
  model_only  → closed-book prompt, no retrieval → answer + "no sources used" disclaimer
  reasoning   → optional Groq planner/synthesiser over local retrieval (cloud, separate experiment)
```

- **One prompt module** (`backend/app/prompts/medical.py`) builds every prompt for the app, the training data and the evaluation — no train/serve skew.
- **Relevance threshold 0.63** (true cosine similarity), calibrated on a recorded 20-question check set (`backend/scripts/calibrate_threshold.py`).
- **Uploads are private**: chunks carry `user_id` and are only searchable by their owner.

## The fine-tuning pipeline

| Step | File | What it does |
|---|---|---|
| 1. Dataset | `backend/scripts/finetune/build_reader_dataset.py` | PubMedQA → 6,610 chat examples: grounded answers (verdict + open form), refusals with random and **hard-negative** (most similar other study) excerpts, closed-book answers. Balanced 50/50 yes/no, 1/3 shuffled excerpt order, leakage-checked, SHA-256 manifest. |
| 2. Training | `notebooks/grounded_reader_qlora.ipynb` | QLoRA on a free Colab T4 (Unsloth): 4-bit base, LoRA r=16 on all attention + MLP projections (~1% of weights), loss on the answer tokens only, validation loss + early stopping, merged and exported to GGUF Q4_K_M. |
| 3. Packaging | `backend/scripts/finetune/make_modelfile.py` | Ollama Modelfile that reuses the base model's chat template verbatim. |
| 4. Evaluation | `backend/scripts/finetune/eval_reader.py` | Five answers per question (no RAG, real retrieval, correct abstract, random negatives, hard negatives); deterministic settings; resumable; records Ollama version and model digest. |
| 5. Figures | `backend/scripts/finetune/make_figures.py` | Charts above, from saved results only. |

Training runs: 1.5B — 827 steps, 62 min, 18.5M trainable parameters; 3B — 827 steps, 111 min, 29.9M trainable parameters (both on a free Colab T4). Full record in `backend/model-provenance.json` and `backend/finetune/train-summary-*.json`.

### Reproduce

```powershell
cd backend
..\.venv\Scripts\python.exe -m scripts.finetune.build_reader_dataset      # dataset + manifest
# Colab: run notebooks/grounded_reader_qlora.ipynb with train.jsonl, val.jsonl, dataset-manifest.json
..\.venv\Scripts\python.exe -m scripts.finetune.make_modelfile --base qwen2.5:3b-instruct --gguf finetune/medllm-reader-3b-Q4_K_M.gguf --out finetune/Modelfile.3b
ollama create medllm-reader-3b -f finetune/Modelfile.3b
..\.venv\Scripts\python.exe -m scripts.finetune.eval_reader --build-index
..\.venv\Scripts\python.exe -m scripts.finetune.eval_reader --model medllm-reader-3b
..\.venv\Scripts\python.exe -m scripts.finetune.make_figures
```

The `.gguf` files, dataset `.jsonl` files and raw evaluation answers are not committed (size); everything above regenerates them. The dataset manifest's SHA-256 hashes, checked in the notebook, prove which data a model was trained on.

### Licences

- `medllm-reader-1.5b` — base `Qwen2.5-1.5B-Instruct`, **Apache-2.0**.
- `medllm-reader-3b` — base `Qwen2.5-3B-Instruct`, **Qwen Research License (non-commercial use only)**.
- Training/evaluation data: **PubMedQA** (MIT). CDC source cards: public CDC material with attribution and non-endorsement notice.

## Run locally

Requirements: Python 3.11+, Node.js 18+, Ollama, and Tesseract for image/scanned-PDF OCR. An NVIDIA GPU is optional (embeddings and Ollama use it when present).

1. Copy `backend/.env.example` to `backend/.env`, then set `OLLAMA_MODEL` to a model shown by `ollama list` (for example `medllm-reader-3b` after creating it, or `qwen2.5:3b-instruct`).
2. In `backend`, create and activate a virtual environment, install `requirements.txt`, and run `python -m uvicorn app.main:app --reload`. Check `http://localhost:8000/api/runtime`.
3. Build the curated index once: `python scripts/build_curated_index.py --replace-curated`.
4. In `frontend`, run `npm install` and `npm run dev`, then open `http://localhost:5173`.

In the chat, pick the model in the dropdown and the mode: **Normal (sources)**, **Reasoning** (needs `GROQ_API_KEY`) or **Model only (comparison)**, which answers without retrieval and labels every answer.

Run the tests with `..\.venv\Scripts\python.exe -m pytest -q` from `backend`.

## Other features

- PDF, DOCX, image-OCR and text uploads (OCR fallback for scanned PDFs), chunked into the vector store.
- Browser-recorded audio transcribed locally with OpenAI Whisper.
- Server-Sent Events streaming with cancel; source labels show retrieval relevance (not confidence).

## Curated corpus

Three SHA-256-pinned CDC source cards on diabetes and high blood pressure:

```powershell
cd backend
python scripts/build_curated_index.py --verify-only
python scripts/build_curated_index.py --replace-curated
```

The rebuild replaces only chunks marked `corpus=curated`; uploads are kept.

## Project layout

```text
frontend/                       React + Vite interface
backend/app/                    FastAPI routes, services, prompts, models
backend/scripts/finetune/       dataset builder, evaluation, Modelfile, figures
backend/finetune/               training summaries, Modelfiles (GGUF files not committed)
backend/data/eval_results/      evaluation summaries (raw answers not committed)
notebooks/                      QLoRA training notebook (Colab)
docs/figures/                   result charts
docs/learning/build-journal.md  step-by-step build journal (what, why, concepts)
docs/interview-notes.md         condensed concepts and results
```

## Local runtime troubleshooting

If Ollama reports `llama runner process has terminated` on Windows, `backend/scripts/start_ollama_stable.ps1` selects a stable GPU backend or CPU fallback. On a 6 GB GPU a 7B model does not fit fully with a 4,096-token context; Ollama splits it between GPU and CPU (slower, same answers).
