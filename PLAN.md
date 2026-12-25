# MedLLM roadmap

`README.md` is the current project overview; `CHANGELOG.md` is historical context only; `docs/learning/build-journal.md` records every step of the fine-tuning work.

## Current state (2026-12-24)

- Fine-tune + RAG evidence plan (`docs/superpowers/plans/2026-12-02-medical-finetune-rag-evidence.md`) complete through evaluation, figures and documentation.
- Two fine-tuned grounded readers in Ollama: `medllm-reader-1.5b` (Apache-2.0 base) and `medllm-reader-3b` (Qwen Research base, non-commercial). Provenance in `backend/model-provenance.json`.
- Evaluation: 500 held-out PubMedQA questions, three conditions (no RAG / real retrieval / correct abstract) plus refusal tests; mistral 7B reference on the first 150. Results and figures in the README.
- App: normal (retrieval-gated), model-only comparison, and optional Groq reasoning modes; relevance threshold 0.63 calibrated; uploads scoped per user.

## Next (optional)

1. Teach "The evidence is mixed": more "maybe" training examples (currently 55), retrain the 3B.
2. Reduce the 3B's 6% false refusals while keeping hard-negative refusal high.
3. Prompt-engineering baseline: few-shot prompts for the base models vs fine-tuning.
4. Evaluate on CDC-style questions (the app's own corpus), not only PubMedQA abstracts.
5. Publish the adapters/GGUF with a model card (results, licences, limitations) if desired.

## Not in scope

- Restoring or recommending `medllama:latest`.
- Any clinical accuracy or currentness claim.
