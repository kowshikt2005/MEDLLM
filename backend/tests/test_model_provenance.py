import json
from pathlib import Path

from app.config import Settings


def test_model_provenance_matches_the_configured_mistral_baseline(monkeypatch):
    provenance = json.loads(
        (Path(__file__).resolve().parents[1] / "model-provenance.json").read_text(encoding="utf-8")
    )
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    settings = Settings(_env_file=None)

    baseline = provenance["baseline"]
    assert baseline["ollama_model"] == settings.ollama_model == "mistral:latest"
    assert baseline["ollama_list_identifier"] == settings.ollama_baseline_identifier
    assert provenance["quality_claim"] == "No medical reliability or accuracy claim is made for this model."
    assert "medllama:latest" in provenance["retired_models"]


BACKEND_DIR = Path(__file__).resolve().parents[1]


def test_fine_tuned_entries_reference_existing_files():
    prov = json.loads((BACKEND_DIR / "model-provenance.json").read_text(encoding="utf-8"))
    entries = prov["fine_tuned"]
    assert [e["ollama_model"] for e in entries] == ["medllm-reader-1.5b", "medllm-reader-3b"]
    manifest_sha = __import__("hashlib").sha256((BACKEND_DIR / "data/finetune/dataset-manifest.json").read_bytes()).hexdigest()
    for entry in entries:
        assert (BACKEND_DIR / entry["eval_summary_path"]).exists()
        assert (BACKEND_DIR / entry["train_summary_path"]).exists()
        assert entry["dataset_manifest_sha256"] == manifest_sha
        train = json.loads((BACKEND_DIR / entry["train_summary_path"]).read_text(encoding="utf-8"))
        assert train["dataset_manifest_sha256"] == manifest_sha      # trained on exactly this dataset
        assert train["base_model"] == entry["base_model"]
        assert len(entry["gguf_sha256"]) == 64 and entry["base_licence"]
    assert "medllama:latest" in prov["retired_models"]
