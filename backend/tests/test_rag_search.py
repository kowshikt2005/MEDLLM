"""Retrieval scoring and scoping.

Chroma with hnsw:space=cosine returns distance = 1 - cosine_similarity,
so the relevance score must be 1 - distance (not 1 - distance / 2).
"""

import pytest

from app.services import rag_service


class FakeCollection:
    def __init__(self, distances):
        self.distances = distances
        self.last_query = None

    def count(self):
        return len(self.distances)

    def query(self, **kwargs):
        self.last_query = kwargs
        n = len(self.distances)
        return {
            "documents": [[f"doc{i}" for i in range(n)]],
            "metadatas": [[{"source": f"s{i}"} for i in range(n)]],
            "distances": [self.distances],
        }


@pytest.fixture
def fake_collection(request, monkeypatch):
    distances = getattr(request, "param", [0.5])
    collection = FakeCollection(distances)
    monkeypatch.setattr(rag_service, "_get_collection", lambda name=rag_service.COLLECTION_NAME: collection)
    monkeypatch.setattr(rag_service, "embed_query", lambda q: [0.0])
    return collection


@pytest.mark.parametrize("fake_collection", [[0.5]], indirect=True)
def test_score_is_true_cosine_similarity(fake_collection):
    hits = rag_service.search("q", min_score=0.0)
    assert hits[0]["score"] == 0.5


_T = rag_service.RELEVANCE_THRESHOLD


@pytest.mark.parametrize("fake_collection", [[1 - (_T + 0.01), 1 - (_T - 0.01)]], indirect=True)
def test_threshold_filters_on_true_cosine(fake_collection):
    # One chunk just above the default threshold, one just below.
    hits = rag_service.search("q")
    assert [h["score"] for h in hits] == [round(_T + 0.01, 3)]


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


@pytest.mark.parametrize("fake_collection", [[0.1, 0.2, 0.3]], indirect=True)
def test_collection_size_of_reports_named_collection_count(fake_collection):
    assert rag_service.collection_size_of("pubmedqa_eval") == 3


def test_search_on_eval_collection_has_no_scope_filter(fake_collection):
    rag_service.search("q", collection_name="pubmedqa_eval")
    assert "where" not in fake_collection.last_query
