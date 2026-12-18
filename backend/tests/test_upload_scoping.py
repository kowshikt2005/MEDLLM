from app.routers.upload import tag_upload_chunks


def test_tag_upload_chunks_sets_owner_and_corpus():
    metas, ids = tag_upload_chunks([{"source": "a.pdf"}], ["a.pdf_chunk_0_abc"], "u1")
    assert metas[0]["user_id"] == "u1" and metas[0]["corpus"] == "upload"


def test_same_file_from_two_users_gets_distinct_ids():
    # Same filename + same content would otherwise produce the same chunk ID,
    # and Chroma's upsert would silently hand user 1's chunk to user 2.
    _, ids1 = tag_upload_chunks([{}], ["a.pdf_chunk_0_abc"], "u1")
    _, ids2 = tag_upload_chunks([{}], ["a.pdf_chunk_0_abc"], "u2")
    assert ids1 != ids2
