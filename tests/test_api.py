"""API and core logic tests. External services (Milvus, watsonx.ai, embeddings) are replaced with fakes."""

from fastapi.testclient import TestClient

from app.api import main
from app.generate.answer import _process_citations
from app.ingest.chunk import chunk_document
from app.ingest.parse import Block

client = TestClient(main.app)  # not used as a context manager -> embedding model is not loaded

CHUNKS = [
    {"chunk_id": f"doc-a#000{i}", "doc_id": "doc-a", "title": "Doc A", "source_path": "s3://b/a.pdf",
     "section": "S", "page_start": i + 1, "page_end": i + 1, "char_start": 0, "char_end": 10,
     "text": f"passage {i}", "rank": i + 1, "score": 0.5}
    for i in range(3)
]


def fake_ask(message, session_id=None, mode=None, top_k=None, rerank=None, doc_ids=None):
    return {
        "request_id": "r1", "session_id": session_id or "s1", "timestamp": "2026-12-01T00:00:00Z",
        "question": message, "standalone_question": message, "answer": "Answer [1].", "answered": True,
        "citations": [{**CHUNKS[0], "n": 1, "retrieval_rank": 1, "retrieval_score": 0.5}],
        "validation": {"invalid_citations": [], "uncited_sentences": 0},
        "retrieval": {"mode": mode or "hybrid", "rerank": False, "top_k": 6, "filter": None,
                      "embedding_model": "m", "llm": "l",
                      "chunks": [{k: CHUNKS[0][k] for k in ("rank", "chunk_id", "doc_id", "title", "score")}]},
        "timings": {"total_ms": 1},
    }


def test_chat_ok(monkeypatch):
    monkeypatch.setattr(main.chat, "ask", fake_ask)
    r = client.post("/chat", json={"message": "hello", "mode": "sparse"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "Answer [1]." and body["retrieval"]["mode"] == "sparse"
    assert body["citations"][0]["chunk_id"] == "doc-a#0000"


def test_chat_validation():
    assert client.post("/chat", json={"message": ""}).status_code == 422
    assert client.post("/chat", json={"message": "x", "mode": "magic"}).status_code == 422
    assert client.post("/chat", json={"message": "x", "top_k": 0}).status_code == 422


def test_chat_upstream_error(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("watsonx down")
    monkeypatch.setattr(main.chat, "ask", boom)
    r = client.post("/chat", json={"message": "hello"})
    assert r.status_code == 502 and "watsonx down" in r.json()["detail"]


def test_chunk_not_found(monkeypatch):
    monkeypatch.setattr(main.milvus, "get_chunks", lambda ids: [])
    assert client.get("/chunks", params={"chunk_id": "nope#0001"}).status_code == 404


def test_citations_validated_and_renumbered():
    raw = "Fact one [S2]. Fact two [S1, S3]. Made up [S9]."
    text, cites, invalid = _process_citations(raw, CHUNKS)
    assert text == "Fact one [1]. Fact two [2][3]. Made up."
    assert [c["chunk_id"] for c in cites] == ["doc-a#0001", "doc-a#0000", "doc-a#0002"]
    assert invalid == ["S9"]


def test_bare_source_labels_become_citations():
    text, cites, invalid = _process_citations("According to S2, it was 1948, while S1 says 1949 [S1].", CHUNKS)
    assert text == "According to [1], it was 1948, while [2] says 1949 [2]."
    assert [c["chunk_id"] for c in cites] == ["doc-a#0001", "doc-a#0000"] and invalid == []


def test_chunks_are_exact_source_slices():
    blocks = [Block("1. INTRO", 0, "1. INTRO", "heading")] + [
        Block(f"Sentence number {i} about the navy and its ships.", 1 + i // 5, "1. INTRO", "text") for i in range(40)]
    full, chunks = chunk_document("d", blocks, lambda t: len(t.split()), max_tokens=60, overlap_tokens=10)
    assert len(chunks) > 1
    for c in chunks:
        assert full[c.char_start:c.char_end] == c.text
        assert c.tokens <= 60
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_cors_allows_widget_origin():
    r = client.options("/chat", headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST",
                                        "Access-Control-Request-Headers": "content-type"})
    assert r.status_code == 200 and r.headers["access-control-allow-origin"] == "http://localhost:5173"
    r = client.options("/chat", headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in r.headers


def _fake_bucket(monkeypatch, files: dict[str, bytes]):
    import io
    from app.storage import s3
    docs = [s3.StoredDoc(key=k, doc_id=s3.doc_id_from_key(k), filename=k, ext="." + k.rsplit(".", 1)[1],
                         etag="e", size=len(v)) for k, v in files.items()]

    class FakeClient:
        def get_object(self, Bucket, Key):
            data = files[Key]
            body = io.BytesIO(data)
            body.iter_chunks = lambda n: iter([data])
            return {"Body": body, "ContentLength": len(data)}

    monkeypatch.setattr(main.s3, "list_documents", lambda: docs)
    monkeypatch.setattr(main.s3, "client", lambda: FakeClient())


def test_document_file_and_preview(monkeypatch):
    import io
    from docx import Document
    d = Document()
    d.add_heading("Title", 1)
    d.add_paragraph("Body text")
    t = d.add_table(rows=2, cols=2)
    t.cell(0, 0).text, t.cell(1, 1).text = "h", "v"
    buf = io.BytesIO()
    d.save(buf)
    _fake_bucket(monkeypatch, {"notes.txt": b"hello <b>world</b>", "brief.docx": buf.getvalue(), "a.pdf": b"%PDF-1.4"})

    r = client.get("/documents/a/file")
    assert r.status_code == 200 and r.headers["content-type"] == "application/pdf"
    assert r.headers["content-disposition"].startswith("inline")
    assert client.get("/documents/a/file", params={"download": True}).headers["content-disposition"].startswith("attachment")
    assert client.get("/documents/missing/file").status_code == 404

    assert client.get("/documents/notes/preview").json() == {"doc_id": "notes", "kind": "text", "text": "hello <b>world</b>"}
    blocks = client.get("/documents/brief/preview").json()["blocks"]
    assert blocks[0] == {"type": "heading", "level": 1, "text": "Title"}
    assert {"type": "paragraph", "text": "Body text"} in blocks
    assert blocks[-1] == {"type": "table", "rows": [["h", ""], ["", "v"]]}


# ------------------------------------------------------------------ uploads / deletes
class FakeBucket:
    def __init__(self, files=None):
        self.files = dict(files or {})
        self.meta = {}

    def docs(self):
        from app.storage import s3
        return sorted((s3.StoredDoc(key=k, doc_id=s3.doc_id_from_key(k), filename=k, ext="." + k.rsplit(".", 1)[1],
                                    etag="e", size=len(v)) for k, v in self.files.items()), key=lambda d: d.doc_id)


def _uploads(monkeypatch, files=None, token=""):
    from pydantic import SecretStr
    bucket = FakeBucket(files)
    queued, deleted_index = [], []
    monkeypatch.setattr(main.s3, "list_documents", bucket.docs)
    monkeypatch.setattr(main.s3, "key_for", lambda name: name)
    monkeypatch.setattr(main.s3, "upload", lambda key, data, ctype, title=None: (bucket.files.__setitem__(key, data),
                                                                                bucket.meta.__setitem__(key, title)))
    monkeypatch.setattr(main.s3, "delete", lambda key: bucket.files.pop(key))
    monkeypatch.setattr(main.milvus, "doc_etags", lambda: {d.doc_id: "e" for d in bucket.docs()})
    monkeypatch.setattr(main.milvus, "delete_doc", deleted_index.append)
    monkeypatch.setattr(main.jobs, "enqueue", lambda doc_id, filename, title, replaced, **kw: queued.append(
        (doc_id, title, replaced)) or {"doc_id": doc_id, "filename": filename, "status": "queued", "replaced": replaced})
    monkeypatch.setattr(main.jobs, "is_busy", lambda doc_id: False)
    monkeypatch.setattr(main.get_settings(), "admin_token", SecretStr(token))
    return bucket, queued, deleted_index


def test_upload_new_document(monkeypatch):
    bucket, queued, _ = _uploads(monkeypatch)
    r = client.post("/documents", files={"file": ("Field Notes.txt", b"Some text", "text/plain")}, data={"title": "Notes"})
    assert r.status_code == 202 and r.json()["status"] == "queued"
    assert bucket.files == {"Field Notes.txt": b"Some text"} and bucket.meta["Field Notes.txt"] == "Notes"
    assert queued == [("field-notes", "Notes", False)]


def test_upload_rejects_bad_files(monkeypatch):
    bucket, queued, _ = _uploads(monkeypatch)
    cases = [("a.exe", b"MZ", 400), ("a.pdf", b"not a pdf", 400), ("a.docx", b"PK not a zip", 400),
             ("a.txt", b"", 400), ("a.txt", b"\xff\xfe\x00bin", 400), ("---.txt", b"x", 400)]
    for name, data, code in cases:
        assert client.post("/documents", files={"file": (name, data)}).status_code == code, name
    monkeypatch.setattr(main.get_settings(), "upload_max_mb", 0)
    assert client.post("/documents", files={"file": ("big.txt", b"x")}).status_code == 413
    assert bucket.files == {} and queued == []


def test_upload_existing_needs_replace(monkeypatch):
    bucket, queued, _ = _uploads(monkeypatch, {"report.pdf": b"%PDF-old"})
    r = client.post("/documents", files={"file": ("Report.txt", b"new text")})
    assert r.status_code == 409 and r.json()["detail"]["code"] == "exists"
    assert r.json()["detail"]["existing_file"] == "report.pdf" and queued == []
    r = client.post("/documents", files={"file": ("Report.txt", b"new text")}, data={"replace": "true"})
    assert r.status_code == 202
    assert bucket.files == {"Report.txt": b"new text"}  # old report.pdf removed: one file per document id
    assert queued == [("report", None, True)]


def test_delete_document(monkeypatch):
    bucket, _, deleted_index = _uploads(monkeypatch, {"a.txt": b"x", "b.txt": b"y"})
    assert client.delete("/documents/a").json() == {"doc_id": "a", "deleted": True}
    assert bucket.files == {"b.txt": b"y"} and deleted_index == ["a"]
    assert client.delete("/documents/a").status_code == 404


def test_admin_token_required_when_set(monkeypatch):
    bucket, _, _ = _uploads(monkeypatch, {"a.txt": b"x"}, token="s3cret")
    assert client.get("/uploads").json()["requires_token"] is True
    assert client.post("/documents", files={"file": ("n.txt", b"x")}).status_code == 401
    assert client.delete("/documents/a", headers={"X-Admin-Token": "wrong"}).status_code == 401
    assert client.post("/ingest", json={}).status_code == 401
    assert client.delete("/documents/a", headers={"X-Admin-Token": "s3cret"}).status_code == 200


def test_sync_picks_up_bucket_changes(monkeypatch):
    from app.storage import s3
    bucket, queued, deleted_index = _uploads(monkeypatch, {"kept.txt": b"a", "edited.txt": b"b", "added.pdf": b"%PDF"})
    # index: kept is current, edited has an old etag, gone.txt was removed from the bucket, added.pdf is new
    monkeypatch.setattr(main.milvus, "doc_etags", lambda: {"kept": "e", "edited": "old", "gone": "e"})
    failed = {"doc_id": "broken", "status": "failed", "etag": "e"}
    monkeypatch.setattr(main.jobs, "get", lambda doc_id: failed if doc_id == "broken" else None)
    monkeypatch.setattr(main.jobs, "forget", lambda doc_id: None)
    bucket.files["broken.pdf"] = b"%PDF"  # failed before and unchanged: not retried
    r = client.post("/documents/sync")
    assert r.status_code == 200
    assert r.json() == {"added": ["added"], "updated": ["edited"], "removed": ["gone"], "skipped_failed": ["broken"]}
    assert [q[0] for q in queued] == ["added", "edited"] and deleted_index == ["gone"]
