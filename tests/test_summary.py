import pytest
from pydantic import ValidationError

from app.api.schemas import ChatRequest
from app.chat import _spread, is_summary_request


@pytest.mark.parametrize("q", ["Summarise this document.", "Give me a summary", "summarize it", "What is this document about?",
                               "What are the key points?", "Brief me on this", "overview please",
                               "What does this document cover, and who is it useful for?"])
def test_summary_requests(q):
    assert is_summary_request(q)


@pytest.mark.parametrize("q", ["Who was the first Indian Commander-in-Chief of the Navy?", "What is Sagar Prahari Bal?",
                               "How long is India's coastline?"])
def test_normal_questions(q):
    assert not is_summary_request(q)


def test_spread_keeps_order_and_first_chunk():
    rows = [{"chunk_index": i} for i in range(100)]
    out = _spread(rows, 10)
    assert len(out) == 10 and out[0]["chunk_index"] == 0
    assert [r["chunk_index"] for r in out] == sorted(r["chunk_index"] for r in out)
    assert _spread(rows[:5], 10) == rows[:5]


def test_doc_ids_validated():
    assert ChatRequest(message="x", doc_ids=["india-2004"]).doc_ids == ["india-2004"]
    with pytest.raises(ValidationError):
        ChatRequest(message="x", doc_ids=['a" or 1==1'])  # no filter injection
    with pytest.raises(ValidationError):
        ChatRequest(message="x", doc_ids=[f"d{i}" for i in range(6)])
