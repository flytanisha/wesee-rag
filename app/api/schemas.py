"""Request / response models for the API."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000, examples=["Which submarine sank INS Khukri?"])
    session_id: str | None = Field(None, max_length=64, description="Omit to start a new conversation")
    mode: Literal["dense", "sparse", "hybrid"] | None = Field(None, description="Default: hybrid")
    top_k: int | None = Field(None, ge=1, le=20)
    rerank: bool | None = Field(None, description="Rerank with the watsonx.ai rerank model")
    doc_ids: list[Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9-]{0,127}$")]] | None = Field(
        None, max_length=5, description="Answer only from these documents (@ mentions). "
                                        "With a summary request, summarises them.")


class Citation(BaseModel):
    n: int
    chunk_id: str
    doc_id: str
    title: str
    source_path: str
    section: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    char_start: int | None = None
    char_end: int | None = None
    text: str
    retrieval_rank: int | None = None
    retrieval_score: float | None = None


class RetrievedChunk(BaseModel):
    rank: int
    chunk_id: str
    doc_id: str
    title: str
    page_start: int | None = None
    page_end: int | None = None
    section: str | None = None
    score: float | None = None  # None for summary passages (picked by position, not similarity)
    dense_rank: int | None = None
    dense_score: float | None = None
    sparse_rank: int | None = None
    sparse_score: float | None = None
    fused_rank: int | None = None
    fused_score: float | None = None


class RetrievalTrace(BaseModel):
    mode: str
    rerank: bool
    top_k: int | None
    filter: str | None
    embedding_model: str
    llm: str
    chunks: list[RetrievedChunk]


class Validation(BaseModel):
    invalid_citations: list[str]
    uncited_sentences: int


class ChatResponse(BaseModel):
    request_id: str
    session_id: str
    timestamp: str
    question: str
    standalone_question: str
    answer: str
    answered: bool
    citations: list[Citation]
    validation: Validation
    retrieval: RetrievalTrace
    timings: dict[str, int]


class ChunkResponse(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    source_path: str
    doc_type: str
    section: str | None
    page_start: int
    page_end: int
    char_start: int
    char_end: int
    text: str


class DocumentInfo(BaseModel):
    doc_id: str
    title: str
    source_path: str
    doc_type: str


class IngestRequest(BaseModel):
    force: bool = False
    doc_ids: list[str] | None = None


class IngestStatus(BaseModel):
    running: bool
    last_report: dict | None = None
    error: str | None = None
