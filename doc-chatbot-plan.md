# Document Chatbot (RAG) - Plan and Architecture

## 1. Goal

A chatbot that answers questions about a set of unstructured documents and shows where each answer came from.

It must demonstrate:
- document ingestion, chunking, embedding generation and vector indexing
- semantic (dense) and hybrid (dense + keyword) retrieval
- LLM answers with source citations and an evidence trail back to the passage

It must be measured on:
- answer correctness
- relevance of the retrieved context
- citation accuracy and traceability to source passages
- retrieval quality

## 2. Decisions

| Component | Choice | Origin / licence |
|---|---|---|
| Documents | 12 documents (10 PDF, 1 DOCX, 1 TXT; Indian armed forces and military history) in the watsonx.data MinIO bucket `rag-docs` | - |
| Parser | Docling | IBM, MIT |
| Embeddings | `google/embeddinggemma-2`, 768-dim, run locally with sentence-transformers | Google, Apache 2.0 |
| Vector store | Milvus in IBM watsonx.data, dense + BM25 sparse | IBM-hosted Milvus |
| LLM | `meta-llama/llama-4-maverick-17b-128e-instruct-fp8` on IBM watsonx.ai | Meta, Llama 4 Community Licence |
| API | FastAPI | - |
| UI | Streamlit, plus an embeddable React chat widget and demo page (`web/`), both calling the FastAPI service | - |
| Evaluation | Custom evaluation harness (no AutoAI RAG, no watsonx.governance). Judge: Llama 3.3 70B on watsonx.ai | - |

**Rules**
- **No Chinese-origin models anywhere.** This covers embeddings, reranker, OCR and LLM. It excludes BGE / bge-reranker (BAAI), Qwen and GTE (Alibaba), DeepSeek, GLM (Zhipu), Kimi (Moonshot), PaddleOCR and RapidOCR (Baidu PaddleOCR models). Check the origin of every model before adding it, including models a library downloads by default.
- **No access control.** This is a normal chatbot: every user can query every document.

## 3. Architecture

```mermaid
flowchart LR
    subgraph Storage["watsonx.data"]
        B[(Object storage bucket<br/>PDF, DOCX, TXT)]
        M[(Milvus<br/>collection doc_chunks<br/>dense 768 + BM25 sparse)]
    end

    subgraph Ingestion["Ingestion (offline, repeatable)"]
        P[Docling parser<br/>text, page, headings<br/>OCR off] --> C[Chunker<br/>heading-aware,<br/>stable chunk ids]
        C --> E1[EmbeddingGemma 2<br/>encode_document]
    end

    subgraph Service["FastAPI service"]
        API[/chat, /chunks, /documents, /ingest, /health/]
        RW[Rewrite follow-up<br/>into standalone question]
        E2[EmbeddingGemma 2<br/>encode_query]
        R[Retriever<br/>dense / sparse / hybrid RRF<br/>optional rerank]
        G[Answer generator<br/>answer only from chunks,<br/>cite passages as S1, S2, ...]
        V[Citation validator]
        API --> RW --> E2 --> R --> G --> V --> API
    end

    WX[watsonx.ai<br/>Llama 4 Maverick]

    B --> P
    E1 --> M
    R <--> M
    RW <--> WX
    G <--> WX
    UI[Streamlit chat UI /<br/>React chat widget] <--> API
    API --> LOG[(Evidence log)]
    LOG --> EV[Evaluation harness]
```

### Request flow
1. The user sends a message in Streamlit or the React widget, which calls `POST /chat` on FastAPI. FastAPI keeps the conversation history per session (in memory).
2. If the message is a follow-up, Llama 4 Maverick (watsonx.ai) rewrites it into a standalone question.
3. The question is embedded with EmbeddingGemma 2 (`encode_query`).
4. Milvus runs the selected mode: dense only, BM25 only, or hybrid (both, fused with Reciprocal Rank Fusion). The default is hybrid with top_k = 8. Reranking is optional and off by default.
5. The top chunks go to Llama 4 Maverick with an instruction to answer only from them and cite passages as `[S1]`, `[S2]`, ... (position in the passage list).
6. Cited ids are checked against the retrieved set. Unknown ids are removed and flagged; the rest are renumbered `[1]`, `[2]`, ...
7. The response returns the answer, citations (document, page, section, passage text) and the retrieval trace (mode, scores, ranks).
8. Everything is logged as evidence and can be replayed by the evaluation harness.

## 4. Component design

### 4.1 watsonx.data bucket setup
1. In the watsonx.data console, open Infrastructure manager and add or choose a storage bucket (IBM Cloud Object Storage, MinIO or S3-compatible, depending on what the instance offers).
2. Record the endpoint, bucket name, prefix, access key and secret key in `.env` (`S3_*`; never in code).
3. Path convention: files sit directly under the prefix (`S3_PREFIX`, default `rag-docs/`) in the bucket. There is no manifest file.
4. Documents are added by uploading in the web page's Library tab (`POST /documents`, up to `UPLOAD_MAX_MB`, optional `ADMIN_TOKEN`) or by hand in the MinIO console. Deleting is done from the Library tab (`DELETE /documents/{doc_id}`), which removes the file and its chunks.
5. Ingestion lists the bucket: `doc_id` comes from the file name (lower-case, non-alphanumerics to `-`), the title from `titles.yaml`, upload metadata or the file name, the type from the extension, and the object ETag is the change checksum. New or changed files are re-ingested; deleted files are removed from Milvus. `make ingest`, `POST /ingest` and the Library's Refresh (`POST /documents/sync`) all do this.
6. Ingestion reads only from the bucket, never from a local folder, so the demo shows the data coming from the lakehouse.
7. Keep file names stable: renaming a file gives it a new `doc_id`, which changes citations and the question set's ground truth. Two file names that map to the same `doc_id` are rejected.

### 4.2 Parsing
- Docling for PDF and DOCX. It keeps page numbers and headings. TXT is read directly (no pages, so the line range is used instead).
- OCR is **off** (`do_ocr=False`, table structure on). If OCR is ever needed, set the engine explicitly to **Tesseract** (or EasyOCR); RapidOCR uses Baidu PaddleOCR models and is blocked in `pyproject.toml`. Scanned PDFs with no text layer fail with "No readable text found".
- Decision (2026-12-01): the corpus has no scanned pages, so OCR is turned off. Tesseract was tested on the only scanned pages (RTI handbook pp. 22-24, VII CPC pay-matrix tables): numbers were misread and table structure was lost. Those pages were removed from the bucket copy; the original is kept in `data/original/`. Page numbers in `RTI_HANDBOOK.pdf` after page 21 are therefore 3 lower than in the original.
- Repeated page headers and footers are dropped.
- Docling's layout models are IBM's own (from the DocLayNet dataset). Confirm this during setup.

### 4.3 Chunking
- Heading-aware: a chunk does not cross a section boundary.
- 400 tokens with 60 tokens of overlap (`CHUNK_TOKENS`, `CHUNK_OVERLAP_TOKENS`).
- EmbeddingGemma 2 accepts up to 8,192 tokens, so chunk size is chosen for retrieval quality, not the model limit.
- Chunk id = `doc_id#NNNN` (zero-padded index), so re-ingesting gives the same ids (no duplicates).

### 4.4 Embeddings: EmbeddingGemma 2
- Load text-only: `SentenceTransformer("google/embeddinggemma-2", config_kwargs={"vision_config": None, "audio_config": None})`. This skips the image and audio encoders (740M -> 270M parameters). Needs `sentence-transformers[image]` 6.1 or later (torchvision is required even for text).
- Set `max_seq_length = 8192` (the model card's context window); the tokenizer reports no limit.
- Prompts (from the model card):
  - questions: `prompt_name="QuestionAnswering"` -> `task: question answering | query: {question}` (compare with `SearchQuery` in evaluation)
  - chunks: `title: {document title} | text: {chunk}`, built manually so the real title is used
- 768 dimensions by default. It can be truncated to 512/256/128; vectors must be re-normalised after truncation, and queries and chunks must use the same size. Try 768 first, then 256 as a comparison.
- Multimodal (text, image, audio, video). This plan uses text only, but images could be added later without changing the model.
- It runs locally inside the FastAPI process (CPU or Apple `mps`). Verified in step 1 on `mps`: loads in about 3.5s, 768-dim output.
- Wrapped behind one `Embedder` interface so the model can be swapped.

### 4.5 Milvus collection `doc_chunks`

| Field | Type | Notes |
|---|---|---|
| `chunk_id` | VARCHAR (primary key) | `doc_id#index` |
| `doc_id` | VARCHAR | scalar index |
| `title` | VARCHAR | document title |
| `source_path` | VARCHAR | object storage key |
| `doc_type` | VARCHAR | pdf / docx / txt |
| `page` | INT64 | first page of the chunk (0 for TXT) |
| `section` | VARCHAR | heading path |
| `char_start`, `char_end` | INT64 | offsets in the parsed document |
| `text` | VARCHAR (analyzer enabled) | chunk text, input to BM25 |
| `dense` | FLOAT_VECTOR(768) | EmbeddingGemma 2, COSINE, HNSW |
| `sparse` | SPARSE_FLOAT_VECTOR | Milvus BM25 function on `text` |

- The Milvus BM25 function needs Milvus 2.5 or later. Check the watsonx.data Milvus version. If it is not supported, compute BM25 vectors in Python and insert them.
- Hybrid search: two `AnnSearchRequest`s (dense, sparse) fused with `RRFRanker` (k = 60); `WeightedRanker` is available. `CANDIDATES` (default 30) hits per retriever go into the fusion.
- Insert in batches and flush after ingestion.

### 4.6 Reranking (optional, off by default)
- Implemented in `app/retrieve/retriever.py` with the watsonx.ai rerank model `ibm/slate-125m-english-rtrvr-v2` (`WATSONX_RERANK_MODEL_ID`). It is switched on per request (`rerank: true`) or with the `RERANK` setting. When on, a wider pool is fetched and the reranker picks the top_k.
- Decision: the rerank models watsonx.ai serves are bi-encoders, not cross-encoders. Slate lowered MRR (0.89 to 0.73), so it stays off.
- Any other candidate must pass the no-Chinese-model check.

### 4.7 LLM: Llama 4 Maverick on watsonx.ai
- Model id `meta-llama/llama-4-maverick-17b-128e-instruct-fp8`, called through the `ibm-watsonx-ai` Python SDK (`ModelInference.chat`).
- Config from environment: `WATSONX_URL`, `WATSONX_APIKEY` (or a token for on-prem), `WATSONX_PROJECT_ID` or `WATSONX_SPACE_ID`, `WATSONX_MODEL_ID`.
- Setup check: confirm the model is available on your watsonx.ai instance (on-prem software may need it deployed on demand).
- Prompt rules: answer only from the supplied passages, cite every claim with `[S#]` (the passage's position in the list; validated and renumbered afterwards), reply "I could not find this in the documents" when the context is not enough, and report disagreements between sources rather than resolve them. Temperature 0 for evaluation runs.
- Behind one `LLMClient` interface.

### 4.8 FastAPI service
- `POST /chat` - message, session id, mode (`dense` | `sparse` | `hybrid`), top_k, rerank. Returns answer, citations, trace, timings. Also `DELETE /chat/{session_id}` and `GET /chat/{session_id}/history`.
- `GET /chunks?chunk_id=...` - full source passage for a citation.
- `GET /documents` - list of ingested documents. `GET /documents/{doc_id}/link | file | preview` open the original file or a readable preview.
- `POST /documents` (upload), `DELETE /documents/{doc_id}`, `POST /documents/sync`, `GET /uploads` - managing documents from the web page.
- `POST /ingest`, `GET /ingest` - (re)ingest the bucket or one document in the background, and its status.
- `GET /health` - Milvus, bucket, embedding model and LLM settings.
- Upload, delete and `POST /ingest` require `ADMIN_TOKEN` when it is set. There is no other access control.
- Pydantic request/response models; OpenAPI docs at `/docs`.

### 4.9 Streamlit UI
- Chat with history (`st.chat_message`), sidebar for retrieval mode and top-k, and a document list.
- Each answer shows numbered citations; expanding one shows the passage, document, page and section.
- A "Retrieval trace" expander shows the retrieved chunks with dense, sparse and fused scores.
- Talks only to FastAPI, never to Milvus or watsonx.ai directly.

### 4.9a React chat widget and demo page (`web/`)
- `web/src/widget/` is an embeddable chat widget (floating button or inline panel) with citation chips that open the source passage and the original file at the cited page.
- `make web` runs the demo page (intro, chat, Library tab with upload / delete / refresh) on :5173. `make web-build` also builds a one-file script (`web/dist-widget/doc-chat.js`) for any other site. The page's origin must be in `CORS_ORIGINS`.

### 4.10 Evaluation harness
- Question set `eval/questions.yaml`: 53 questions with ground-truth answer and expected source quote. Types: factual, keyword, table, multi-passage, multi-document, conflicting-source, follow-up (chat), unanswerable. `eval/check_questions.py` verifies every quote appears on the stated page.
- Retrieval quality: recall@k, precision@k, MRR per mode (dense, sparse, hybrid, hybrid + rerank if used).
- Context relevance: share of retrieved chunks that are relevant.
- Citation accuracy: the cited chunk exists in the retrieved set and supports the claim.
- Answer correctness: compared with ground truth. LLM-as-judge using Llama 3.3 70B (a different model from the answering LLM), plus a manual review CSV sample. The judge can still be wrong.
- Run with `make eval-retrieval` and `make eval-answers`; reports go to `reports/`.

## 5. Project layout

```
WESEE-RAG/
  app/
    config.py          # settings from environment variables (pydantic-settings)
    storage/           # object storage client (boto3), upload preview
    ingest/            # Docling parser, chunker, ingest pipeline, background jobs, titles.yaml
    embed/             # Embedder interface + EmbeddingGemma 2
    store/             # Milvus schema, insert, search
    retrieve/          # dense / sparse / hybrid / rerank
    generate/          # LLM client (watsonx.ai), prompts, citation validator
    chat.py            # memory, rewrite, retrieve, answer, evidence log
    api/               # FastAPI app and schemas
  ui/streamlit_app.py
  web/                 # React demo page + embeddable chat widget
  scripts/             # check_connections.py, ingest.py, preview_chunks.py
  eval/                # question set, metrics, reports
  tests/
  Makefile
  .env.example
  pyproject.toml
```

## 6. Build steps

Status (2026-12-01): steps 1-10 built, plus the React widget and document upload / delete from the web page (not in the original plan). README.md is the up-to-date reference for how to run and what is built; this file records the plan and decisions.
- Question set: `eval/questions.yaml` (53 questions, all source quotes verified by `eval/check_questions.py`).
- Parsing/chunking: Docling (OCR off, RapidOCR blocked as a dependency, OpenCV added for TableFormer). Repeated page headers/footers are dropped. 414 chunks; every ground-truth quote falls inside a chunk on the right page.
- Ingestion: 12 documents in about 4 minutes; re-runs skip unchanged files (ETag).
- Retrieval decisions (49 answerable questions): hybrid is the default (hit@6 0.980, MRR 0.888, keyword recall 1.0 vs dense 0.923). IBM Slate rerank lowered MRR to 0.732, so it is off by default. top_k = 8 (hit@8 = 1.0).
- Generation: Llama 4 Maverick with `[S#]` citations, validated and renumbered; follow-ups rewritten into standalone questions; evidence log in `logs/evidence.jsonl`.
- Evaluation judge: Llama 3.3 70B (a different model from the answering LLM).
- Final evaluation (report `reports/answer-eval-20261201-061928.json`): correctness 0.96, citation support 0.98, citations 100% resolvable, hit@8 1.00, MRR 0.89, latency 9.4 s mean. See README "Results".
- Found during evaluation: a third conflict in the corpus (Coast Guard: "February 1978" in the Navy lesson vs "18 Aug 78" in the cadet handbook), so q08 is now a conflict question. Fixed: model sometimes wrote "S1" outside brackets; these are now converted to citations.

1. **Setup and checks** - project skeleton and config. Connect to the watsonx.data bucket and Milvus (check the version and BM25 function). Load EmbeddingGemma 2 and check its max input length. Send a test chat to Llama 4 Maverick on watsonx.ai.
2. **Bucket and corpus** - upload the 12 documents to the bucket (MinIO console, later the web Library tab).
3. **Question set** - 53 questions with ground truth and source passages.
4. **Parse and chunk** - Docling (OCR off) and heading-aware chunks.
5. **Ingest** - create the collection, embed, insert, flush, write an ingestion report.
6. **Retrieval** - dense, sparse and hybrid. Retrieval metrics on the question set. Reranker decision.
7. **Generation** - prompt, watsonx.ai call, citation validation, no-answer handling.
8. **FastAPI** - endpoints, session history, query rewriting, evidence logging, tests.
9. **Streamlit UI** - chat, citations, passage viewer, trace panel.
10. **Evaluation** - full run across modes and a results summary.
11. **Docs** - README, run scripts, model licences and origins, known limitations.

## 7. Optional: other unstructured data types

The corpus is PDF, TXT and DOCX. Other types that could show breadth if wanted:

| Type | How it would be handled |
|---|---|
| HTML, Markdown | Docling parses them; headings come for free |
| PPTX | Docling; one slide per page for citations |
| Scanned PDFs / images of pages | Docling with Tesseract OCR |
| Images (diagrams, photos) | Embedded directly by EmbeddingGemma 2 (multimodal), or captioned |
| Emails (EML/MSG) | Parse headers + body; attachments as separate documents |
| Spreadsheets (XLSX/CSV) | Semi-structured; Docling table export, row-group chunks |
| Audio / video | Transcribe first (needs a non-Chinese speech model), or embed directly with EmbeddingGemma 2 |

Suggestion: keep the main 12 as PDF/TXT/DOCX and, if useful, add one or two HTML or PPTX files and one scanned PDF to show OCR (this would need OCR turned on).

## 8. Step 1 results (2026-11-28)

| Item | Result |
|---|---|
| Milvus (gRPC, public port 389xx) | Works. Server `v2.5.0-gpu`. TLS with a self-signed cert: trust it via `MILVUS_SERVER_PEM_PATH=certs/watsonxdata.pem`. The cert covers `*.services.cloud.techzone.ibm.com`. |
| Milvus BM25 function + hybrid (dense + sparse, RRF) | Works (temporary collection test passed). No client-side BM25 needed. |
| Milvus HTTP port (341xx) | Health endpoint only (`/healthz`, basic auth). The v2 REST API is not served there. Not needed: the app uses gRPC. |
| Object storage | MinIO over plain `http` on public port 46332. New bucket `rag-docs` (no versioning, locking, quota or retention). Read and write work. Path-style addressing. Other buckets (`iceberg-bucket`, `hive-bucket`, `wxd-milvus`, `wxd-system`) are left untouched. |
| EmbeddingGemma 2 | Works on `mps`, 768-dim, 8,192-token context, text-only load. |
| watsonx.ai | Works. IBM Cloud SaaS (`us-south`), API key + project id. Llama 4 Maverick is listed and replied in 0.5s. |
| watsonx.ai rerank models | `ibm/slate-125m-english-rtrvr-v2`, `ibm/slate-30m-english-rtrvr-v2`, `intfloat/multilingual-e5-large`, `sentence-transformers/all-minilm-l6-v2`. These are embedding (bi-encoder) models used for reranking, not cross-encoders, so gains may be small. Candidate: IBM Slate 125m (IBM origin). |
| Other watsonx.ai chat models | granite-4-h-small, llama-3-3-70b, mistral-large/medium/small, gpt-oss-120b (fallbacks if needed; all non-Chinese). |

Notes:
- watsonx.ai here is SaaS on IBM Cloud, not on-prem. Document text is sent to IBM Cloud for answer generation.
- `intfloat/multilingual-e5-large` comes from Microsoft Research (E5 team, largely at Microsoft Research Asia, Beijing). Treat as borderline under the no-Chinese-model rule; not planned for use.

Still to verify:
- Docling's default model downloads contain no Chinese-origin models, with OCR set to Tesseract.
