# WESEE Document Chatbot

A retrieval-augmented chatbot over unstructured documents (PDF, DOCX, TXT) stored in **IBM watsonx.data**. Every answer comes with citations that trace back to the exact source passage.

| Part | Choice |
|---|---|
| Documents | IBM Cloud Object Storage bucket (`wesee-rag-bucket`) attached to watsonx.data |
| Parsing | Docling (IBM, MIT), OCR off. RapidOCR is blocked in `pyproject.toml` |
| Chunking | Heading-aware, ~400 tokens, 60-token overlap, page range and character offsets kept |
| Embeddings | `google/embeddinggemma-2` (Apache 2.0), 768-dim, run locally with sentence-transformers |
| Vector store | Milvus 2.5 in watsonx.data (IBM Cloud SaaS): dense HNSW (cosine) + Milvus BM25 sparse, hybrid with RRF |
| LLM | `meta-llama/llama-3-3-70b-instruct` on watsonx.ai (Toronto) |
| API / UI | FastAPI + an embeddable React chat widget and document library (`web/`) |

No Chinese-origin models are used anywhere: embeddings, LLM, reranker, OCR and evaluation judge.

## How it works

```mermaid
flowchart LR
    B[(watsonx.data bucket)] --> P[Docling parse] --> C[Chunk] --> E[EmbeddingGemma 2] --> M[(Milvus<br/>dense + BM25)]
    U[React chat widget] --> A[FastAPI /chat]
    A --> RW[Rewrite follow-up] --> R[Hybrid search] <--> M
    R --> G[Llama 3.3 70B<br/>watsonx.ai] --> V[Validate citations] --> A
    A --> L[(logs/evidence.jsonl)]
```

1. **Ingestion** (`scripts/ingest.py`) lists the bucket, parses each file, chunks it and embeds the chunks. Milvus generates the BM25 vectors from the chunk text. The pipeline is re-runnable: unchanged files (same ETag) are skipped, changed files are replaced, and deleted files are removed.
2. **Chat** (`POST /chat`): follow-up messages are rewritten into standalone questions, then a hybrid search runs in Milvus (dense + BM25 fused with RRF) and returns the top 8 chunks. Llama 3.3 70B answers only from those chunks, citing `[S1]`, `[S2]`, … Citations are checked against the retrieved chunks, invented ids are removed, and the rest are renumbered `[1]`, `[2]`.
3. **Evidence**: every response carries its citations (document, page range, section, character offsets, passage text, link to the original file) and a retrieval trace (dense rank, BM25 rank, fused score per chunk). Each request is also appended to `logs/evidence.jsonl`.

## Setup

Requires [uv](https://docs.astral.sh/uv/). Python 3.12 is installed automatically.

```bash
make install
cp .env.example .env        # fill in Milvus, bucket and watsonx.ai values
make check                  # all checks should PASS
```

Without uv, use pip with the pinned files generated from `uv.lock` (Python 3.12):

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install --no-deps -r requirements.txt   # add -r requirements-dev.txt for the tests
```

`--no-deps` installs exactly the pinned list. Without it, pip would add RapidOCR back through Docling. RapidOCR uses Chinese-origin PaddleOCR models, which `uv.lock` excludes.

After changing dependencies in `pyproject.toml`, run `uv lock && make requirements` so both stay in sync.

**watsonx.data (IBM Cloud) notes**
- `MILVUS_HOST` is the host only (no port, no `https://`), from the Milvus service's connection details. The gRPC port goes in `MILVUS_GRPC_PORT`.
- `MILVUS_USER` is `ibmlhapikey_<IBM Cloud email of the API key owner>` and `MILVUS_PASSWORD` is that user's IBM Cloud API key. Plain `ibmlhapikey` is rejected.
- Use the **public** COS endpoint (`s3.<region>.cloud-object-storage.appdomain.cloud`), not `s3.direct.*`, which only works inside IBM Cloud.
- The bucket also stores Milvus's own data under `rag-docs/`. Never delete that folder.
- `WATSONX_MODEL_ID` must be a chat model offered in your watsonx.ai region (`make check` lists what's available).
- Variables exported in your shell override `.env`. If a setting seems ignored, open a new terminal.

## Run

```bash
make ingest     # load documents from the bucket into Milvus
make api        # http://localhost:8000/docs
make web        # React page: intro, then chat (embedded view) and library tabs: http://localhost:5173
```

| Command | What it starts | URL | Notes |
|---|---|---|---|
| `make api` | The FastAPI backend (`uvicorn app.api.main:app`, host `0.0.0.0`, port 8000) | http://localhost:8000 (docs at `/docs`) | Start this first: the web page calls it. It needs Milvus, the bucket and watsonx.ai (`make check` tests them). |
| `make web` | The React demo page with the embeddable chat widget (`npm install && npm run dev` in `web/`) | http://localhost:5173 | Needs Node.js. Reads the API address from `VITE_API_URL` (`web/.env`, default `http://localhost:8000`). The page's origin must be in `CORS_ORIGINS`. Has the Library tab for upload, delete and refresh. |

Each command runs until you stop it (Ctrl+C), so use a separate terminal for each. `make web` needs `make api` running.

To add documents, use **Upload** in the web page's Library tab, or upload them to the bucket (IBM Cloud Object Storage console) and press **Refresh** in the Library tab (or run `make ingest`). Refresh indexes new or changed files, drops documents whose files were removed from the bucket, and reloads the list; a file that failed to index is retried only once it changes.

**Uploading and deleting from the web page.** Files go into the bucket and are indexed in the background, usually in a few seconds for small files and up to a couple of minutes for long PDFs. The card shows *Waiting / Reading and indexing / New*, or the reason indexing failed.
- PDF, DOCX and TXT up to `UPLOAD_MAX_MB` (default 50). Files are checked before they are stored (real PDF / Word / UTF-8 text).
- A file whose name matches an existing document asks before replacing it. If the new version can't be indexed, the old one stays searchable.
- Scanned PDFs with no text layer fail with "No readable text found" (OCR is off).
- The optional display title is stored as object metadata on the file and used in the library and citations. `titles.yaml` still takes priority.
- Delete (bin icon on a card, with confirmation) removes the file from the bucket and its passages from Milvus.
- There is no login. Set `ADMIN_TOKEN` in `.env` to require a password for uploads, deletes and `POST /ingest`; the page asks for it once per browser session. Keep file names stable: the file name becomes the document id used in citations. Optional display titles go in `app/ingest/titles.yaml`.

### Embedding the chatbot in a web page (`web/`)

`web/src/widget/` is a self-contained React chat widget: a floating button with a chat panel, or an inline panel that fills its container. Answers show numbered citation chips. Clicking one opens the exact source passage, with document, pages and section, and a button that opens the original file at that page.

- **Ask about one document**: type `@` (or click the **@** button) to pick documents; questions then search only those (up to 5). Pressing Enter with no question, or asking for a summary / overview / key points, summarises the whole document from passages spread across it. The **+** catalog has ready-made summary prompts.
- **React app**: copy `web/src/widget/` and render `<ChatWidget apiUrl="http://localhost:8000" />`, or use `variant="inline"`.
- **Any other site**: `make web-build`, host `web/dist-widget/doc-chat.js`, and add
  `<script src="…/doc-chat.js" data-api-url="https://your-api" defer></script>`.
  The widget renders inside a shadow root, so page CSS and widget CSS don't affect each other. `web/embed-example.html` is a plain HTML example.
- The page's origin must be listed in `CORS_ORIGINS` in `.env`. The default allows `http://localhost:5173`.
- Host pages can open the chat with `window.dispatchEvent(new CustomEvent("doc-chat:open", {detail: {question: "…"}}))`. The demo page also accepts `?ask=…` in the URL.
- The API URL for the demo page is `VITE_API_URL` (`web/.env`, default `http://localhost:8000`).

### API

| Endpoint | Purpose |
|---|---|
| `POST /chat` | `{message, session_id?, mode?: dense\|sparse\|hybrid, top_k?, rerank?, doc_ids?}` → answer, citations, retrieval trace, timings. `doc_ids` (up to 5) limits the answer to those documents; with a summary request it summarises them |
| `DELETE /chat/{session_id}` | Forget a conversation |
| `GET /chunks?chunk_id=…` | Full source passage for a citation |
| `GET /documents` | Indexed documents |
| `GET /documents/{doc_id}/link` | Temporary link to the original file |
| `GET /documents/{doc_id}/file` | The original file, shown in the browser (`?download=true` to download) |
| `GET /documents/{doc_id}/preview` | Readable content for the web viewer: text for TXT, structured blocks for DOCX |
| `POST /documents` | Upload a file (multipart: `file`, `title?`, `replace?`). Stored in the bucket, then indexed in the background. 409 if the name exists and `replace` is false |
| `DELETE /documents/{doc_id}` | Remove a document from the bucket and the index |
| `POST /documents/sync` | Index files added or changed in the bucket, remove ones deleted from it (the Library's Refresh button) |
| `GET /uploads` | Upload settings and status of recent uploads (queued / processing / ready / failed) |
| `POST /ingest`, `GET /ingest` | Background (re)ingestion and its status |
| `GET /health` | Milvus, bucket, embedding model, LLM settings |

## Deploying to an offline site

`make package` builds one bundle for an x86-64 Linux host with Podman and no internet: `deploy/bundle/wesee-rag-<version>.tar.gz`. It contains:

- the backend image, with CPU PyTorch and the Docling models built in;
- the web image (nginx, which forwards `/api` to the backend);
- the documents in `data/navy_docs/`;
- the `wesee.sh` script for load / up / check / seed / status / logs / down;
- `compose.yaml` and an on-prem `.env.example`;
- this README, the install guide (`INSTALL.md`) and the deployment plan (`DEPLOYMENT-PLAN.md`).

At the site, the embedding model is mounted from disk, and Milvus, object storage and watsonx.ai (Software Hub) are reached through `.env`. See [deploy/INSTALL.md](deploy/INSTALL.md) and [deploy/DEPLOYMENT-PLAN.md](deploy/DEPLOYMENT-PLAN.md).

## Evaluation

The question set is `eval/questions.yaml`: 53 questions with ground-truth answers and the exact source quote for each. It covers factual, keyword, table, multi-passage, multi-document, conflicting-source, unanswerable and follow-up questions. `make questions` checks that every quote really appears on the stated page.

```bash
make eval-retrieval   # hit@k, recall@k, MRR, precision@k for each retrieval mode
make eval-answers     # answer correctness, context relevance, citation accuracy, retrieval, latency
```

Reports are written to `reports/`. They include a manual-review CSV sample, because the LLM judge (Mistral Small 3.1 by default, a different model from the answering LLM) can be wrong.

### Results (2026-12-01, hybrid, top 8, 53 questions)

These results are for the earlier document set and Llama 4 Maverick on TechZone. Re-run the evaluation for the current Navy document set.

| Measure | Result |
|---|---|
| Answer correctness | 0.96 mean on answerable questions; 92% fully correct; 4/4 unanswerable handled; 3/3 conflicts reported |
| Relevance of retrieved context | 28% of the 8 passages judged relevant (most questions need 1-2 passages; 8 are passed so nothing is missed) |
| Citation traceability | 84 citations, 100% resolve to the stored passage; 0 invented citations; every answer cites a ground-truth passage |
| Citation accuracy | 98% of cited sentences supported by the cited passage (LLM judge) |
| Retrieval quality | hit@8 1.00, recall@8 0.95, MRR 0.89 |
| Latency | 9.4 s mean, 15.6 s p95 (mostly the LLM on watsonx.ai) |

Retrieval mode comparison (k = 6): dense MRR 0.82, BM25 0.80, **hybrid 0.89**, hybrid + Slate rerank 0.73. On keyword-heavy questions, hybrid and BM25 reach recall 1.00 and dense 0.92.

Remaining weak spots: about 31% of answers have one sentence without a citation (usually an introductory sentence), and multi-document questions are sometimes answered from one document (q45).

## Project layout

```
app/
  config.py            settings from .env
  storage/s3.py        bucket access, doc ids
  ingest/              parse.py (Docling), chunk.py, pipeline.py, titles.yaml
  embed/embedder.py    EmbeddingGemma 2 behind an Embedder interface
  store/milvus.py      schema, BM25 function, dense / sparse / hybrid search
  retrieve/            retrieval modes, rerank, trace
  generate/            watsonx.ai LLM client, prompts, citation validation
  chat.py              memory, rewrite, retrieve, answer, evidence log
  api/                 FastAPI app and schemas
web/                   React demo page; src/widget/ = embeddable chat widget; src/embed.tsx = script-tag build
scripts/               check_connections.py, ingest.py, preview_chunks.py
eval/                  questions.yaml, check_questions.py, retrieval_eval.py, answer_eval.py
tests/
```

## Known limitations

- **watsonx.ai here is IBM Cloud SaaS**, so retrieved passages are sent to IBM Cloud for answer generation. Embeddings, documents and vectors stay in this environment. For a fully on-prem setup, point `WATSONX_URL` at watsonx.ai software.
- **No access control**: every user can query every document, and anyone who can open the web page can upload or delete documents unless `ADMIN_TOKEN` is set. Out of scope for this demo.
- **Upload status is in memory**: the processing / failed labels are lost when the API restarts. The files and the index are not affected.
- **OCR is off**: scanned pages are not read. Three scanned pay-matrix pages (pp. 22-24) were removed from the RTI handbook after Tesseract misread them.
- **Conflicting sources**: the corpus contains documents that disagree (IAF motto chapter: 6 vs 11; Cariappa: 1948 vs 1949). The bot is told to report disagreements, not resolve them.
- **Rerank**: the watsonx.ai rerank models available are embedding (bi-encoder) models. IBM Slate lowered retrieval quality in evaluation, so reranking is off by default.
- **Sessions are in memory**: conversations are lost when the API restarts.
- **LLM-judge metrics are estimates**: use the manual review sample to check them.
