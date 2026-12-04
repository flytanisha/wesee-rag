.PHONY: install check ingest ingest-force api ui web web-build test eval-retrieval eval-answers questions

install:          ## install dependencies (Python 3.12 via uv)
	uv sync --group dev

check:            ## verify Milvus, bucket, embeddings and watsonx.ai
	uv run python scripts/check_connections.py

ingest:           ## ingest new / changed documents from the bucket
	uv run python scripts/ingest.py

ingest-force:     ## re-ingest every document
	uv run python scripts/ingest.py --force

api:              ## FastAPI on :8000 (docs at /docs)
	uv run uvicorn app.api.main:app --host 0.0.0.0 --port 8000

ui:               ## Streamlit chat UI on :8501
	uv run streamlit run ui/streamlit_app.py --server.port 8501

web:              ## React demo page with the embeddable chat widget on :5173
	cd web && npm install && npm run dev

web-build:        ## build the demo page (web/dist) and the one-file embed script (web/dist-widget/doc-chat.js)
	cd web && npm install && npm run build

test:             ## unit + API tests (no external services)
	uv run --group dev pytest -q tests

questions:        ## validate the evaluation question set against the documents
	uv run python eval/check_questions.py

eval-retrieval:   ## retrieval quality for dense / sparse / hybrid / hybrid+rerank
	uv run python eval/retrieval_eval.py --k 8

eval-answers:     ## end-to-end evaluation (answers, citations, context, retrieval)
	uv run python eval/answer_eval.py
