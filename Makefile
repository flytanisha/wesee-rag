.PHONY: install requirements check ingest ingest-force seed api web web-build test eval-retrieval eval-answers questions package

install:          ## install dependencies (Python 3.12 via uv)
	uv sync --group dev

requirements:     ## regenerate requirements.txt / requirements-dev.txt from uv.lock (for pip users)
	uv export --format requirements-txt --no-hashes --no-dev --no-emit-project -o requirements.txt
	uv export --format requirements-txt --no-hashes --only-group dev --no-emit-project -o requirements-dev.txt

check:            ## verify Milvus, bucket, embeddings and watsonx.ai
	uv run python scripts/check_connections.py

ingest:           ## ingest new / changed documents from the bucket
	uv run python scripts/ingest.py

ingest-force:     ## re-ingest every document
	uv run python scripts/ingest.py --force

seed:             ## upload data/navy_docs to the bucket (skips files already there) and index them
	uv run python scripts/seed.py --dir data/navy_docs

api:              ## FastAPI on :8000 (docs at /docs)
	uv run uvicorn app.api.main:app --host 0.0.0.0 --port 8000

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

package:          ## build the offline bundle for the client site: deploy/bundle/wesee-rag-<VERSION>.tar.gz
	VERSION=$(or $(VERSION),$(shell date +%Y%m%d)) ./scripts/package.sh
