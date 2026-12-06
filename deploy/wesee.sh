#!/usr/bin/env bash
# WESEE document chatbot - manage the containers with plain podman (no compose tool needed).
#
#   ./wesee.sh load      load the images from images/wesee-rag-images.tar
#   ./wesee.sh up        start (or restart) the backend and the web page
#   ./wesee.sh check     test Milvus, object storage, embedding model and watsonx.ai
#   ./wesee.sh seed      upload the documents/ folder to the bucket and index it
#   ./wesee.sh status    containers + backend health
#   ./wesee.sh logs      follow the backend log (Ctrl+C to stop)
#   ./wesee.sh down      stop and remove the containers (documents and index are kept)
#
# Settings come from .env in this folder.
set -euo pipefail
cd "$(dirname "$0")"

[ -f .env ] || { [ "${1:-}" = load ] || { echo "No .env here. Copy .env.example to .env and fill it in." >&2; exit 1; }; }

env_get() {  # value of KEY from .env (or default)
  local v
  v="$(grep -E "^$1=" .env 2>/dev/null | tail -1 | cut -d= -f2- | sed -e 's/^"//' -e 's/"$//')" || true
  echo "${v:-$2}"
}

VERSION="$(env_get WESEE_VERSION latest)"
PORT="$(env_get WEB_PORT 8080)"
MODEL_DIR="$(env_get EMBED_MODEL_DIR ./models/embeddinggemma-2)"
NET=wesee
BACKEND=wesee-backend
FRONTEND=wesee-frontend

abs() { (cd "$1" && pwd); }

case "${1:-}" in
  load)
    podman load -i images/wesee-rag-images.tar
    podman images | grep -E 'wesee-rag|REPOSITORY'
    ;;

  up)
    [ -f "$MODEL_DIR/config.json" ] || { echo "Embedding model not found: $MODEL_DIR/config.json (set EMBED_MODEL_DIR in .env)" >&2; exit 1; }
    podman network exists "$NET" || podman network create "$NET" >/dev/null
    for v in wesee-logs wesee-reports wesee-cache; do podman volume exists "$v" || podman volume create "$v" >/dev/null; done
    podman rm -f "$FRONTEND" "$BACKEND" >/dev/null 2>&1 || true

    podman run -d --name "$BACKEND" --network "$NET" --network-alias backend \
      --env-file .env \
      -e EMBED_MODEL_ID=/models/embedding -e EMBED_DEVICE=cpu -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
      -v "$(abs "$MODEL_DIR")":/models/embedding:ro,z \
      -v "$(abs documents)":/app/documents:ro,z \
      -v "$(abs certs)":/certs:ro,z \
      -v wesee-logs:/app/logs -v wesee-reports:/app/reports -v wesee-cache:/app/data/cache \
      --restart unless-stopped \
      "localhost/wesee-rag-backend:$VERSION" >/dev/null

    podman run -d --name "$FRONTEND" --network "$NET" -p "$PORT:8080" \
      --restart unless-stopped \
      "localhost/wesee-rag-frontend:$VERSION" >/dev/null

    echo "Started $VERSION. Waiting for the backend to load the embedding model..."
    for _ in $(seq 1 60); do
      if podman exec "$BACKEND" python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=5)" 2>/dev/null; then
        echo "Ready: http://$(hostname -f 2>/dev/null || hostname):$PORT"
        exit 0
      fi
      sleep 5
    done
    echo "Backend not ready after 5 minutes. See: ./wesee.sh logs" >&2
    exit 1
    ;;

  check)
    podman exec "$BACKEND" python scripts/check_connections.py
    ;;

  seed)
    podman exec -it "$BACKEND" python scripts/seed.py --dir /app/documents
    ;;

  status)
    podman ps -a --filter "name=wesee-" --format "table {{.Names}}\t{{.Status}}\t{{.Ports}}\t{{.Image}}"
    echo
    podman exec "$BACKEND" python -c "import json,urllib.request;print(json.dumps(json.load(urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=30)),indent=2))" \
      || echo "backend not responding"
    ;;

  logs)
    podman logs -f --tail 200 "$BACKEND"
    ;;

  down)
    podman rm -f "$FRONTEND" "$BACKEND"
    ;;

  *)
    sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
    ;;
esac
