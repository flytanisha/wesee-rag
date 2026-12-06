#!/usr/bin/env bash
# Build the offline delivery bundle for the client site (x86-64 Linux, Podman, no internet).
#
#   make package                 # version = today's date
#   VERSION=1.0.0 make package
#
# Output: deploy/bundle/wesee-rag-<version>.tar.gz (+ .sha256) containing
#   images/wesee-rag-images.tar   backend + frontend images (podman load / docker load)
#   wesee.sh, compose.yaml, .env.example, README.md, INSTALL.md, DEPLOYMENT-PLAN.md
#   documents/                    the Navy documents (from data/navy_docs)
#   certs/, models/               empty folders for the site's CA certificates and the embedding model
#
# Needs: podman (machine running), uv, internet (to pull base images and Python packages).
set -euo pipefail

cd "$(dirname "$0")/.."
VERSION="${VERSION:-$(date +%Y%m%d)}"
PLATFORM="${PLATFORM:-linux/amd64}"
HF_HUB="${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}"
DOCS_DIR="${DOCS_DIR:-data/navy_docs}"
NAME="wesee-rag-$VERSION"
OUT="deploy/bundle/$NAME"

echo "==> version $VERSION, platform $PLATFORM"

echo "==> requirements.txt from uv.lock"
uv export --format requirements-txt --no-hashes --no-dev --no-emit-project -o requirements.txt >/dev/null

echo "==> staging Docling models from $HF_HUB"
rm -rf deploy/.build && mkdir -p deploy/.build/hf/hub
for repo in docling-project--docling-layout-heron docling-project--docling-models; do
  src="$HF_HUB/models--$repo"
  if [ ! -d "$src/snapshots" ]; then
    echo "missing $src - run one ingestion locally first so Docling downloads its models" >&2
    exit 1
  fi
  dst="deploy/.build/hf/hub/models--$repo"
  mkdir -p "$dst/snapshots"
  cp -R "$src/refs" "$dst/"
  # only the revisions a ref points to (e.g. main, v2.3.0); -L turns blob symlinks into real files
  for ref in $(find "$src/refs" -type f); do
    rev="$(cat "$ref")"
    [ -d "$dst/snapshots/$rev" ] || cp -RL "$src/snapshots/$rev" "$dst/snapshots/"
  done
done
du -sh deploy/.build

echo "==> building backend image"
podman build --platform "$PLATFORM" -f deploy/backend.Containerfile \
  -t "localhost/wesee-rag-backend:$VERSION" -t localhost/wesee-rag-backend:latest .

echo "==> building frontend image"
podman build --platform "$PLATFORM" -f deploy/frontend.Containerfile \
  -t "localhost/wesee-rag-frontend:$VERSION" -t localhost/wesee-rag-frontend:latest .

echo "==> assembling $OUT"
rm -rf "$OUT" "$OUT.tar.gz" "$OUT.tar.gz.sha256"
mkdir -p "$OUT/images" "$OUT/documents" "$OUT/certs" "$OUT/models"
podman save -m -o "$OUT/images/wesee-rag-images.tar" \
  "localhost/wesee-rag-backend:$VERSION" "localhost/wesee-rag-frontend:$VERSION"
cp README.md deploy/wesee.sh deploy/compose.yaml deploy/INSTALL.md deploy/DEPLOYMENT-PLAN.md "$OUT/"
chmod +x "$OUT/wesee.sh"
sed "s/__VERSION__/$VERSION/" deploy/site.env.example > "$OUT/.env.example"
find "$DOCS_DIR" -maxdepth 1 -type f \( -iname '*.pdf' -o -iname '*.docx' -o -iname '*.txt' \) \
  -exec cp {} "$OUT/documents/" \;
echo "Put the site's CA certificate files (.pem) here if Milvus, object storage or watsonx.ai use an internal CA." \
  > "$OUT/certs/README.txt"
echo "Copy (or point EMBED_MODEL_DIR in .env at) the google/embeddinggemma-2 model folder, e.g. models/embeddinggemma-2/" \
  > "$OUT/models/README.txt"

echo "==> compressing"
COPYFILE_DISABLE=1 tar --no-mac-metadata -czf "$OUT.tar.gz" -C deploy/bundle "$NAME"
( cd deploy/bundle && shasum -a 256 "$NAME.tar.gz" > "$NAME.tar.gz.sha256" )
rm -rf "$OUT" deploy/.build

echo
ls -lh "$OUT.tar.gz"
cat "$OUT.tar.gz.sha256"
echo "documents: $(find "$DOCS_DIR" -maxdepth 1 -type f | wc -l | tr -d ' ')   images: backend + frontend ($VERSION)"
