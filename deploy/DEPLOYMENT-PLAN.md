# WESEE Document Chatbot: On-Premises Deployment Plan

This plan describes how the WESEE document chatbot will be installed at the client site, which has no internet access. It covers:

- what we ship;
- what the chatbot uses from the client's environment;
- what we have assumed;
- what the client needs to confirm before we build the final package.

Items marked **[CONFIRM]** are assumptions. Please correct any that are wrong.

---

## 1. Summary

The chatbot is one small application with two parts: a **backend** (the API that searches documents and generates answers) and a **frontend** (the chat web page and document library). It does **not** include its own AI models or database. It connects to services that already run at the site:

| What the chatbot needs | Provided by (at the client site) |
|---|---|
| Vector database | **Milvus** in IBM watsonx.data (software) |
| Document storage | **S3-compatible object storage** used by watsonx.data (MinIO, Ceph/ODF, or similar) |
| Large language model (answers) | **watsonx.ai** (software, on Cloud Pak for Data) |
| Embedding model (search vectors) | **Model files on disk** at the site, loaded by the backend |
| PDF reading (layout and tables) | Docling models, **shipped inside the backend image** |

We deliver **one `.tar.gz` bundle**. It holds the container images, the Navy documents, a start/stop script, an example settings file and an install guide. No internet access is needed at the site at any point.

---

## 2. What we ship

| Item | Contents | Approx. size |
|---|---|---|
| `wesee-rag-backend` image | Python 3.12, CPU PyTorch, application code, Docling PDF models (layout + table structure) | ~3–4 GB |
| `wesee-rag-frontend` image | nginx serving the built web page; forwards `/api` to the backend | ~50 MB |
| `wesee.sh` | Load, start, stop, check connections, load documents, using plain `podman` | — |
| `compose.yaml` | The same setup for sites with `podman-compose` / `docker compose` | — |
| `documents/` | The 12 public Navy / defence documents to load | ~62 MB |
| `.env.example` | Every setting, with no credentials | — |
| `INSTALL.md` | Step-by-step install and check | — |
| `DEPLOYMENT-PLAN.md` | This document: what is used and assumed | — |
| `README.md` | Project overview: how the chatbot works, settings, local development | — |

**Not shipped:**

- Credentials. They are entered in `.env` at the site.
- Search indexes. They are built at the site from the bundled documents, with one command (`./wesee.sh seed`).
- The embedding model. It is already on disk at the site.

**Models we use and never ship or download:** we use no Chinese-origin models anywhere. Optical character recognition (OCR) is switched off, and the RapidOCR/PaddleOCR packages are excluded from the build.

---

## 3. Target environment (assumed)

| Area | Assumption | Status |
|---|---|---|
| Server for the chatbot | x86-64 (amd64) Linux server or VM, **RHEL 9** | **[CONFIRM]** RHEL version |
| Container runtime | **Podman** (with `podman compose` or `podman-compose`) | Stated by client |
| Where containers run | A RHEL 9 host with Podman, **not** inside OpenShift. The images will also run on OpenShift as a non-root user if preferred. | **[CONFIRM]** |
| Server size | 4 vCPU, 16 GB RAM, 40 GB free disk | **[CONFIRM]** |
| GPU for the chatbot | **Not required.** The site's GPUs serve the watsonx.ai models. The backend runs on CPU. A GPU build can be provided if the chatbot host has an NVIDIA GPU with the NVIDIA container toolkit; it makes ingesting large PDFs faster. | **[CONFIRM]** |
| Platform version | **IBM Software Hub (Cloud Pak for Data) 5.4.0 patch 8**, so `WATSONX_VERSION=5.4`. The watsonx.ai library we ship (ibm-watsonx-ai 1.9.1) supports 5.4. | Confirmed |

---

## 4. Connections the chatbot makes

All connections go from the chatbot host to services inside the client network. The chatbot makes **no outbound internet calls**: its model libraries run in offline mode.

| To | Protocol / port | Setting(s) in `.env` |
|---|---|---|
| watsonx.data Milvus | gRPC over TLS, port from the Milvus connection details | `MILVUS_HOST`, `MILVUS_GRPC_PORT` |
| Object storage | HTTPS (S3 API), usually 443 or 9000 | `S3_ENDPOINT` |
| watsonx.ai (CPD route) | HTTPS 443 | `WATSONX_URL` |
| Users' browsers → chatbot | HTTP 8080 (or HTTPS through the client's reverse proxy) | — |

**Firewall request:** allow the chatbot host to reach those three internal endpoints, and allow users to reach port 8080 on the chatbot host.

---

## 5. Service by service: what we use and assume

### 5.1 Milvus (watsonx.data)

- **Requirement: Milvus 2.5 or newer.** Search combines meaning (vectors) and keywords (BM25). The keyword half uses Milvus's built-in full-text search, which arrived in 2.5. **[CONFIRM]** the Milvus version from watsonx.data → Infrastructure manager → Milvus service.
  - If the site has Milvus 2.4, we will ship a meaning-only search mode. It works, but exact terms such as clause numbers are found less reliably.
- The chatbot creates its own collection (default name `doc_chunks`) on first start. It needs a Milvus user that is allowed to **create collections, insert, delete and search**.
- We assume TLS is on. If the certificate is self-signed or from an internal certificate authority (CA), we need the **CA certificate file** (`.pem`). It is mounted into the container and set in `MILVUS_SERVER_PEM_PATH`. **[CONFIRM]**
- Credentials: a watsonx.data user and password or API key (for example `ibmlhadmin`, or a CPD user). **[CONFIRM]** which kind.

### 5.2 Object storage

- An S3-compatible bucket, with an access key and secret key (HMAC style).
- The chatbot reads documents from the bucket and writes uploads to it. It needs **read, write, list and delete** permissions on that bucket. A dedicated bucket, or a dedicated folder (`S3_PREFIX`) in a shared bucket, is recommended.
- If the endpoint uses an internal CA, we need the CA certificate, or `S3_VERIFY_SSL=false` as a last resort. **[CONFIRM]**
- The chatbot never touches watsonx.data's own internal folders.

### 5.3 watsonx.ai (answers)

- The chatbot calls watsonx.ai **software** using: CPD URL, CPD username, CPD API key, `instance_id=openshift`, and the CPD version. This is already supported by the code.
- It needs a **project or deployment space ID** in which the user can run the model.
- **The language model is interchangeable.** The model ID is one setting (`WATSONX_MODEL_ID`) with no code change. The model must:
  - be an **instruction-tuned chat model** that supports the watsonx.ai chat API;
  - have a **context window of at least 16k tokens** (document summaries send about 10k tokens);
  - **not be of Chinese origin** (for example, not Qwen or DeepSeek). This is a project rule.

  Preferred: `meta-llama/llama-3-3-70b-instruct` (what we test with). Alternatives: other Llama 3.x 70B instruct, Mistral, or IBM Granite instruct models. **[CONFIRM]** the model IDs installed at the site.
- If the model is a *deploy-on-demand* or *custom* model, it is called through a deployment ID rather than a model ID. This needs a small change on our side. **[CONFIRM]** how the model is installed.
- The reranker (`ibm/slate-125m-english-rtrvr-v2`) is **optional and off by default**. It is only needed if enabled later.

### 5.4 Embedding model (search vectors)

- The backend loads the model **from a folder on disk**. The folder is mounted read-only into the container at `/models/embedding`.
- **The model is `google/embeddinggemma-2`** (768-dimension vectors), as confirmed by the client. We assume the folder is in standard Sentence-Transformers / Hugging Face format: `config.json`, `*.safetensors`, tokenizer files, `modules.json`. **[CONFIRM]** the folder path, and that it contains these files.
- **Unlike the language model, the embedding model is not freely interchangeable:**
  - The code uses EmbeddingGemma's specific query and document prompt formats.
  - The vector size (768) is fixed in the Milvus collection.
  - All documents and all questions must use the same model.

  A different model is possible, but needs a small code change and a new collection. It must also not be of Chinese origin, which rules out BGE, GTE and similar.
- Documents are indexed at the site, so nothing indexed elsewhere needs to match.

### 5.5 PDF reading

- Docling layout and table models (from IBM Research, Apache-2.0 licence) are baked into the backend image and run on CPU.
- OCR is **off**: scanned image-only PDFs are not read. Text-based PDFs, Word documents and text files are supported. **[CONFIRM]** whether scanned documents must be supported; if so, Tesseract (a non-Chinese engine) can be added.

---

## 6. Security assumptions

- Credentials live only in `.env` on the chatbot host, readable by the service account only. They are never in the image.
- Document uploads and deletes are protected by an admin token (`ADMIN_TOKEN`). Asking questions is open to anyone who can reach the page. **[CONFIRM]** whether user login is needed. It is not included today.
- Traffic between the browser and the chatbot is plain HTTP on the internal network, unless the client puts it behind its own HTTPS reverse proxy (recommended). **[CONFIRM]**
- The containers run as a non-root user.

---

## 7. Install outline (detailed in `INSTALL.md`)

1. Copy the bundle to the chatbot host, check its checksum, and unpack it.
2. Run `./wesee.sh load` to load the images.
3. Copy `.env.example` to `.env`. Fill in the Milvus, storage and watsonx.ai values, the embedding model folder path, and the admin token.
4. Run `./wesee.sh up`.
5. Run `./wesee.sh check`. It reports PASS or FAIL for Milvus, storage, the embedding model and watsonx.ai.
6. Run `./wesee.sh seed`. It uploads the bundled documents to the bucket and indexes them (one time).
7. Open `http://<host>:8080` and ask a test question. Check that the answer has a citation.

---

## 8. Information needed from the client

| # | Question | Answer |
|---|---|---|
| 1 | RHEL version and size (CPU / RAM / disk) of the chatbot host. Will the chatbot run on that host with Podman, or on OpenShift? | |
| 2 | Does the chatbot host have an NVIDIA GPU usable by Podman? (optional) | |
| 3 | IBM Software Hub / CPD version | 5.4.0 patch 8 |
| 4 | Milvus version in watsonx.data; host, gRPC port, and the user type for login | |
| 5 | Object storage endpoint, bucket name, and whether access keys can be issued | |
| 6 | watsonx.ai: CPD URL, project/space ID, and **exact model IDs installed** (and whether they are deploy-on-demand) | |
| 7 | Embedding model folder path on disk | Model: `embeddinggemma-2` (path: ) |
| 8 | Are certificates self-signed / internal CA? If yes, please provide the CA `.pem` | |
| 9 | Are scanned (image-only) PDFs in scope? | |
| 10 | Is user login required, and is there an HTTPS reverse proxy? | |
