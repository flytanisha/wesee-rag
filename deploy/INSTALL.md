# WESEE Document Chatbot: Install Guide (offline site)

This guide installs the chatbot from the delivery bundle on a RHEL 9 (x86-64) server with Podman. No internet access is needed.

The chatbot connects to services that already run at the site:

- watsonx.data Milvus
- the object storage bucket
- watsonx.ai (IBM Software Hub 5.4)

It also needs the **EmbeddingGemma 2** model files on disk.

Time needed: about 30 minutes, plus one-time document indexing (roughly 20–40 minutes on CPU).

---

## 0. Before you start

You will need:

| What | Where to find it |
|---|---|
| A RHEL 9 x86-64 host with **Podman 4.4 or newer**: 4 vCPU, 16 GB RAM, 40 GB free disk | `podman --version` |
| Network access from that host to Milvus (gRPC port), object storage and the Software Hub route | Ask the network team |
| Milvus host, gRPC port, user and password | watsonx.data → Infrastructure manager → Milvus service |
| Bucket name, endpoint, access key and secret key | Object storage admin |
| Software Hub URL, username, API key, project ID, LLM model ID | Software Hub → Profile and settings → API key; project → Manage → General; watsonx.ai → Resource hub |
| The `google/embeddinggemma-2` model folder | On the site's disk |
| CA certificates (`.pem`), if the site uses an internal certificate authority | Platform admin |

---

## 1. Copy and unpack the bundle

Copy `wesee-rag-<version>.tar.gz` and its `.sha256` file to the server (for example by USB), then:

```bash
sha256sum -c wesee-rag-<version>.tar.gz.sha256      # must print: OK
tar -xzf wesee-rag-<version>.tar.gz
cd wesee-rag-<version>
```

The folder contains:

```text
wesee.sh              start / stop / check / seed (plain podman, no compose tool needed)
compose.yaml          the same setup, for sites that have podman-compose or docker compose
.env.example          all settings; copy to .env
images/               the two container images (backend, web page)
documents/            the Navy documents to load
certs/                put CA certificates here if needed
models/               put the embedding model folder here (or point to it in .env)
README.md             project overview: how the chatbot works, settings, local development
INSTALL.md            this guide
DEPLOYMENT-PLAN.md    what is used and assumed
```

`.env.example` starts with a dot, so `ls` and file browsers hide it; use `ls -a` to see it.

## 2. Load the images

```bash
./wesee.sh load
```

You should see `localhost/wesee-rag-backend` and `localhost/wesee-rag-frontend`. (`podman load -i images/wesee-rag-images.tar` does the same.)

## 3. Put the embedding model in place

Either copy the model folder into the bundle:

```bash
cp -r /path/to/embeddinggemma-2 models/embeddinggemma-2
```

or leave it where it is and set `EMBED_MODEL_DIR` in `.env` (step 4) to its path.

Either way, the folder must contain `config.json`, `model.safetensors`, `tokenizer.json` and `modules.json`, and must be readable by all users:

```bash
chmod -R a+rX models/embeddinggemma-2
```

## 4. Fill in the settings

```bash
cp .env.example .env
chmod 600 .env
vi .env
```

Replace every `<...>` value. `.env.example` explains each one. In particular:

- **`WATSONX_MODEL_ID`**: must be a chat model that is installed on this watsonx.ai. Check under watsonx.ai → Resource hub. It must not be of Chinese origin.
- **`WATSONX_VERSION=5.4`** and **`WATSONX_INSTANCE_ID=openshift`**: these are correct for Software Hub 5.4. Leave them.
- **`ADMIN_TOKEN`**: the password for uploading and deleting documents in the web Library.
- **Certificates.** If Milvus uses an internal CA, copy its file to `certs/milvus-ca.pem` and uncomment `MILVUS_SERVER_PEM_PATH=/certs/milvus-ca.pem`. For object storage or watsonx.ai with an untrusted certificate, set `S3_VERIFY_SSL=false` or `WATSONX_VERIFY_SSL=false`.

## 5. Start

```bash
./wesee.sh up
```

The backend loads the embedding model, which takes about 1–2 minutes. On first start it also creates the Milvus collection by itself. The command finishes with:

```text
Ready: http://<this-host>:8080
```

## 6. Check every connection

```bash
./wesee.sh check
```

Every line should say **PASS**. The summary at the end lists `config`, `milvus`, `milvus_hybrid`, `s3`, `embed` and `watsonx`. If a line fails, see *Troubleshooting* below, fix `.env`, and run `./wesee.sh up` again.

> A `milvus_rest` warning is harmless: the chatbot uses gRPC only.

## 7. Load the Navy documents (once)

```bash
./wesee.sh seed
```

This uploads the files in `documents/` to the bucket (files already there are skipped) and queues them for indexing. Progress is printed every 30 seconds and also shows in the web page's **Library**.

Indexing runs in the backend. If you press Ctrl+C, the script only stops watching; indexing carries on. Expect about 20–40 minutes in total on CPU; the 691-page *Defence Acquisition Procedure 2020* takes the longest.

More documents can be added at any time:

- in the web **Library**, with **Upload**; or
- by copying files into the bucket and clicking **Refresh** in the Library.

## 8. Try it

Open `http://<this-host>:8080`:

1. Ask: *"What is the Indian Navy's role in maritime security?"* The answer should come with numbered sources. Click one to see the cited passage.
2. Type `@` and pick *Indian Maritime Doctrine*, then ask *"Summarise this document."*

---

## Everyday commands

```bash
./wesee.sh status     # containers + health of Milvus, bucket, embedding model, LLM settings
./wesee.sh logs       # follow the backend log
./wesee.sh down       # stop (documents and the index are kept)
./wesee.sh up         # start again / apply .env changes
```

**Start automatically after a reboot** (rootless Podman):

```bash
loginctl enable-linger $USER
systemctl --user enable --now podman-restart.service
```

**Using compose instead of `wesee.sh`** (only if `podman-compose` or `docker compose` is installed): `podman compose up -d`, then run the check and seed through `podman compose exec backend python scripts/check_connections.py` and `podman compose exec backend python scripts/seed.py`.

**Installing a newer version:**

1. Unpack the new bundle.
2. Copy over your `.env` and set `WESEE_VERSION` to the new version.
3. Run `./wesee.sh load`, then `./wesee.sh up`.

The index in Milvus is kept, so there is no need to seed again.

---

## Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| `check`: **milvus** fails with a timeout | The host cannot reach `MILVUS_HOST:MILVUS_GRPC_PORT`. Check the firewall; test with `curl -v telnet://<host>:<port>`. |
| `check`: **milvus** fails with an SSL / certificate error | Internal CA: put the CA `.pem` in `certs/` and set `MILVUS_SERVER_PEM_PATH=/certs/<file>.pem` (and `MILVUS_SERVER_NAME` if the certificate's name differs from the host). |
| `check`: **milvus** fails with an auth error | Wrong `MILVUS_USER` / `MILVUS_PASSWORD`. Use the user shown in the watsonx.data connection details. |
| `check`: **milvus_hybrid** fails | Milvus is older than 2.5 (no built-in BM25). Tell the WESEE team: a vector-only build is needed. |
| `check`: **s3** fails | Wrong endpoint, keys or bucket name; or `S3_VERIFY_SSL=false` is needed for a self-signed certificate. |
| `check`: **watsonx** says model not found | `WATSONX_MODEL_ID` is not installed. Pick an installed chat model and run `./wesee.sh up` again. |
| `check`: **watsonx** fails with 401 / 403 | Wrong `WATSONX_USERNAME` / `WATSONX_APIKEY`, or the user is not a member of `WATSONX_PROJECT_ID`. |
| `up`: "Embedding model not found" | `EMBED_MODEL_DIR` does not point at the folder with `config.json`. |
| Backend log: `Permission denied` on `/models/embedding` | Make the model files readable: `chmod -R a+rX <model folder>`. |
| Web page loads but says it cannot reach the chatbot service | The backend is not running or still starting: run `./wesee.sh status`, then `./wesee.sh logs`. |
| A document shows **failed** in the Library | Scanned (image-only) PDFs are not supported (OCR is off). Other failures: see `./wesee.sh logs`. |
