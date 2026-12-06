"""Settings loaded from environment variables / .env. No secrets in code."""

from functools import lru_cache

from pydantic import SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    @model_validator(mode="before")
    @classmethod
    def _strip(cls, data):
        """Drop stray spaces around values: podman --env-file / docker keep them, .env parsing does not."""
        if isinstance(data, dict):
            return {k: v.strip() if isinstance(v, str) else v for k, v in data.items()}
        return data

    # Milvus (watsonx.data)
    milvus_host: str = ""
    milvus_grpc_port: int | None = None
    milvus_rest_port: int | None = None
    milvus_user: str = ""
    milvus_password: SecretStr = SecretStr("")
    milvus_secure: bool = True
    milvus_server_pem_path: str = ""
    milvus_server_name: str = ""
    milvus_collection: str = "doc_chunks"

    # Object storage
    s3_endpoint: str = ""
    s3_access_key: SecretStr = SecretStr("")
    s3_secret_key: SecretStr = SecretStr("")
    s3_bucket: str = ""
    s3_region: str = "us-east-1"
    s3_prefix: str = "rag-docs/"
    s3_verify_ssl: bool = True

    # Embeddings
    embed_model_id: str = "google/embeddinggemma-2"
    embed_dim: int = 768
    embed_device: str = ""
    hf_token: SecretStr = SecretStr("")

    # Chunking (tokens measured with the embedding model's tokenizer)
    chunk_tokens: int = 400
    chunk_overlap_tokens: int = 60

    # watsonx.ai
    watsonx_url: str = ""
    watsonx_apikey: SecretStr = SecretStr("")
    watsonx_project_id: str = ""
    watsonx_space_id: str = ""
    watsonx_model_id: str = "meta-llama/llama-3-3-70b-instruct"
    watsonx_username: str = ""
    watsonx_instance_id: str = ""
    watsonx_version: str = ""
    watsonx_verify_ssl: bool = True
    watsonx_rerank_model_id: str = "ibm/slate-125m-english-rtrvr-v2"
    # Evaluation judge: a different model from the answering LLM to reduce self-preference bias
    eval_judge_model_id: str = "mistralai/mistral-small-3-1-24b-instruct-2503"

    # Retrieval defaults
    retrieval_mode: str = "hybrid"        # dense | sparse | hybrid
    top_k: int = 8                        # hit@8 = 1.0 on the question set (vs 0.98 at 6)
    candidates: int = 30                  # per-retriever candidates before fusion / rerank
    rerank: bool = False

    # Web pages allowed to call the API from a browser (comma-separated origins)
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    # Uploads / deletes from the web page. If ADMIN_TOKEN is set, they need the X-Admin-Token header.
    admin_token: SecretStr = SecretStr("")
    upload_max_mb: int = 50

    @property
    def milvus_scheme(self) -> str:
        return "https" if self.milvus_secure else "http"

    @property
    def milvus_grpc_uri(self) -> str:
        return f"{self.milvus_scheme}://{self.milvus_host}:{self.milvus_grpc_port}"

    @property
    def milvus_rest_base(self) -> str:
        return f"{self.milvus_scheme}://{self.milvus_host}:{self.milvus_rest_port}"

    @property
    def milvus_token(self) -> str:
        return f"{self.milvus_user}:{self.milvus_password.get_secret_value()}"


@lru_cache
def get_settings() -> Settings:
    return Settings()
