"""Application settings, read from environment variables and an optional `.env` file."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All tunable values of the pipeline. Env var names are the upper-case field names."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Infrastructure. 127.0.0.1 instead of "localhost": on Windows "localhost" tries IPv6
    # first and adds ~2 s per connection when the service only listens on IPv4.
    database_url: str = "postgresql://grounded:grounded@127.0.0.1:5432/grounded_docs"
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_timeout_s: float = Field(default=120.0, gt=0)

    # Models
    llm_model: str = "qwen2.5:7b-instruct"
    llm_num_ctx: int = Field(default=8192, gt=0)  # Ollama defaults to 4096, tight for 5 chunks
    embed_model: str = "bge-m3"
    embed_dim: int = Field(default=1024, gt=0)
    embed_batch_size: int = Field(default=32, gt=0)

    # Ingestion (sizes in approximate tokens, 1 token ~ 4 characters)
    chunk_size: int = Field(default=500, gt=0)
    chunk_overlap: int = Field(default=80, ge=0)

    # Retrieval
    top_k: int = Field(default=5, gt=0)
    retrieve_candidates: int = Field(default=20, gt=0)  # per search, before fusion
    rrf_k: int = Field(default=60, gt=0)  # RRF constant: score = sum 1 / (rrf_k + rank)
    abstain_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    use_reranker: bool = False
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    # Fused candidates the reranker re-scores (fusion yields up to 2 x RETRIEVE_CANDIDATES).
    rerank_candidates: int = Field(default=40, gt=0)

    # Groundedness check
    verify_mode: Literal["nli", "llm"] = "nli"
    verify_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    nli_model: str = "cross-encoder/nli-deberta-v3-base"
    # Premises are runs of 1..N consecutive chunk sentences, max wins: NLI models are
    # trained on short premises and miss facts buried in longer text.
    nli_window_sentences: int = Field(default=2, ge=1, le=5)

    # API
    max_upload_mb: int = Field(default=25, gt=0)
    max_top_k: int = Field(default=20, gt=0)  # upper bound for top_k in /ask requests
    warmup_models: bool = True  # load the NLI model in the background at API startup

    @model_validator(mode="after")
    def _check_chunking(self) -> "Settings":
        """Overlap must be smaller than the chunk, otherwise chunking never advances."""
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        return self


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings instance (cached after the first call)."""
    return Settings()
