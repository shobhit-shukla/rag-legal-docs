"""Central config — reads from .env, exposes typed settings."""

from pathlib import Path
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # "local" = LM Studio | "groq" = Groq cloud
    llm_provider: str = "local"

    # LM Studio (local dev)
    lmstudio_base_url: str = "http://localhost:1234/v1"
    lmstudio_llm_model: str = "gemma-4-e4b-it"
    lmstudio_embed_model: str = "text-embedding-nomic-embed-text-v1.5"

    # Groq (cloud / production)
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"
    groq_max_tokens: int = 1024
    groq_temperature: float = 0.1

    # Vector DB — if set, uses Neon pgvector; otherwise uses ChromaDB
    database_url: str = ""
    chroma_persist_dir: str = "./data/chroma"

    # Retrieval
    top_k_dense: int = 10
    top_k_bm25: int = 10
    top_k_final: int = 5

    model_config = {"env_file": Path(__file__).parent.parent / ".env", "extra": "ignore"}

    @property
    def use_postgres(self) -> bool:
        return bool(self.database_url)


settings = Settings()
