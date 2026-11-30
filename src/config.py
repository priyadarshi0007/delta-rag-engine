from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Project root (assumes src/config.py)
    project_root: Path = Path(__file__).resolve().parent.parent
    raw_data_dir: Path = project_root / "data" / "raw"
    duckdb_path: Path = project_root / "storage" / "catalog.duckdb"
    qdrant_path: Path = project_root / "storage" / "qdrant_local"

    # API Keys (loaded from .env when needed in later phases)
    openai_api_key: str = ""
    embedding_model: str = "text-embedding-3-small"
    llm_model: str = "gpt-4o-mini"

    # Pipeline tuning
    batch_size: int = 50
    chunk_size_tokens: int = 512
    chunk_overlap_tokens: int = 64
    semantic_cache_threshold: float = 0.92


settings = Settings()