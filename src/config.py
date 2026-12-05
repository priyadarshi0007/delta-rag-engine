import os
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Project root (assumes src/config.py)
    project_root: Path = Path(__file__).resolve().parent.parent

    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parent.parent / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    raw_data_dir: Path = project_root / "data" / "raw"
    duckdb_path: Path = project_root / "storage" / "catalog.duckdb"
    qdrant_path: Path = project_root / "storage" / "qdrant_local"

    # API Keys
    gemini_api_key: str = ""
    openai_api_key: str = ""
    embedding_model: str = "gemini-embedding-001"
    llm_model: str = "gemini-3.8-flash"

    # Pipeline tuning
    batch_size: int = 50
    chunk_size_tokens: int = 512
    chunk_overlap_tokens: int = 64
    semantic_cache_threshold: float = 0.92


settings = Settings()

if settings.gemini_api_key and not os.environ.get("GEMINI_API_KEY"):
    os.environ["GEMINI_API_KEY"] = settings.gemini_api_key