"""
src/settings.py
---------------
Centralized configuration management with Pydantic-Settings.
Reads from the .env file, combined with config.yaml.

USAGE:
    from src.settings import settings
    print(settings.neo4j_uri)
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All environment variables are read from here."""

    model_config = SettingsConfigDict(
        env_file=Path(__file__).parent.parent / ".env",  # absolute path → works from any CWD
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # OpenAI
    openai_api_key: str = Field(..., description="OpenAI API key")

    # Neo4j
    neo4j_uri: str = Field("bolt://localhost:7687")
    neo4j_user: str = Field("neo4j")
    neo4j_password: str = Field("neuralgraph123")

    # Qdrant
    qdrant_url: str = Field("http://localhost:6333")
    qdrant_api_key: str | None = Field(None, description="Required for Qdrant Cloud")

    # MLflow
    mlflow_tracking_uri: str = Field("http://localhost:5000")

    # vLLM
    vllm_base_url: str = Field("http://localhost:8001/v1")

    # HuggingFace
    hf_token: str | None = Field(None)
    hf_model_repo: str | None = Field(None)

    # API
    api_host: str = Field("0.0.0.0")
    api_port: int = Field(8000)
    log_level: str = Field("INFO")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Singleton: returns the same object on every import."""
    return Settings()


# Module-level short alias
settings = get_settings()


def load_config(path: str = "configs/config.yaml") -> dict:
    """Reads configs/config.yaml and returns a dict."""
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path.absolute()}")
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)
