"""Application configuration using pydantic-settings."""

from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    """Global application settings loaded from environment variables."""

    # ChromaDB
    chroma_persist_dir: str = "./chroma_data"
    chroma_collection_name: str = "seo_content"

    # spaCy
    spacy_model: str = "en_core_web_sm"

    # Sentence Transformers
    embedding_model: str = "all-MiniLM-L6-v2"

    # Server
    app_host: str = "0.0.0.0"
    app_port: int = 8001
    app_debug: bool = False

    # Content analysis defaults
    default_min_content_length: int = 300
    default_max_keyword_density: float = 3.0
    default_min_keyword_density: float = 0.5
    default_ideal_title_length: int = 60
    default_ideal_meta_desc_length: int = 155

    # Feature flags
    enable_chromadb: bool = True
    enable_embeddings: bool = True

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "case_sensitive": False,
    }


settings = Settings()
