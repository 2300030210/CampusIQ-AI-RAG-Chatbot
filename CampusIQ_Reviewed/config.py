"""Application configuration."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
VECTOR_STORE_DIR = ROOT_DIR / "vector_store"
ASSETS_DIR = ROOT_DIR / "assets"

load_dotenv(ROOT_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    llm_provider: str = "groq"
    groq_model: str = "openai/gpt-oss-20b"
    ollama_model: str = "llama3.2:3b"
    ollama_base_url: str = "http://localhost:11434"
    retrieval_method: str = "semantic"
    top_k: int = 5
    similarity_threshold: float = 0.35
    temperature: float = 0.1
    max_output_tokens: int = 700
    show_sources: bool = True
    show_scores: bool = True
    debug_mode: bool = False


def get_settings() -> Settings:
    return Settings(
        llm_provider=os.getenv("LLM_PROVIDER", "groq"),
        groq_model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
        ollama_model=os.getenv("OLLAMA_MODEL", "llama3.2:3b"),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    )
