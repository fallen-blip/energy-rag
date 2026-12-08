"""Settings, read from environment variables (see .env.example)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    data_dir: Path = ROOT / "data"
    db_path: Path = ROOT / "data" / "index.duckdb"
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    llm_provider: str = "none"  # none | anthropic | ollama
    anthropic_model: str = "claude-opus-5-5"
    anthropic_effort: str = "low"  # low | medium | high
    ollama_model: str = "llama3.2"
    ollama_url: str = "http://localhost:11434"
    top_k: int = 5
    chunk_chars: int = 1200
    chunk_overlap: int = 200

    @property
    def sources_csv(self) -> Path:
        return self.data_dir / "sources.csv"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def docs_path(self) -> Path:
        return self.data_dir / "processed" / "docs.jsonl"


def load_settings() -> Settings:
    env = os.environ.get
    base = Settings()
    return Settings(
        data_dir=Path(env("DATA_DIR", str(base.data_dir))),
        db_path=Path(env("DB_PATH", str(base.db_path))),
        embed_model=env("EMBED_MODEL", base.embed_model),
        llm_provider=env("LLM_PROVIDER", base.llm_provider).lower(),
        anthropic_model=env("ANTHROPIC_MODEL", base.anthropic_model),
        anthropic_effort=env("ANTHROPIC_EFFORT", base.anthropic_effort),
        ollama_model=env("OLLAMA_MODEL", base.ollama_model),
        ollama_url=env("OLLAMA_URL", base.ollama_url),
        top_k=int(env("TOP_K", str(base.top_k))),
        chunk_chars=int(env("CHUNK_CHARS", str(base.chunk_chars))),
        chunk_overlap=int(env("CHUNK_OVERLAP", str(base.chunk_overlap))),
    )
