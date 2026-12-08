"""Retrieval evaluation: does the right EIA page show up in the top-k results?

Metrics:
  hit@k  share of questions where the expected page is among the top k chunks
  MRR    mean reciprocal rank of the first chunk from the expected page
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from .embed import Embedder
from .rag import retrieve
from .store import VectorStore


@dataclass
class EvalRow:
    question: str
    expected_url: str
    rank: int | None  # 1-based rank of the first matching chunk, None if missed


def load_questions(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)["questions"]


def run_eval(questions: list[dict], store: VectorStore, embedder: Embedder, k: int = 5) -> tuple[dict, list[EvalRow]]:
    rows: list[EvalRow] = []
    for q in questions:
        hits = retrieve(q["question"], store, embedder, k)
        urls = [h.url for h in hits]
        rank = urls.index(q["expected_url"]) + 1 if q["expected_url"] in urls else None
        rows.append(EvalRow(q["question"], q["expected_url"], rank))
    n = max(len(rows), 1)
    summary = {
        "questions": len(rows),
        f"hit@{k}": round(sum(r.rank is not None for r in rows) / n, 3),
        "hit@1": round(sum(r.rank == 1 for r in rows) / n, 3),
        "mrr": round(sum(1 / r.rank for r in rows if r.rank) / n, 3),
    }
    return summary, rows
