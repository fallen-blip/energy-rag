"""Vector store on DuckDB: retrieval is a plain SQL query."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np

from .chunk import Chunk


@dataclass
class Hit:
    chunk_id: str
    url: str
    title: str
    topic: str
    section: str
    text: str
    score: float


class VectorStore:
    def __init__(self, db_path: Path | str, dim: int):
        if str(db_path) != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.con = duckdb.connect(str(db_path))
        self.dim = int(dim)

    def reset(self) -> None:
        self.con.execute("DROP TABLE IF EXISTS chunks")
        self.con.execute(
            f"""
            CREATE TABLE chunks (
                chunk_id  VARCHAR PRIMARY KEY,
                doc_id    VARCHAR,
                url       VARCHAR,
                title     VARCHAR,
                topic     VARCHAR,
                section   VARCHAR,
                text      VARCHAR,
                embedding FLOAT[{self.dim}]
            )
            """
        )

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        rows = [
            (c.chunk_id, c.doc_id, c.url, c.title, c.topic, c.section, c.text, v.astype(np.float32).tolist())
            for c, v in zip(chunks, vectors, strict=True)
        ]
        self.con.executemany("INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)

    def search(self, query_vec: np.ndarray, k: int = 5, topic: str | None = None) -> list[Hit]:
        sql = f"""
            SELECT chunk_id, url, title, topic, section, text,
                   array_cosine_similarity(embedding, ?::FLOAT[{self.dim}]) AS score
            FROM chunks
            WHERE ? IS NULL OR topic = ?
            ORDER BY score DESC
            LIMIT ?
        """
        rows = self.con.execute(sql, [query_vec.astype(np.float32).tolist(), topic, topic, k]).fetchall()
        return [Hit(*r) for r in rows]

    def topics(self) -> list[str]:
        return [r[0] for r in self.con.execute("SELECT DISTINCT topic FROM chunks ORDER BY 1").fetchall()]

    def stats(self) -> dict:
        n_chunks, n_docs = self.con.execute("SELECT count(*), count(DISTINCT doc_id) FROM chunks").fetchone()
        return {"chunks": n_chunks, "documents": n_docs}
