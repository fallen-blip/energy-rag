"""Split documents into overlapping, heading-aware chunks."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .ingest import Document

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    url: str
    title: str
    topic: str
    section: str
    text: str


def _split_sentences(text: str) -> list[str]:
    return [s for s in _SENTENCE_END.split(text) if s.strip()]


def chunk_text(text: str, max_chars: int, overlap: int) -> list[str]:
    """Pack whole sentences into chunks of up to max_chars, carrying ~overlap chars forward."""
    if max_chars <= overlap:
        raise ValueError("max_chars must be larger than overlap")
    chunks: list[str] = []
    current: list[str] = []
    for sentence in _split_sentences(text):
        if len(sentence) > max_chars:  # very long sentence: hard split
            for i in range(0, len(sentence), max_chars - overlap):
                chunks.append(sentence[i : i + max_chars])
            current = []
            continue
        if current and len(" ".join(current + [sentence])) > max_chars:
            chunks.append(" ".join(current))
            tail: list[str] = []
            for s in reversed(current):  # keep the last sentences as overlap
                if len(" ".join([s] + tail)) > overlap:
                    break
                tail.insert(0, s)
            current = tail
        current.append(sentence)
    if current:
        chunks.append(" ".join(current))
    return chunks


def chunk_document(doc: Document, max_chars: int = 1200, overlap: int = 200) -> list[Chunk]:
    out: list[Chunk] = []
    for s_idx, section in enumerate(doc.sections):
        for c_idx, text in enumerate(chunk_text(section.text, max_chars, overlap)):
            out.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}-{s_idx:02d}-{c_idx:02d}",
                    doc_id=doc.doc_id,
                    url=doc.url,
                    title=doc.title,
                    topic=doc.topic,
                    section=section.heading,
                    # Prefix the heading so a chunk keeps its context when retrieved alone.
                    text=f"{doc.title} > {section.heading}\n{text}",
                )
            )
    return out
