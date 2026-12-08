"""Command line: ingest -> index -> ask / eval."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .chunk import chunk_document
from .config import ROOT, load_settings
from .embed import SentenceTransformerEmbedder
from .evaluate import load_questions, run_eval
from .ingest import load_docs, run_ingest
from .llm import get_llm
from .rag import answer
from .store import VectorStore


def cmd_ingest(args, s) -> None:
    run_ingest(s.sources_csv, s.raw_dir, s.docs_path)


def cmd_index(args, s) -> None:
    docs = load_docs(s.docs_path)
    chunks = [c for d in docs for c in chunk_document(d, s.chunk_chars, s.chunk_overlap)]
    embedder = SentenceTransformerEmbedder(s.embed_model)
    vectors = embedder.encode([c.text for c in chunks])
    store = VectorStore(s.db_path, embedder.dim)
    store.reset()
    store.add(chunks, vectors)
    print(f"Indexed {store.stats()} into {s.db_path}")


def cmd_ask(args, s) -> None:
    embedder = SentenceTransformerEmbedder(s.embed_model)
    store = VectorStore(s.db_path, embedder.dim)
    result = answer(args.question, store, embedder, get_llm(s), k=s.top_k, topic=args.topic)
    print(result.text, "\n\nSources:")
    for i, h in enumerate(result.hits, start=1):
        print(f"  [{i}] {h.score:.2f}  {h.title} - {h.section}\n       {h.url}")


def cmd_eval(args, s) -> None:
    embedder = SentenceTransformerEmbedder(s.embed_model)
    store = VectorStore(s.db_path, embedder.dim)
    summary, rows = run_eval(load_questions(Path(args.questions)), store, embedder, k=s.top_k)
    for r in rows:
        mark = f"rank {r.rank}" if r.rank else "MISS  "
        print(f"  {mark:<7} {r.question}")
    print("\n", summary)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="energy-rag", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("ingest", help="download and clean the pages in data/sources.csv")
    sub.add_parser("index", help="chunk, embed and load into DuckDB")
    ask = sub.add_parser("ask", help="ask a question")
    ask.add_argument("question")
    ask.add_argument("--topic", default=None, help="only search one topic, e.g. solar")
    ev = sub.add_parser("eval", help="measure retrieval quality")
    ev.add_argument("--questions", default=str(ROOT / "eval" / "questions.yaml"))
    args = p.parse_args(argv)
    {"ingest": cmd_ingest, "index": cmd_index, "ask": cmd_ask, "eval": cmd_eval}[args.command](args, load_settings())
    return 0


if __name__ == "__main__":
    sys.exit(main())
