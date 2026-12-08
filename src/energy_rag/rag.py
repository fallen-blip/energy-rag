"""Retrieve, build a grounded prompt, generate an answer with numbered citations."""

from __future__ import annotations

from dataclasses import dataclass

from .embed import Embedder
from .llm import LLM, NoLLM
from .store import Hit, VectorStore

SYSTEM_PROMPT = """You answer questions about energy using only the numbered sources you are given.
Cite every fact with its source number in square brackets, like [1] or [2][3].
If the sources do not contain the answer, say that you could not find it in the sources.
Keep answers short: three to six sentences, plain English."""

MIN_SCORE = 0.25  # below this, retrieval found nothing relevant (tune on Saturday with the eval set)


@dataclass
class Answer:
    question: str
    text: str
    hits: list[Hit]
    model: str


def build_prompt(question: str, hits: list[Hit]) -> str:
    blocks = [f"[{i}] {h.title} - {h.section}\nURL: {h.url}\n{h.text}" for i, h in enumerate(hits, start=1)]
    return "Sources:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


def retrieve(question: str, store: VectorStore, embedder: Embedder, k: int, topic: str | None = None) -> list[Hit]:
    qvec = embedder.encode([question])[0]
    return store.search(qvec, k=k, topic=topic)


def answer(
    question: str,
    store: VectorStore,
    embedder: Embedder,
    llm: LLM,
    k: int = 5,
    topic: str | None = None,
) -> Answer:
    hits = retrieve(question, store, embedder, k, topic)
    relevant = [h for h in hits if h.score >= MIN_SCORE]
    if not relevant:
        return Answer(question, "I could not find this in the indexed EIA pages.", hits, llm.name)
    if isinstance(llm, NoLLM):
        best = relevant[0]
        text = f"Most relevant passage [1] ({best.title} - {best.section}):\n{best.text}"
        return Answer(question, text, relevant, llm.name)
    return Answer(question, llm.generate(SYSTEM_PROMPT, build_prompt(question, relevant)), relevant, llm.name)
