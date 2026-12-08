import pytest

from energy_rag.chunk import chunk_document
from energy_rag.embed import HashingEmbedder
from energy_rag.ingest import Document, Section
from energy_rag.store import VectorStore

DOCS = [
    Document(
        "solar01",
        "https://example.org/solar",
        "Solar explained",
        "solar",
        "2026-12-05",
        [
            Section(
                "Photovoltaics",
                "Photovoltaic cells convert sunlight directly into electricity. "
                "Solar panels are made of many photovoltaic cells.",
            )
        ],
    ),
    Document(
        "wind01",
        "https://example.org/wind",
        "Wind explained",
        "wind",
        "2026-12-05",
        [
            Section(
                "Wind turbines",
                "Wind turbines use blades to turn a rotor and a generator. "
                "Most utility-scale wind turbines are horizontal-axis turbines.",
            )
        ],
    ),
    Document(
        "coal01",
        "https://example.org/coal",
        "Coal explained",
        "coal",
        "2026-12-05",
        [
            Section(
                "Coal mining",
                "Coal is mined in surface mines and underground mines. "
                "Most coal is moved by train from the mine to power plants.",
            )
        ],
    ),
]


@pytest.fixture
def embedder():
    return HashingEmbedder(dim=128)


@pytest.fixture
def store(embedder):
    s = VectorStore(":memory:", embedder.dim)
    s.reset()
    chunks = [c for d in DOCS for c in chunk_document(d, 400, 50)]
    s.add(chunks, embedder.encode([c.text for c in chunks]))
    return s
