from energy_rag.chunk import chunk_text
from energy_rag.evaluate import run_eval
from energy_rag.ingest import parse_html
from energy_rag.llm import NoLLM
from energy_rag.rag import answer, build_prompt, retrieve


def test_chunks_respect_size_and_keep_overlap():
    text = " ".join(f"Sentence number {i} is here." for i in range(60))
    chunks = chunk_text(text, max_chars=200, overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)
    last_sentence = chunks[0].split(". ")[-1]
    assert last_sentence.rstrip(".") in chunks[1]


def test_parse_html_keeps_headings_and_drops_nav():
    html = (
        """<html><head><title>Wind - U.S. Energy Information Administration (EIA)</title></head>
    <body><nav>Menu Home About</nav><main><h1>Wind explained</h1>
    <p>"""
        + "Wind is moving air. " * 40
        + """</p><h2>Turbines</h2><p>Blades turn a rotor.</p></main>
    <footer>Contact us</footer></body></html>"""
    )
    doc = parse_html(html, "https://example.org/wind", "wind")
    assert doc.title == "Wind"
    assert [s.heading for s in doc.sections] == ["Wind explained", "Turbines"]
    assert "Menu" not in " ".join(s.text for s in doc.sections)


def test_sql_retrieval_finds_right_page(store, embedder):
    hits = retrieve("how do photovoltaic solar panels make electricity", store, embedder, k=3)
    assert hits[0].url == "https://example.org/solar"
    assert hits[0].score >= hits[-1].score


def test_topic_filter(store, embedder):
    hits = retrieve("turbines and blades", store, embedder, k=3, topic="coal")
    assert {h.topic for h in hits} == {"coal"}


def test_answer_without_llm_returns_passage(store, embedder):
    result = answer("how is coal moved to power plants by train", store, embedder, NoLLM(), k=3)
    assert "train" in result.text
    assert result.hits[0].topic == "coal"


def test_prompt_numbers_sources(store, embedder):
    hits = retrieve("wind turbines", store, embedder, k=2)
    prompt = build_prompt("What is a wind turbine?", hits)
    assert "[1]" in prompt and "[2]" in prompt and prompt.endswith("What is a wind turbine?")


def test_eval_metrics(store, embedder):
    questions = [
        {"question": "photovoltaic cells sunlight", "expected_url": "https://example.org/solar"},
        {"question": "coal mines underground", "expected_url": "https://example.org/coal"},
    ]
    summary, rows = run_eval(questions, store, embedder, k=3)
    assert summary["hit@3"] == 1.0
    assert summary["mrr"] == 1.0
