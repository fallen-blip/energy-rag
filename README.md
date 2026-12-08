# ⚡ Energy RAG

[![CI](https://github.com/fallen-blip/energy-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/fallen-blip/energy-rag/actions/workflows/ci.yml)
[![Pipeline](https://github.com/fallen-blip/energy-rag/actions/workflows/pipeline.yml/badge.svg)](https://github.com/fallen-blip/energy-rag/actions/workflows/pipeline.yml)

Ask plain-English questions about energy and get short answers with citations, grounded in the U.S. Energy Information Administration's public-domain [Energy Explained](https://www.eia.gov/energyexplained/) pages.

Built as a small, end-to-end retrieval-augmented generation (RAG) project: scraping and cleaning, chunking, local embeddings, **vector search written in SQL on DuckDB**, a pluggable LLM, a Streamlit UI, and a **retrieval eval** that measures whether the right page comes back.

```text
$ energy-rag ask "How does a photovoltaic cell make electricity?"
Most relevant passage [1] (Photovoltaics and electricity - Photovoltaic cells):
A photovoltaic (PV) cell, commonly called a solar cell, is a nonmechanical device that
converts sunlight directly into electricity. ...

Sources:
  [1] 0.78  Photovoltaics and electricity - Photovoltaic cells
  [2] 0.72  Solar explained - Solar photovoltaic systems
  [3] 0.72  Photovoltaics and electricity - The flow of electricity in a solar cell
```

## What it shows

| Area | How |
|---|---|
| Data engineering | Polite scraper (robots.txt, rate limit, cache), HTML cleaning into heading-aware sections, JSONL staging |
| SQL | Vectors stored as `FLOAT[384]` in DuckDB; retrieval is one query with `array_cosine_similarity` and an optional topic filter |
| GenAI | Grounded prompt with numbered sources, refusal when sources don't cover the question, swappable LLM (none / Ollama / any OpenAI-compatible API) |
| Quality | Retrieval eval (hit@k, MRR) over a hand-written question set, unit tests, lint, and two GitHub Actions workflows: fast offline tests, and the full pipeline on live EIA pages |

## How it works

```mermaid
flowchart LR
    A[sources.csv<br/>EIA URLs] --> B[ingest<br/>fetch + clean]
    B --> C[docs.jsonl]
    C --> D[chunk<br/>~1,200 chars, overlap]
    D --> E[embed<br/>all-MiniLM-L6-v2]
    E --> F[(DuckDB<br/>chunks + vectors)]
    Q[question] --> G[embed]
    G --> H[SQL top-k<br/>cosine similarity]
    F --> H
    H --> I[prompt with<br/>numbered sources]
    I --> J[LLM]
    J --> K[answer + citations]
```

Retrieval is plain SQL:

```sql
SELECT chunk_id, url, title, section, text,
       array_cosine_similarity(embedding, ?::FLOAT[384]) AS score
FROM chunks
WHERE ? IS NULL OR topic = ?
ORDER BY score DESC
LIMIT 5;
```

## Quickstart

```bash
git clone https://github.com/fallen-blip/energy-rag.git
cd energy-rag
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[embed,app,dev]"

energy-rag ingest      # download and clean 51 EIA pages (cached in data/raw)
energy-rag index       # chunk, embed, load into data/index.duckdb
energy-rag ask "How does a photovoltaic cell make electricity?"
energy-rag eval        # retrieval quality on eval/questions.yaml
streamlit run app/streamlit_app.py
```

By default answers are **retrieval only** (free, no API key): you get the best matching passage and its sources. To have a model write the answer, copy `.env.example` to `.env` and set `LLM_PROVIDER`:

- `ollama`: free local model. Install [Ollama](https://ollama.com), then `ollama pull llama3.2`.
- `openai`: any OpenAI-compatible chat API (OpenAI, Groq, GitHub Models, or a local vLLM / LM Studio server). Set `LLM_BASE_URL`, `LLM_MODEL` and `LLM_API_KEY`. Hosted APIs bill by usage.

## Evaluation

`eval/questions.yaml` holds questions, each paired with the EIA page that should answer it. `energy-rag eval` reports:

- **hit@k**: share of questions where the expected page is in the top k chunks
- **MRR**: mean reciprocal rank of the first chunk from the expected page

| Setup | Pages | Chunks | Questions | hit@1 | hit@5 | MRR |
|---|---|---|---|---|---|---|
| all-MiniLM-L6-v2, 1,200-char chunks, top 5 | 51 | 353 | 20 | 0.95 | 1.00 | 0.97 |

From the [Pipeline workflow](https://github.com/fallen-blip/energy-rag/actions/workflows/pipeline.yml), which runs ingest, index and eval on every change.

These questions mostly paraphrase page titles, so this is an easy set: it proves the pipeline works end to end, not that retrieval is hard to beat. The one miss at rank 1 (grid batteries and pumped storage, found at rank 3) is the kind of question where several long pages overlap. The next step is a harder set written from page content, then comparing chunk sizes and hybrid search against it.

## Project layout

```
src/energy_rag/
  ingest.py     fetch (robots-aware, cached) and clean pages into sections
  chunk.py      sentence-packed, overlapping, heading-prefixed chunks
  embed.py      sentence-transformers embedder (+ a hashing embedder for tests)
  store.py      DuckDB vector store, SQL retrieval
  llm.py        none / Ollama / OpenAI-compatible backends
  rag.py        retrieve -> grounded prompt -> answer with citations
  evaluate.py   hit@k and MRR
  cli.py        energy-rag ingest | index | ask | eval
app/streamlit_app.py
eval/questions.yaml
tests/          run offline in CI, no model downloads
```

## Design choices

- **DuckDB over a dedicated vector DB.** At a few thousand chunks, exact cosine search in SQL is fast, needs no server, and makes filtering by metadata a `WHERE` clause.
- **Local embeddings.** all-MiniLM-L6-v2 (384-d) runs on a laptop CPU, so indexing costs nothing.
- **Heading-prefixed chunks.** Each chunk starts with `Page > Section`, so a retrieved passage keeps its context.
- **Honest answers.** Below a similarity threshold the app says it can't find the answer instead of guessing.

## Roadmap

- Harder eval set written from page content, not titles
- Hybrid search: add BM25 keyword scores (DuckDB full-text search) and compare on the eval
- Answer-level eval: check citations point to the expected page
- Add EIA *Today in Energy* articles for more recent analysis
- Dockerfile for one-command run
- Screenshot of the Streamlit app

## Data and licence

Source content: U.S. Energy Information Administration, *Energy Explained* (pages retrieved December 2026). EIA states that U.S. government publications are in the public domain; see [EIA copyrights and reuse](https://www.eia.gov/about/copyrights_reuse.php). Raw pages are not committed; run `energy-rag ingest` to fetch them. This project is not affiliated with or endorsed by EIA.

Code: MIT, see [LICENSE](LICENSE).
