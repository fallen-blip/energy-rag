"""Streamlit UI: streamlit run app/streamlit_app.py"""

import streamlit as st

from energy_rag.config import load_settings
from energy_rag.embed import SentenceTransformerEmbedder
from energy_rag.llm import get_llm
from energy_rag.rag import answer
from energy_rag.store import VectorStore

settings = load_settings()


@st.cache_resource
def load():
    embedder = SentenceTransformerEmbedder(settings.embed_model)
    return embedder, VectorStore(settings.db_path, embedder.dim), get_llm(settings)


embedder, store, llm = load()

st.set_page_config(page_title="Energy RAG", page_icon="⚡")
st.title("⚡ Ask the EIA Energy Explained pages")
st.caption(f"{store.stats()['documents']} public-domain pages indexed · answers by {llm.name}")

topic = st.selectbox("Topic", ["all"] + store.topics())
question = st.text_input("Question", placeholder="Why do electricity prices vary across the day?")

if question:
    with st.spinner("Searching..."):
        result = answer(question, store, embedder, llm, k=settings.top_k, topic=None if topic == "all" else topic)
    st.markdown(result.text)
    st.subheader("Sources")
    for i, h in enumerate(result.hits, start=1):
        with st.expander(f"[{i}] {h.title} - {h.section}  (score {h.score:.2f})"):
            st.write(h.text)
            st.markdown(f"[Open on eia.gov]({h.url})")

st.divider()
st.caption("Source: U.S. Energy Information Administration, Energy Explained. Public domain.")
