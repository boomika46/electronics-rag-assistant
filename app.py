import streamlit as st
from src.pipeline import ElectronicsRAG

st.set_page_config(page_title="Electronics Book Assistant", page_icon="📘", layout="wide")
st.title("📘 Electronics Book Assistant")
st.caption("Answers are grounded only in your local PDF textbooks. Every factual answer must cite textbook title and PDF page.")

@st.cache_resource(show_spinner="Loading local indexes and models…")
def load_rag():
    return ElectronicsRAG()

try:
    rag = load_rag()
except Exception as exc:
    st.error(f"Could not initialize the assistant: {exc}")
    st.info("Install requirements, place PDF textbooks in data/books/, then run: python -m src.ingest")
    st.stop()

with st.sidebar:
    st.header("Settings")
    mode = st.radio("Retrieval method", ["Improved hybrid", "Baseline vector"], index=0)
    top_k = st.slider("Sources to show", 1, 10, 5)
    st.divider()
    st.markdown("**Local data**")
    st.write(f"Indexed chunks: {len(rag.chunks)}")
    st.caption("PDFs are read locally and excluded from Git by .gitignore.")
    if st.button("Rebuild index"):
        st.cache_resource.clear()
        st.info("Run `python -m src.ingest` in your terminal, then refresh this page.")

question = st.chat_input("Ask an electronics question…")
if question:
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching your textbooks and checking the answer…"):
            result = rag.answer(question, mode="hybrid" if mode.startswith("Improved") else "vector", top_k=top_k)
        st.markdown(result["answer"])
        if result.get("calculation"):
            with st.expander("Numerical verification"):
                st.code(result["calculation"])
        st.subheader("Retrieved textbook evidence")
        for i, item in enumerate(result["sources"], 1):
            with st.expander(f"{i}. {item['textbook_title']} — PDF page {item['pdf_page_number']} (score {item['score']:.3f})"):
                st.write(item["text"])
