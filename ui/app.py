import sys
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(ROOT)

import streamlit as st
from src.pipelines.rag_pipeline import RAGPipeline


@st.cache_resource
def load_rag():
    return RAGPipeline()


rag = load_rag()

st.set_page_config(page_title="AmbedkarGPT", layout="wide")
st.title("📘 AmbedkarGPT — SemRAG Q&A System")

query = st.text_input("Ask a question about Ambedkar's works:")

if st.button("Generate Answer"):
    if not query.strip():
        st.warning("Enter a question.")
    else:
        with st.spinner("Processing..."):
            answer, local_chunks, global_chunks, subgraph = rag.ask(query)

        st.subheader("🧠 Final Answer")
        st.write(answer)

        st.subheader("📌 Concept Graph")
        try:
            from pyvis.network import Network

            net = Network(
                height="550px",
                width="100%",
                bgcolor="#1e1e1e",
                font_color="white",
                directed=False
            )

            # disable chaotic physics
            net.barnes_hut(gravity=-50000, central_gravity=0.3)
            net.toggle_physics(False)

            net.from_nx(subgraph)

            path = "data/processed/subgraph.html"
            net.save_graph(path)

            with open(path, "r", encoding="utf-8") as f:
                html = f.read()
            st.components.v1.html(html, height=550, scrolling=False)

        except Exception as e:
            st.error(f"Graph error: {e}")

        with st.expander("🔍 Local Chunks"):
            for idx, text, score in local_chunks:
                st.write(f"**[{idx}] score={score:.3f}**")
                st.write(text[:400] + "...")

        with st.expander("🌍 Global Chunks"):
            for idx, text, score in global_chunks:
                st.write(f"**[{idx}] score={score:.3f}**")
                st.write(text[:400] + "...")
