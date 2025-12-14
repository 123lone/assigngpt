import json
import re
import math
import numpy as np
import networkx as nx
from collections import defaultdict

from src.retrieval.local_search import LocalGraphRAG
from src.retrieval.global_search import GlobalGraphRAG
from src.llm.answer_generator import AnswerGenerator
from sentence_transformers import SentenceTransformer


class RAGPipeline:
    def __init__(self):
        print("⚙️ Initializing RAG Pipeline...")

        # -------- LOAD + NORMALIZE CHUNKS --------
        with open("data/processed/chunks.json", "r", encoding="utf-8") as f:
            raw_chunks = json.load(f)

        self.chunks = []
        for c in raw_chunks:
            if isinstance(c, dict) and "text" in c:
                self.chunks.append(c)
            elif isinstance(c, dict):
                self.chunks.append({"text": next(iter(c.values()))})
            else:
                self.chunks.append({"text": str(c)})

        self.feedback = {}

        # -------- LOAD GRAPH --------
        with open("data/processed/knowledge_graph.json", "r", encoding="utf-8") as f:
            kg = json.load(f)
            self.graph = nx.readwrite.json_graph.node_link_graph(kg)

        self.graph_adj = {
            n: set(self.graph.neighbors(n))
            for n in self.graph.nodes()
        }

        # -------- LOAD EMBEDDINGS --------
        self.chunk_emb = np.load("data/processed/chunk_emb.npy").astype("float32")

        if len(self.chunk_emb) != len(self.chunks):
            raise RuntimeError("chunk_emb and chunks size mismatch")

        # -------- EMBEDDING MODEL --------
        self.embed_model = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2",
            backend="onnx"
        )

        # -------- RAG MODULES --------
        self.local_rag = LocalGraphRAG(
            chunks=self.chunks,
            entities=[],
            graph=self.graph,
            top_k=7,
            pipeline=self,
            embed_model=self.embed_model,
            precomputed_embeddings=self.chunk_emb
        )

        # ⚠️ GlobalGraphRAG uses STRING query only
        self.global_rag = GlobalGraphRAG(
            graph=self.graph,
            chunks=self.chunks
        )

        self.answer_gen = AnswerGenerator()

        print("✅ Pipeline ready")

    # ------------------------------------------------
    def _needs_global(self, query):
        return len(query.split()) > 6 or any(
            k in query.lower()
            for k in ("compare", "impact", "relationship", "influence")
        )

    def _expand_query(self, query):
        words = re.findall(r"[A-Za-z]{4,}", query.lower())
        return query + " " + " ".join(words[:4])

    def _normalize_scores(self, results):
        if not results:
            return results

        scores = np.array([s for _, _, s in results])
        scores = np.exp(scores - scores.max())
        scores /= scores.sum() + 1e-9

        return [
            (idx, text, float(scores[i]))
            for i, (idx, text, _) in enumerate(results)
        ]

    def _extract_entities(self, text):
        return re.findall(r"[A-Za-z]{5,}", text)[:3]

    def extract_subgraph(self, local_chunks, global_chunks):
        G = nx.Graph()
        G.add_node("QUERY", x=0, y=0, size=30, color="#FF6B6B")

        scores = defaultdict(float)

        for _, text, s in local_chunks[:5]:
            for e in self._extract_entities(text):
                scores[e] += s * 1.3

        for _, text, s in global_chunks[:3]:
            for e in self._extract_entities(text):
                scores[e] += s * 0.8

        top = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:10]
        r = 260

        for i, (e, sc) in enumerate(top):
            ang = 2 * math.pi * i / max(len(top), 1)
            x, y = r * math.cos(ang), r * math.sin(ang)
            G.add_node(e, x=x, y=y, size=15 + sc * 20, color="#3498DB")
            G.add_edge("QUERY", e)

        return G

    # ------------------------------------------------
    def ask(self, query):
        expanded = self._expand_query(query)

        # LOCAL → embeddings
        qvec = self.embed_model.encode(
            [expanded], convert_to_numpy=True
        ).astype("float32")

        local = self._normalize_scores(
            self.local_rag.retrieve(qvec)
        )[:7]

        # GLOBAL → STRING QUERY
        global_res = self.global_rag.global_search(query)
        global_res = self._normalize_scores(global_res)
        global_res = global_res[:4] if self._needs_global(query) else global_res[:2]

        answer = self.answer_gen.answer(
            query=query,
            local_chunks=local,
            global_chunks=global_res
        )

        graph = self.extract_subgraph(local, global_res)

        return answer, local, global_res, graph
