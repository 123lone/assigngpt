import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer


class LocalGraphRAG:

    def __init__(
        self,
        chunks,
        entities,
        graph,
        embed_model="all-MiniLM-L6-v2",
        entity_threshold=0.25,
        chunk_threshold=0.15,
        top_k=10,
        pipeline=None
    ):
        self.chunks = chunks
        self.entities = entities
        self.graph = graph
        self.entity_threshold = entity_threshold
        self.chunk_threshold = chunk_threshold
        self.top_k = top_k
        self.pipeline = pipeline

        # -------- LOAD MODEL (ONLY FOR QUERY) -------- #
        self.model = SentenceTransformer(embed_model)

        # -------- LOAD PRECOMPUTED EMBEDDINGS -------- #
        print("📂 Loading precomputed chunk embeddings...")
        self.chunk_embeddings = np.load("data/processed/chunk_emb.npy")
        print(f"✅ Loaded {self.chunk_embeddings.shape[0]} precomputed embeddings.")


    def retrieve(self, query):

        # Encode query ONLY (fast)
        query_vec = self.model.encode([query])

        # Semantic similarity to all chunks
        similarity_scores = cosine_similarity(query_vec, self.chunk_embeddings)[0]

        ranked = sorted(
            list(enumerate(similarity_scores)),
            key=lambda x: x[1],
            reverse=True
        )

        # Take top 30 and re-rank
        candidates = ranked[:30]
        hybrid_scores = []

        for idx, sim in candidates:
            text = self.chunks[idx].lower()
            entity_score = sum(1 for e in self.entities if e.lower() in text)

            # Feedback mechanism
            if self.pipeline and hasattr(self.pipeline, "feedback"):
                if idx in self.pipeline.feedback:
                    sim += self.pipeline.feedback[idx] * 0.3

            final_score = sim * 0.7 + entity_score * 0.3
            hybrid_scores.append((idx, self.chunks[idx], final_score))

        hybrid_scores = sorted(hybrid_scores, key=lambda x: x[2], reverse=True)

        return hybrid_scores[:self.top_k]
