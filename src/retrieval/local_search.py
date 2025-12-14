import numpy as np


class LocalGraphRAG:
    def __init__(
        self,
        chunks,
        entities,
        graph,
        top_k,
        pipeline,
        embed_model,
        precomputed_embeddings
    ):
        self.chunks = chunks
        self.top_k = top_k
        self.pipeline = pipeline

        if precomputed_embeddings is None:
            raise ValueError("precomputed_embeddings is None")

        self.chunk_embeddings = precomputed_embeddings.astype("float32")

        if len(self.chunk_embeddings) != len(self.chunks):
            raise ValueError(
                f"Embeddings ({len(self.chunk_embeddings)}) "
                f"!= chunks ({len(self.chunks)})"
            )

    def retrieve(self, query_vec):
        sims = np.dot(self.chunk_embeddings, query_vec[0])
        top_idx = sims.argsort()[-self.top_k:][::-1]

        results = []
        for idx in top_idx:
            score = float(sims[idx])
            text = self.chunks[idx]["text"]

            if idx in self.pipeline.feedback:
                score *= 1.1

            results.append((idx, text, score))

        return results
