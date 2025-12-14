import re
from collections import defaultdict


class GlobalGraphRAG:
    def __init__(self, graph, chunks):
        self.graph = graph
        self.chunks = chunks

    def _match_entities(self, query: str):
        tokens = re.findall(r"[a-zA-Z]{4,}", query.lower())
        return [n for n in self.graph.nodes() if isinstance(n, str) and n.lower() in tokens]

    def global_search(self, query: str):
        start_nodes = self._match_entities(query)
        results = []

        for i, chunk in enumerate(self.chunks):
            text = chunk["text"]
            score = 0.0
            for node in start_nodes:
                if node.lower() in text.lower():
                    score += 1.0
            if score > 0:
                results.append((i, text, score))

        return results
