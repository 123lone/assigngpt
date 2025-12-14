import json
import networkx as nx
from community import community_louvain   # python-louvain
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


class CommunityDetector:
    def __init__(self, embed_model="sentence-transformers/all-MiniLM-L6-v2"):
        print("🔢 Loading embedding model...")
        self.model = SentenceTransformer(embed_model)

        print("🧠 Loading Knowledge Graph...")
        with open("data/processed/knowledge_graph.json", "r", encoding="utf-8") as f:
            self.kg_json = json.load(f)

        # Convert back to graph
        self.G = nx.readwrite.json_graph.node_link_graph(self.kg_json)

    def detect_communities(self):
        print("🔍 Running Louvain Community Detection...")
        partitions = community_louvain.best_partition(self.G)

        # group nodes by community ID
        communities = {}
        for node, comm_id in partitions.items():
            communities.setdefault(comm_id, []).append(node)

        print(f"📌 Found {len(communities)} communities.")
        return communities

    def summarize_communities(self, communities):
        """
        Simple summary = join node names.
        (Later we'll replace with Llama3 summarization.)
        """
        summaries = {}
        for cid, nodes in communities.items():
            summaries[cid] = " ".join(nodes)
        return summaries

    def embed_summary(self, text):
        return self.model.encode([text])[0]

    def select_top_communities(self, query, community_summaries, top_k=3):
        query_vec = self.embed_summary(query)
        scores = []

        for cid, summary in community_summaries.items():
            vec = self.embed_summary(summary)
            sim = cosine_similarity([query_vec], [vec])[0][0]
            scores.append((cid, sim))

        scores = sorted(scores, key=lambda x: x[1], reverse=True)
        return scores[:top_k]
