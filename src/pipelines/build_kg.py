import json
from src.graph.kg_builder import KnowledgeGraphBuilder

print("📄 Loading chunks...")
with open("data/processed/chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

kg_builder = KnowledgeGraphBuilder()
G = kg_builder.build_graph(chunks)
kg_builder.save_graph(G, "data/processed/knowledge_graph.json")

print("✅ Knowledge Graph saved!")
