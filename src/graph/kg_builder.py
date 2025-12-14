import spacy
import networkx as nx
from tqdm import tqdm
import json

class KnowledgeGraphBuilder:
    def __init__(self):
        print("🔧 Loading spaCy model...")
        self.nlp = spacy.load("en_core_web_sm")

    def extract_entities(self, text):
        doc = self.nlp(text)
        return [ent.text for ent in doc.ents]

    def build_graph(self, chunks):
        print("🧠 Building Knowledge Graph...")
        G = nx.Graph()

        for chunk in tqdm(chunks):
            entities = self.extract_entities(chunk)

            for e in entities:
                if e not in G:
                    G.add_node(e, count=0)
                G.nodes[e]['count'] += 1

            for i in range(len(entities)):
                for j in range(i + 1, len(entities)):
                    e1, e2 = entities[i], entities[j]
                    if G.has_edge(e1, e2):
                        G[e1][e2]['weight'] += 1
                    else:
                        G.add_edge(e1, e2, weight=1)

        print(f"📌 KG Summary: {len(G.nodes())} nodes, {len(G.edges())} edges")
        return G

    def save_graph(self, G, path="data/processed/knowledge_graph.json"):
        print("💾 Saving KG...")
        data = nx.readwrite.json_graph.node_link_data(G)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
