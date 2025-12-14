import os
import json
import numpy as np
from sentence_transformers import SentenceTransformer

# -------- LOAD CHUNKS -------- #
with open("data/processed/chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

print(f"Loaded {len(chunks)} chunks.")

# chunks.json is a list of strings → use directly
texts = chunks

# -------- LOAD MODEL -------- #
print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

# -------- GENERATE EMBEDDINGS -------- #
print("Encoding chunks... (This may take 1–2 minutes)")
embeddings = model.encode(
    texts,
    batch_size=32,
    show_progress_bar=True,
    convert_to_numpy=True
)

# -------- SAVE EMBEDDINGS -------- #
os.makedirs("data/processed", exist_ok=True)
np.save("data/processed/chunk_emb.npy", embeddings)

print("✅ Saved embeddings to data/processed/chunk_emb.npy")
