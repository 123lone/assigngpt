from src.chunking.semantic_chunker import SemanticChunker
import json

pdf_path = "data/raw/processed/Ambedkar_book.pdf"

chunker = SemanticChunker()
chunks = chunker.chunk_pdf(pdf_path)

print(f"Total Chunks: {len(chunks)}")

with open("data/processed/chunks.json", "w", encoding="utf-8") as f:
    json.dump(chunks, f, indent=2, ensure_ascii=False)
