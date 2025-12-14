import re
import numpy as np
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
from sklearn.metrics.pairwise import cosine_similarity


class SemanticChunker:
    def __init__(self,
                 max_chunk_tokens=512,
                 sentence_embed_model="sentence-transformers/all-MiniLM-L6-v2",
                 similarity_threshold=0.65):
        
        self.model = SentenceTransformer(sentence_embed_model)
        self.max_chunk_tokens = max_chunk_tokens
        self.similarity_threshold = similarity_threshold

    # -----------------------------
    # STEP 1: Extract text from PDF
    # -----------------------------
    def load_pdf(self, pdf_path):
        reader = PdfReader(pdf_path)
        pages = []
        for page in reader.pages:
            text = page.extract_text() or ""
            pages.append(text)
        return "\n".join(pages)

    # -----------------------------
    # STEP 2: Clean + split into sentences
    # -----------------------------
    def split_into_sentences(self, text):
        text = text.replace("\n", " ")
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if len(s.strip()) > 0]

    # -----------------------------
    # STEP 3: Embed sentences
    # -----------------------------
    def embed_sentences(self, sentences):
        return self.model.encode(sentences, show_progress_bar=True)

    # -----------------------------
    # STEP 4: Merge similar sentences into chunks
    # -----------------------------
    def create_semantic_chunks(self, sentences, embeddings):
        chunks = []
        current_chunk = sentences[0]
        current_tokens = len(current_chunk.split(" "))

        for i in range(1, len(sentences)):
            sim = cosine_similarity(
                [embeddings[i]], 
                [embeddings[i - 1]]
            )[0][0]

            if sim > self.similarity_threshold and current_tokens < self.max_chunk_tokens:
                current_chunk += " " + sentences[i]
                current_tokens += len(sentences[i].split(" "))
            else:
                chunks.append(current_chunk)
                current_chunk = sentences[i]
                current_tokens = len(sentences[i].split(" "))

        chunks.append(current_chunk)
        return chunks

    # -----------------------------
    # Full pipeline
    # -----------------------------
    def chunk_pdf(self, pdf_path):
        print("📄 Loading PDF...")
        text = self.load_pdf(pdf_path)

        print("✂️ Splitting into sentences...")
        sentences = self.split_into_sentences(text)

        print("🔢 Embedding sentences...")
        embeddings = self.embed_sentences(sentences)

        print("🧩 Creating semantic chunks...")
        chunks = self.create_semantic_chunks(sentences, embeddings)

        return chunks
