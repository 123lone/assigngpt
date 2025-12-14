# AmbedkarGPT — Semantic RAG with Knowledge Graph

AmbedkarGPT is a **Semantic Retrieval-Augmented Generation (RAG)** system built on the writings of **Dr. B. R. Ambedkar**.
It combines **vector-based semantic search**, **knowledge graph grounding**, and an **interactive UI** to deliver accurate and explainable answers.

The system is inspired by the **SemRAG research paper** and focuses on practical performance, clarity, and explainability.

---

## ✨ Features

* Semantic chunk retrieval using sentence embeddings
* Precomputed embeddings for fast inference
* Hybrid **Local + Global** retrieval strategy
* Knowledge-graph–aware context grounding
* Query-centric concept graph visualization
* Streamlit-based interactive UI

---

## 🧠 Architecture Overview

### 1. Preprocessing

* PDF → semantic chunks
* Chunk embeddings precomputed and cached
* Knowledge graph constructed from extracted concepts

### 2. Retrieval

* **Local Retrieval**

  * Vector similarity search over chunks
  * Score normalization and ranking
* **Global Retrieval**

  * Triggered only for complex or analytical questions
  * Graph-aware context expansion

### 3. Answer Generation

* Combines top-ranked local and global chunks
* Generates final answer via LLM

### 4. Visualization

* Question-centered concept graph
* Minimal, readable layout for interpretability

---

## 📁 Project Structure

```
ambedkargpt/
├── src/
│   ├── pipelines/
│   │   ├── rag_pipeline.py
│   │   └── precompute_embeddings.py
│   ├── retrieval/
│   │   ├── local_search.py
│   │   └── global_search.py
│   ├── llm/
│   │   └── answer_generator.py
│
├── ui/
│   └── app.py
│
├── data/
│   └── processed/
│       ├── chunks.json
│       ├── knowledge_graph.json
│       └── chunk_emb.npy
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 🚀 Setup Instructions

### 1. Create virtual environment

```bash
python -m venv venv
venv\Scripts\activate   # Windows
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Generate embeddings (one-time)

```bash
python src/pipelines/precompute_embeddings.py
```

### 4. Run the application

```bash
streamlit run ui/app.py
```

---

## 📊 Example Questions

* What was Ambedkar’s view on the caste system?
* How did Ambedkar define social democracy?
* What factors contributed to caste rigidity?
* Compare Ambedkar’s views on caste and class.
* What is the relationship between caste and religion according to Ambedkar?

---

## 🛠 Tech Stack

* Python 3.11
* Sentence Transformers (MiniLM)
* NumPy
* NetworkX
* FAISS / cosine similarity
* Streamlit
* PyVis

---

## ⚡ Performance Optimizations

* Precomputed embeddings
* Query embedding computed once per request
* Conditional global retrieval
* Indexed knowledge graph lookups
* Limited graph nodes for clarity and speed

---

## ⚠️ Notes

* `chunk_emb.npy` is generated locally and may be excluded from version control
* Graph visualization is intentionally minimal to avoid clutter
* Focus is on explainability rather than exhaustive graph coverage

---

## 👤 Author

**Atharva Rane**
Final Year Engineering Student (Graduating 2026)
Interests: AI systems, RAG pipelines, applied machine learning

---

## 📌 Summary

This project demonstrates:

* End-to-end RAG system design
* Knowledge graph integration
* Performance-aware engineering
* Explainable AI through visualization
