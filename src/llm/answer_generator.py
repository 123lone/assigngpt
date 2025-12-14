from src.llm.ollama_client import OllamaClient


class AnswerGenerator:
    def __init__(self, model="llama3.1"):
        self.llm = OllamaClient(model)

    def build_prompt(self, query, local_chunks, global_chunks):
        local_text = "\n".join(
            [f"[Local {i}]: {t}" for i, t, _ in local_chunks]
        )

        global_text = "\n".join(
            [f"[Global {i}]: {t}" for i, t, _ in global_chunks]
        )

        return f"""
You are AmbedkarGPT, an academic research assistant.

Answer ONLY using the context below.
Write a detailed explanation (8–10 sentences).
Cite evidence like (Local 2), (Global 1).
Do NOT use outside knowledge.

QUESTION:
{query}

LOCAL CONTEXT:
{local_text}

GLOBAL CONTEXT:
{global_text}

ANSWER:
"""

    def answer(self, query, local_chunks, global_chunks):
        prompt = self.build_prompt(query, local_chunks, global_chunks)
        return self.llm.generate(prompt)
