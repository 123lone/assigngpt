import requests
import json

class OllamaClient:
    def __init__(self, model="llama3.1"):
        self.model = model
        self.url = "http://localhost:11434/api/generate"

    def generate(self, prompt):
        """
        Calls Ollama API with a prompt and returns the generated text.
        """
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False
        }

        response = requests.post(self.url, json=payload)
        response.raise_for_status()

        data = response.json()
        return data.get("response", "")
