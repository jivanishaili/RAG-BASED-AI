import os
from typing import List
import numpy as np

class EmbeddingClient:
    """
    Client for generating text embeddings using local models or API providers.
    Supports lazy loading of dependencies to avoid unnecessary package requirements.
    """
    def __init__(self, method: str = "local", api_key: str = None):
        """
        method: 'local', 'gemini', or 'openai'
        """
        self.method = method.lower()
        self.api_key = api_key
        self._local_model = None

        if self.method not in ["local", "gemini", "openai"]:
            print(f"Warning: Unknown embedding method '{method}'. Falling back to local.")
            self.method = "local"

    def _get_local_model(self):
        """Lazy loads sentence-transformers model."""
        if self._local_model is None:
            try:
                from sentence_transformers import SentenceTransformer
                # Using a very lightweight and popular 384-dimensional model
                self._local_model = SentenceTransformer('all-MiniLM-L6-v2')
            except ImportError:
                raise ImportError(
                    "sentence-transformers is not installed. "
                    "Run 'pip install sentence-transformers' for local embeddings, "
                    "or change the configuration to use 'gemini' or 'openai' embeddings."
                )
        return self._local_model

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Generates list of embeddings for list of texts."""
        if not texts:
            return []

        if self.method == "local":
            model = self._get_local_model()
            embeddings = model.encode(texts, convert_to_numpy=True)
            return embeddings.tolist()

        elif self.method == "gemini":
            if not self.api_key:
                self.api_key = os.getenv("GEMINI_API_KEY")
            if not self.api_key:
                raise ValueError("GEMINI_API_KEY is not set. Cannot generate Gemini embeddings.")
            
            try:
                import google.generativeai as genai
                genai.configure(api_key=self.api_key)
                
                # Gemini text-embedding-004 is the standard embedding model
                embeddings = []
                # Process in batches to avoid API limits
                for i in range(0, len(texts), 100):
                    batch = texts[i:i+100]
                    result = genai.embed_content(
                        model="models/text-embedding-004",
                        content=batch,
                        task_type="retrieval_document"
                    )
                    embeddings.extend(result['embedding'])
                return embeddings
            except Exception as e:
                raise RuntimeError(f"Error calling Gemini Embedding API: {e}")

        elif self.method == "openai":
            if not self.api_key:
                self.api_key = os.getenv("OPENAI_API_KEY")
            if not self.api_key:
                raise ValueError("OPENAI_API_KEY is not set. Cannot generate OpenAI embeddings.")
            
            try:
                from openai import OpenAI
                client = OpenAI(api_key=self.api_key)
                
                response = client.embeddings.create(
                    input=texts,
                    model="text-embedding-3-small"
                )
                return [data.embedding for data in response.data]
            except Exception as e:
                raise RuntimeError(f"Error calling OpenAI Embedding API: {e}")

    def embed_query(self, query: str) -> List[float]:
        """Generates an embedding for a single query string."""
        embeddings = self.embed_texts([query])
        return embeddings[0] if embeddings else []

    def get_dimension(self) -> int:
        """Returns the vector size (dimension) of the chosen model."""
        if self.method == "local":
            return 384  # all-MiniLM-L6-v2 dimension
        elif self.method == "gemini":
            return 768  # text-embedding-004 dimension
        elif self.method == "openai":
            return 1536  # text-embedding-3-small dimension
        return 384
