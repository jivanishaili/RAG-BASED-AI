import os
from typing import List, Dict, Any, Tuple
from doc_loader import process_document
from embeddings import EmbeddingClient
from vector_store import VectorStore
from llm_client import LLMClient

class RAGEngine:
    """
    Orchestrates the entire RAG pipeline:
    Document loading -> Text Chunking -> Vector Embedding -> SQLite Store -> Retrieval -> LLM Generation.
    """
    def __init__(
        self, 
        embedding_method: str = "local", 
        llm_provider: str = "gemini",
        db_path: str = "vector_store.db",
        embedding_api_key: str = None,
        llm_api_key: str = None
    ):
        # Initialize Embeddings
        self.embedding_client = EmbeddingClient(method=embedding_method, api_key=embedding_api_key)
        
        # Initialize Vector Database
        self.vector_store = VectorStore(db_path=db_path)
        
        # Initialize LLM Client
        self.llm_client = LLMClient(provider=llm_provider, api_key=llm_api_key)

    def ingest_file(self, file_path: str, chunk_size: int = 600, chunk_overlap: int = 100) -> bool:
        """
        Parses a document, computes vector embeddings, and stores it in the database.
        """
        filename = os.path.basename(file_path)
        
        # 1. Process document into chunks
        chunks = process_document(file_path, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        if not chunks:
            print(f"No text extracted or document empty: {filename}")
            return False
            
        # 2. Extract texts to compute embeddings
        texts = [chunk["text"] for chunk in chunks]
        
        # 3. Generate embeddings (either locally or via API)
        try:
            embeddings = self.embedding_client.embed_texts(texts)
        except Exception as e:
            print(f"Error generating embeddings during ingestion of {filename}: {e}")
            return False

        # 4. Save to Vector Store
        try:
            self.vector_store.add_document(filename, chunks, embeddings)
            return True
        except Exception as e:
            print(f"Error saving {filename} to Vector Store: {e}")
            return False

    def query(self, question: str, k: int = 4, temperature: float = 0.3) -> Tuple[str, List[Dict[str, Any]]]:
        """
        Takes a student query, retrieves context, formats prompt, and calls LLM.
        Returns:
            Tuple of (LLM Response, List of Retrieved Context Chunks with metadata)
        """
        # 1. Generate query embedding
        try:
            query_emb = self.embedding_client.embed_query(question)
        except Exception as e:
            return f"Error generating query embedding: {e}", []

        # 2. Retrieve top-k documents
        retrieved_chunks = self.vector_store.similarity_search(query_emb, k=k)
        
        if not retrieved_chunks:
            # Fallback when there are no documents indexed
            no_docs_msg = (
                "📚 **Welcome to your Teaching Assistant!**\n\n"
                "I don't have any class materials or lecture notes indexed yet. "
                "Please upload documents (PDF, DOCX, TXT) via the **Teacher Dashboard** "
                "so I can answer your questions based on the course materials."
            )
            return no_docs_msg, []

        # 3. Build system instruction (prevent hallucination, direct focus)
        system_instruction = (
            "You are a knowledgeable, friendly, and helpful AI Teaching Assistant. "
            "Your task is to answer the student's question accurately using ONLY the provided course context. "
            "Follow these strict guidelines:\n"
            "1. Answer the question based only on the facts directly mentioned in the Context. Do not bring in outside general knowledge to answer.\n"
            "2. If the context does not contain the answer, state politely: "
            "'Based on the uploaded course materials, I cannot find the answer to this question.' "
            "Then offer a brief suggestion of related questions they might ask instead.\n"
            "3. Be educational and concise. Break down complex terms if necessary.\n"
            "4. Cite sources implicitly (e.g., 'According to Chapter 1...', 'Based on Syllabus...')."
        )

        # 4. Construct context block and user prompt
        context_str = ""
        for idx, chunk in enumerate(retrieved_chunks):
            meta = chunk["metadata"]
            context_str += f"\n--- Source: {meta['source']} (Chunk {meta['chunk_id']}) (Similarity: {meta['similarity']}) ---\n"
            context_str += f"{chunk['text']}\n"

        prompt = (
            f"Here is the retrieved course material context:\n"
            f"{context_str}\n"
            f"=========================================\n"
            f"STUDENT QUESTION: {question}\n\n"
            f"Provide a clear and educational answer based on the context above:"
        )

        # 5. Send to LLM
        response = self.llm_client.generate_response(
            system_instruction=system_instruction,
            prompt=prompt,
            temperature=temperature
        )

        return response, retrieved_chunks
