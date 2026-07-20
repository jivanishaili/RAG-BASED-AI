import os
import sqlite3
import json
from typing import List, Dict, Any, Tuple
import numpy as np

class VectorStore:
    """
    A lightweight Vector Database implemented using SQLite for storage and NumPy for vector operations.
    Perfect for self-contained, dependency-free local search.
    """
    def __init__(self, db_path: str = "vector_store.db"):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        """Initializes the database schema if it doesn't exist."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Enable Foreign Key support
            cursor.execute("PRAGMA foreign_keys = ON;")
            
            # Table for parent documents
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT UNIQUE,
                    ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            # Table for text chunks and their embeddings
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id INTEGER,
                    text TEXT,
                    chunk_id INTEGER,
                    embedding BLOB,
                    FOREIGN KEY (document_id) REFERENCES documents (id) ON DELETE CASCADE
                )
            """)
            conn.commit()

    def document_exists(self, filename: str) -> bool:
        """Checks if a document with the same filename is already indexed."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT 1 FROM documents WHERE filename = ?", (filename,))
            return cursor.fetchone() is not None

    def add_document(self, filename: str, chunks: List[Dict[str, Any]], embeddings: List[List[float]]):
        """
        Saves document, its text chunks, and their embedding vectors into the database.
        """
        if not chunks or not embeddings or len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings must be non-empty and have matching lengths.")

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            try:
                # 1. Insert document record
                cursor.execute("INSERT OR REPLACE INTO documents (filename) VALUES (?)", (filename,))
                document_id = cursor.lastrowid
                
                # If it was a replace, we need to clear previous chunks associated with this file manually
                # (although sqlite REPLACE on a unique constraint might not trigger cascade deletes properly in all configs)
                cursor.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
                
                # 2. Insert chunks and embeddings
                chunk_records = []
                for idx, chunk in enumerate(chunks):
                    emb_array = np.array(embeddings[idx], dtype=np.float32)
                    emb_blob = emb_array.tobytes()
                    
                    chunk_records.append((
                        document_id,
                        chunk["text"],
                        chunk["metadata"]["chunk_id"],
                        emb_blob
                    ))
                
                cursor.executemany("""
                    INSERT INTO chunks (document_id, text, chunk_id, embedding)
                    VALUES (?, ?, ?, ?)
                """, chunk_records)
                
                conn.commit()
            except Exception as e:
                conn.rollback()
                raise RuntimeError(f"Failed to add document to vector store: {e}")

    def delete_document(self, filename: str) -> bool:
        """Deletes a document and all its chunks via cascade delete."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("PRAGMA foreign_keys = ON;")
            cursor.execute("DELETE FROM documents WHERE filename = ?", (filename,))
            conn.commit()
            return cursor.rowcount > 0

    def list_documents(self) -> List[Dict[str, Any]]:
        """Lists all ingested documents and their chunk counts."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT d.id, d.filename, d.ingested_at, COUNT(c.id) 
                FROM documents d
                LEFT JOIN chunks c ON d.id = c.document_id
                GROUP BY d.id
            """)
            rows = cursor.fetchall()
            return [
                {
                    "id": row[0],
                    "filename": row[1],
                    "ingested_at": row[2],
                    "chunk_count": row[3]
                }
                for row in rows
            ]

    def clear_all(self):
        """Clears all tables in the database."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM chunks")
            cursor.execute("DELETE FROM documents")
            conn.commit()

    def similarity_search(self, query_embedding: List[float], k: int = 4) -> List[Dict[str, Any]]:
        """
        Computes cosine similarity between query embedding and all indexed embeddings,
        returning the top k matching chunks.
        """
        query_vector = np.array(query_embedding, dtype=np.float32)
        
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT c.text, c.chunk_id, d.filename, c.embedding
                FROM chunks c
                JOIN documents d ON c.document_id = d.id
            """)
            rows = cursor.fetchall()
            
        if not rows:
            return []

        results = []
        for text, chunk_id, filename, emb_blob in rows:
            # Reconstruct the numpy array from BLOB
            doc_vector = np.frombuffer(emb_blob, dtype=np.float32)
            
            # Calculate cosine similarity: dot(A, B) / (norm(A) * norm(B))
            dot_product = np.dot(query_vector, doc_vector)
            norm_q = np.linalg.norm(query_vector)
            norm_d = np.linalg.norm(doc_vector)
            
            if norm_q == 0 or norm_d == 0:
                similarity = 0.0
            else:
                similarity = float(dot_product / (norm_q * norm_d))
                
            results.append({
                "text": text,
                "metadata": {
                    "source": filename,
                    "chunk_id": chunk_id,
                    "similarity": round(similarity, 4)
                }
            })
            
        # Sort results by similarity score in descending order
        results.sort(key=lambda x: x["metadata"]["similarity"], reverse=True)
        return results[:k]
