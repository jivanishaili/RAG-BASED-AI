# RAG-based AI Teaching Assistant - Jupyter Notebook Step-by-Step Demo
# Copy the blocks below into individual cells in your Jupyter Notebook.

# =====================================================================
# CELL 1: Imports and Initialization
# =====================================================================
import os
import sys
from dotenv import load_dotenv

# Load API keys from .env file
load_dotenv()

from rag_engine import RAGEngine
from doc_loader import process_document

# Initialize the RAG engine in Demo Mode (does not require API keys)
# Set llm_provider="gemini" or "openai" if you have keys set up in .env
db_file = "notebook_store.db"
if os.path.exists(db_file):
    os.remove(db_file)

engine = RAGEngine(
    embedding_method="local",
    llm_provider="demo",
    db_path=db_file
)
print("✅ RAG Engine initialized successfully!")

# =====================================================================
# CELL 2: Create a Sample Class Document
# =====================================================================
sample_file = "class_syllabus.txt"
syllabus_content = """
Course: Machine Learning & Deep Learning Essentials (CS-501)
Instructor: Prof. Sarah Jenkins (sarah.jenkins@university.edu)
Credits: 4 Credits

Grading Breakdown:
- Programming Assignments: 30%
- Midterm Exam (Theory): 30%
- Final Term Project: 40%

Prerequisites:
Students must have completed Python Programming and Linear Algebra with a minimum grade of B.

Textbook:
Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow by Aurélien Géron.
"""

with open(sample_file, "w", encoding="utf-8") as f:
    f.write(syllabus_content)
print(f"✅ Created sample document '{sample_file}'")

# =====================================================================
# CELL 3: Document Chunking Demo
# =====================================================================
# Show how document loader splits text into chunks with overlap
chunks = process_document(sample_file, chunk_size=200, chunk_overlap=30)
print(f"📊 Document split into {len(chunks)} chunks.")
for i, chunk in enumerate(chunks):
    print(f"\n--- Chunk {i+1} ---")
    print(f"Metadata: {chunk['metadata']}")
    print(f"Text content: '{chunk['text']}'")

# =====================================================================
# CELL 4: Ingestion and Database Storage
# =====================================================================
# Read and save chunks + embeddings into local SQLite database
success = engine.ingest_file(sample_file, chunk_size=200, chunk_overlap=30)
if success:
    print("✅ Document ingested and indexed inside database successfully!")
else:
    print("❌ Ingestion failed.")

# List indexed documents in database
indexed_docs = engine.vector_store.list_documents()
print(f"\nIndexed Files in DB: {indexed_docs}")

# =====================================================================
# CELL 5: Querying & Retrieval (Cosine Similarity Search)
# =====================================================================
# We will embed a student question and search the vector store manually
question = "What is the grading policy and weightage of the midterm?"
query_emb = engine.embedding_client.embed_query(question)

# Retrieve top 2 matches
retrieved_chunks = engine.vector_store.similarity_search(query_emb, k=2)

print(f"🔍 Question: '{question}'")
print("\n📚 Top Retrieved Reference Chunks:")
for i, chunk in enumerate(retrieved_chunks):
    meta = chunk["metadata"]
    print(f"\n[Match {i+1}] Source: {meta['source']} (Similarity Score: {meta['similarity']})")
    print(f"Text: \"{chunk['text']}\"")

# =====================================================================
# CELL 6: Generating Final Contextual Answer
# =====================================================================
# Send the context to the LLM Client to generate the TA answer
answer, _ = engine.query(question, k=2)
print("🤖 AI Teaching Assistant Answer:")
print(answer)

# =====================================================================
# CELL 7: Cleanup (Optional)
# =====================================================================
# Clean up temporary test files
if os.path.exists(sample_file):
    os.remove(sample_file)
if os.path.exists(db_file):
    try:
        os.remove(db_file)
        print("🧹 Temporary files cleaned up successfully!")
    except PermissionError:
        pass
