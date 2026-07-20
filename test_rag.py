import os
import sys

# Ensure UTF-8 output on Windows consoles to prevent UnicodeEncodeError with emojis
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

from rag_engine import RAGEngine

def run_test():
    print("🚀 Starting RAG pipeline end-to-end test...")
    
    # 1. Create a temporary test syllabus file
    test_file = "test_syllabus.txt"
    test_content = (
        "Course: Advanced Data Science 101\n"
        "Instructor: Dr. Jane Doe\n"
        "Grading Policy: Homework is 40%, Midterm Exam is 30%, and Final Project is 30%.\n"
        "Office Hours: Mondays and Wednesdays from 2:00 PM to 4:00 PM in Room 402.\n"
        "Late Submission: Late assignments lose 10% grade per day late, up to 3 days maximum."
    )
    
    with open(test_file, "w", encoding="utf-8") as f:
        f.write(test_content)
        
    print(f"📄 Created test file '{test_file}' with sample course policies.")
    
    db_file = "test_vector_store.db"
    if os.path.exists(db_file):
        os.remove(db_file)
        
    try:
        # 2. Initialize RAG Engine in Demo/Mock Mode with Local Embeddings
        print("⚙️ Initializing RAG Engine in Demo Mode...")
        # We use 'local' embedding mode. If sentence-transformers isn't installed, 
        # the user can still run the web-app, but here we'll verify if the imports work.
        # If sentence-transformers is missing, we catch it and print advice.
        engine = RAGEngine(
            embedding_method="local",
            llm_provider="demo",
            db_path=db_file
        )
        
        # 3. Ingest document
        print("📥 Ingesting test syllabus file...")
        success = engine.ingest_file(test_file, chunk_size=200, chunk_overlap=30)
        if not success:
            print("❌ Ingestion failed!")
            return
            
        print("✅ Document ingested and indexed successfully!")
        
        # 4. Check list of documents
        docs = engine.vector_store.list_documents()
        print(f"📊 Indexed Documents inside Vector DB: {docs}")
        assert len(docs) == 1, "Expected exactly 1 document in database."
        assert docs[0]["filename"] == test_file, f"Expected filename to be {test_file}"
        
        # 5. Query
        question = "What is the grading policy and late submission rule?"
        print(f"💬 Asking TA: '{question}'")
        answer, sources = engine.query(question, k=2)
        
        print("\n🤖 AI Teaching Assistant Response:")
        print(answer)
        print("\n📚 Reference Sources:")
        for idx, src in enumerate(sources):
            print(f"Source {idx+1}: {src['metadata']['source']} (Similarity: {src['metadata']['similarity']})")
            print(f"Text snippet: \"{src['text']}\"\n")
            
        # Assertions
        assert len(sources) > 0, "No sources retrieved!"
        assert "Advanced Data Science" in sources[0]["text"] or "Grading" in sources[0]["text"] or "Late" in sources[0]["text"], "Retrieved chunk doesn't match content."
        assert "DEMO MODE" in answer, "Response should indicate Demo Mode."
        
        print("🎉 SUCCESS! The entire RAG pipeline (loader, chunker, embeddings, SQLite database, and retrieval logic) works perfectly!")

    except ImportError as ie:
        print(f"\n⚠️ Dependency Warning: {ie}")
        print("Note: To run local embeddings, 'sentence-transformers' and its dependencies must be installed.")
        print("If you run the Streamlit app (app.py), you can toggle the settings to use Gemini API or OpenAI API embeddings instead, which require no local machine installation!")
    except Exception as e:
        print(f"❌ Test encountered an error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Clean up files created during test
        if os.path.exists(test_file):
            os.remove(test_file)
        if os.path.exists(db_file):
            try:
                os.remove(db_file)
            except PermissionError:
                pass # SQLite connection might still be open

if __name__ == "__main__":
    run_test()
