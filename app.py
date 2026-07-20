import os
import tempfile
import streamlit as st
from dotenv import load_dotenv

# Load local environment variables from .env if present
load_dotenv()

from rag_engine import RAGEngine

# Set Streamlit page configuration
st.set_page_config(
    page_title="RAG-based AI Teaching Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium Styling
st.markdown("""
<style>
    /* Google Font Integration */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Main Header Styling */
    .main-header {
        font-size: 2.8rem;
        font-weight: 700;
        background: linear-gradient(135deg, #FF4B4B, #4B6BFF);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    
    .sub-header {
        font-size: 1.1rem;
        color: #7f8c8d;
        margin-bottom: 2rem;
    }
    
    /* Status Badge styling */
    .status-badge {
        padding: 4px 12px;
        border-radius: 12px;
        font-size: 0.85rem;
        font-weight: 600;
        display: inline-block;
    }
    
    .status-loaded {
        background-color: rgba(46, 204, 113, 0.15);
        color: #2ecc71;
        border: 1px solid rgba(46, 204, 113, 0.3);
    }
    
    .status-missing {
        background-color: rgba(231, 76, 60, 0.15);
        color: #e74c3c;
        border: 1px solid rgba(231, 76, 60, 0.3);
    }
    
    .status-demo {
        background-color: rgba(241, 196, 15, 0.15);
        color: #f1c40f;
        border: 1px solid rgba(241, 196, 15, 0.3);
    }

    /* Card Layouts for citations */
    .citation-card {
        background-color: rgba(255, 255, 255, 0.05);
        border-left: 4px solid #4B6BFF;
        padding: 15px;
        border-radius: 4px;
        margin-bottom: 12px;
    }
</style>
""", unsafe_allow_html=True)

# ----------------- SIDEBAR CONFIGURATION -----------------
st.sidebar.markdown("## ⚙️ RAG System Controls")

# API Key check flags
gemini_key_exists = bool(os.getenv("GEMINI_API_KEY"))
openai_key_exists = bool(os.getenv("OPENAI_API_KEY"))

# LLM Provider selection
llm_provider = st.sidebar.selectbox(
    "LLM Provider",
    ["Gemini", "OpenAI", "Demo Mode (Offline)"],
    index=0 if gemini_key_exists else (1 if openai_key_exists else 2)
)

# Translate provider names to code string
provider_mapping = {
    "Gemini": "gemini",
    "OpenAI": "openai",
    "Demo Mode (Offline)": "demo"
}
selected_provider = provider_mapping[llm_provider]

# Embedding model selection
embedding_method = st.sidebar.selectbox(
    "Embedding Method",
    ["Local (sentence-transformers)", "Gemini Embedding API", "OpenAI Embedding API"],
    index=0
)

embedding_mapping = {
    "Local (sentence-transformers)": "local",
    "Gemini Embedding API": "gemini",
    "OpenAI Embedding API": "openai"
}
selected_embedding = embedding_mapping[embedding_method]

# RAG Hyperparameters
st.sidebar.markdown("### 🎚️ Parameters")
top_k = st.sidebar.slider("Number of Retracted Chunks (Top-k)", min_value=1, max_value=10, value=4)
temperature = st.sidebar.slider("LLM Temperature", min_value=0.0, max_value=1.0, value=0.3, step=0.05)

# API Status indicators in Sidebar
st.sidebar.markdown("### 🔑 API Key Status")

def get_status_html(exists: bool) -> str:
    if exists:
        return '<span class="status-badge status-loaded">Active</span>'
    return '<span class="status-badge status-missing">Not Configured</span>'

st.sidebar.markdown(f"**Gemini API:** {get_status_html(gemini_key_exists)}", unsafe_allow_html=True)
st.sidebar.markdown(f"**OpenAI API:** {get_status_html(openai_key_exists)}", unsafe_allow_html=True)

# System details footer
st.sidebar.markdown("---")
st.sidebar.markdown(
    "<div style='font-size: 0.8rem; color: #7f8c8d;'>"
    "📁 DB: vector_store.db<br>"
    "📦 Embeddings: all-MiniLM-L6-v2<br>"
    "✨ Resumé Project Edition"
    "</div>", 
    unsafe_allow_html=True
)

# ----------------- INITIALIZE RAG ENGINE -----------------
# Cache the RAG engine initialization to avoid reloading models on every interaction
@st.cache_resource
def get_rag_engine(emb_method: str, provider: str) -> RAGEngine:
    return RAGEngine(
        embedding_method=emb_method,
        llm_provider=provider,
        db_path="vector_store.db"
    )

# Force re-initialization if provider or embedding method changes
try:
    rag_engine = get_rag_engine(selected_embedding, selected_provider)
except Exception as e:
    st.error(f"Error loading models: {e}")
    st.stop()

# ----------------- MAIN LAYOUT -----------------
st.markdown("<h1 class='main-header'>RAG-based AI Teaching Assistant</h1>", unsafe_allow_html=True)
st.markdown("<p class='sub-header'>Answer student questions accurately using loaded class syllabus, notes, and references.</p>", unsafe_allow_html=True)

# Tabs
tab_student, tab_teacher = st.tabs(["🎓 Student Portal", "👨‍🏫 Teacher Ingestion Dashboard"])

# ----------------- TAB 1: STUDENT PORTAL -----------------
with tab_student:
    st.markdown("### 💬 Ask a Course Question")
    
    # Pre-packaged sample questions if DB is empty to guide the user
    docs_list = rag_engine.vector_store.list_documents()
    if not docs_list:
        st.info("💡 **Getting Started:** There are currently no documents indexed. Please switch to the **Teacher Ingestion Dashboard** to upload some slides, syllabus, or lecture notes first!")
    
    query_input = st.text_input(
        "Enter your question:",
        placeholder="e.g., What are the grading criteria for this course? Or ask about specific lecture topics.",
        key="student_query"
    )
    
    col_ask, col_clear = st.columns([1, 10])
    with col_ask:
        ask_button = st.button("Ask TA", type="primary")
    with col_clear:
        clear_chat = st.button("Clear Screen")
        
    if ask_button and query_input:
        with st.spinner("Searching class knowledge base & generating answer..."):
            answer, sources = rag_engine.query(query_input, k=top_k, temperature=temperature)
            
            # Display Answer
            st.markdown("### 🤖 Answer:")
            st.markdown(answer)
            
            # Display Sources if available
            if sources:
                st.markdown("---")
                with st.expander("📚 View Reference Sources", expanded=False):
                    st.markdown(f"*Found {len(sources)} matching document chunks:*")
                    for i, source in enumerate(sources):
                        meta = source["metadata"]
                        st.markdown(
                            f"<div class='citation-card'>"
                            f"<strong>Source {i+1}: {meta['source']}</strong> (Chunk {meta['chunk_id']}) "
                            f"| Cosine Similarity: <code style='color: #4B6BFF;'>{meta['similarity']}</code><br><br>"
                            f"<em>\"{source['text']}\"</em>"
                            f"</div>",
                            unsafe_allow_html=True
                        )

# ----------------- TAB 2: TEACHER DASHBOARD -----------------
with tab_teacher:
    col_upload, col_status = st.columns([1, 1])
    
    with col_upload:
        st.markdown("### 📥 Upload Course Materials")
        st.markdown("Upload files (PDF, DOCX, TXT, MD) to add them to the Teaching Assistant's searchable knowledge base.")
        
        uploaded_files = st.file_uploader(
            "Choose files",
            type=["pdf", "docx", "txt", "md"],
            accept_multiple_files=True
        )
        
        chunk_size_cfg = st.number_input("Chunk Size (characters)", min_value=100, max_value=2000, value=600, step=50)
        chunk_overlap_cfg = st.number_input("Chunk Overlap", min_value=10, max_value=500, value=100, step=10)
        
        if st.button("Ingest and Index Documents", type="primary") and uploaded_files:
            success_count = 0
            for uploaded_file in uploaded_files:
                # Save to a temporary file
                with tempfile.NamedTemporaryFile(delete=False, suffix=f"_{uploaded_file.name}") as temp_file:
                    temp_file.write(uploaded_file.read())
                    temp_file_path = temp_file.name
                
                # Ingest temporary file but display actual filename in logs
                with st.spinner(f"Processing and embedding {uploaded_file.name}..."):
                    # We rename the temp file reference inside RAG to keep actual filename in DB
                    try:
                        # Direct ingestion
                        # Copy temp file content to a file with the actual name to preserve file extension
                        actual_ext = os.path.splitext(uploaded_file.name)[1]
                        with tempfile.TemporaryDirectory() as temp_dir:
                            target_path = os.path.join(temp_dir, uploaded_file.name)
                            import shutil
                            shutil.copy(temp_file_path, target_path)
                            
                            success = rag_engine.ingest_file(
                                target_path, 
                                chunk_size=chunk_size_cfg, 
                                chunk_overlap=chunk_overlap_cfg
                            )
                            if success:
                                success_count += 1
                                st.toast(f"✅ Indexed {uploaded_file.name} successfully!")
                            else:
                                st.error(f"❌ Failed to process {uploaded_file.name}")
                    finally:
                        # Clean up temp file
                        if os.path.exists(temp_file_path):
                            os.remove(temp_file_path)
            
            if success_count > 0:
                st.success(f"Indexed {success_count} file(s) successfully!")
                # Rerun to update lists
                st.rerun()

    with col_status:
        st.markdown("### 📊 Indexed Document Base")
        
        # Display list of documents in DB
        docs = rag_engine.vector_store.list_documents()
        
        if docs:
            st.write(f"Total documents indexed: `{len(docs)}`")
            
            # Build display table
            table_data = []
            for doc in docs:
                table_data.append({
                    "Document Name": doc["filename"],
                    "Chunks": doc["chunk_count"],
                    "Indexed Time": doc["ingested_at"]
                })
            
            st.table(table_data)
            
            # Action: Delete document
            st.markdown("#### 🗑️ Manage Indexed Documents")
            doc_to_delete = st.selectbox(
                "Select a document to remove:",
                [doc["filename"] for doc in docs]
            )
            
            col_del, col_reset = st.columns([1, 1])
            with col_del:
                if st.button("Delete Document", type="secondary"):
                    if rag_engine.vector_store.delete_document(doc_to_delete):
                        st.success(f"Removed '{doc_to_delete}' from index.")
                        st.rerun()
                    else:
                        st.error(f"Failed to remove '{doc_to_delete}'.")
            
            with col_reset:
                if st.button("Delete Entire Database", type="secondary", help="Deletes all indexes. Action is permanent."):
                    rag_engine.vector_store.clear_all()
                    st.success("Vector Database cleared successfully!")
                    st.rerun()
        else:
            st.warning("Database is empty. No files indexed yet.")
