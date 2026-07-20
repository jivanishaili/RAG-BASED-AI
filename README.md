# 🎓 RAG-based AI Teaching Assistant

A modern, highly presentable Retrieval-Augmented Generation (RAG) system that acts as an intelligent AI Teaching Assistant. It ingests course materials (such as syllabi, lecture slides, books, or notes) and answers student questions accurately with **verifiable source citations** and **similarity scoring**. 

This project features a clean, modular Python codebase alongside a beautiful **Streamlit dashboard** divided into a **Student Q&A Portal** and a **Teacher Ingestion Dashboard**. It is designed to be 100% self-contained and run on any local computer without complex database installations.

---

## 🏗️ Architecture & Core Components

```
                   +----------------------------------+
                   |           Streamlit UI           |
                   |  (Student Portal / Teacher Panel)|
                   +----------------+-----------------+
                                    |
                                    v
                   +----------------------------------+
                   |            RAG Engine            |
                   |         (rag_engine.py)          |
                   +-------+------------------+-------+
                           |                  |
            +--------------+                  +--------------+
            v                                                v
+-----------------------+                        +-----------------------+
|  Vector DB Store      |                        |      LLM Client       |
|  - SQLite (Metadata)  |                        |  - Gemini API (1.5)   |
|  - NumPy (Cosine Sim) |                        |  - OpenAI API (GPT-4) |
|  (vector_store.py)    |                        |  - Offline Demo Mode  |
+-----------^-----------+                        +-----------------------+
            |
+-----------+-----------+
|    Document Loader    |
|    - pypdf (PDFs)     |
|    - docx (Word)      |
|    - Recursive Split  |
|    (doc_loader.py)    |
+-----------------------+
```

1. **Document Loader & Splitter (`doc_loader.py`)**: Supports `PDF`, `DOCX`, `TXT`, and `MD` files. Text is extracted and split into chunks using a custom **Recursive Character Splitter** with user-defined size and overlap.
2. **Embedding Client (`embeddings.py`)**: Can generate text embeddings using local Hugging Face models (`all-MiniLM-L6-v2`, 384 dimensions) completely offline, or call Google Gemini / OpenAI embedding APIs.
3. **SQLite & NumPy Vector Store (`vector_store.py`)**: A custom vector database that stores chunk metadata and texts in SQLite, while using NumPy to perform cosine similarity calculations on raw vectors. *No heavy database servers or complex compilation tools are required.*
4. **LLM Integration (`llm_client.py` & `rag_engine.py`)**: Connects to Gemini or OpenAI APIs to synthesize answers. Includes a **Demo Mode** fallback that synthesizes mock answers offline when no API key is provided, allowing the code to be tested instantly.

---

## 🌟 Key Technical Features

- **Hallucination Prevention**: Prompt templates force the LLM to base its answers *only* on the retrieved chunks. If the information isn't in the documents, the TA will say so rather than hallucinating.
- **Traceable Citations**: When answering, the TA displays matching snippets, indicating which document they came from (with similarity scores).
- **Flexible Embedding Options**: Choose between free, local embeddings or cloud-based embedding endpoints.
- **SQLite Persistence**: Your indexed files remain saved locally inside `vector_store.db` across application restarts.

---

## 🛠️ Installation & Setup

### Prerequisites
- **Python 3.10 to 3.13** installed on your system.

### 1. Clone the Directory
Open your terminal and navigate to the project directory:
```bash
cd "C:\Data science course\rad_based_AI"
```

### 2. Create and Activate a Virtual Environment
```bash
# Create virtual environment
python -m venv venv

# Activate it (Windows)
venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure API Keys
1. Copy the example environment file:
   ```bash
   copy .env.example .env
   ```
2. Open `.env` and fill in your API key:
   - **Gemini API Key**: Get a free key from [Google AI Studio](https://aistudio.google.com/).
   - **OpenAI API Key** (Optional): Get a key from [OpenAI Platform](https://platform.openai.com/).
3. Choose your default LLM provider in `.env` (`LLM_PROVIDER=gemini`).

### 5. Launch the Web Application
```bash
streamlit run app.py
```
This command opens the application in your default web browser (usually at `http://localhost:8501`).

---

## 🎓 Data Science Concepts Explained (For Resume Reviewers)

### 1. Document Chunking & Overlap
Large documents contain too much text to send directly to an LLM context window due to token limits and costs. 
- **Chunking** divides text into smaller passages (e.g., 600 characters). A recursive character splitter is preferred because it attempts to split on logical boundaries (paragraphs first, then sentences, then words) rather than cutting words in half.
- **Overlap** (e.g., 100 characters) keeps duplicate context between consecutive chunks. This prevents a critical sentence or topic that crosses a chunk boundary from being split and losing its semantic meaning.

### 2. Vector Embeddings
An embedding model converts text into a high-dimensional vector (an array of floating-point numbers). In this vector space, texts with similar semantic meanings are mapped closer together. 
For example, the local `all-MiniLM-L6-v2` model maps text to a 384-dimensional space, capturing complex relationships and vocabulary synonyms (e.g., "exam" and "test" will map to similar directions).

### 3. Cosine Similarity
To find which document chunks are relevant to a student's question, we compute the cosine similarity between the query vector $A$ and each chunk vector $B$:

$$\text{similarity} = \cos(\theta) = \frac{A \cdot B}{\|A\| \|B\|}$$

Since our embedding models generate normalized vectors (where the magnitude $\|A\| = \|B\| = 1$), the cosine similarity is simplified to the dot product:

$$\text{similarity} = A \cdot B = \sum_{i=1}^{d} A_i B_i$$

NumPy computes this matrix operation extremely quickly. The chunks with the highest scores are returned as context.

### 4. RAG and Grounding
Instead of relying on the LLM's pre-trained knowledge (which might lead to hallucinated dates or policies), Retrieval-Augmented Generation (RAG) acts as an "open-book exam". 
The retrieved relevant chunks are injected directly into the LLM system prompt. The model is instructed to act as a Teaching Assistant whose knowledge is *grounded* in these chunks. This ensures answers are specific, up-to-date, and completely verifiable.
