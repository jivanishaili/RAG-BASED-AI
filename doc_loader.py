import os
import re
from typing import List, Dict, Any

class DocumentLoader:
    """
    Handles loading and extracting text from various file formats (PDF, DOCX, TXT, MD).
    """
    
    @staticmethod
    def load_pdf(file_path: str) -> str:
        """Extracts text from a PDF file."""
        text = []
        try:
            from pypdf import PdfReader
            reader = PdfReader(file_path)
            for page_num, page in enumerate(reader.pages):
                page_text = page.extract_text()
                if page_text:
                    text.append(page_text)
        except Exception as e:
            print(f"Error reading PDF {file_path}: {e}")
        return "\n\n".join(text)

    @staticmethod
    def load_docx(file_path: str) -> str:
        """Extracts text from a DOCX file."""
        text = []
        try:
            from docx import Document
            doc = Document(file_path)
            for paragraph in doc.paragraphs:
                if paragraph.text.strip():
                    text.append(paragraph.text)
        except Exception as e:
            print(f"Error reading DOCX {file_path}: {e}")
        return "\n".join(text)

    @staticmethod
    def load_txt(file_path: str) -> str:
        """Extracts text from a TXT or MD file."""
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                return f.read()
        except Exception as e:
            print(f"Error reading text file {file_path}: {e}")
            return ""

    def load_document(self, file_path: str) -> str:
        """Detects file extension and extracts text accordingly."""
        _, ext = os.path.splitext(file_path.lower())
        if ext == ".pdf":
            return self.load_pdf(file_path)
        elif ext == ".docx":
            return self.load_docx(file_path)
        elif ext in [".txt", ".md"]:
            return self.load_txt(file_path)
        else:
            print(f"Unsupported file format: {ext}")
            return ""


class RecursiveCharacterTextSplitter:
    """
    Splits text recursively using a list of separators (e.g., paragraphs, sentences, spaces).
    Ensures that chunks respect boundaries where possible and overlap correctly.
    """
    def __init__(self, chunk_size: int = 600, chunk_overlap: int = 100, separators: List[str] = None):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", ". ", " ", ""]

    def split_text(self, text: str) -> List[str]:
        """Splits the text recursively to fit within chunk_size with chunk_overlap."""
        if not text:
            return []
            
        chunks = []
        # Run recursive splitting
        self._split_recurse(text, self.separators, chunks)
        
        # Merge small chunks to maximize context up to chunk_size
        return self._merge_splits(chunks)

    def _split_recurse(self, text: str, separators: List[str], chunks: List[str]):
        """Helper to recursively split text using the hierarchy of separators."""
        if len(text) <= self.chunk_size:
            chunks.append(text)
            return

        if not separators:
            # No more separators, hard-cut the text
            for i in range(0, len(text), self.chunk_size - self.chunk_overlap):
                chunks.append(text[i:i + self.chunk_size])
            return

        separator = separators[0]
        # Split text by current separator
        if separator == "":
            splits = list(text)
        else:
            splits = text.split(separator)

        current_doc = []
        for split in splits:
            # Reconstruct the string with separator if not empty
            part = split + separator if separator != "" else split
            
            # If adding this part exceeds chunk size, recursively split the current accumulated doc
            if len("".join(current_doc) + part) > self.chunk_size:
                if current_doc:
                    self._split_recurse("".join(current_doc), separators[1:], chunks)
                    current_doc = []
                
                # If a single part is larger than chunk size, split it recursively
                if len(part) > self.chunk_size:
                    self._split_recurse(part, separators[1:], chunks)
                else:
                    current_doc.append(part)
            else:
                current_doc.append(part)
                
        if current_doc:
            self._split_recurse("".join(current_doc), separators[1:], chunks)

    def _merge_splits(self, splits: List[str]) -> List[str]:
        """Merges adjacent chunks to be as close to chunk_size as possible without exceeding it."""
        merged_chunks = []
        current_chunk = ""
        
        for split in splits:
            if not current_chunk:
                current_chunk = split
            elif len(current_chunk) + len(split) <= self.chunk_size:
                current_chunk += split
            else:
                merged_chunks.append(current_chunk)
                # To handle overlap, we take the last characters from current_chunk
                overlap_start = max(0, len(current_chunk) - self.chunk_overlap)
                overlap_text = current_chunk[overlap_start:]
                
                # Start new chunk with overlap
                current_chunk = overlap_text + split
                if len(current_chunk) > self.chunk_size:
                    current_chunk = current_chunk[:self.chunk_size]
                    
        if current_chunk:
            merged_chunks.append(current_chunk)
            
        return [c.strip() for c in merged_chunks if c.strip()]


def process_document(file_path: str, chunk_size: int = 600, chunk_overlap: int = 100) -> List[Dict[str, Any]]:
    """
    Loads a document and splits it into chunk dictionaries with metadata.
    """
    loader = DocumentLoader()
    raw_text = loader.load_document(file_path)
    if not raw_text.strip():
        return []

    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_text(raw_text)
    
    file_name = os.path.basename(file_path)
    processed_chunks = []
    
    for i, chunk in enumerate(chunks):
        processed_chunks.append({
            "text": chunk,
            "metadata": {
                "source": file_name,
                "chunk_id": i,
                "char_length": len(chunk)
            }
        })
        
    return processed_chunks
