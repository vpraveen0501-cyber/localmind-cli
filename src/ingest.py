import os
import fitz  # PyMuPDF
from docx import Document
import chromadb
from chromadb.utils import embedding_functions
import uuid

class DocumentIngestor:
    def __init__(self, db_path="./chroma_db", collection_name="localmind_docs"):
        self.client = chromadb.PersistentClient(path=db_path)
        self.embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
        self.collection = self.client.get_or_create_collection(
            name=collection_name, 
            embedding_function=self.embedding_function
        )

    def extract_text(self, file_path):
        ext = os.path.splitext(file_path)[1].lower()
        if ext == ".pdf":
            text = ""
            with fitz.open(file_path) as doc:
                for page in doc:
                    text += page.get_text()
            return text
        elif ext == ".docx":
            doc = Document(file_path)
            return "\n".join([para.text for para in doc.paragraphs])
        elif ext == ".txt":
            with open(file_path, "r", encoding="utf-8") as f:
                return f.read()
        else:
            raise ValueError(f"Unsupported file format: {ext}")

    def chunk_text(self, text, chunk_size=512, overlap=50):
        words = text.split()
        chunks = []
        for i in range(0, len(words), chunk_size - overlap):
            chunk = " ".join(words[i : i + chunk_size])
            chunks.append(chunk)
        return chunks

    def ingest(self, file_path):
        print(f"Ingesting {file_path}...")
        text = self.extract_text(file_path)
        chunks = self.chunk_text(text)
        
        ids = [str(uuid.uuid4()) for _ in chunks]
        metadatas = [{"source": os.path.basename(file_path)} for _ in chunks]
        
        self.collection.add(
            documents=chunks,
            metadatas=metadatas,
            ids=ids
        )
        print(f"Successfully ingested {len(chunks)} chunks from {file_path}")

if __name__ == "__main__":
    # Example usage (can be tested manually or via CLI later)
    # ingestor = DocumentIngestor()
    # ingestor.ingest("path/to/your/doc.pdf")
    pass
