import pytest
from unittest.mock import MagicMock, patch
from src.ingest import DocumentIngestor
from src.memory import ConversationMemory

def test_memory_add_turn():
    mem = ConversationMemory(capacity=2)
    mem.add_turn("user", "Hello")
    mem.add_turn("assistant", "Hi")
    mem.add_turn("user", "How are you?")
    
    history = mem.get_history()
    assert len(history) == 2
    assert history[0]["content"] == "Hi"
    assert history[1]["content"] == "How are you?"

@patch("chromadb.PersistentClient")
def test_ingestor_init(mock_client):
    ingestor = DocumentIngestor(db_path="/tmp/test_db")
    mock_client.assert_called_once_with(path="/tmp/test_db")

def test_chunk_text():
    ingestor = DocumentIngestor()
    text = "word " * 10
    chunks = ingestor.chunk_text(text, chunk_size=5, overlap=2)
    # 10 words, chunk size 5, overlap 2
    # Chunk 1: indices 0-5
    # Chunk 2: indices 3-8 (5-2=3)
    # Chunk 3: indices 6-11
    assert len(chunks) > 1
