"""Unit tests for embedder module."""
import os
import tempfile
import numpy as np
import pytest
from embedaudit.embedder import Embedder


def test_embedder_initialization():
    """Test Embedder initialization."""
    embedder = Embedder(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        batch_size=32,
        device="cpu",
    )
    
    assert embedder.model_name == "sentence-transformers/all-MiniLM-L6-v2"
    assert embedder.batch_size == 32
    assert embedder.device == "cpu"
    assert embedder.model is None


def test_embed_texts():
    """Test text embedding."""
    embedder = Embedder(model_name="sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    
    texts = ["hello world", "machine learning", "natural language processing"]
    embeddings = embedder.embed_texts(texts, show_progress=False)
    
    assert embeddings.shape[0] == 3
    assert embeddings.shape[1] > 0
    assert isinstance(embeddings, np.ndarray)


def test_load_text_file():
    """Test loading text file."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
        f.write("line one\n")
        f.write("line two\n")
        f.write("line three\n")
        for i in range(17):
            f.write(f"line {i+4}\n")
        temp_file = f.name
    
    try:
        embedder = Embedder(device="cpu")
        labels, embeddings = embedder.load_text_file(temp_file, min_tokens=20)
        
        assert len(labels) == 20
        assert embeddings.shape[0] == 20
    finally:
        os.unlink(temp_file)


def test_load_text_file_too_small():
    """Test error on small corpus."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
        f.write("line one\n")
        f.write("line two\n")
        temp_file = f.name
    
    try:
        embedder = Embedder(device="cpu")
        with pytest.raises(ValueError, match="Corpus too small"):
            embedder.load_text_file(temp_file, min_tokens=20)
    finally:
        os.unlink(temp_file)


def test_save_and_load_precomputed():
    """Test saving and loading embeddings."""
    embedder = Embedder(device="cpu")
    
    # Create dummy embeddings
    embeddings = np.random.randn(10, 384)
    labels = [f"token_{i}" for i in range(10)]
    
    with tempfile.TemporaryDirectory() as tmpdir:
        embed_file = os.path.join(tmpdir, "embeddings.npy")
        labels_file = os.path.join(tmpdir, "labels.txt")
        
        # Save
        embedder.save_embeddings(embeddings, labels, embed_file, labels_file)
        
        # Load
        loaded_labels, loaded_embeddings = embedder.load_precomputed(embed_file, labels_file)
        
        assert len(loaded_labels) == 10
        assert loaded_embeddings.shape == (10, 384)
        np.testing.assert_array_almost_equal(embeddings, loaded_embeddings)
