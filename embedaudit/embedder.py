"""Embedding extraction module supporting multiple providers."""
import os
from pathlib import Path
from typing import List, Optional, Tuple, Union
from abc import ABC, abstractmethod
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm


class EmbeddingProvider(ABC):
    """Abstract base class for embedding providers."""
    
    @abstractmethod
    def encode(self, texts: List[str], batch_size: int, show_progress: bool) -> np.ndarray:
        """Extract embeddings from text list.
        
        Args:
            texts: List of texts to embed.
            batch_size: Batch size for processing.
            show_progress: Whether to show progress bar.
        
        Returns:
            Embedding matrix of shape (n_texts, embedding_dim).
        """
        pass


class HuggingFaceLocalProvider(EmbeddingProvider):
    """Local HuggingFace SentenceTransformer provider."""
    
    def __init__(self, model_name: str, device: str, normalize: bool = True):
        """Initialize HuggingFace local provider.
        
        Args:
            model_name: HuggingFace model name or path.
            device: Device to use ("cpu" or "cuda").
            normalize: Whether to L2-normalize embeddings.
        """
        self.model_name = model_name
        self.device = device
        self.normalize = normalize
        self.model: Optional[SentenceTransformer] = None
    
    def load_model(self) -> None:
        """Load the sentence-transformers model."""
        if self.model is None:
            try:
                self.model = SentenceTransformer(self.model_name, device=self.device)
            except Exception as e:
                raise RuntimeError(
                    f"Failed to load model '{self.model_name}'. "
                    f"Error: {e}\n"
                    f"Suggestion: Try 'sentence-transformers/all-MiniLM-L6-v2' or check model name."
                )
    
    def encode(self, texts: List[str], batch_size: int, show_progress: bool) -> np.ndarray:
        """Extract embeddings using SentenceTransformer.
        
        Args:
            texts: List of texts to embed.
            batch_size: Batch size for processing.
            show_progress: Whether to show progress bar.
        
        Returns:
            Embedding matrix of shape (n_texts, embedding_dim).
        """
        self.load_model()
        
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=self.normalize,
        )
        
        return embeddings


class OpenAICompatibleProvider(EmbeddingProvider):
    """OpenAI-compatible API provider for OpenRouter, HuggingFace Inference, etc."""
    
    def __init__(
        self,
        api_key: str,
        api_base_url: str,
        model_name: str,
        normalize: bool = True,
        max_batch_size: int = 100,
    ):
        """Initialize OpenAI-compatible API provider.
        
        Args:
            api_key: API key for authentication.
            api_base_url: Base URL for API endpoint.
            model_name: Model name to use (e.g., "text-embedding-3-small").
            normalize: Whether to L2-normalize embeddings.
            max_batch_size: Maximum batch size for API calls (to respect rate limits).
        """
        self.api_key = api_key
        self.api_base_url = api_base_url
        self.model_name = model_name
        self.normalize = normalize
        self.max_batch_size = max_batch_size
        self.client = None
    
    def load_client(self) -> None:
        """Initialize the OpenAI client."""
        if self.client is None:
            try:
                from openai import OpenAI
                self.client = OpenAI(
                    api_key=self.api_key,
                    base_url=self.api_base_url,
                )
            except ImportError:
                raise RuntimeError(
                    "OpenAI library not installed. Install with: pip install openai"
                )
            except Exception as e:
                raise RuntimeError(f"Failed to initialize OpenAI client: {e}")
    
    def encode(self, texts: List[str], batch_size: int, show_progress: bool) -> np.ndarray:
        """Extract embeddings using OpenAI-compatible API.
        
        Args:
            texts: List of texts to embed.
            batch_size: Batch size for processing (capped at max_batch_size).
            show_progress: Whether to show progress bar.
        
        Returns:
            Embedding matrix of shape (n_texts, embedding_dim).
        """
        self.load_client()
        
        # Cap batch size for API constraints
        effective_batch_size = min(batch_size, self.max_batch_size)
        
        all_embeddings = []
        iterator = range(0, len(texts), effective_batch_size)
        
        if show_progress:
            iterator = tqdm(iterator, desc="Embedding", unit="batch")
        
        for i in iterator:
            batch = texts[i:i + effective_batch_size]
            
            try:
                response = self.client.embeddings.create(
                    input=batch,
                    model=self.model_name,
                )
                
                # Extract embeddings from response
                batch_embeddings = [item.embedding for item in response.data]
                all_embeddings.extend(batch_embeddings)
                
            except Exception as e:
                raise RuntimeError(
                    f"API embedding request failed: {e}\n"
                    f"Check your API key, base URL, and model name."
                )
        
        embeddings = np.array(all_embeddings, dtype=np.float32)
        
        # L2 normalize if requested
        if self.normalize:
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            embeddings = embeddings / (norms + 1e-8)
        
        return embeddings


class Embedder:
    """Extract embeddings from text using multiple providers or load pre-computed embeddings.
    
    Supports:
    - Local HuggingFace models via sentence-transformers
    - OpenAI-compatible APIs (OpenRouter, HuggingFace Inference, OpenAI)
    - Text files (one sentence/token per line)
    - CSV files (specify column to embed)
    - Vocab files (wordlist, one word per line)
    - Pre-computed .npy embedding matrices
    """
    
    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        batch_size: int = 64,
        device: str = "auto",
        normalize: bool = True,
        provider: str = "huggingface_local",
        api_key: Optional[str] = None,
        api_base_url: Optional[str] = None,
        api_model_name: Optional[str] = None,
    ):
        """Initialize Embedder.
        
        Args:
            model_name: HuggingFace model name or path (for huggingface_local).
            batch_size: Batch size for embedding extraction.
            device: Device to use ("auto", "cpu", "cuda") for local models.
            normalize: Whether to L2-normalize embeddings.
            provider: Embedding provider ("huggingface_local" or "openai_compatible").
            api_key: API key for OpenAI-compatible providers.
            api_base_url: Base URL for OpenAI-compatible APIs.
            api_model_name: Model name for API (overrides model_name for API providers).
        """
        self.batch_size = batch_size
        self.normalize = normalize
        self.provider_name = provider
        
        # Auto-detect device for local models
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        # Initialize appropriate provider
        if provider == "huggingface_local":
            self.provider: EmbeddingProvider = HuggingFaceLocalProvider(
                model_name=model_name,
                device=self.device,
                normalize=normalize,
            )
        elif provider == "openai_compatible":
            if not api_key:
                raise ValueError(
                    "API key required for openai_compatible provider. "
                    "Set via --api-key flag or OPENAI_API_KEY environment variable."
                )
            if not api_base_url:
                api_base_url = "https://api.openai.com/v1"
            
            # Use api_model_name if provided, otherwise fall back to model_name
            effective_model = api_model_name or model_name
            
            self.provider = OpenAICompatibleProvider(
                api_key=api_key,
                api_base_url=api_base_url,
                model_name=effective_model,
                normalize=normalize,
            )
        else:
            raise ValueError(
                f"Unknown provider: {provider}. "
                f"Supported: 'huggingface_local', 'openai_compatible'"
            )
    
    def embed_texts(
        self,
        texts: List[str],
        show_progress: bool = True,
    ) -> np.ndarray:
        """Extract embeddings from text list.
        
        Args:
            texts: List of texts to embed.
            show_progress: Whether to show progress bar.
        
        Returns:
            Embedding matrix of shape (n_texts, embedding_dim).
        """
        return self.provider.encode(texts, self.batch_size, show_progress)
    
    def load_text_file(
        self,
        filepath: str,
        min_tokens: int = 20,
    ) -> Tuple[List[str], np.ndarray]:
        """Load texts from file and extract embeddings.
        
        Args:
            filepath: Path to text file (one sentence/token per line).
            min_tokens: Minimum number of tokens required.
        
        Returns:
            Tuple of (labels, embeddings).
        
        Raises:
            ValueError: If file has fewer than min_tokens lines.
        """
        with open(filepath, "r", encoding="utf-8") as f:
            texts = [line.strip() for line in f if line.strip()]
        
        if len(texts) < min_tokens:
            raise ValueError(
                f"Corpus too small: found {len(texts)} tokens, need at least {min_tokens}. "
                f"Please provide a larger corpus."
            )
        
        print(f"✓ Loaded {len(texts)} texts from {filepath}")
        embeddings = self.embed_texts(texts)
        
        return texts, embeddings
    
    def load_csv_file(
        self,
        filepath: str,
        column: str,
        min_tokens: int = 20,
    ) -> Tuple[List[str], np.ndarray]:
        """Load texts from CSV file and extract embeddings.
        
        Args:
            filepath: Path to CSV file.
            column: Column name containing text to embed.
            min_tokens: Minimum number of tokens required.
        
        Returns:
            Tuple of (labels, embeddings).
        
        Raises:
            ValueError: If column not found or file too small.
        """
        try:
            df = pd.read_csv(filepath)
        except Exception as e:
            raise ValueError(f"Failed to read CSV file {filepath}: {e}")
        
        if column not in df.columns:
            available = ", ".join(df.columns)
            raise ValueError(
                f"Column '{column}' not found in CSV. "
                f"Available columns: {available}"
            )
        
        texts = df[column].astype(str).tolist()
        texts = [t.strip() for t in texts if t.strip() and t.strip() != "nan"]
        
        if len(texts) < min_tokens:
            raise ValueError(
                f"Corpus too small: found {len(texts)} valid entries in column '{column}', "
                f"need at least {min_tokens}."
            )
        
        print(f"✓ Loaded {len(texts)} texts from column '{column}' in {filepath}")
        embeddings = self.embed_texts(texts)
        
        return texts, embeddings
    
    def load_vocab_file(
        self,
        filepath: str,
        min_tokens: int = 20,
    ) -> Tuple[List[str], np.ndarray]:
        """Load vocabulary from file and extract embeddings.
        
        Args:
            filepath: Path to vocab file (one word per line).
            min_tokens: Minimum number of tokens required.
        
        Returns:
            Tuple of (labels, embeddings).
        
        Raises:
            ValueError: If file has fewer than min_tokens lines.
        """
        return self.load_text_file(filepath, min_tokens)
    
    def load_precomputed(
        self,
        embed_file: str,
        labels_file: Optional[str] = None,
    ) -> Tuple[List[str], np.ndarray]:
        """Load pre-computed embeddings from .npy file.
        
        Args:
            embed_file: Path to .npy embedding file.
            labels_file: Optional path to labels file (one label per line).
        
        Returns:
            Tuple of (labels, embeddings).
        
        Raises:
            ValueError: If files don't exist or shapes don't match.
        """
        if not os.path.exists(embed_file):
            raise ValueError(f"Embedding file not found: {embed_file}")
        
        try:
            embeddings = np.load(embed_file)
        except Exception as e:
            raise ValueError(f"Failed to load embeddings from {embed_file}: {e}")
        
        if embeddings.ndim != 2:
            raise ValueError(
                f"Invalid embedding shape: expected 2D array, got {embeddings.shape}"
            )
        
        # Load labels if provided
        if labels_file:
            if not os.path.exists(labels_file):
                raise ValueError(f"Labels file not found: {labels_file}")
            
            with open(labels_file, "r", encoding="utf-8") as f:
                labels = [line.strip() for line in f if line.strip()]
            
            if len(labels) != len(embeddings):
                raise ValueError(
                    f"Label count mismatch: {len(labels)} labels vs {len(embeddings)} embeddings"
                )
        else:
            # Generate default labels
            labels = [f"token_{i}" for i in range(len(embeddings))]
        
        print(f"✓ Loaded {len(embeddings)} pre-computed embeddings from {embed_file}")
        
        return labels, embeddings
    
    def save_embeddings(
        self,
        embeddings: np.ndarray,
        labels: List[str],
        embed_file: str,
        labels_file: Optional[str] = None,
    ) -> None:
        """Save embeddings and labels to files.
        
        Args:
            embeddings: Embedding matrix to save.
            labels: List of labels.
            embed_file: Path to save embeddings (.npy).
            labels_file: Optional path to save labels (text file).
        """
        # Save embeddings
        np.save(embed_file, embeddings)
        print(f"✓ Saved embeddings to {embed_file}")
        
        # Save labels if requested
        if labels_file:
            with open(labels_file, "w", encoding="utf-8") as f:
                f.write("\n".join(labels))
            print(f"✓ Saved labels to {labels_file}")
