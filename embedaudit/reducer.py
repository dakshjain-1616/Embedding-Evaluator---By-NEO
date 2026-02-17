"""Dimensionality reduction module for embeddings."""
from typing import Literal, Optional
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

try:
    import umap
    UMAP_AVAILABLE = True
except ImportError:
    UMAP_AVAILABLE = False


class Reducer:
    """Dimensionality reduction wrapper for PCA, UMAP, and t-SNE.
    
    Supports:
    - PCA for fast intermediate reduction
    - UMAP for final 2D visualization (preferred)
    - t-SNE fallback if UMAP unavailable
    """
    
    def __init__(
        self,
        method: Literal["pca", "umap", "tsne"] = "umap",
        n_components: int = 2,
        random_seed: int = 42,
        **kwargs,
    ):
        """Initialize Reducer.
        
        Args:
            method: Reduction method ("pca", "umap", "tsne").
            n_components: Number of dimensions to reduce to.
            random_seed: Random seed for reproducibility.
            **kwargs: Additional method-specific parameters.
        """
        self.method = method
        self.n_components = n_components
        self.random_seed = random_seed
        self.kwargs = kwargs
        
        # Check UMAP availability
        if method == "umap" and not UMAP_AVAILABLE:
            print("⚠ UMAP not available, falling back to t-SNE")
            self.method = "tsne"
        
        self.reducer = None
    
    def fit_transform(self, embeddings: np.ndarray) -> np.ndarray:
        """Fit reducer and transform embeddings.
        
        Args:
            embeddings: Input embeddings of shape (n_samples, n_features).
        
        Returns:
            Reduced embeddings of shape (n_samples, n_components).
        """
        if self.method == "pca":
            return self._reduce_pca(embeddings)
        elif self.method == "umap":
            return self._reduce_umap(embeddings)
        elif self.method == "tsne":
            return self._reduce_tsne(embeddings)
        else:
            raise ValueError(f"Unknown reduction method: {self.method}")
    
    def _reduce_pca(self, embeddings: np.ndarray) -> np.ndarray:
        """Reduce using PCA.
        
        Args:
            embeddings: Input embeddings.
        
        Returns:
            Reduced embeddings.
        """
        self.reducer = PCA(
            n_components=self.n_components,
            random_state=self.random_seed,
            **self.kwargs,
        )
        reduced = self.reducer.fit_transform(embeddings)
        
        variance_explained = self.reducer.explained_variance_ratio_.sum()
        print(f"✓ PCA reduction: {embeddings.shape[1]}D → {self.n_components}D "
              f"(variance explained: {variance_explained:.2%})")
        
        return reduced
    
    def _reduce_umap(self, embeddings: np.ndarray) -> np.ndarray:
        """Reduce using UMAP.
        
        Args:
            embeddings: Input embeddings.
        
        Returns:
            Reduced embeddings.
        """
        # Set defaults if not provided
        n_neighbors = self.kwargs.get("n_neighbors", 15)
        min_dist = self.kwargs.get("min_dist", 0.1)
        metric = self.kwargs.get("metric", "cosine")
        
        self.reducer = umap.UMAP(
            n_components=self.n_components,
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            metric=metric,
            random_state=self.random_seed,
        )
        
        reduced = self.reducer.fit_transform(embeddings)
        
        print(f"✓ UMAP reduction: {embeddings.shape[1]}D → {self.n_components}D "
              f"(n_neighbors={n_neighbors}, min_dist={min_dist})")
        
        return reduced
    
    def _reduce_tsne(self, embeddings: np.ndarray) -> np.ndarray:
        """Reduce using t-SNE.
        
        Args:
            embeddings: Input embeddings.
        
        Returns:
            Reduced embeddings.
        """
        # Set defaults if not provided
        perplexity = self.kwargs.get("perplexity", 30)
        
        # Adjust perplexity if too large for dataset
        max_perplexity = (len(embeddings) - 1) // 3
        if perplexity > max_perplexity:
            perplexity = max(5, max_perplexity)
            print(f"⚠ Adjusted t-SNE perplexity to {perplexity} for dataset size")
        
        self.reducer = TSNE(
            n_components=self.n_components,
            perplexity=perplexity,
            random_state=self.random_seed,
            **self.kwargs,
        )
        
        reduced = self.reducer.fit_transform(embeddings)
        
        print(f"✓ t-SNE reduction: {embeddings.shape[1]}D → {self.n_components}D "
              f"(perplexity={perplexity})")
        
        return reduced
    
    @staticmethod
    def reduce_for_clustering(
        embeddings: np.ndarray,
        target_dims: int = 50,
        random_seed: int = 42,
    ) -> np.ndarray:
        """Fast PCA reduction for clustering pre-processing.
        
        Args:
            embeddings: Input embeddings.
            target_dims: Target dimensionality (default: 50).
            random_seed: Random seed.
        
        Returns:
            Reduced embeddings.
        """
        if embeddings.shape[1] <= target_dims:
            print(f"✓ Embeddings already {embeddings.shape[1]}D, skipping PCA")
            return embeddings
        
        reducer = Reducer(method="pca", n_components=target_dims, random_seed=random_seed)
        return reducer.fit_transform(embeddings)
