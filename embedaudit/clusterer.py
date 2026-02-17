"""Clustering module for embedding space analysis."""
from typing import Dict, List, Optional, Tuple
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import hdbscan


class Clusterer:
    """Clustering wrapper for HDBSCAN and KMeans.
    
    Supports:
    - HDBSCAN with auto min_cluster_size
    - KMeans with manual or auto K-selection (silhouette score)
    - "both" mode to run both algorithms and compare
    """
    
    def __init__(
        self,
        method: str = "hdbscan",
        n_clusters: Optional[int] = None,
        min_cluster_size: Optional[int] = None,
        random_seed: int = 42,
    ):
        """Initialize Clusterer.
        
        Args:
            method: Clustering method ("hdbscan", "kmeans", "both").
            n_clusters: Number of clusters for KMeans (None = auto-select).
            min_cluster_size: Min cluster size for HDBSCAN (None = auto-calculate).
            random_seed: Random seed for reproducibility.
        """
        self.method = method
        self.n_clusters = n_clusters
        self.min_cluster_size = min_cluster_size
        self.random_seed = random_seed
        
        self.labels_: Optional[np.ndarray] = None
        self.centroids_: Optional[np.ndarray] = None
        self.silhouette_: Optional[float] = None
        self.model_ = None
    
    def fit(self, embeddings: np.ndarray) -> np.ndarray:
        """Fit clustering model and return labels.
        
        Args:
            embeddings: Input embeddings of shape (n_samples, n_features).
        
        Returns:
            Cluster labels of shape (n_samples,).
        """
        if self.method == "hdbscan":
            return self._cluster_hdbscan(embeddings)
        elif self.method == "kmeans":
            return self._cluster_kmeans(embeddings)
        elif self.method == "both":
            return self._cluster_both(embeddings)
        else:
            raise ValueError(f"Unknown clustering method: {self.method}")
    
    def _cluster_hdbscan(self, embeddings: np.ndarray) -> np.ndarray:
        """Cluster using HDBSCAN.
        
        Args:
            embeddings: Input embeddings.
        
        Returns:
            Cluster labels.
        """
        # Auto-calculate min_cluster_size if not provided
        if self.min_cluster_size is None:
            self.min_cluster_size = max(5, int(np.sqrt(len(embeddings))))
        
        self.model_ = hdbscan.HDBSCAN(
            min_cluster_size=self.min_cluster_size,
            metric="euclidean",
            cluster_selection_method="eom",
        )
        
        self.labels_ = self.model_.fit_predict(embeddings)
        
        # Calculate statistics
        n_clusters = len(set(self.labels_)) - (1 if -1 in self.labels_ else 0)
        n_noise = np.sum(self.labels_ == -1)
        
        print(f"✓ HDBSCAN clustering: {n_clusters} clusters found "
              f"(min_cluster_size={self.min_cluster_size}, noise_points={n_noise})")
        
        # Calculate centroids (excluding noise)
        self._calculate_centroids(embeddings)
        
        # Calculate silhouette score (excluding noise points)
        if n_clusters > 1:
            valid_mask = self.labels_ != -1
            if np.sum(valid_mask) > n_clusters:
                self.silhouette_ = silhouette_score(
                    embeddings[valid_mask],
                    self.labels_[valid_mask],
                )
                print(f"  Silhouette score: {self.silhouette_:.3f}")
        
        return self.labels_
    
    def _cluster_kmeans(self, embeddings: np.ndarray) -> np.ndarray:
        """Cluster using KMeans.
        
        Args:
            embeddings: Input embeddings.
        
        Returns:
            Cluster labels.
        """
        # Auto-select K if not provided
        if self.n_clusters is None:
            self.n_clusters = self._auto_select_k(embeddings)
        
        self.model_ = KMeans(
            n_clusters=self.n_clusters,
            random_state=self.random_seed,
            n_init=10,
        )
        
        self.labels_ = self.model_.fit_predict(embeddings)
        self.centroids_ = self.model_.cluster_centers_
        
        # Calculate silhouette score
        if self.n_clusters > 1:
            self.silhouette_ = silhouette_score(embeddings, self.labels_)
            print(f"✓ KMeans clustering: {self.n_clusters} clusters "
                  f"(silhouette: {self.silhouette_:.3f})")
        else:
            print(f"✓ KMeans clustering: {self.n_clusters} cluster")
        
        return self.labels_
    
    def _cluster_both(self, embeddings: np.ndarray) -> np.ndarray:
        """Run both HDBSCAN and KMeans, return best by silhouette score.
        
        Args:
            embeddings: Input embeddings.
        
        Returns:
            Cluster labels from best method.
        """
        print("Running both HDBSCAN and KMeans...")
        
        # Run HDBSCAN
        hdbscan_clusterer = Clusterer(
            method="hdbscan",
            min_cluster_size=self.min_cluster_size,
            random_seed=self.random_seed,
        )
        hdbscan_labels = hdbscan_clusterer.fit(embeddings)
        hdbscan_score = hdbscan_clusterer.silhouette_
        
        # Run KMeans
        kmeans_clusterer = Clusterer(
            method="kmeans",
            n_clusters=self.n_clusters,
            random_seed=self.random_seed,
        )
        kmeans_labels = kmeans_clusterer.fit(embeddings)
        kmeans_score = kmeans_clusterer.silhouette_
        
        # Select best
        if hdbscan_score is not None and kmeans_score is not None:
            if hdbscan_score >= kmeans_score:
                print(f"✓ Selected HDBSCAN (silhouette: {hdbscan_score:.3f} vs {kmeans_score:.3f})")
                self.labels_ = hdbscan_labels
                self.silhouette_ = hdbscan_score
                self.centroids_ = hdbscan_clusterer.centroids_
                self.model_ = hdbscan_clusterer.model_
            else:
                print(f"✓ Selected KMeans (silhouette: {kmeans_score:.3f} vs {hdbscan_score:.3f})")
                self.labels_ = kmeans_labels
                self.silhouette_ = kmeans_score
                self.centroids_ = kmeans_clusterer.centroids_
                self.model_ = kmeans_clusterer.model_
        elif kmeans_score is not None:
            print("✓ Selected KMeans (HDBSCAN silhouette unavailable)")
            self.labels_ = kmeans_labels
            self.silhouette_ = kmeans_score
            self.centroids_ = kmeans_clusterer.centroids_
            self.model_ = kmeans_clusterer.model_
        else:
            print("✓ Selected HDBSCAN (default)")
            self.labels_ = hdbscan_labels
            self.silhouette_ = hdbscan_score
            self.centroids_ = hdbscan_clusterer.centroids_
            self.model_ = hdbscan_clusterer.model_
        
        return self.labels_
    
    def _auto_select_k(
        self,
        embeddings: np.ndarray,
        k_range: Tuple[int, int] = (2, 20),
    ) -> int:
        """Auto-select optimal K using silhouette score.
        
        Args:
            embeddings: Input embeddings.
            k_range: Range of K values to test (min, max).
        
        Returns:
            Optimal K value.
        """
        min_k, max_k = k_range
        max_k = min(max_k, len(embeddings) - 1)
        
        if max_k < min_k:
            return min_k
        
        best_k = min_k
        best_score = -1.0
        
        print(f"Auto-selecting K from range [{min_k}, {max_k}]...")
        
        for k in range(min_k, max_k + 1):
            kmeans = KMeans(n_clusters=k, random_state=self.random_seed, n_init=10)
            labels = kmeans.fit_predict(embeddings)
            score = silhouette_score(embeddings, labels)
            
            if score > best_score:
                best_score = score
                best_k = k
        
        print(f"  Selected K={best_k} (silhouette: {best_score:.3f})")
        
        return best_k
    
    def _calculate_centroids(self, embeddings: np.ndarray) -> None:
        """Calculate cluster centroids.
        
        Args:
            embeddings: Input embeddings.
        """
        if self.labels_ is None:
            return
        
        unique_labels = set(self.labels_)
        if -1 in unique_labels:
            unique_labels.remove(-1)  # Exclude noise
        
        unique_labels = sorted(unique_labels)
        
        centroids = []
        for label in unique_labels:
            mask = self.labels_ == label
            centroid = embeddings[mask].mean(axis=0)
            centroids.append(centroid)
        
        if centroids:
            self.centroids_ = np.array(centroids)
    
    def get_cluster_stats(self) -> Dict[int, Dict[str, float]]:
        """Get statistics for each cluster.
        
        Returns:
            Dictionary mapping cluster_id to stats (size, cohesion).
        """
        if self.labels_ is None:
            return {}
        
        stats = {}
        unique_labels = set(self.labels_)
        
        for label in unique_labels:
            if label == -1:
                continue  # Skip noise
            
            mask = self.labels_ == label
            size = np.sum(mask)
            
            stats[int(label)] = {
                "size": int(size),
                "percentage": float(size / len(self.labels_) * 100),
            }
        
        return stats
