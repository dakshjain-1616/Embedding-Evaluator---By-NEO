"""Unit tests for clusterer module."""
import numpy as np
import pytest
from embedaudit.clusterer import Clusterer


def test_clusterer_initialization():
    """Test Clusterer initialization."""
    clusterer = Clusterer(
        method="kmeans",
        n_clusters=3,
        random_seed=42,
    )
    
    assert clusterer.method == "kmeans"
    assert clusterer.n_clusters == 3
    assert clusterer.random_seed == 42


def test_kmeans_clustering():
    """Test KMeans clustering."""
    # Create synthetic data with clear clusters
    np.random.seed(42)
    cluster1 = np.random.randn(30, 10) + np.array([5, 5, 0, 0, 0, 0, 0, 0, 0, 0])
    cluster2 = np.random.randn(30, 10) + np.array([0, 0, 5, 5, 0, 0, 0, 0, 0, 0])
    cluster3 = np.random.randn(30, 10) + np.array([0, 0, 0, 0, 5, 5, 0, 0, 0, 0])
    
    embeddings = np.vstack([cluster1, cluster2, cluster3])
    
    clusterer = Clusterer(method="kmeans", n_clusters=3, random_seed=42)
    labels = clusterer.fit(embeddings)
    
    assert len(labels) == 90
    assert len(set(labels)) == 3
    assert clusterer.silhouette_ is not None
    assert clusterer.centroids_ is not None
    assert clusterer.centroids_.shape == (3, 10)


def test_hdbscan_clustering():
    """Test HDBSCAN clustering."""
    np.random.seed(42)
    cluster1 = np.random.randn(30, 10) + np.array([5, 5, 0, 0, 0, 0, 0, 0, 0, 0])
    cluster2 = np.random.randn(30, 10) + np.array([0, 0, 5, 5, 0, 0, 0, 0, 0, 0])
    
    embeddings = np.vstack([cluster1, cluster2])
    
    clusterer = Clusterer(method="hdbscan", min_cluster_size=10, random_seed=42)
    labels = clusterer.fit(embeddings)
    
    assert len(labels) == 60
    assert len(set(labels)) >= 2  # At least 2 clusters (may include noise as -1)


def test_auto_select_k():
    """Test automatic K selection."""
    np.random.seed(42)
    cluster1 = np.random.randn(20, 5) + np.array([3, 0, 0, 0, 0])
    cluster2 = np.random.randn(20, 5) + np.array([0, 3, 0, 0, 0])
    
    embeddings = np.vstack([cluster1, cluster2])
    
    clusterer = Clusterer(method="kmeans", n_clusters=None, random_seed=42)
    labels = clusterer.fit(embeddings)
    
    assert clusterer.n_clusters is not None
    assert clusterer.n_clusters >= 2


def test_get_cluster_stats():
    """Test cluster statistics."""
    np.random.seed(42)
    embeddings = np.random.randn(50, 10)
    
    clusterer = Clusterer(method="kmeans", n_clusters=3, random_seed=42)
    clusterer.fit(embeddings)
    
    stats = clusterer.get_cluster_stats()
    
    assert len(stats) == 3
    for cluster_id, cluster_stats in stats.items():
        assert "size" in cluster_stats
        assert "percentage" in cluster_stats
        assert cluster_stats["size"] > 0
        assert 0 <= cluster_stats["percentage"] <= 100
