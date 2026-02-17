"""Unit tests for auditor module."""
import numpy as np
import pytest
from embedaudit.auditor import Auditor


def test_auditor_initialization():
    """Test Auditor initialization."""
    embeddings = np.random.randn(50, 10)
    labels = [f"token_{i}" for i in range(50)]
    cluster_labels = np.random.randint(0, 3, 50)
    
    auditor = Auditor(
        embeddings=embeddings,
        labels=labels,
        cluster_labels=cluster_labels,
        outlier_std=2.0,
    )
    
    assert auditor.embeddings.shape == (50, 10)
    assert len(auditor.labels) == 50
    assert len(auditor.cluster_labels) == 50


def test_check_a_outliers():
    """Test Check A (intra-cluster outliers)."""
    np.random.seed(42)
    
    # Create cluster with one clear outlier
    cluster = np.random.randn(20, 10)
    outlier = cluster.mean(axis=0) + 10  # Far from centroid
    embeddings = np.vstack([cluster, outlier.reshape(1, -1)])
    
    labels = [f"token_{i}" for i in range(21)]
    cluster_labels = np.zeros(21, dtype=int)
    
    # Calculate centroid
    centroids = np.array([embeddings.mean(axis=0)])
    
    auditor = Auditor(
        embeddings=embeddings,
        labels=labels,
        cluster_labels=cluster_labels,
        centroids=centroids,
        outlier_std=2.0,
    )
    
    auditor._check_a_intra_cluster_outliers()
    
    # Should detect at least the outlier
    assert len(auditor.anomalies["A"]) >= 1


def test_check_e_global_collapse():
    """Test Check E (global similarity collapse)."""
    np.random.seed(42)
    
    # Create highly similar embeddings (collapse scenario)
    base = np.random.randn(10)
    embeddings = np.array([base + np.random.randn(10) * 0.01 for _ in range(20)])
    
    labels = [f"token_{i}" for i in range(20)]
    cluster_labels = np.zeros(20, dtype=int)
    
    auditor = Auditor(
        embeddings=embeddings,
        labels=labels,
        cluster_labels=cluster_labels,
        collapse_threshold=0.9,
    )
    
    auditor._check_e_global_collapse()
    
    # Should detect collapse
    assert len(auditor.anomalies["E"]) > 0


def test_run_all_checks():
    """Test running all checks."""
    np.random.seed(42)
    embeddings = np.random.randn(30, 10)
    labels = [f"token_{i}" for i in range(30)]
    cluster_labels = np.random.randint(0, 3, 30)
    
    # Calculate centroids
    centroids = []
    for i in range(3):
        mask = cluster_labels == i
        centroids.append(embeddings[mask].mean(axis=0))
    centroids = np.array(centroids)
    
    auditor = Auditor(
        embeddings=embeddings,
        labels=labels,
        cluster_labels=cluster_labels,
        centroids=centroids,
    )
    
    anomalies = auditor.run_all_checks()
    
    # All checks should be present
    assert "A" in anomalies
    assert "B" in anomalies
    assert "C" in anomalies
    assert "D" in anomalies
    assert "E" in anomalies


def test_get_summary():
    """Test anomaly summary."""
    embeddings = np.random.randn(30, 10)
    labels = [f"token_{i}" for i in range(30)]
    cluster_labels = np.random.randint(0, 3, 30)
    
    auditor = Auditor(
        embeddings=embeddings,
        labels=labels,
        cluster_labels=cluster_labels,
    )
    
    auditor.run_all_checks()
    summary = auditor.get_summary()
    
    assert isinstance(summary, dict)
    assert len(summary) == 5
    
    for check in ["A", "B", "C", "D", "E"]:
        assert check in summary
        assert isinstance(summary[check], int)
