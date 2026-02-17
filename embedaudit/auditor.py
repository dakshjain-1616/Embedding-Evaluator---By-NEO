"""Semantic anomaly detection module for embedding spaces."""
from typing import Dict, List, Optional, Set, Tuple
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances


class Auditor:
    """Semantic anomaly detector for embedding spaces.
    
    Implements 5 semantic inconsistency checks:
    - Check A: Intra-cluster outliers (distance to centroid > N std devs)
    - Check B: Boundary-ambiguous tokens (high distance ratios)
    - Check C: Isolated tokens (low cohesion, high percentile distance)
    - Check D: Polarity mismatches (contradictory nearest neighbors)
    - Check E: Global similarity collapse (avg pairwise similarity > threshold)
    """
    
    def __init__(
        self,
        embeddings: np.ndarray,
        labels: List[str],
        cluster_labels: np.ndarray,
        centroids: Optional[np.ndarray] = None,
        outlier_std: float = 2.0,
        boundary_ratio: float = 0.85,
        isolation_percentile: float = 90,
        collapse_threshold: float = 0.92,
        polarity_threshold: float = 0.3,
    ):
        """Initialize Auditor.
        
        Args:
            embeddings: Embedding matrix (n_samples, n_features).
            labels: Token/text labels.
            cluster_labels: Cluster assignments.
            centroids: Cluster centroids (n_clusters, n_features).
            outlier_std: Std dev threshold for outlier detection.
            boundary_ratio: Distance ratio threshold for boundary detection.
            isolation_percentile: Percentile threshold for isolation detection.
            collapse_threshold: Similarity threshold for collapse detection.
            polarity_threshold: Similarity threshold for polarity detection.
        """
        self.embeddings = embeddings
        self.labels = labels
        self.cluster_labels = cluster_labels
        self.centroids = centroids
        self.outlier_std = outlier_std
        self.boundary_ratio = boundary_ratio
        self.isolation_percentile = isolation_percentile
        self.collapse_threshold = collapse_threshold
        self.polarity_threshold = polarity_threshold
        
        self.anomalies: Dict[str, List[Dict]] = {
            "A": [],  # Intra-cluster outliers
            "B": [],  # Boundary-ambiguous
            "C": [],  # Isolated tokens
            "D": [],  # Polarity mismatches
            "E": [],  # Global collapse
        }
        
        # Pre-compute similarity matrix for efficiency
        self.similarity_matrix = cosine_similarity(embeddings)
    
    def run_all_checks(self, checks: Optional[Set[str]] = None) -> Dict[str, List[Dict]]:
        """Run all or selected anomaly checks.
        
        Args:
            checks: Set of check IDs to run (None = all).
        
        Returns:
            Dictionary mapping check ID to list of anomalies.
        """
        if checks is None:
            checks = {"A", "B", "C", "D", "E"}
        
        if "A" in checks:
            self._check_a_intra_cluster_outliers()
        
        if "B" in checks:
            self._check_b_boundary_ambiguous()
        
        if "C" in checks:
            self._check_c_isolated_tokens()
        
        if "D" in checks:
            self._check_d_polarity_mismatches()
        
        if "E" in checks:
            self._check_e_global_collapse()
        
        return self.anomalies
    
    def _check_a_intra_cluster_outliers(self) -> None:
        """Check A: Detect tokens far from their cluster centroid."""
        if self.centroids is None:
            print("⚠ Skipping Check A: centroids not available")
            return
        
        outliers = []
        
        unique_clusters = set(self.cluster_labels)
        if -1 in unique_clusters:
            unique_clusters.remove(-1)  # Skip noise
        
        for cluster_id in unique_clusters:
            mask = self.cluster_labels == cluster_id
            cluster_embeddings = self.embeddings[mask]
            cluster_indices = np.where(mask)[0]
            
            if cluster_id >= len(self.centroids):
                continue
            
            centroid = self.centroids[cluster_id]
            
            # Calculate distances to centroid
            distances = euclidean_distances(cluster_embeddings, centroid.reshape(1, -1)).flatten()
            
            # Calculate threshold (mean + N*std)
            mean_dist = distances.mean()
            std_dist = distances.std()
            threshold = mean_dist + self.outlier_std * std_dist
            
            # Find outliers
            outlier_mask = distances > threshold
            
            for idx, dist in zip(cluster_indices[outlier_mask], distances[outlier_mask]):
                severity = self._calculate_severity(dist, threshold, mean_dist, std_dist)
                outliers.append({
                    "token": self.labels[idx],
                    "index": int(idx),
                    "cluster": int(cluster_id),
                    "distance": float(dist),
                    "threshold": float(threshold),
                    "severity": severity,
                })
        
        self.anomalies["A"] = outliers
        print(f"✓ Check A (Intra-cluster outliers): {len(outliers)} anomalies")
    
    def _check_b_boundary_ambiguous(self) -> None:
        """Check B: Detect tokens close to multiple cluster boundaries."""
        if self.centroids is None:
            print("⚠ Skipping Check B: centroids not available")
            return
        
        ambiguous = []
        
        for idx in range(len(self.embeddings)):
            cluster_id = self.cluster_labels[idx]
            
            if cluster_id == -1:
                continue  # Skip noise
            
            embedding = self.embeddings[idx].reshape(1, -1)
            
            # Calculate distances to all centroids
            distances = euclidean_distances(embedding, self.centroids).flatten()
            
            # Find own cluster distance and nearest foreign cluster
            own_dist = distances[cluster_id]
            foreign_distances = np.delete(distances, cluster_id)
            
            if len(foreign_distances) == 0:
                continue
            
            nearest_foreign_dist = foreign_distances.min()
            
            # Calculate ratio
            ratio = own_dist / nearest_foreign_dist if nearest_foreign_dist > 0 else 0
            
            # Flag if ratio is high (close to boundary)
            if ratio >= self.boundary_ratio:
                severity = "high" if ratio >= 0.95 else ("medium" if ratio >= 0.90 else "low")
                ambiguous.append({
                    "token": self.labels[idx],
                    "index": int(idx),
                    "cluster": int(cluster_id),
                    "own_distance": float(own_dist),
                    "foreign_distance": float(nearest_foreign_dist),
                    "ratio": float(ratio),
                    "severity": severity,
                })
        
        self.anomalies["B"] = ambiguous
        print(f"✓ Check B (Boundary-ambiguous): {len(ambiguous)} anomalies")
    
    def _check_c_isolated_tokens(self) -> None:
        """Check C: Detect tokens with low cohesion to neighbors."""
        isolated = []
        
        # Calculate mean similarity to top-K nearest neighbors
        k = min(10, len(self.embeddings) - 1)
        
        for idx in range(len(self.embeddings)):
            # Get similarities to all other tokens
            similarities = self.similarity_matrix[idx].copy()
            similarities[idx] = -1  # Exclude self
            
            # Get top-K nearest neighbors
            top_k_indices = np.argsort(similarities)[-k:]
            top_k_sims = similarities[top_k_indices]
            
            # Calculate mean cohesion
            cohesion = top_k_sims.mean()
            
            # Calculate percentile threshold
            all_cohesions = []
            for i in range(len(self.embeddings)):
                sims = self.similarity_matrix[i].copy()
                sims[i] = -1
                top_k = np.sort(sims)[-k:]
                all_cohesions.append(top_k.mean())
            
            threshold = np.percentile(all_cohesions, 100 - self.isolation_percentile)
            
            # Flag if cohesion is below threshold
            if cohesion < threshold:
                severity = "high" if cohesion < threshold * 0.8 else ("medium" if cohesion < threshold * 0.9 else "low")
                isolated.append({
                    "token": self.labels[idx],
                    "index": int(idx),
                    "cluster": int(self.cluster_labels[idx]),
                    "cohesion": float(cohesion),
                    "threshold": float(threshold),
                    "severity": severity,
                })
        
        self.anomalies["C"] = isolated
        print(f"✓ Check C (Isolated tokens): {len(isolated)} anomalies")
    
    def _check_d_polarity_mismatches(self) -> None:
        """Check D: Detect tokens with contradictory nearest neighbors."""
        mismatches = []
        
        k = min(5, len(self.embeddings) - 1)
        
        for idx in range(len(self.embeddings)):
            cluster_id = self.cluster_labels[idx]
            
            if cluster_id == -1:
                continue
            
            # Get top-K nearest neighbors
            similarities = self.similarity_matrix[idx].copy()
            similarities[idx] = -1
            top_k_indices = np.argsort(similarities)[-k:]
            
            # Count neighbors from different clusters
            neighbor_clusters = self.cluster_labels[top_k_indices]
            foreign_count = np.sum(neighbor_clusters != cluster_id)
            
            # Calculate foreign ratio
            foreign_ratio = foreign_count / k
            
            # Flag if majority of neighbors are from different clusters
            if foreign_ratio > 0.5:
                # Additional check: low similarity to cluster centroid
                if self.centroids is not None and cluster_id < len(self.centroids):
                    centroid_sim = cosine_similarity(
                        self.embeddings[idx].reshape(1, -1),
                        self.centroids[cluster_id].reshape(1, -1)
                    )[0, 0]
                    
                    if centroid_sim < self.polarity_threshold:
                        severity = "high" if foreign_ratio > 0.8 else ("medium" if foreign_ratio > 0.6 else "low")
                        mismatches.append({
                            "token": self.labels[idx],
                            "index": int(idx),
                            "cluster": int(cluster_id),
                            "foreign_ratio": float(foreign_ratio),
                            "centroid_similarity": float(centroid_sim),
                            "severity": severity,
                        })
        
        self.anomalies["D"] = mismatches
        print(f"✓ Check D (Polarity mismatches): {len(mismatches)} anomalies")
    
    def _check_e_global_collapse(self) -> None:
        """Check E: Detect global similarity collapse."""
        # Calculate average pairwise similarity
        n = len(self.embeddings)
        
        # Exclude diagonal
        mask = ~np.eye(n, dtype=bool)
        avg_similarity = self.similarity_matrix[mask].mean()
        
        if avg_similarity > self.collapse_threshold:
            self.anomalies["E"] = [{
                "type": "global_collapse",
                "avg_similarity": float(avg_similarity),
                "threshold": float(self.collapse_threshold),
                "severity": "high",
                "message": f"High average pairwise similarity ({avg_similarity:.3f}) suggests "
                          f"embedding space collapse. Tokens may not be well-differentiated.",
            }]
            print(f"✓ Check E (Global collapse): WARNING - avg similarity {avg_similarity:.3f}")
        else:
            self.anomalies["E"] = []
            print(f"✓ Check E (Global collapse): OK - avg similarity {avg_similarity:.3f}")
    
    def _calculate_severity(
        self,
        value: float,
        threshold: float,
        mean: float,
        std: float,
    ) -> str:
        """Calculate severity level based on distance from threshold.
        
        Args:
            value: Measured value.
            threshold: Threshold value.
            mean: Mean value.
            std: Standard deviation.
        
        Returns:
            Severity level ("low", "medium", "high").
        """
        if value > mean + 3 * std:
            return "high"
        elif value > mean + 2.5 * std:
            return "medium"
        else:
            return "low"
    
    def get_summary(self) -> Dict[str, int]:
        """Get summary statistics of anomalies.
        
        Returns:
            Dictionary mapping check ID to anomaly count.
        """
        return {check: len(anomalies) for check, anomalies in self.anomalies.items()}
    
    def get_severity_breakdown(self) -> Dict[str, Dict[str, int]]:
        """Get severity breakdown for each check.
        
        Returns:
            Dictionary mapping check ID to severity counts.
        """
        breakdown = {}
        
        for check, anomalies in self.anomalies.items():
            if check == "E":  # Global check has different structure
                if anomalies:
                    breakdown[check] = {"high": 1, "medium": 0, "low": 0}
                else:
                    breakdown[check] = {"high": 0, "medium": 0, "low": 0}
            else:
                breakdown[check] = {"high": 0, "medium": 0, "low": 0}
                for anomaly in anomalies:
                    severity = anomaly.get("severity", "medium")
                    breakdown[check][severity] += 1
        
        return breakdown
