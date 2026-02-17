"""Visualization module for embedding space analysis."""
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics.pairwise import cosine_similarity

try:
    import plotly.graph_objects as go
    import plotly.express as px
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False


class Visualizer:
    """Generate visualizations for embedding space analysis.
    
    Supports:
    - 2D cluster scatter plots with labels
    - Anomaly overlays by severity
    - Cluster centroid similarity heatmaps
    - Anomaly summary bar charts
    - Model comparison side-by-side plots
    - Interactive Plotly versions (optional)
    """
    
    def __init__(self, output_dir: str, interactive: bool = False):
        """Initialize Visualizer.
        
        Args:
            output_dir: Directory to save plots.
            interactive: Whether to generate interactive Plotly plots.
        """
        self.output_dir = output_dir
        self.interactive = interactive and PLOTLY_AVAILABLE
        
        if self.interactive and not PLOTLY_AVAILABLE:
            print("⚠ Plotly not available, falling back to static plots")
        
        # Set style
        sns.set_style("whitegrid")
        plt.rcParams['figure.dpi'] = 100
    
    def plot_clusters(
        self,
        embeddings_2d: np.ndarray,
        labels: List[str],
        cluster_labels: np.ndarray,
        centroids_2d: Optional[np.ndarray] = None,
        title: str = "Embedding Space Clusters",
    ) -> str:
        """Plot 2D cluster map with token labels.
        
        Args:
            embeddings_2d: 2D embeddings (n_samples, 2).
            labels: Token labels.
            cluster_labels: Cluster assignments.
            centroids_2d: Optional 2D centroids.
            title: Plot title.
        
        Returns:
            Path to saved plot.
        """
        if self.interactive:
            return self._plot_clusters_interactive(
                embeddings_2d, labels, cluster_labels, centroids_2d, title
            )
        else:
            return self._plot_clusters_static(
                embeddings_2d, labels, cluster_labels, centroids_2d, title
            )
    
    def _plot_clusters_static(
        self,
        embeddings_2d: np.ndarray,
        labels: List[str],
        cluster_labels: np.ndarray,
        centroids_2d: Optional[np.ndarray] = None,
        title: str = "Embedding Space Clusters",
    ) -> str:
        """Static matplotlib cluster plot."""
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Get unique clusters
        unique_clusters = sorted(set(cluster_labels))
        n_clusters = len([c for c in unique_clusters if c != -1])
        
        # Color palette
        colors = sns.color_palette("husl", n_clusters)
        color_map = {cluster: colors[i] for i, cluster in enumerate(unique_clusters) if cluster != -1}
        color_map[-1] = (0.5, 0.5, 0.5)  # Gray for noise
        
        # Plot points
        for cluster in unique_clusters:
            mask = cluster_labels == cluster
            cluster_embeddings = embeddings_2d[mask]
            
            label = f"Cluster {cluster}" if cluster != -1 else "Noise"
            color = color_map[cluster]
            
            ax.scatter(
                cluster_embeddings[:, 0],
                cluster_embeddings[:, 1],
                c=[color],
                label=label,
                alpha=0.6,
                s=50,
            )
        
        # Plot centroids
        if centroids_2d is not None:
            ax.scatter(
                centroids_2d[:, 0],
                centroids_2d[:, 1],
                c='black',
                marker='X',
                s=200,
                label='Centroids',
                edgecolors='white',
                linewidths=2,
            )
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('Dimension 1')
        ax.set_ylabel('Dimension 2')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        plt.tight_layout()
        
        output_path = os.path.join(self.output_dir, "cluster_map.png")
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Saved cluster map to {output_path}")
        return output_path
    
    def _plot_clusters_interactive(
        self,
        embeddings_2d: np.ndarray,
        labels: List[str],
        cluster_labels: np.ndarray,
        centroids_2d: Optional[np.ndarray] = None,
        title: str = "Embedding Space Clusters",
    ) -> str:
        """Interactive Plotly cluster plot."""
        fig = go.Figure()
        
        unique_clusters = sorted(set(cluster_labels))
        
        for cluster in unique_clusters:
            mask = cluster_labels == cluster
            cluster_embeddings = embeddings_2d[mask]
            cluster_labels_text = [labels[i] for i in np.where(mask)[0]]
            
            label = f"Cluster {cluster}" if cluster != -1 else "Noise"
            
            fig.add_trace(go.Scatter(
                x=cluster_embeddings[:, 0],
                y=cluster_embeddings[:, 1],
                mode='markers',
                name=label,
                text=cluster_labels_text,
                hovertemplate='%{text}<extra></extra>',
                marker=dict(size=8, opacity=0.6),
            ))
        
        if centroids_2d is not None:
            fig.add_trace(go.Scatter(
                x=centroids_2d[:, 0],
                y=centroids_2d[:, 1],
                mode='markers',
                name='Centroids',
                marker=dict(size=15, color='black', symbol='x', line=dict(width=2, color='white')),
            ))
        
        fig.update_layout(
            title=title,
            xaxis_title='Dimension 1',
            yaxis_title='Dimension 2',
            hovermode='closest',
        )
        
        output_path = os.path.join(self.output_dir, "cluster_map.html")
        fig.write_html(output_path)
        
        print(f"✓ Saved interactive cluster map to {output_path}")
        return output_path
    
    def plot_anomalies(
        self,
        embeddings_2d: np.ndarray,
        labels: List[str],
        anomalies: Dict[str, List[Dict]],
        severity_filter: Optional[str] = None,
    ) -> str:
        """Plot anomaly overlay on embedding space.
        
        Args:
            embeddings_2d: 2D embeddings.
            labels: Token labels.
            anomalies: Anomaly results from auditor.
            severity_filter: Optional severity filter ("low", "medium", "high").
        
        Returns:
            Path to saved plot.
        """
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Plot all points in gray
        ax.scatter(
            embeddings_2d[:, 0],
            embeddings_2d[:, 1],
            c='lightgray',
            alpha=0.3,
            s=30,
        )
        
        # Collect anomaly indices by severity
        severity_colors = {"high": "red", "medium": "orange", "low": "yellow"}
        severity_indices = {"high": set(), "medium": set(), "low": set()}
        
        for check, check_anomalies in anomalies.items():
            if check == "E":  # Skip global check
                continue
            
            for anomaly in check_anomalies:
                idx = anomaly["index"]
                severity = anomaly.get("severity", "medium")
                severity_indices[severity].add(idx)
        
        # Plot anomalies by severity
        for severity in ["low", "medium", "high"]:
            if severity_filter and severity != severity_filter:
                continue
            
            indices = list(severity_indices[severity])
            if indices:
                ax.scatter(
                    embeddings_2d[indices, 0],
                    embeddings_2d[indices, 1],
                    c=severity_colors[severity],
                    label=f"{severity.capitalize()} severity",
                    alpha=0.7,
                    s=100,
                    edgecolors='black',
                    linewidths=1,
                )
        
        ax.set_title("Anomaly Overlay", fontsize=14, fontweight='bold')
        ax.set_xlabel('Dimension 1')
        ax.set_ylabel('Dimension 2')
        ax.legend()
        
        plt.tight_layout()
        
        output_path = os.path.join(self.output_dir, "anomaly_overlay.png")
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Saved anomaly overlay to {output_path}")
        return output_path
    
    def plot_centroid_heatmap(
        self,
        centroids: np.ndarray,
        cluster_ids: Optional[List[int]] = None,
    ) -> str:
        """Plot cluster centroid similarity heatmap.
        
        Args:
            centroids: Cluster centroids (n_clusters, n_features).
            cluster_ids: Optional cluster IDs for labels.
        
        Returns:
            Path to saved plot.
        """
        # Calculate similarity matrix
        similarity = cosine_similarity(centroids)
        
        # Create labels
        if cluster_ids is None:
            cluster_ids = list(range(len(centroids)))
        
        labels = [f"C{cid}" for cid in cluster_ids]
        
        # Plot heatmap
        fig, ax = plt.subplots(figsize=(10, 8))
        
        sns.heatmap(
            similarity,
            annot=True,
            fmt='.2f',
            cmap='coolwarm',
            xticklabels=labels,
            yticklabels=labels,
            vmin=0,
            vmax=1,
            ax=ax,
        )
        
        ax.set_title("Cluster Centroid Similarity", fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        output_path = os.path.join(self.output_dir, "centroid_heatmap.png")
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Saved centroid heatmap to {output_path}")
        return output_path
    
    def plot_anomaly_summary(
        self,
        severity_breakdown: Dict[str, Dict[str, int]],
    ) -> str:
        """Plot anomaly summary bar chart.
        
        Args:
            severity_breakdown: Severity counts per check.
        
        Returns:
            Path to saved plot.
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        checks = sorted(severity_breakdown.keys())
        severities = ["low", "medium", "high"]
        colors = {"low": "yellow", "medium": "orange", "high": "red"}
        
        x = np.arange(len(checks))
        width = 0.25
        
        for i, severity in enumerate(severities):
            counts = [severity_breakdown[check][severity] for check in checks]
            ax.bar(
                x + i * width,
                counts,
                width,
                label=severity.capitalize(),
                color=colors[severity],
                edgecolor='black',
            )
        
        ax.set_xlabel('Check ID')
        ax.set_ylabel('Anomaly Count')
        ax.set_title('Anomaly Summary by Severity', fontsize=14, fontweight='bold')
        ax.set_xticks(x + width)
        ax.set_xticklabels(checks)
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        
        output_path = os.path.join(self.output_dir, "anomaly_summary.png")
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Saved anomaly summary to {output_path}")
        return output_path
    
    def plot_comparison(
        self,
        embeddings_2d_a: np.ndarray,
        embeddings_2d_b: np.ndarray,
        labels: List[str],
        label_a: str = "Model A",
        label_b: str = "Model B",
    ) -> str:
        """Plot side-by-side comparison of two embedding spaces.
        
        Args:
            embeddings_2d_a: 2D embeddings from model A.
            embeddings_2d_b: 2D embeddings from model B.
            labels: Token labels.
            label_a: Name for model A.
            label_b: Name for model B.
        
        Returns:
            Path to saved plot.
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
        
        # Plot A
        ax1.scatter(embeddings_2d_a[:, 0], embeddings_2d_a[:, 1], alpha=0.6, s=50)
        ax1.set_title(label_a, fontsize=14, fontweight='bold')
        ax1.set_xlabel('Dimension 1')
        ax1.set_ylabel('Dimension 2')
        
        # Plot B
        ax2.scatter(embeddings_2d_b[:, 0], embeddings_2d_b[:, 1], alpha=0.6, s=50)
        ax2.set_title(label_b, fontsize=14, fontweight='bold')
        ax2.set_xlabel('Dimension 1')
        ax2.set_ylabel('Dimension 2')
        
        plt.tight_layout()
        
        output_path = os.path.join(self.output_dir, "comparison_plot.png")
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Saved comparison plot to {output_path}")
        return output_path
