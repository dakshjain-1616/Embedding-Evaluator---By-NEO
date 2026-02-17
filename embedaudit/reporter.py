"""Report generation module for embedding space analysis."""
import json
import os
from datetime import datetime
from typing import Any, Dict, List, Optional
from tabulate import tabulate


class Reporter:
    """Generate JSON and Markdown reports for audit results.
    
    Supports:
    - JSON reports with full metrics and anomalies
    - Markdown reports with human-readable summaries
    - run_metadata.json for reproducibility
    """
    
    def __init__(self, output_dir: str):
        """Initialize Reporter.
        
        Args:
            output_dir: Directory to save reports.
        """
        self.output_dir = output_dir
    
    def generate_full_report(
        self,
        labels: List[str],
        embeddings_shape: tuple,
        cluster_labels: List[int],
        cluster_stats: Dict[int, Dict[str, float]],
        anomalies: Dict[str, List[Dict]],
        severity_breakdown: Dict[str, Dict[str, int]],
        silhouette_score: Optional[float],
        metadata: Dict[str, Any],
        format: str = "both",
    ) -> List[str]:
        """Generate complete audit report.
        
        Args:
            labels: Token labels.
            embeddings_shape: Shape of embedding matrix.
            cluster_labels: Cluster assignments.
            cluster_stats: Per-cluster statistics.
            anomalies: Anomaly results.
            severity_breakdown: Severity counts per check.
            silhouette_score: Clustering quality score.
            metadata: Run metadata (config, timestamps, etc.).
            format: Report format ("json", "markdown", "both").
        
        Returns:
            List of generated report file paths.
        """
        report_paths = []
        
        # Generate JSON report
        if format in ["json", "both"]:
            json_path = self._generate_json_report(
                labels,
                embeddings_shape,
                cluster_labels,
                cluster_stats,
                anomalies,
                severity_breakdown,
                silhouette_score,
                metadata,
            )
            report_paths.append(json_path)
        
        # Generate Markdown report
        if format in ["markdown", "both"]:
            md_path = self._generate_markdown_report(
                labels,
                embeddings_shape,
                cluster_labels,
                cluster_stats,
                anomalies,
                severity_breakdown,
                silhouette_score,
                metadata,
            )
            report_paths.append(md_path)
        
        return report_paths
    
    def _generate_json_report(
        self,
        labels: List[str],
        embeddings_shape: tuple,
        cluster_labels: List[int],
        cluster_stats: Dict[int, Dict[str, float]],
        anomalies: Dict[str, List[Dict]],
        severity_breakdown: Dict[str, Dict[str, int]],
        silhouette_score: Optional[float],
        metadata: Dict[str, Any],
    ) -> str:
        """Generate JSON report."""
        report = {
            "metadata": metadata,
            "dataset": {
                "n_tokens": len(labels),
                "embedding_dim": embeddings_shape[1] if len(embeddings_shape) > 1 else 0,
            },
            "clustering": {
                "n_clusters": len(cluster_stats),
                "silhouette_score": silhouette_score,
                "cluster_stats": cluster_stats,
            },
            "anomalies": {
                "summary": {check: len(anoms) for check, anoms in anomalies.items()},
                "severity_breakdown": severity_breakdown,
                "details": anomalies,
            },
            "recommendations": self._generate_recommendations(anomalies, severity_breakdown),
        }
        
        output_path = os.path.join(self.output_dir, "audit_report.json")
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        
        print(f"✓ Saved JSON report to {output_path}")
        return output_path
    
    def _generate_markdown_report(
        self,
        labels: List[str],
        embeddings_shape: tuple,
        cluster_labels: List[int],
        cluster_stats: Dict[int, Dict[str, float]],
        anomalies: Dict[str, List[Dict]],
        severity_breakdown: Dict[str, Dict[str, int]],
        silhouette_score: Optional[float],
        metadata: Dict[str, Any],
    ) -> str:
        """Generate Markdown report."""
        lines = []
        
        # Header
        lines.append("# EmbedAudit Report")
        lines.append("")
        lines.append(f"**Generated:** {metadata.get('timestamp', 'N/A')}")
        lines.append(f"**Model:** {metadata.get('model', 'N/A')}")
        lines.append("")
        
        # Dataset Summary
        lines.append("## Dataset Summary")
        lines.append("")
        lines.append(f"- **Tokens Embedded:** {len(labels)}")
        lines.append(f"- **Embedding Dimension:** {embeddings_shape[1] if len(embeddings_shape) > 1 else 0}")
        lines.append("")
        
        # Clustering Results
        lines.append("## Clustering Results")
        lines.append("")
        lines.append(f"- **Number of Clusters:** {len(cluster_stats)}")
        if silhouette_score is not None:
            lines.append(f"- **Silhouette Score:** {silhouette_score:.3f}")
        lines.append("")
        
        # Cluster statistics table
        if cluster_stats:
            lines.append("### Cluster Statistics")
            lines.append("")
            table_data = []
            for cluster_id, stats in sorted(cluster_stats.items()):
                table_data.append([
                    f"Cluster {cluster_id}",
                    stats["size"],
                    f"{stats['percentage']:.1f}%",
                ])
            
            lines.append(tabulate(
                table_data,
                headers=["Cluster", "Size", "Percentage"],
                tablefmt="github",
            ))
            lines.append("")
        
        # Anomaly Summary
        lines.append("## Anomaly Detection Results")
        lines.append("")
        
        total_anomalies = sum(len(anoms) for check, anoms in anomalies.items() if check != "E")
        lines.append(f"**Total Anomalies Detected:** {total_anomalies}")
        lines.append("")
        
        # Anomaly breakdown table
        lines.append("### Anomaly Breakdown by Check")
        lines.append("")
        table_data = []
        check_names = {
            "A": "Intra-cluster outliers",
            "B": "Boundary-ambiguous tokens",
            "C": "Isolated tokens",
            "D": "Polarity mismatches",
            "E": "Global similarity collapse",
        }
        
        for check in ["A", "B", "C", "D", "E"]:
            anoms = anomalies.get(check, [])
            breakdown = severity_breakdown.get(check, {"low": 0, "medium": 0, "high": 0})
            
            if check == "E":
                count = 1 if anoms else 0
            else:
                count = len(anoms)
            
            table_data.append([
                check,
                check_names[check],
                count,
                breakdown["high"],
                breakdown["medium"],
                breakdown["low"],
            ])
        
        lines.append(tabulate(
            table_data,
            headers=["Check", "Description", "Total", "High", "Medium", "Low"],
            tablefmt="github",
        ))
        lines.append("")
        
        # Recommendations
        lines.append("## Recommendations")
        lines.append("")
        recommendations = self._generate_recommendations(anomalies, severity_breakdown)
        
        if recommendations:
            for rec in recommendations:
                lines.append(f"- {rec}")
        else:
            lines.append("- No significant issues detected. Embedding space appears healthy.")
        
        lines.append("")
        
        # Check Explanations
        lines.append("## Check Explanations")
        lines.append("")
        lines.append("- **Check A (Intra-cluster outliers):** Tokens far from their cluster centroid")
        lines.append("- **Check B (Boundary-ambiguous):** Tokens close to multiple cluster boundaries")
        lines.append("- **Check C (Isolated tokens):** Tokens with low cohesion to neighbors")
        lines.append("- **Check D (Polarity mismatches):** Tokens with contradictory nearest neighbors")
        lines.append("- **Check E (Global collapse):** High average pairwise similarity across all tokens")
        lines.append("")
        
        # Write to file
        output_path = os.path.join(self.output_dir, "audit_report.md")
        with open(output_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        
        print(f"✓ Saved Markdown report to {output_path}")
        return output_path
    
    def _generate_recommendations(
        self,
        anomalies: Dict[str, List[Dict]],
        severity_breakdown: Dict[str, Dict[str, int]],
    ) -> List[str]:
        """Generate actionable recommendations based on anomalies.
        
        Args:
            anomalies: Anomaly results.
            severity_breakdown: Severity counts.
        
        Returns:
            List of recommendation strings.
        """
        recommendations = []
        
        # Check for high-severity issues
        total_high = sum(breakdown.get("high", 0) for breakdown in severity_breakdown.values())
        
        if total_high > 0:
            recommendations.append(
                f"**HIGH PRIORITY:** {total_high} high-severity anomalies detected. "
                "Review flagged tokens and consider re-training or data cleaning."
            )
        
        # Check-specific recommendations
        if len(anomalies.get("A", [])) > len(anomalies) * 0.1:
            recommendations.append(
                "Many intra-cluster outliers detected. Consider increasing cluster granularity "
                "or adjusting min_cluster_size parameter."
            )
        
        if len(anomalies.get("B", [])) > len(anomalies) * 0.1:
            recommendations.append(
                "Many boundary-ambiguous tokens detected. Cluster boundaries may be unclear. "
                "Consider using a different clustering method or adjusting parameters."
            )
        
        if len(anomalies.get("C", [])) > len(anomalies) * 0.05:
            recommendations.append(
                "Isolated tokens detected. These may represent rare concepts or data quality issues. "
                "Review for potential outliers or noise."
            )
        
        if len(anomalies.get("D", [])) > 0:
            recommendations.append(
                "Polarity mismatches detected. Some tokens may be semantically ambiguous "
                "or incorrectly clustered. Manual review recommended."
            )
        
        if anomalies.get("E", []):
            recommendations.append(
                "**CRITICAL:** Global similarity collapse detected. Embedding space may not be "
                "well-differentiated. Consider using a different model or adjusting training parameters."
            )
        
        return recommendations
    
    def save_metadata(self, metadata: Dict[str, Any]) -> str:
        """Save run metadata for reproducibility.
        
        Args:
            metadata: Run configuration and parameters.
        
        Returns:
            Path to saved metadata file.
        """
        output_path = os.path.join(self.output_dir, "run_metadata.json")
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)
        
        print(f"✓ Saved run metadata to {output_path}")
        return output_path
    
    def print_summary(
        self,
        n_tokens: int,
        n_clusters: int,
        silhouette_score: Optional[float],
        total_anomalies: int,
        severity_breakdown: Dict[str, Dict[str, int]],
        output_dir: str,
    ) -> None:
        """Print summary statistics to stdout.
        
        Args:
            n_tokens: Number of tokens embedded.
            n_clusters: Number of clusters found.
            silhouette_score: Clustering quality score.
            total_anomalies: Total anomalies detected.
            severity_breakdown: Severity counts per check.
            output_dir: Output directory path.
        """
        print("\n" + "="*60)
        print("EMBEDAUDIT SUMMARY")
        print("="*60)
        print(f"✓ Tokens Embedded:      {n_tokens}")
        print(f"✓ Clusters Found:       {n_clusters}")
        if silhouette_score is not None:
            print(f"✓ Silhouette Score:     {silhouette_score:.3f}")
        
        print(f"\n✓ Total Anomalies:      {total_anomalies}")
        
        # Severity breakdown
        total_high = sum(breakdown.get("high", 0) for breakdown in severity_breakdown.values())
        total_medium = sum(breakdown.get("medium", 0) for breakdown in severity_breakdown.values())
        total_low = sum(breakdown.get("low", 0) for breakdown in severity_breakdown.values())
        
        print(f"  - High severity:      {total_high}")
        print(f"  - Medium severity:    {total_medium}")
        print(f"  - Low severity:       {total_low}")
        
        print(f"\n✓ Output saved to:      {output_dir}")
        print("="*60 + "\n")
