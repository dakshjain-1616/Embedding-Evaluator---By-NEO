"""Command-line interface for EmbedAudit."""
import os
import sys
import json
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple
import click
import torch
import numpy as np

from embedaudit.config import Config
from embedaudit.embedder import Embedder
from embedaudit.reducer import Reducer
from embedaudit.clusterer import Clusterer
from embedaudit.auditor import Auditor
from embedaudit.visualizer import Visualizer
from embedaudit.reporter import Reporter
from embedaudit import __version__


def handle_error(message: str, exit_code: int = 1) -> None:
    """Print error message and exit."""
    click.echo(f"❌ Error: {message}", err=True)
    sys.exit(exit_code)


def create_output_dir(base_dir: str) -> str:
    """Create timestamped output directory."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"{base_dir}_{timestamp}"
    os.makedirs(output_dir, exist_ok=True)
    return output_dir


@click.group()
@click.version_option(version=__version__)
def main():
    """EmbedAudit: A production-grade CLI tool for embedding space analysis."""
    pass


@main.command()
@click.option("--text-file", type=click.Path(exists=True), help="Text file (one sentence/token per line)")
@click.option("--csv-file", type=click.Path(exists=True), help="CSV file")
@click.option("--column", type=str, help="CSV column to embed")
@click.option("--vocab-file", type=click.Path(exists=True), help="Vocabulary file (one word per line)")
@click.option("--embed-file", type=click.Path(exists=True), help="Pre-computed embeddings (.npy)")
@click.option("--labels-file", type=click.Path(exists=True), help="Labels file for pre-computed embeddings")
@click.option("--model", type=str, default=None, help="HuggingFace model name or API model name")
@click.option("--provider", type=click.Choice(["huggingface_local", "openai_compatible"]), default=None, help="Embedding provider")
@click.option("--api-key", type=str, default=None, help="API key for OpenAI-compatible providers")
@click.option("--api-base", type=str, default=None, help="API base URL for OpenAI-compatible providers")
@click.option("--method", type=click.Choice(["hdbscan", "kmeans", "both"]), default=None, help="Clustering method")
@click.option("--n-clusters", type=int, default=None, help="Number of clusters (KMeans)")
@click.option("--min-cluster", type=int, default=None, help="Min cluster size (HDBSCAN)")
@click.option("--reducer", type=click.Choice(["umap", "tsne", "pca"]), default=None, help="Reduction method")
@click.option("--pca-dims", type=int, default=None, help="PCA intermediate dimensions")
@click.option("--outlier-std", type=float, default=None, help="Outlier detection std threshold")
@click.option("--boundary-ratio", type=float, default=None, help="Boundary detection ratio threshold")
@click.option("--collapse-threshold", type=float, default=None, help="Global collapse threshold")
@click.option("--checks", type=str, default=None, help="Checks to run (e.g., 'A,B,C,D,E')")
@click.option("--severity", type=click.Choice(["low", "medium", "high"]), default=None, help="Severity filter")
@click.option("--output-dir", type=str, default=None, help="Output directory")
@click.option("--format", type=click.Choice(["json", "markdown", "both"]), default=None, help="Report format")
@click.option("--plots", type=click.Choice(["all", "cluster", "anomaly", "heatmap", "summary", "none"]), default=None, help="Plots to generate")
@click.option("--interactive", is_flag=True, help="Generate interactive Plotly plots")
@click.option("--no-plots", is_flag=True, help="Disable plot generation")
@click.option("--batch-size", type=int, default=None, help="Batch size for embedding")
@click.option("--device", type=click.Choice(["auto", "cpu", "cuda"]), default=None, help="Device to use")
@click.option("--quiet", is_flag=True, help="Suppress progress output")
def audit(**kwargs):
    """Run full audit: embed → reduce → cluster → detect → report → plot."""
    try:
        # Load config
        config = Config()
        
        # Override with CLI args
        for key, value in kwargs.items():
            if value is not None:
                config.set(key.replace("-", "_"), value)
        
        # Validate input
        input_sources = [
            kwargs.get("text_file"),
            kwargs.get("csv_file"),
            kwargs.get("vocab_file"),
            kwargs.get("embed_file"),
        ]
        
        if sum(1 for src in input_sources if src is not None) != 1:
            handle_error("Provide exactly one input source: --text-file, --csv-file, --vocab-file, or --embed-file")
        
        if kwargs.get("csv_file") and not kwargs.get("column"):
            handle_error("--column is required when using --csv-file")
        
        if kwargs.get("embed_file") and not kwargs.get("labels_file"):
            click.echo("⚠ No labels file provided, using default labels")
        
        # Create output directory
        output_base = config.get("output_dir", "./embedaudit_output")
        output_dir = create_output_dir(output_base)
        
        if not kwargs.get("quiet"):
            click.echo(f"\n{'='*60}")
            click.echo(f"EmbedAudit v{__version__}")
            click.echo(f"{'='*60}\n")
        
        # Step 1: Load or extract embeddings
        if not kwargs.get("quiet"):
            click.echo("[1/6] Loading/extracting embeddings...")
        
        embedder = Embedder(
            model_name=config.get("model"),
            batch_size=config.get("batch_size"),
            device=config.get("device"),
            provider=config.get("embedding_provider", "huggingface_local"),
            api_key=config.get("api_key"),
            api_base_url=config.get("api_base_url"),
            api_model_name=config.get("model_name"),
        )
        
        if kwargs.get("text_file"):
            labels, embeddings = embedder.load_text_file(kwargs["text_file"])
        elif kwargs.get("csv_file"):
            labels, embeddings = embedder.load_csv_file(kwargs["csv_file"], kwargs["column"])
        elif kwargs.get("vocab_file"):
            labels, embeddings = embedder.load_vocab_file(kwargs["vocab_file"])
        else:  # embed_file
            labels, embeddings = embedder.load_precomputed(
                kwargs["embed_file"],
                kwargs.get("labels_file"),
            )
        
        # Step 2: Dimensionality reduction for clustering
        if not kwargs.get("quiet"):
            click.echo("\n[2/6] Reducing dimensions for clustering...")
        
        pca_dims = config.get("pca_dims", 50)
        embeddings_pca = Reducer.reduce_for_clustering(
            embeddings,
            target_dims=pca_dims,
            random_seed=config.get("random_seed"),
        )
        
        # Step 3: Clustering
        if not kwargs.get("quiet"):
            click.echo("\n[3/6] Clustering embeddings...")
        
        clusterer = Clusterer(
            method=config.get("cluster_method", "hdbscan"),
            n_clusters=config.get("kmeans_n_clusters"),
            min_cluster_size=config.get("hdbscan_min_cluster_size"),
            random_seed=config.get("random_seed"),
        )
        
        cluster_labels = clusterer.fit(embeddings_pca)
        cluster_stats = clusterer.get_cluster_stats()
        
        # Step 4: Dimensionality reduction for visualization
        if not kwargs.get("quiet"):
            click.echo("\n[4/6] Reducing to 2D for visualization...")
        
        reducer = Reducer(
            method=config.get("reducer", "umap"),
            n_components=2,
            random_seed=config.get("random_seed"),
        )
        embeddings_2d = reducer.fit_transform(embeddings_pca)
        
        # Reduce centroids to 2D if available
        centroids_2d = None
        if clusterer.centroids_ is not None:
            centroids_2d = reducer.fit_transform(clusterer.centroids_)
        
        # Step 5: Semantic anomaly detection
        if not kwargs.get("quiet"):
            click.echo("\n[5/6] Running semantic anomaly checks...")
        
        # Parse checks
        checks_str = config.get("checks", "A,B,C,D,E")
        checks_set = set(check.strip().upper() for check in checks_str.split(","))
        
        auditor = Auditor(
            embeddings=embeddings_pca,
            labels=labels,
            cluster_labels=cluster_labels,
            centroids=clusterer.centroids_,
            outlier_std=config.get("outlier_std"),
            boundary_ratio=config.get("boundary_ratio"),
            collapse_threshold=config.get("collapse_threshold"),
        )
        
        anomalies = auditor.run_all_checks(checks_set)
        severity_breakdown = auditor.get_severity_breakdown()
        
        # Step 6: Generate reports and visualizations
        if not kwargs.get("quiet"):
            click.echo("\n[6/6] Generating reports and visualizations...")
        
        # Save metadata
        metadata = {
            "timestamp": datetime.now().isoformat(),
            "version": __version__,
            "model": config.get("model"),
            "config": config.to_dict(),
            "input": {
                "text_file": kwargs.get("text_file"),
                "csv_file": kwargs.get("csv_file"),
                "vocab_file": kwargs.get("vocab_file"),
                "embed_file": kwargs.get("embed_file"),
            },
        }
        
        reporter = Reporter(output_dir)
        reporter.save_metadata(metadata)
        
        # Generate reports
        report_format = config.get("report_format", "both")
        reporter.generate_full_report(
            labels=labels,
            embeddings_shape=embeddings.shape,
            cluster_labels=cluster_labels.tolist(),
            cluster_stats=cluster_stats,
            anomalies=anomalies,
            severity_breakdown=severity_breakdown,
            silhouette_score=clusterer.silhouette_,
            metadata=metadata,
            format=report_format,
        )
        
        # Generate plots
        if not kwargs.get("no_plots"):
            plots_option = config.get("plots", "all")
            
            visualizer = Visualizer(output_dir, interactive=config.get("interactive", False))
            
            if plots_option in ["all", "cluster"]:
                visualizer.plot_clusters(
                    embeddings_2d,
                    labels,
                    cluster_labels,
                    centroids_2d,
                )
            
            if plots_option in ["all", "anomaly"]:
                visualizer.plot_anomalies(embeddings_2d, labels, anomalies)
            
            if plots_option in ["all", "heatmap"] and clusterer.centroids_ is not None:
                visualizer.plot_centroid_heatmap(clusterer.centroids_)
            
            if plots_option in ["all", "summary"]:
                visualizer.plot_anomaly_summary(severity_breakdown)
        
        # Print summary
        if not kwargs.get("quiet"):
            total_anomalies = sum(len(anoms) for check, anoms in anomalies.items() if check != "E")
            reporter.print_summary(
                n_tokens=len(labels),
                n_clusters=len(cluster_stats),
                silhouette_score=clusterer.silhouette_,
                total_anomalies=total_anomalies,
                severity_breakdown=severity_breakdown,
                output_dir=output_dir,
            )
        
    except Exception as e:
        handle_error(str(e), exit_code=2)


@main.command()
@click.option("--text-file", type=click.Path(exists=True), help="Text file")
@click.option("--csv-file", type=click.Path(exists=True), help="CSV file")
@click.option("--column", type=str, help="CSV column")
@click.option("--vocab-file", type=click.Path(exists=True), help="Vocabulary file")
@click.option("--output", type=str, required=True, help="Output embeddings file (.npy)")
@click.option("--save-labels", type=str, help="Save labels to file")
@click.option("--model", type=str, help="HuggingFace model name or API model name")
@click.option("--provider", type=click.Choice(["huggingface_local", "openai_compatible"]), help="Embedding provider")
@click.option("--api-key", type=str, help="API key for OpenAI-compatible providers")
@click.option("--api-base", type=str, help="API base URL for OpenAI-compatible providers")
@click.option("--batch-size", type=int, help="Batch size")
@click.option("--device", type=click.Choice(["auto", "cpu", "cuda"]), help="Device")
def embed(**kwargs):
    """Extract and save embeddings only."""
    try:
        config = Config()
        
        # Validate input
        input_sources = [kwargs.get("text_file"), kwargs.get("csv_file"), kwargs.get("vocab_file")]
        if sum(1 for src in input_sources if src is not None) != 1:
            handle_error("Provide exactly one input source")
        
        if kwargs.get("csv_file") and not kwargs.get("column"):
            handle_error("--column is required when using --csv-file")
        
        # Extract embeddings
        embedder = Embedder(
            model_name=kwargs.get("model") or config.get("model"),
            batch_size=kwargs.get("batch_size") or config.get("batch_size"),
            device=kwargs.get("device") or config.get("device"),
            provider=kwargs.get("provider") or config.get("embedding_provider", "huggingface_local"),
            api_key=kwargs.get("api_key") or config.get("api_key"),
            api_base_url=kwargs.get("api_base") or config.get("api_base_url"),
            api_model_name=kwargs.get("model") or config.get("model_name"),
        )
        
        if kwargs.get("text_file"):
            labels, embeddings = embedder.load_text_file(kwargs["text_file"])
        elif kwargs.get("csv_file"):
            labels, embeddings = embedder.load_csv_file(kwargs["csv_file"], kwargs["column"])
        else:
            labels, embeddings = embedder.load_vocab_file(kwargs["vocab_file"])
        
        # Save
        embedder.save_embeddings(
            embeddings,
            labels,
            kwargs["output"],
            kwargs.get("save_labels"),
        )
        
        click.echo(f"✓ Done: {len(embeddings)} embeddings saved to {kwargs['output']}")
        
    except Exception as e:
        handle_error(str(e), exit_code=2)


@main.command()
@click.option("--embed-file", type=click.Path(exists=True), required=True, help="Embeddings file (.npy)")
@click.option("--labels-file", type=click.Path(exists=True), help="Labels file")
@click.option("--method", type=click.Choice(["hdbscan", "kmeans", "both"]), help="Clustering method")
@click.option("--n-clusters", type=int, help="Number of clusters (KMeans)")
@click.option("--output-dir", type=str, help="Output directory")
def cluster(**kwargs):
    """Clustering on pre-computed embeddings."""
    try:
        config = Config()
        
        # Load embeddings
        embeddings = np.load(kwargs["embed_file"])
        
        if kwargs.get("labels_file"):
            with open(kwargs["labels_file"], "r") as f:
                labels = [line.strip() for line in f if line.strip()]
        else:
            labels = [f"token_{i}" for i in range(len(embeddings))]
        
        # Cluster
        clusterer = Clusterer(
            method=kwargs.get("method") or config.get("cluster_method"),
            n_clusters=kwargs.get("n_clusters"),
            random_seed=config.get("random_seed"),
        )
        
        cluster_labels = clusterer.fit(embeddings)
        
        # Save results
        output_dir = create_output_dir(kwargs.get("output_dir") or "./embedaudit_output")
        
        np.save(os.path.join(output_dir, "cluster_labels.npy"), cluster_labels)
        
        with open(os.path.join(output_dir, "cluster_assignments.txt"), "w") as f:
            for label, cluster in zip(labels, cluster_labels):
                f.write(f"{label}\t{cluster}\n")
        
        click.echo(f"✓ Clustering complete. Results saved to {output_dir}")
        
    except Exception as e:
        handle_error(str(e), exit_code=2)


@main.command()
@click.option("--embed-file-a", type=click.Path(exists=True), required=True, help="Embeddings A (.npy)")
@click.option("--labels-file-a", type=click.Path(exists=True), help="Labels A")
@click.option("--embed-file-b", type=click.Path(exists=True), required=True, help="Embeddings B (.npy)")
@click.option("--labels-file-b", type=click.Path(exists=True), help="Labels B")
@click.option("--label-a", type=str, default="Model A", help="Name for model A")
@click.option("--label-b", type=str, default="Model B", help="Name for model B")
@click.option("--output-dir", type=str, help="Output directory")
def compare(**kwargs):
    """Compare two embedding spaces."""
    try:
        config = Config()
        
        # Load embeddings
        embeddings_a = np.load(kwargs["embed_file_a"])
        embeddings_b = np.load(kwargs["embed_file_b"])
        
        if kwargs.get("labels_file_a"):
            with open(kwargs["labels_file_a"], "r") as f:
                labels = [line.strip() for line in f if line.strip()]
        else:
            labels = [f"token_{i}" for i in range(len(embeddings_a))]
        
        # Reduce both to 2D
        reducer = Reducer(method="umap", n_components=2, random_seed=config.get("random_seed"))
        embeddings_2d_a = reducer.fit_transform(embeddings_a)
        embeddings_2d_b = reducer.fit_transform(embeddings_b)
        
        # Visualize
        output_dir = create_output_dir(kwargs.get("output_dir") or "./embedaudit_output")
        visualizer = Visualizer(output_dir)
        
        visualizer.plot_comparison(
            embeddings_2d_a,
            embeddings_2d_b,
            labels,
            kwargs["label_a"],
            kwargs["label_b"],
        )
        
        click.echo(f"✓ Comparison complete. Results saved to {output_dir}")
        
    except Exception as e:
        handle_error(str(e), exit_code=2)


@main.command()
@click.option("--audit-dir", type=click.Path(exists=True), required=True, help="Audit output directory")
@click.option("--token", type=str, required=True, help="Token to inspect")
@click.option("--top-n", type=int, default=10, help="Number of nearest neighbors")
def inspect(**kwargs):
    """Deep-dive on a specific token from saved audit output."""
    try:
        audit_dir = kwargs["audit_dir"]
        
        # Load audit report
        report_file = os.path.join(audit_dir, "audit_report.json")
        if not os.path.exists(report_file):
            handle_error(f"Audit report not found in {audit_dir}")
        
        with open(report_file, "r") as f:
            report = json.load(f)
        
        # Find token
        token = kwargs["token"]
        
        # Search in anomalies
        found = False
        click.echo(f"\n{'='*60}")
        click.echo(f"INSPECTION: {token}")
        click.echo(f"{'='*60}\n")
        
        for check, anomalies in report["anomalies"]["details"].items():
            for anomaly in anomalies:
                if anomaly.get("token") == token:
                    found = True
                    click.echo(f"[Check {check}] {anomaly}")
        
        if not found:
            click.echo(f"Token '{token}' not found in anomalies (may be normal).")
        
    except Exception as e:
        handle_error(str(e), exit_code=2)


@main.command()
@click.option("--audit-dir", type=click.Path(exists=True), required=True, help="Audit output directory")
@click.option("--query", type=str, required=True, help="Query text")
@click.option("--top-n", type=int, default=20, help="Number of results")
def search(**kwargs):
    """Semantic search in embedding space."""
    try:
        click.echo(f"Searching for: '{kwargs['query']}'")
        click.echo("(Feature requires stored embeddings - implement custom logic)")
        
    except Exception as e:
        handle_error(str(e), exit_code=2)


@main.group()
def config():
    """Manage .embedaudit.yaml configuration file."""
    pass


@config.command()
@click.option("--output", type=str, default=".embedaudit.yaml", help="Output file")
def init(**kwargs):
    """Generate a template config file."""
    try:
        Config.generate_template(kwargs["output"])
    except Exception as e:
        handle_error(str(e), exit_code=2)


@config.command()
def show():
    """Print resolved config (file + CLI defaults)."""
    try:
        cfg = Config()
        click.echo(json.dumps(cfg.to_dict(), indent=2))
    except Exception as e:
        handle_error(str(e), exit_code=2)


@config.command()
@click.option("--config-file", type=click.Path(exists=True), default=".embedaudit.yaml", help="Config file to validate")
def validate(**kwargs):
    """Check config file for errors."""
    try:
        if not os.path.exists(kwargs["config_file"]):
            click.echo(f"✓ No config file found at {kwargs['config_file']}")
        else:
            Config(kwargs["config_file"])
            click.echo(f"✓ Config file {kwargs['config_file']} is valid")
    except Exception as e:
        handle_error(f"Invalid config: {e}", exit_code=1)


@main.command()
def info():
    """Print system info: libraries, GPU status, model cache, config path."""
    try:
        click.echo(f"\n{'='*60}")
        click.echo("EMBEDAUDIT SYSTEM INFO")
        click.echo(f"{'='*60}\n")
        
        click.echo(f"Version:        {__version__}")
        click.echo(f"Python:         {sys.version.split()[0]}")
        
        # GPU info
        if torch.cuda.is_available():
            click.echo(f"GPU:            {torch.cuda.get_device_name(0)}")
            click.echo(f"CUDA Version:   {torch.version.cuda}")
        else:
            click.echo("GPU:            Not available")
        
        # Config file
        config_path = ".embedaudit.yaml"
        if os.path.exists(config_path):
            click.echo(f"Config:         {os.path.abspath(config_path)}")
        else:
            click.echo("Config:         Not found (using defaults)")
        
        click.echo(f"\n{'='*60}\n")
        
    except Exception as e:
        handle_error(str(e), exit_code=2)


if __name__ == "__main__":
    main()
