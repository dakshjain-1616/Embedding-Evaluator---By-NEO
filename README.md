# EmbedAudit

**A Production-Grade CLI Tool for Embedding Space Analysis**

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

EmbedAudit is a comprehensive command-line tool for auditing and analyzing semantic embedding spaces. It provides automated detection of semantic inconsistencies, visualization capabilities, and detailed reporting to help you validate and understand your embeddings.

---

## Table of Contents

1. [Overview](#overview)
2. [Installation](#installation)
3. [Quick Start](#quick-start)
4. [CLI Reference](#cli-reference)
5. [Usage Examples](#usage-examples)
6. [Provider Configuration Examples](examples.md) - **Detailed guide for HuggingFace, OpenRouter, and other LLM providers**
7. [Semantic Check Explanations](#semantic-check-explanations)
8. [Plot Interpretation](#plot-interpretation)
9. [Configuration Management](#configuration-management)
10. [Model Comparison](#model-comparison)
11. [Troubleshooting](#troubleshooting)

---

## Overview

### What is EmbedAudit?

EmbedAudit helps you answer critical questions about your embedding spaces:

- Are there semantic outliers or anomalies in my embeddings?
- How well-separated are the clusters in my semantic space?
- Are there tokens with ambiguous or contradictory neighbors?
- Is my embedding space suffering from collapse (over-similarity)?
- How do different embedding models compare on my data?

### Key Features

- **5 Semantic Inconsistency Checks**: Automated detection of outliers, boundary ambiguities, isolated tokens, polarity mismatches, and global collapse
- **Multiple Input Formats**: Text files, CSV, vocabulary lists, or pre-computed embeddings
- **Flexible Clustering**: HDBSCAN, KMeans, or both with auto-parameter selection
- **Rich Visualizations**: 2D cluster maps, anomaly overlays, heatmaps, and comparison plots
- **Detailed Reports**: JSON and Markdown reports with actionable recommendations
- **Reproducible**: Configurable seeds and metadata tracking for full reproducibility
- **Production-Ready**: Type hints, docstrings, error handling, and comprehensive tests

### Architecture

```
Input → Embedder → Reducer → Clusterer → Auditor → Reporter/Visualizer → Output
         ↓          ↓          ↓           ↓         ↓
      [Model]    [UMAP]    [HDBSCAN]   [5 Checks] [Plots + Reports]
```

---

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Install from Source

```bash
# Clone or download the repository
cd /path/to/embeddingAudit

# Install in development mode
pip install -e .

# Or install directly
pip install .
```

### Verify Installation

```bash
embedaudit --version
embedaudit --help
```

### Environment Configuration (Optional)

EmbedAudit automatically loads environment variables from a `.env` file if present. This is useful for:
- Storing API keys securely (OpenAI, OpenRouter, etc.)
- Setting default configuration values
- Using API-based embedding providers

**Setup Steps:**

1. **Copy the example template:**
   ```bash
   cp .env.example .env
   ```

2. **Edit `.env` with your settings:**
   ```bash
   # For local HuggingFace models (default, no API key needed)
   EMBEDDING_PROVIDER=huggingface_local
   HUGGINGFACE_MODEL=sentence-transformers/all-MiniLM-L6-v2
   
   # OR for OpenAI/OpenRouter API-based embeddings
   EMBEDDING_PROVIDER=openai_compatible
   OPENAI_API_KEY=sk-your-key-here
   OPENAI_API_BASE=https://api.openai.com/v1
   EMBEDDING_MODEL_NAME=text-embedding-3-small
   
   # Compute settings
   DEVICE=auto
   BATCH_SIZE=64
   ```

3. **The `.env` file is automatically loaded** - No additional steps needed!

**Important Notes:**
- The `.env` file is already in `.gitignore` and will never be committed
- CLI flags always override `.env` settings
- See `.env.example` for all available configuration options
- If no `.env` file exists, sensible defaults are used

### Dependencies

All dependencies are automatically installed:

- `click` - CLI framework
- `numpy`, `pandas` - Data manipulation
- `scikit-learn` - Machine learning utilities
- `sentence-transformers` - Embedding models
- `umap-learn` - Dimensionality reduction
- `hdbscan` - Density-based clustering
- `matplotlib`, `seaborn`, `plotly` - Visualization
- `tqdm` - Progress bars
- `pyyaml` - Configuration management
- `tabulate` - Table formatting
- `python-dotenv` - Environment variable loading

---

## Quick Start

### Basic Usage

Audit a text corpus in 3 steps:

```bash
# 1. Prepare your data (one sentence/token per line)
echo "machine learning" > corpus.txt
echo "artificial intelligence" >> corpus.txt
echo "deep learning" >> corpus.txt
# ... add 200+ lines for meaningful results

# 2. Run audit
embedaudit audit --text-file corpus.txt

# 3. View results
ls embedaudit_output_*
```

### What You Get

After running the audit, you'll find:

```
embedaudit_output_20240215_143022/
├── cluster_map.png              # 2D visualization of clusters
├── anomaly_overlay.png          # Anomalies highlighted by severity
├── centroid_heatmap.png         # Cluster similarity matrix
├── anomaly_summary.png          # Bar chart of anomaly counts
├── audit_report.json            # Full structured results
├── audit_report.md              # Human-readable summary
└── run_metadata.json            # Configuration for reproducibility
```

---

## CLI Reference

### Main Commands

EmbedAudit provides 8 commands organized by workflow:

#### 1. `audit` - Full Audit Pipeline

Run the complete analysis workflow: embed → reduce → cluster → detect → report → visualize.

```bash
embedaudit audit [OPTIONS]
```

**Input Options** (choose one):
- `--text-file PATH` - Text file (one sentence/token per line)
- `--csv-file PATH` - CSV file
  - `--column NAME` - Column name to embed (required with CSV)
- `--vocab-file PATH` - Vocabulary file (one word per line)
- `--embed-file PATH` - Pre-computed embeddings (.npy)
  - `--labels-file PATH` - Corresponding labels (optional)

**Model Options**:
- `--model NAME` - HuggingFace model (default: `sentence-transformers/all-MiniLM-L6-v2`)
- `--batch-size N` - Embedding batch size (default: 64)
- `--device {auto,cpu,cuda}` - Device selection (default: auto)

**Clustering Options**:
- `--method {hdbscan,kmeans,both}` - Clustering algorithm (default: hdbscan)
- `--n-clusters N` - Number of clusters for KMeans (auto if not set)
- `--min-cluster N` - Min cluster size for HDBSCAN (auto if not set)

**Reduction Options**:
- `--reducer {umap,tsne,pca}` - Reduction method (default: umap)
- `--pca-dims N` - PCA intermediate dimensions (default: 50)

**Audit Options**:
- `--outlier-std FLOAT` - Outlier detection threshold (default: 2.0)
- `--boundary-ratio FLOAT` - Boundary detection ratio (default: 0.85)
- `--collapse-threshold FLOAT` - Global collapse threshold (default: 0.92)
- `--checks STRING` - Comma-separated checks to run (default: "A,B,C,D,E")
- `--severity {low,medium,high}` - Filter anomalies by severity

**Output Options**:
- `--output-dir PATH` - Output directory (default: ./embedaudit_output)
- `--format {json,markdown,both}` - Report format (default: both)
- `--plots {all,cluster,anomaly,heatmap,summary,none}` - Plots to generate (default: all)
- `--interactive` - Generate interactive Plotly plots
- `--no-plots` - Disable plot generation
- `--quiet` - Suppress progress output

#### 2. `embed` - Extract Embeddings

Extract and save embeddings without running full audit.

```bash
embedaudit embed --text-file corpus.txt --output embeddings.npy --save-labels labels.txt
```

#### 3. `cluster` - Clustering Only

Run clustering on pre-computed embeddings.

```bash
embedaudit cluster --embed-file embeddings.npy --labels-file labels.txt --method kmeans
```

#### 4. `compare` - Model Comparison

Compare two embedding spaces side-by-side.

```bash
embedaudit compare \
  --embed-file-a model_a.npy --labels-file-a labels_a.txt \
  --embed-file-b model_b.npy --labels-file-b labels_b.txt \
  --label-a "BERT" --label-b "RoBERTa"
```

#### 5. `inspect` - Token Deep-Dive

Inspect a specific token's anomaly details.

```bash
embedaudit inspect --audit-dir embedaudit_output_* --token "ambiguous_word"
```

#### 6. `search` - Semantic Search

Find semantically similar tokens (requires stored embeddings).

```bash
embedaudit search --audit-dir embedaudit_output_* --query "machine learning" --top-n 20
```

#### 7. `config` - Configuration Management

Manage `.embedaudit.yaml` configuration files.

```bash
# Generate template config
embedaudit config init

# Show resolved configuration
embedaudit config show

# Validate config file
embedaudit config validate --config-file .embedaudit.yaml
```

#### 8. `info` - System Information

Display system capabilities and configuration.

```bash
embedaudit info
```

---

## Usage Examples

### Example 1: Basic Text Audit

```bash
embedaudit audit --text-file examples/sample_corpus.txt
```

### Example 2: Vocabulary Audit

```bash
embedaudit audit --vocab-file examples/sample_vocab.txt --method kmeans --n-clusters 5
```

### Example 3: CSV Column Audit

```bash
embedaudit audit --csv-file data.csv --column "description" --output-dir ./results
```

### Example 4: Pre-computed Embeddings

```bash
# First, extract embeddings
embedaudit embed --text-file corpus.txt --output embeddings.npy --save-labels labels.txt

# Then audit them
embedaudit audit --embed-file embeddings.npy --labels-file labels.txt
```

### Example 5: Custom Clustering

```bash
# Force 10 clusters with KMeans
embedaudit audit --text-file corpus.txt --method kmeans --n-clusters 10

# Use HDBSCAN with min_cluster_size=20
embedaudit audit --text-file corpus.txt --method hdbscan --min-cluster 20

# Compare both methods
embedaudit audit --text-file corpus.txt --method both
```

### Example 6: Selective Checks

```bash
# Run only checks A, C, and E
embedaudit audit --text-file corpus.txt --checks "A,C,E"

# Filter high-severity anomalies only
embedaudit audit --text-file corpus.txt --severity high
```

### Example 7: Different Models

```bash
# Use a different embedding model
embedaudit audit --text-file corpus.txt --model "sentence-transformers/paraphrase-MiniLM-L6-v2"

# Compare two models
embedaudit embed --text-file corpus.txt --model "model-a" --output embed_a.npy --save-labels labels.txt
embedaudit embed --text-file corpus.txt --model "model-b" --output embed_b.npy
embedaudit compare --embed-file-a embed_a.npy --labels-file-a labels.txt --embed-file-b embed_b.npy --labels-file-b labels.txt
```

### Example 8: Interactive Visualization

```bash
# Generate interactive HTML plots
embedaudit audit --text-file corpus.txt --interactive
```

---

## Semantic Check Explanations

EmbedAudit performs 5 semantic consistency checks:

### Check A: Intra-Cluster Outliers

**What it detects**: Tokens that are far from their cluster centroid (> N standard deviations).

**Why it matters**: These tokens may be misclustered or represent edge cases that don't fit well with their assigned cluster.

**Example**: In a cluster of programming languages, "Assembly" might be flagged as an outlier if most other members are high-level languages.

**Thresholds**: `--outlier-std` (default: 2.0)

### Check B: Boundary-Ambiguous Tokens

**What it detects**: Tokens that are almost equidistant to multiple cluster centroids.

**Why it matters**: These tokens have unclear cluster membership and may be semantically ambiguous or multi-faceted.

**Example**: "Python" could be ambiguous between "programming languages" and "animals" clusters.

**Thresholds**: `--boundary-ratio` (default: 0.85, meaning distance to own cluster is ≥85% of distance to nearest foreign cluster)

### Check C: Isolated Tokens

**What it detects**: Tokens with low semantic cohesion to their nearest neighbors.

**Why it matters**: These tokens don't fit well with any group and may represent rare concepts, noise, or data quality issues.

**Example**: A typo like "machien learning" would have low similarity to all neighbors.

**Thresholds**: Bottom 10th percentile of cohesion scores (configurable)

### Check D: Polarity Mismatches

**What it detects**: Tokens whose nearest neighbors are mostly from different clusters.

**Why it matters**: Suggests the token might be in the wrong cluster or represents a bridging concept between domains.

**Example**: "neural network" might have neighbors from both "biology" and "computer science" clusters.

**Thresholds**: Majority (>50%) of top-5 neighbors from foreign clusters

### Check E: Global Similarity Collapse

**What it detects**: Unusually high average pairwise similarity across all embeddings.

**Why it matters**: Indicates the embedding space is not well-differentiated—all tokens are too similar, reducing the model's ability to distinguish concepts.

**Example**: A poorly trained or overtrained model where all embeddings converge to similar values.

**Thresholds**: `--collapse-threshold` (default: 0.92 average cosine similarity)

---

## Plot Interpretation

### Cluster Map (`cluster_map.png`)

**What you see**: 2D UMAP projection of embeddings colored by cluster.

**How to interpret**:
- **Tight clusters**: Good semantic coherence
- **Overlapping clusters**: Ambiguous boundaries, consider adjusting clustering parameters
- **Scattered noise points** (gray): Outliers that don't fit any cluster
- **Black X markers**: Cluster centroids

### Anomaly Overlay (`anomaly_overlay.png`)

**What you see**: 2D projection with anomalies highlighted by severity.

**How to interpret**:
- **Red points**: High-severity anomalies (require immediate attention)
- **Orange points**: Medium-severity anomalies (review recommended)
- **Yellow points**: Low-severity anomalies (informational)
- **Clusters of anomalies**: Systematic issues in that semantic region

### Centroid Heatmap (`centroid_heatmap.png`)

**What you see**: Cosine similarity matrix between cluster centroids.

**How to interpret**:
- **Dark red (high similarity)**: Clusters may be too similar, consider merging
- **Dark blue (low similarity)**: Well-separated clusters (good)
- **Diagonal**: Always 1.0 (self-similarity)
- **Off-diagonal patterns**: Related semantic domains

### Anomaly Summary (`anomaly_summary.png`)

**What you see**: Bar chart showing anomaly counts by check and severity.

**How to interpret**:
- **High bars on Checks A-D**: Localized issues with specific tokens
- **High bar on Check E**: Systemic issue with entire embedding space
- **Balanced severity distribution**: Normal; mostly low/medium is healthy
- **Many high-severity**: Indicates significant quality concerns

---

## Configuration Management

### Using Configuration Files

Create a `.embedaudit.yaml` file to set default parameters:

```bash
# Generate template
embedaudit config init
```

Example `.embedaudit.yaml`:

```yaml
# Model settings
model: sentence-transformers/all-MiniLM-L6-v2
batch_size: 64
device: auto

# Clustering settings
cluster_method: hdbscan

# Audit settings
outlier_std: 2.0
boundary_ratio: 0.85
collapse_threshold: 0.92
checks: A,B,C,D,E

# Output settings
output_dir: ./embedaudit_output
report_format: both
plots: all
```

**Priority**: CLI flags > `.embedaudit.yaml` > built-in defaults

### Validating Configuration

```bash
# Check for syntax errors
embedaudit config validate

# View resolved configuration
embedaudit config show
```

---

## Model Comparison

### Workflow

1. **Extract embeddings from both models**:
```bash
embedaudit embed --text-file corpus.txt --model "model-a" --output embed_a.npy --save-labels labels.txt
embedaudit embed --text-file corpus.txt --model "model-b" --output embed_b.npy
```

2. **Run full audits separately** (optional):
```bash
embedaudit audit --embed-file embed_a.npy --labels-file labels.txt --output-dir results_a
embedaudit audit --embed-file embed_b.npy --labels-file labels.txt --output-dir results_b
```

3. **Compare visualizations**:
```bash
embedaudit compare --embed-file-a embed_a.npy --labels-file-a labels.txt \
                   --embed-file-b embed_b.npy --labels-file-b labels.txt \
                   --label-a "BERT" --label-b "RoBERTa"
```

### Comparison Metrics

Compare the audit reports to evaluate:
- **Silhouette scores**: Higher is better (cluster quality)
- **Number of clusters**: Does one model create more coherent groupings?
- **Anomaly counts**: Fewer anomalies suggests better semantic consistency
- **Check E results**: Which model has lower global collapse risk?

---

## Troubleshooting

### Common Issues

#### 1. "Corpus too small" Error

**Problem**: Input has fewer than 20 tokens.

**Solution**: Provide a larger corpus. Meaningful embedding analysis requires at least 20-50 tokens, ideally 100+.

```bash
# Add more data to your file
cat additional_data.txt >> corpus.txt
embedaudit audit --text-file corpus.txt
```

#### 2. CUDA Out of Memory

**Problem**: GPU memory overflow during embedding extraction.

**Solution**: Reduce batch size or use CPU.

```bash
embedaudit audit --text-file corpus.txt --batch-size 16 --device cpu
```

#### 3. UMAP Not Available

**Problem**: `umap-learn` not installed.

**Solution**: Install UMAP or use t-SNE fallback.

```bash
pip install umap-learn
# Or use t-SNE
embedaudit audit --text-file corpus.txt --reducer tsne
```

#### 4. Model Download Fails

**Problem**: HuggingFace model download error (network/authentication).

**Solution**: Check model name or try a different model.

```bash
# Use default model (pre-tested)
embedaudit audit --text-file corpus.txt --model "sentence-transformers/all-MiniLM-L6-v2"
```

#### 5. CSV Column Not Found

**Problem**: Specified column doesn't exist in CSV.

**Solution**: Check available columns.

```bash
# EmbedAudit will list available columns in error message
embedaudit audit --csv-file data.csv --column "wrong_name"
# Error: Column 'wrong_name' not found. Available columns: id, text, label
```

#### 6. Poor Clustering Results

**Problem**: All tokens in one cluster or too many noise points.

**Solution**: Adjust clustering parameters.

```bash
# For HDBSCAN: reduce min_cluster_size
embedaudit audit --text-file corpus.txt --method hdbscan --min-cluster 5

# For KMeans: manually set K
embedaudit audit --text-file corpus.txt --method kmeans --n-clusters 8

# Try both methods
embedaudit audit --text-file corpus.txt --method both
```

#### 7. Slow Embedding Extraction

**Problem**: Large corpus takes too long.

**Solution**: Use GPU and increase batch size.

```bash
embedaudit audit --text-file large_corpus.txt --device cuda --batch-size 128
```

### Getting Help

- **Check system info**: `embedaudit info`
- **View configuration**: `embedaudit config show`
- **Validate setup**: `embedaudit config validate`
- **Run tests**: `pytest tests/`

### Performance Tips

1. **Pre-compute embeddings** for repeated analysis:
   ```bash
   embedaudit embed --text-file corpus.txt --output embeddings.npy --save-labels labels.txt
   embedaudit audit --embed-file embeddings.npy --labels-file labels.txt --checks "A,C"
   ```

2. **Use PCA for large embeddings**:
   ```bash
   embedaudit audit --text-file corpus.txt --pca-dims 100
   ```

3. **Disable plots for faster runs**:
   ```bash
   embedaudit audit --text-file corpus.txt --no-plots
   ```

4. **Quiet mode for scripting**:
   ```bash
   embedaudit audit --text-file corpus.txt --quiet
   ```

---

## License

MIT License - see LICENSE file for details.

## Citation

If you use EmbedAudit in your research, please cite:

```bibtex
@software{embedaudit2024,
  title={EmbedAudit: A Production-Grade CLI Tool for Embedding Space Analysis},
  author={EmbedAudit Team},
  year={2024},
  url={https://github.com/embedaudit/embedaudit}
}
```

## Contributing

Contributions are welcome! Please see CONTRIBUTING.md for guidelines.

## Support

- **Issues**: Report bugs or request features on GitHub Issues
- **Documentation**: This README and inline docstrings
- **Examples**: See `examples/` directory for working code samples
