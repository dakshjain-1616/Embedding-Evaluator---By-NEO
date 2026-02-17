<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0f62fe,100:00b4d8&height=160&section=header&text=EmbedAudit&fontSize=48&fontColor=ffffff&fontAlignY=38&desc=Production-Grade%20CLI%20for%20Embedding%20Space%20Analysis%20%7C%20Built%20by%20NEO&descAlignY=58&descSize=14" width="100%"/>

[![Python](https://img.shields.io/badge/python-3.8+-0f62fe.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-00b4d8.svg)](LICENSE)
[![Built by NEO](https://img.shields.io/badge/built%20by-NEO-0f62fe.svg)](https://heyneo.so/)

> Written autonomously by [**NEO**](https://heyneo.so/) — an ML agent that plans, codes, and ships software end-to-end without human intervention.

</div>

---

EmbedAudit is a CLI tool for auditing and analyzing semantic embedding spaces. It automates detection of semantic inconsistencies, generates visualizations, and produces detailed reports to help you validate and understand your embeddings.

```
Input → Embedder → Reducer → Clusterer → Auditor → Reporter/Visualizer → Output
         ↓          ↓          ↓           ↓
      [Model]    [UMAP]    [HDBSCAN]   [5 Checks]
```

---

## Features

- **5 Semantic Checks** — Outliers, boundary ambiguity, isolated tokens, polarity mismatches, global collapse
- **Multiple Input Formats** — Text files, CSV, vocabulary lists, or pre-computed `.npy` embeddings
- **Flexible Clustering** — HDBSCAN, KMeans, or both with auto-parameter selection
- **Rich Visualizations** — Cluster maps, anomaly overlays, heatmaps, and comparison plots
- **Detailed Reports** — JSON and Markdown with actionable recommendations
- **Reproducible** — Configurable seeds and metadata tracking

---

## Installation

```bash
git clone https://github.com/dakshjain-1616/Embedding-Evaluator---By-NEO
cd Embedding-Evaluator---By-NEO
pip install -e .
embedaudit --version
```

### Environment Setup (Optional)

For API-based providers, create a `.env` file:

```bash
cp .env.example .env
```

```bash
# Local HuggingFace (default, no API key needed)
EMBEDDING_PROVIDER=huggingface_local
HUGGINGFACE_MODEL=sentence-transformers/all-MiniLM-L6-v2

# OR OpenAI / OpenRouter
EMBEDDING_PROVIDER=openai_compatible
OPENAI_API_KEY=sk-your-key-here
OPENAI_API_BASE=https://api.openai.com/v1
EMBEDDING_MODEL_NAME=text-embedding-3-small
```

CLI flags always override `.env` settings. The `.env` file is gitignored.

---

## Quick Start

```bash
# 1. Prepare corpus (one sentence/token per line)
echo "machine learning" > corpus.txt && echo "deep learning" >> corpus.txt

# 2. Run audit
embedaudit audit --text-file corpus.txt

# 3. View output
ls embedaudit_output_*/
```

**Output files:**

```
embedaudit_output_YYYYMMDD_HHMMSS/
├── cluster_map.png        # 2D cluster visualization
├── anomaly_overlay.png    # Anomalies by severity
├── centroid_heatmap.png   # Cluster similarity matrix
├── anomaly_summary.png    # Anomaly count breakdown
├── audit_report.json      # Full structured results
├── audit_report.md        # Human-readable summary
└── run_metadata.json      # Config snapshot for reproducibility
```

---

## CLI Reference

### Commands

| Command | Description |
|---------|-------------|
| `audit` | Full pipeline: embed → reduce → cluster → detect → report |
| `embed` | Extract and save embeddings only |
| `cluster` | Run clustering on pre-computed embeddings |
| `compare` | Side-by-side comparison of two embedding spaces |
| `inspect` | Deep-dive on a specific token's anomaly details |
| `search` | Semantic similarity search across stored embeddings |
| `config` | Manage `.embedaudit.yaml` configuration files |
| `info` | Display system capabilities |

### Key Options for `audit`

```bash
embedaudit audit [INPUT] [OPTIONS]

# Input (pick one)
--text-file PATH          One sentence/token per line
--csv-file PATH           CSV file  (use with --column NAME)
--vocab-file PATH         Vocabulary file
--embed-file PATH         Pre-computed .npy embeddings

# Model
--model NAME              HuggingFace model name (default: all-MiniLM-L6-v2)
--device {auto,cpu,cuda}  Device selection (default: auto)
--batch-size N            Batch size (default: 64)

# Clustering
--method {hdbscan,kmeans,both}   Algorithm (default: hdbscan)
--n-clusters N                   KMeans cluster count
--min-cluster N                  HDBSCAN min cluster size

# Audit
--checks STRING           Comma-separated checks, e.g. "A,C,E" (default: all)
--outlier-std FLOAT        Outlier threshold (default: 2.0)
--collapse-threshold FLOAT Global collapse threshold (default: 0.92)
--severity {low,medium,high}  Filter by severity

# Output
--output-dir PATH         Output directory
--format {json,markdown,both}
--interactive             Generate interactive Plotly HTML plots
--no-plots                Skip plot generation (faster)
--quiet                   Suppress progress output
```

---

## Semantic Checks

| Check | Name | Detects |
|-------|------|---------|
| A | Intra-Cluster Outliers | Tokens far from their cluster centroid |
| B | Boundary-Ambiguous Tokens | Tokens equidistant between multiple clusters |
| C | Isolated Tokens | Tokens with low cohesion to any neighbors |
| D | Polarity Mismatches | Tokens whose neighbors are mostly in foreign clusters |
| E | Global Collapse | Entire embedding space too similar (avg cosine > threshold) |

---

## Common Usage Patterns

```bash
# CSV column
embedaudit audit --csv-file data.csv --column "description"

# Pre-computed embeddings
embedaudit embed --text-file corpus.txt --output embeddings.npy --save-labels labels.txt
embedaudit audit --embed-file embeddings.npy --labels-file labels.txt

# Selective checks, high severity only
embedaudit audit --text-file corpus.txt --checks "A,C,E" --severity high

# Compare two models
embedaudit compare \
  --embed-file-a embed_a.npy --labels-file-a labels.txt \
  --embed-file-b embed_b.npy --labels-file-b labels.txt \
  --label-a "BERT" --label-b "RoBERTa"

# Interactive HTML plots
embedaudit audit --text-file corpus.txt --interactive
```

---

## Configuration File

```bash
embedaudit config init   # generate template
embedaudit config show   # view resolved config
```

```yaml
# .embedaudit.yaml
model: sentence-transformers/all-MiniLM-L6-v2
batch_size: 64
device: auto
cluster_method: hdbscan
outlier_std: 2.0
boundary_ratio: 0.85
collapse_threshold: 0.92
checks: A,B,C,D,E
output_dir: ./embedaudit_output
report_format: both
plots: all
```

Priority: `CLI flags > .embedaudit.yaml > built-in defaults`

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| Corpus too small | Need 20+ tokens; ideally 100+ |
| CUDA out of memory | `--batch-size 16 --device cpu` |
| Poor clustering | Try `--method both` or adjust `--min-cluster` / `--n-clusters` |
| Model download fails | Check network; fallback to `all-MiniLM-L6-v2` |
| Slow on large corpus | `--device cuda --batch-size 128` or `--no-plots` |

---

## Contributing

PRs welcome. Please add tests for new functionality and run `pytest tests/` before submitting.

---

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:00b4d8,100:0f62fe&height=100&section=footer" width="100%"/>

**Built autonomously by [NEO](https://heyneo.so/) · an autonomous ML agent**

[![NEO](https://img.shields.io/badge/🤖%20Built%20by-NEO-0f62fe?style=for-the-badge)](https://heyneo.so/)

*Issues → [GitHub Issue Tracker](https://github.com/dakshjain-1616/Embedding-Evaluator---By-NEO/issues)*

</div>
