# EmbedAudit Usage Examples

This document provides comprehensive examples for using EmbedAudit with different embedding providers and configurations.

## Table of Contents

1. [Basic Local Usage (HuggingFace Models)](#1-basic-local-usage-huggingface-models)
2. [OpenRouter Configuration](#2-openrouter-configuration)
3. [HuggingFace Inference API](#3-huggingface-inference-api)
4. [OpenAI API](#4-openai-api)
5. [Advanced CLI Overrides](#5-advanced-cli-overrides)
6. [Configuration File Setup](#6-configuration-file-setup)

---

## 1. Basic Local Usage (HuggingFace Models)

The default provider uses local HuggingFace sentence-transformers models. No API keys required.

### Example 1: Default Model

```bash
embedaudit audit --text-file examples/sample_corpus.txt
```

This uses `sentence-transformers/all-MiniLM-L6-v2` by default.

### Example 2: Custom Local Model

```bash
embedaudit audit \
  --text-file examples/sample_corpus.txt \
  --model sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
```

### Example 3: CSV Input with Local Model

```bash
embedaudit audit \
  --csv-file data/reviews.csv \
  --column review_text \
  --model sentence-transformers/all-mpnet-base-v2
```

---

## 2. OpenRouter Configuration

OpenRouter provides access to multiple LLM embedding models through a unified API.

### Step 1: Get Your API Key

1. Sign up at [https://openrouter.ai](https://openrouter.ai)
2. Navigate to Keys section
3. Create a new API key

### Step 2: Set Environment Variables (Recommended)

```bash
export OPENAI_API_KEY="sk-or-v1-YOUR_OPENROUTER_KEY"
export OPENAI_API_BASE="https://openrouter.ai/api/v1"
export EMBEDDING_MODEL_NAME="openai/text-embedding-3-small"
```

### Step 3: Run Audit with OpenRouter

```bash
embedaudit audit \
  --text-file examples/sample_corpus.txt \
  --provider openai_compatible
```

### Alternative: CLI Flags (Without Environment Variables)

```bash
embedaudit audit \
  --text-file examples/sample_corpus.txt \
  --provider openai_compatible \
  --api-key "sk-or-v1-YOUR_OPENROUTER_KEY" \
  --api-base "https://openrouter.ai/api/v1" \
  --model "openai/text-embedding-3-small"
```

### OpenRouter Model Options

OpenRouter supports various embedding models:

- `openai/text-embedding-3-small` - Fast and cost-effective
- `openai/text-embedding-3-large` - Higher quality embeddings
- `openai/text-embedding-ada-002` - Legacy OpenAI model

Check [OpenRouter Models](https://openrouter.ai/models) for the latest available models.

---

## 3. HuggingFace Inference API

Use HuggingFace's hosted inference API for remote embedding extraction.

### Step 1: Get Your HuggingFace Token

1. Sign up at [https://huggingface.co](https://huggingface.co)
2. Go to Settings → Access Tokens
3. Create a new token with "Read" permissions

### Step 2: Set Environment Variables

```bash
export OPENAI_API_KEY="hf_YOUR_HUGGINGFACE_TOKEN"
export OPENAI_API_BASE="https://api-inference.huggingface.co/v1"
export EMBEDDING_MODEL_NAME="sentence-transformers/all-MiniLM-L6-v2"
```

### Step 3: Run Audit with HuggingFace API

```bash
embedaudit audit \
  --vocab-file examples/sample_vocab.txt \
  --provider openai_compatible
```

### Alternative: Using CLI Flags

```bash
embedaudit audit \
  --vocab-file examples/sample_vocab.txt \
  --provider openai_compatible \
  --api-key "hf_YOUR_HUGGINGFACE_TOKEN" \
  --api-base "https://api-inference.huggingface.co/v1" \
  --model "sentence-transformers/all-MiniLM-L6-v2"
```

### Popular HuggingFace Embedding Models

- `sentence-transformers/all-MiniLM-L6-v2` - Lightweight, fast
- `sentence-transformers/all-mpnet-base-v2` - Balanced quality/speed
- `BAAI/bge-large-en-v1.5` - High-quality English embeddings
- `intfloat/e5-large-v2` - State-of-the-art performance

---

## 4. OpenAI API

Use OpenAI's official embedding API directly.

### Step 1: Get Your OpenAI API Key

1. Sign up at [https://platform.openai.com](https://platform.openai.com)
2. Navigate to API Keys
3. Create a new secret key

### Step 2: Set Environment Variables

```bash
export OPENAI_API_KEY="sk-proj-YOUR_OPENAI_KEY"
export OPENAI_API_BASE="https://api.openai.com/v1"
export EMBEDDING_MODEL_NAME="text-embedding-3-small"
```

### Step 3: Run Audit

```bash
embedaudit audit \
  --text-file examples/sample_corpus.txt \
  --provider openai_compatible
```

### OpenAI Embedding Models

- `text-embedding-3-small` - 1536 dimensions, cost-effective
- `text-embedding-3-large` - 3072 dimensions, highest quality
- `text-embedding-ada-002` - 1536 dimensions, legacy model

---

## 5. Advanced CLI Overrides

### Example: Custom Clustering with API Provider

```bash
embedaudit audit \
  --text-file examples/sample_corpus.txt \
  --provider openai_compatible \
  --api-key "$OPENAI_API_KEY" \
  --api-base "https://openrouter.ai/api/v1" \
  --model "openai/text-embedding-3-large" \
  --method kmeans \
  --n-clusters 5 \
  --reducer umap \
  --batch-size 50
```

### Example: Extract Embeddings Only (for Later Analysis)

```bash
embedaudit embed \
  --text-file examples/sample_corpus.txt \
  --provider openai_compatible \
  --model "text-embedding-3-small" \
  --output embeddings.npy \
  --save-labels labels.txt
```

### Example: Audit Pre-Computed Embeddings

```bash
embedaudit audit \
  --embed-file embeddings.npy \
  --labels-file labels.txt \
  --method hdbscan \
  --outlier-std 2.5
```

### Example: Compare Two Embedding Providers

```bash
# Generate embeddings with local model
embedaudit embed \
  --text-file examples/sample_corpus.txt \
  --model sentence-transformers/all-MiniLM-L6-v2 \
  --output local_embeddings.npy \
  --save-labels labels.txt

# Generate embeddings with API
embedaudit embed \
  --text-file examples/sample_corpus.txt \
  --provider openai_compatible \
  --model "text-embedding-3-small" \
  --output api_embeddings.npy \
  --save-labels labels.txt

# Compare the two embedding spaces
embedaudit compare \
  --embed-file-a local_embeddings.npy \
  --labels-file-a labels.txt \
  --label-a "Local-MiniLM" \
  --embed-file-b api_embeddings.npy \
  --labels-file-b labels.txt \
  --label-b "OpenAI-Small"
```

---

## 6. Configuration File Setup

For repeated use with the same provider, create a `.embedaudit.yaml` configuration file.

### Step 1: Generate Template

```bash
embedaudit config init
```

This creates `.embedaudit.yaml` in your current directory.

### Step 2: Edit Configuration for OpenRouter

```yaml
# EmbedAudit Configuration File
# CLI flags always override these settings

# Model settings
model: sentence-transformers/all-MiniLM-L6-v2
batch_size: 64
device: auto

# Provider settings (for API-based embeddings)
embedding_provider: openai_compatible
api_key: sk-or-v1-YOUR_OPENROUTER_KEY
api_base_url: https://openrouter.ai/api/v1
model_name: openai/text-embedding-3-small

# Reduction settings
reducer: umap
pca_dims: 50
random_seed: 42

# Clustering settings
cluster_method: hdbscan

# Audit settings
outlier_std: 2.0
boundary_ratio: 0.85
collapse_threshold: 0.92
checks: A,B,C,D,E
severity: medium

# Output settings
output_dir: ./embedaudit_output
report_format: both
plots: all
interactive: false
```

### Step 3: Use Configuration File

```bash
# Config file is automatically loaded from current directory
embedaudit audit --text-file examples/sample_corpus.txt
```

### Configuration for HuggingFace Inference API

```yaml
# Provider settings
embedding_provider: openai_compatible
api_key: hf_YOUR_HUGGINGFACE_TOKEN
api_base_url: https://api-inference.huggingface.co/v1
model_name: sentence-transformers/all-mpnet-base-v2
```

### Configuration for Local Models (Default)

```yaml
# Provider settings
embedding_provider: huggingface_local
model: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
device: cuda  # or cpu
batch_size: 128
```

---

## Best Practices

### 1. Use Environment Variables for API Keys

Never commit API keys to version control. Use environment variables or a `.env` file:

```bash
# .env file (add to .gitignore)
OPENAI_API_KEY=sk-or-v1-YOUR_KEY
OPENAI_API_BASE=https://openrouter.ai/api/v1
EMBEDDING_MODEL_NAME=openai/text-embedding-3-small
```

### 2. Start with Small Datasets

When testing new providers or models, start with a subset:

```bash
head -50 large_corpus.txt > test_corpus.txt
embedaudit audit --text-file test_corpus.txt --provider openai_compatible
```

### 3. Monitor Costs for API Providers

API-based embeddings incur costs. Check pricing:
- OpenRouter: [Pricing](https://openrouter.ai/docs/pricing)
- OpenAI: [Pricing](https://openai.com/pricing)
- HuggingFace: [Pricing](https://huggingface.co/pricing)

### 4. Choose Appropriate Batch Sizes

- **Local models**: Higher batch sizes (64-128) for GPU
- **API providers**: Lower batch sizes (20-50) to respect rate limits

### 5. Validate Configuration

Before running large audits:

```bash
embedaudit config validate
embedaudit config show
```

---

## Troubleshooting

### API Authentication Errors

```
❌ Error: API key required for openai_compatible provider
```

**Solution**: Set environment variable or use `--api-key` flag:

```bash
export OPENAI_API_KEY="your-key-here"
```

### Rate Limit Errors

```
❌ Error: API embedding request failed: Rate limit exceeded
```

**Solution**: Reduce batch size:

```bash
embedaudit audit --text-file corpus.txt --batch-size 10
```

### Model Not Found

```
❌ Error: Model 'invalid-model-name' not found
```

**Solution**: Check provider documentation for valid model names:
- OpenRouter: [Models](https://openrouter.ai/models)
- HuggingFace: [Models](https://huggingface.co/models?pipeline_tag=sentence-similarity)
- OpenAI: [Models](https://platform.openai.com/docs/guides/embeddings)

### Invalid API Base URL

```
❌ Error: Failed to initialize OpenAI client
```

**Solution**: Verify the API base URL matches your provider:
- OpenRouter: `https://openrouter.ai/api/v1`
- HuggingFace: `https://api-inference.huggingface.co/v1`
- OpenAI: `https://api.openai.com/v1`

---

## Additional Resources

- [Main README](README.md) - Installation and overview
- [API Documentation](https://github.com/embedaudit/embedaudit/wiki) - Detailed API reference
- [Issue Tracker](https://github.com/embedaudit/embedaudit/issues) - Report bugs or request features

---

## Quick Reference Table

| Provider | API Key Variable | Base URL | Example Model |
|----------|-----------------|----------|---------------|
| **HuggingFace Local** | None | None | `sentence-transformers/all-MiniLM-L6-v2` |
| **OpenRouter** | `OPENAI_API_KEY` | `https://openrouter.ai/api/v1` | `openai/text-embedding-3-small` |
| **HuggingFace API** | `OPENAI_API_KEY` | `https://api-inference.huggingface.co/v1` | `sentence-transformers/all-mpnet-base-v2` |
| **OpenAI** | `OPENAI_API_KEY` | `https://api.openai.com/v1` | `text-embedding-3-small` |

---

*Last updated: 2026-02-17*
