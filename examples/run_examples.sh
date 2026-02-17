#!/bin/bash
# EmbedAudit Usage Examples
# Run all 8 examples to demonstrate functionality

set -e

echo "=================================="
echo "EmbedAudit Usage Examples"
echo "=================================="
echo ""

# Example 1: Basic audit with text file
echo "[1/8] Basic audit with text file"
embedaudit audit --text-file examples/sample_corpus.txt --output-dir ./output_example1 --quiet
echo "✓ Example 1 complete"
echo ""

# Example 2: Audit with vocab file
echo "[2/8] Audit with vocabulary file"
embedaudit audit --vocab-file examples/sample_vocab.txt --output-dir ./output_example2 --quiet
echo "✓ Example 2 complete"
echo ""

# Example 3: Extract embeddings only
echo "[3/8] Extract embeddings only"
embedaudit embed --text-file examples/sample_corpus.txt --output ./output_example3_embeddings.npy --save-labels ./output_example3_labels.txt
echo "✓ Example 3 complete"
echo ""

# Example 4: Audit with pre-computed embeddings
echo "[4/8] Audit with pre-computed embeddings"
embedaudit audit --embed-file ./output_example3_embeddings.npy --labels-file ./output_example3_labels.txt --output-dir ./output_example4 --quiet
echo "✓ Example 4 complete"
echo ""

# Example 5: KMeans clustering with specific K
echo "[5/8] KMeans clustering with K=5"
embedaudit audit --text-file examples/sample_corpus.txt --method kmeans --n-clusters 5 --output-dir ./output_example5 --quiet
echo "✓ Example 5 complete"
echo ""

# Example 6: Selective anomaly checks
echo "[6/8] Selective anomaly checks (A,C,E only)"
embedaudit audit --text-file examples/sample_corpus.txt --checks "A,C,E" --output-dir ./output_example6 --quiet
echo "✓ Example 6 complete"
echo ""

# Example 7: Config management
echo "[7/8] Config management"
embedaudit config init --output ./example_config.yaml
embedaudit config validate --config-file ./example_config.yaml
embedaudit config show > /dev/null
echo "✓ Example 7 complete"
echo ""

# Example 8: System info
echo "[8/8] System info"
embedaudit info
echo "✓ Example 8 complete"
echo ""

echo "=================================="
echo "All 8 examples completed successfully!"
echo "=================================="
