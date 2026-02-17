"""EmbedAudit: A production-grade CLI tool for embedding space analysis."""

__version__ = "1.0.0"
__author__ = "EmbedAudit Team"
__license__ = "MIT"

from embedaudit.config import Config
from embedaudit.embedder import Embedder
from embedaudit.reducer import Reducer
from embedaudit.clusterer import Clusterer
from embedaudit.auditor import Auditor
from embedaudit.visualizer import Visualizer
from embedaudit.reporter import Reporter

__all__ = [
    "Config",
    "Embedder",
    "Reducer",
    "Clusterer",
    "Auditor",
    "Visualizer",
    "Reporter",
]
