"""Centralized configuration management for EmbedAudit."""
import os
from pathlib import Path
from typing import Any, Dict, Optional
import yaml
from dotenv import load_dotenv

# Load environment variables from .env file if present
load_dotenv()


def _get_provider_api_key() -> str:
    """Get API key with provider-specific priority.
    
    Checks provider-specific environment variables first, then falls back to generic API_KEY.
    Priority order:
    1. HF_API_TOKEN (for Hugging Face)
    2. OPENROUTER_API_KEY (for OpenRouter)
    3. OPENAI_API_KEY (for OpenAI)
    4. API_KEY (generic fallback)
    
    Returns:
        API key string (empty string if not found).
    """
    return (
        os.environ.get("HF_API_TOKEN") or
        os.environ.get("OPENROUTER_API_KEY") or
        os.environ.get("OPENAI_API_KEY") or
        os.environ.get("API_KEY", "")
    )


class Config:
    """Configuration manager for EmbedAudit.
    
    Handles default settings, loads .embedaudit.yaml, and validates configuration.
    CLI flags always override config file values.
    """
    
    # Default configuration values
    DEFAULTS: Dict[str, Any] = {
        # Model settings
        "model": "sentence-transformers/all-MiniLM-L6-v2",
        "batch_size": 64,
        "device": "auto",  # auto-detect, or "cpu"/"cuda"
        
        # Provider settings (for API-based embeddings)
        "embedding_provider": "huggingface_local",  # huggingface_local, openai_compatible
        "api_key": _get_provider_api_key(),
        "api_base_url": os.environ.get("OPENAI_API_BASE", "https://api.openai.com/v1"),
        "model_name": os.environ.get("EMBEDDING_MODEL_NAME", ""),
        
        # Reduction settings
        "reducer": "umap",
        "pca_dims": 50,
        "umap_n_neighbors": 15,
        "umap_min_dist": 0.1,
        "tsne_perplexity": 30,
        "random_seed": 42,
        
        # Clustering settings
        "cluster_method": "hdbscan",
        "hdbscan_min_cluster_size": None,  # Auto-calculated
        "kmeans_n_clusters": None,  # Auto-calculated
        "kmeans_auto_k_range": [2, 20],
        
        # Audit settings
        "outlier_std": 2.0,
        "boundary_ratio": 0.85,
        "isolation_percentile": 90,
        "collapse_threshold": 0.92,
        "polarity_threshold": 0.3,
        "checks": "A,B,C,D,E",
        "severity": "medium",
        
        # Output settings
        "output_dir": "./embedaudit_output",
        "report_format": "both",  # json, markdown, both
        "plots": "all",  # all, cluster, anomaly, heatmap, summary, none
        "interactive": False,
        "quiet": False,
        
        # Search/Inspect settings
        "top_n": 20,
        "inspect_top_n": 10,
    }
    
    def __init__(self, config_file: Optional[str] = None):
        """Initialize configuration.
        
        Args:
            config_file: Path to .embedaudit.yaml config file. If None, looks for
                        .embedaudit.yaml in current working directory.
        """
        self.config: Dict[str, Any] = self.DEFAULTS.copy()
        
        # Load config file if provided or found
        if config_file is None:
            config_file = ".embedaudit.yaml"
        
        if os.path.exists(config_file):
            self.load_config_file(config_file)
    
    def load_config_file(self, config_file: str) -> None:
        """Load configuration from YAML file.
        
        Args:
            config_file: Path to YAML configuration file.
        
        Raises:
            ValueError: If config file is invalid.
        """
        try:
            with open(config_file, "r", encoding="utf-8") as f:
                file_config = yaml.safe_load(f)
            
            if file_config is None:
                return
            
            if not isinstance(file_config, dict):
                raise ValueError(f"Config file {config_file} must contain a YAML dictionary")
            
            # Validate and merge
            self.validate_config(file_config)
            self.config.update(file_config)
            
        except yaml.YAMLError as e:
            raise ValueError(f"Invalid YAML in config file {config_file}: {e}")
        except Exception as e:
            raise ValueError(f"Error loading config file {config_file}: {e}")
    
    def validate_config(self, config: Dict[str, Any]) -> None:
        """Validate configuration keys and values.
        
        Args:
            config: Configuration dictionary to validate.
        
        Raises:
            ValueError: If config contains invalid keys or values.
        """
        valid_keys = set(self.DEFAULTS.keys())
        provided_keys = set(config.keys())
        
        invalid_keys = provided_keys - valid_keys
        if invalid_keys:
            raise ValueError(f"Invalid configuration keys: {invalid_keys}")
        
        # Validate specific values
        if "device" in config and config["device"] not in ["auto", "cpu", "cuda"]:
            raise ValueError(f"Invalid device: {config['device']}")
        
        if "embedding_provider" in config and config["embedding_provider"] not in ["huggingface_local", "openai_compatible"]:
            raise ValueError(f"Invalid embedding_provider: {config['embedding_provider']}")
        
        if "reducer" in config and config["reducer"] not in ["umap", "tsne", "pca"]:
            raise ValueError(f"Invalid reducer: {config['reducer']}")
        
        if "cluster_method" in config and config["cluster_method"] not in ["hdbscan", "kmeans", "both"]:
            raise ValueError(f"Invalid cluster_method: {config['cluster_method']}")
        
        if "report_format" in config and config["report_format"] not in ["json", "markdown", "both"]:
            raise ValueError(f"Invalid report_format: {config['report_format']}")
        
        if "severity" in config and config["severity"] not in ["low", "medium", "high"]:
            raise ValueError(f"Invalid severity: {config['severity']}")
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value.
        
        Args:
            key: Configuration key.
            default: Default value if key not found.
        
        Returns:
            Configuration value or default.
        """
        return self.config.get(key, default)
    
    def set(self, key: str, value: Any) -> None:
        """Set configuration value.
        
        Args:
            key: Configuration key.
            value: Configuration value.
        """
        self.config[key] = value
    
    def update(self, updates: Dict[str, Any]) -> None:
        """Update multiple configuration values.
        
        Args:
            updates: Dictionary of configuration updates.
        """
        self.validate_config(updates)
        self.config.update(updates)
    
    def to_dict(self) -> Dict[str, Any]:
        """Return configuration as dictionary.
        
        Returns:
            Configuration dictionary.
        """
        return self.config.copy()
    
    @staticmethod
    def generate_template(output_file: str = ".embedaudit.yaml") -> None:
        """Generate template configuration file.
        
        Args:
            output_file: Path to output configuration file.
        """
        template = {
            "# Model settings": None,
            "model": Config.DEFAULTS["model"],
            "batch_size": Config.DEFAULTS["batch_size"],
            "device": Config.DEFAULTS["device"],
            "# Provider settings (for API-based embeddings)": None,
            "embedding_provider": Config.DEFAULTS["embedding_provider"],
            "api_key": "your-api-key-here",
            "api_base_url": Config.DEFAULTS["api_base_url"],
            "model_name": "text-embedding-3-small",
            "# Reduction settings": None,
            "reducer": Config.DEFAULTS["reducer"],
            "pca_dims": Config.DEFAULTS["pca_dims"],
            "random_seed": Config.DEFAULTS["random_seed"],
            "# Clustering settings": None,
            "cluster_method": Config.DEFAULTS["cluster_method"],
            "# Audit settings": None,
            "outlier_std": Config.DEFAULTS["outlier_std"],
            "boundary_ratio": Config.DEFAULTS["boundary_ratio"],
            "collapse_threshold": Config.DEFAULTS["collapse_threshold"],
            "checks": Config.DEFAULTS["checks"],
            "severity": Config.DEFAULTS["severity"],
            "# Output settings": None,
            "output_dir": Config.DEFAULTS["output_dir"],
            "report_format": Config.DEFAULTS["report_format"],
            "plots": Config.DEFAULTS["plots"],
            "interactive": Config.DEFAULTS["interactive"],
        }
        
        # Filter out comment markers
        output_dict = {k: v for k, v in template.items() if v is not None}
        
        with open(output_file, "w", encoding="utf-8") as f:
            f.write("# EmbedAudit Configuration File\n")
            f.write("# CLI flags always override these settings\n\n")
            yaml.dump(output_dict, f, default_flow_style=False, sort_keys=False)
        
        print(f"✓ Template configuration written to {output_file}")
