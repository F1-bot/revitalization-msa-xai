"""Small helper around PyYAML for loading the project configuration."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict

import yaml

log = logging.getLogger(__name__)


def load_config(config_path: str | Path = "config.yaml") -> Dict[str, Any]:
    """Load a YAML configuration file and return its contents as a dictionary."""
    config_path = Path(config_path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    log.debug("Loaded configuration from %s", config_path)
    return config
