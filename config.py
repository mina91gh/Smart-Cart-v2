"""Configuration loading for Smart Cart.

Reads config.yaml (or a path given via the SMARTCART_CONFIG environment
variable) and returns it as a plain dict. The config file's directory is
stored under the "_config_dir" key so callers can resolve relative paths
(prices file, model weights) against it.
"""

import os

import yaml

DEFAULT_CONFIG_PATH = "config.yaml"


def load_config(path=None):
    """Load and return the YAML configuration as a dict.

    Args:
        path: Path to the config file. Defaults to the SMARTCART_CONFIG
            environment variable, then config.yaml in the current directory.
    """
    path = path or os.environ.get("SMARTCART_CONFIG", DEFAULT_CONFIG_PATH)
    path = os.path.abspath(path)

    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    cfg["_config_dir"] = os.path.dirname(path)
    return cfg
