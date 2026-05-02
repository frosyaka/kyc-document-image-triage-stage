from pathlib import Path
from typing import Any

import yaml

ConfigDict = dict[str, Any]


class ConfigError(ValueError):
    """Raised when a configuration file is missing or malformed."""


def load_config(path: str | Path) -> ConfigDict:
    """Load a YAML config file and return it as a dictionary.

    Args:
        path: Path to a YAML file.

    Returns:
        Parsed YAML mapping.

    Raises:
        FileNotFoundError: If the file does not exist.
        ConfigError: If the YAML content is empty or not a mapping.
    """
    config_path = Path(path)

    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    if not config_path.is_file():
        raise ConfigError(f"Config path is not a file: {config_path}")

    with config_path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)

    if data is None:
        raise ConfigError(f"Config file is empty: {config_path}")
    if not isinstance(data, dict):
        raise ConfigError(f"Config must be a YAML mapping/object: {config_path}")

    return data


def require_keys(config: ConfigDict, required_keys: list[str], context: str = "config") -> None:
    """Validate that all required top-level keys exist in a config mapping."""
    missing = [key for key in required_keys if key not in config]
    if missing:
        raise ConfigError(f"Missing required keys in {context}: {missing}")


def get_nested(config: ConfigDict, dotted_key: str, default: Any | None = None) -> Any:
    """Read a nested value using dot notation.

    Example:
        get_nested(config, "training.batch_size", default=32)
    """
    current: Any = config
    for part in dotted_key.split("."):
        if not isinstance(current, dict) or part not in current:
            return default
        current = current[part]
    return current


def save_config(config: ConfigDict, path: str | Path) -> None:
    """Save a config mapping as YAML."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(config, file, sort_keys=False, allow_unicode=True)
