from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any

import yaml


class Config(dict):
    """Dictionary with attribute access for nested experiment configs."""

    def __init__(self, value: dict[str, Any]):
        super().__init__()
        for key, item in value.items():
            self[key] = self._wrap(item)

    @classmethod
    def _wrap(cls, item: Any) -> Any:
        if isinstance(item, dict):
            return cls(item)
        if isinstance(item, list):
            return [cls._wrap(v) for v in item]
        return item

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = self._wrap(value)

    def to_dict(self) -> dict[str, Any]:
        return _to_plain_dict(self)


def _to_plain_dict(value: Any) -> Any:
    if isinstance(value, Config):
        return {k: _to_plain_dict(v) for k, v in value.items()}
    if isinstance(value, dict):
        return {k: _to_plain_dict(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_plain_dict(v) for v in value]
    return value


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _load_config_mapping(path: Path, stack: tuple[Path, ...] = ()) -> dict[str, Any]:
    path = path.resolve()
    if path in stack:
        chain = " -> ".join(str(item) for item in (*stack, path))
        raise ValueError(f"Config inheritance cycle: {chain}")
    with open(path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a YAML mapping: {path}")
    base_value = data.pop("base", None)
    if base_value is None:
        return data
    base_path = Path(str(base_value))
    if not base_path.is_absolute():
        base_path = path.parent / base_path
    return _deep_merge(_load_config_mapping(base_path, (*stack, path)), data)


def load_config(path: str | Path) -> Config:
    return Config(_load_config_mapping(Path(path)))


def save_config(cfg: Config, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(cfg.to_dict(), handle, sort_keys=False)


def set_by_dotted_key(cfg: Config, dotted_key: str, value: Any) -> None:
    cursor: Config = cfg
    parts = dotted_key.split(".")
    for part in parts[:-1]:
        if part not in cursor or not isinstance(cursor[part], Config):
            cursor[part] = Config({})
        cursor = cursor[part]
    cursor[parts[-1]] = Config._wrap(value)


def parse_override_value(raw: str) -> Any:
    try:
        return yaml.safe_load(raw)
    except yaml.YAMLError:
        return raw


def apply_overrides(cfg: Config, overrides: list[str]) -> Config:
    merged = Config(copy.deepcopy(cfg.to_dict()))
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override must be KEY=VALUE, got: {item}")
        key, raw_value = item.split("=", 1)
        set_by_dotted_key(merged, key, parse_override_value(raw_value))
    return merged


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("FedSTAR federated watermarking")
    parser.add_argument(
        "--config",
        default="configs/ours_cifar10.yaml",
        help="Path to a YAML experiment config.",
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override config values, e.g. --set federated.rounds=20",
    )
    return parser
