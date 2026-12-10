from __future__ import annotations

import csv
import os
import random
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(name: str) -> torch.device:
    if name == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(name)


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def append_csv(path: str | Path, row: dict[str, object], fieldnames: Iterable[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with open(path, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def strip_module_prefix(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    if not any(k.startswith("module.") for k in state_dict):
        return state_dict
    return {k.removeprefix("module."): v for k, v in state_dict.items()}


def load_model_state(
    model: nn.Module,
    path: str | Path,
    device: torch.device,
    strict: bool = True,
) -> dict[str, object]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model checkpoint does not exist: {path}")
    checkpoint = torch.load(path, map_location=device, weights_only=True)

    state = _extract_state_dict(checkpoint)
    incompat = model.load_state_dict(strip_module_prefix(state), strict=bool(strict))
    return {
        "path": str(path),
        "checkpoint_keys": sorted(checkpoint.keys()) if isinstance(checkpoint, dict) else [],
        "missing_keys": list(getattr(incompat, "missing_keys", [])),
        "unexpected_keys": list(getattr(incompat, "unexpected_keys", [])),
    }


def _extract_state_dict(checkpoint: object) -> dict[str, torch.Tensor]:
    if isinstance(checkpoint, dict):
        for key in ("model", "model_state", "model_state_dict", "state_dict"):
            value = checkpoint.get(key)
            if _looks_like_state_dict(value):
                return value
        if _looks_like_state_dict(checkpoint):
            return checkpoint
    if _looks_like_state_dict(checkpoint):
        return checkpoint
    raise ValueError("Checkpoint does not contain a recognizable model state_dict")


def _looks_like_state_dict(value: object) -> bool:
    return isinstance(value, dict) and bool(value) and all(
        isinstance(key, str) and torch.is_tensor(item) for key, item in value.items()
    )


def safe_torch_save(obj: object, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)
