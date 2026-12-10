from __future__ import annotations

from contextlib import contextmanager
import math

import torch


def _defense_name(cfg) -> str:
    if not hasattr(cfg, "defense"):
        return "fedavg"
    return str(getattr(cfg.defense, "name", "fedavg")).lower()


def _watermark_active(cfg, round_idx: int) -> bool:
    if not bool(cfg.watermark.enabled):
        return False
    start = int(cfg.watermark.embed_start_round)
    every = max(1, int(cfg.watermark.embed_every))
    return round_idx >= start and ((round_idx - start) % every == 0)


def _parse_index_list(value: object) -> list[int]:
    text = str(value or "").strip()
    if not text:
        return []
    return [int(part) for part in text.split()]


def _selected_clients_from_defense_indices(
    selected_clients: list[int],
    selected_indices: list[int],
    defense_stats: dict[str, object],
) -> list[int]:
    if selected_indices:
        return [selected_clients[index] for index in selected_indices if 0 <= index < len(selected_clients)]
    defense_name = str(defense_stats.get("defense_name", "fedavg")).lower()
    selected_count = int(defense_stats.get("defense_selected_count", len(selected_clients)) or 0)
    if defense_name in {"fedavg", "none"} or selected_count == len(selected_clients):
        return list(selected_clients)
    return []


def _format_client_values(pairs) -> str:
    return " ".join(f"{int(client_id)}:{float(value):.6f}" for client_id, value in pairs)


def _format_client_int_values(pairs) -> str:
    return " ".join(f"{int(client_id)}:{int(value)}" for client_id, value in pairs)


def _delta_cosine(left: dict[str, torch.Tensor], right: dict[str, torch.Tensor]) -> float:
    dot = 0.0
    left_norm_sq = 0.0
    right_norm_sq = 0.0
    for key in left:
        left_value = left[key]
        right_value = right[key]
        if not torch.is_floating_point(left_value):
            continue
        left_flat = left_value.float().reshape(-1)
        right_flat = right_value.float().reshape(-1)
        dot += float(torch.dot(left_flat, right_flat).item())
        left_norm_sq += float(torch.dot(left_flat, left_flat).item())
        right_norm_sq += float(torch.dot(right_flat, right_flat).item())
    denom = math.sqrt(left_norm_sq) * math.sqrt(right_norm_sq)
    if denom <= 0:
        return 0.0
    return dot / denom


@contextmanager
def preserve_torch_rng():
    cpu_state = torch.random.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        torch.random.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)

