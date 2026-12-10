from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np


def resolve_ours_watermark_clients(cfg, num_clients: int) -> list[int]:
    """Resolve an explicit, ordered list of clients for our watermark method."""

    if not bool(getattr(getattr(cfg, "watermark", None), "enabled", False)):
        return []
    raw_clients = getattr(cfg.watermark, "clients", [])
    if isinstance(raw_clients, str):
        raise ValueError(
            "watermark.clients must be an explicit YAML list such as [0, 1, 2]; "
            "the special string 'all' is not supported"
        )
    if not isinstance(raw_clients, Sequence):
        raise ValueError("watermark.clients must be an explicit YAML list of client ids")

    client_ids = [int(value) for value in raw_clients]
    if len(client_ids) != len(set(client_ids)):
        raise ValueError("watermark.clients contains duplicate client ids")
    invalid = [client_id for client_id in client_ids if client_id < 0 or client_id >= int(num_clients)]
    if invalid:
        raise ValueError(
            f"watermark.clients contains ids outside [0, {int(num_clients) - 1}]: {invalid}"
        )
    return client_ids


def resolve_ours_target_classes(
    cfg,
    client_ids: list[int],
    num_classes: int,
) -> dict[int, int]:
    """Resolve one deterministic target class for every configured client."""

    if not client_ids:
        return {}
    num_classes = int(num_classes)
    if num_classes <= 0:
        raise ValueError("num_classes must be positive when resolving watermark targets")

    explicit = getattr(cfg.watermark, "target_class_by_client", None)
    if explicit:
        if not isinstance(explicit, Mapping):
            raise ValueError("watermark.target_class_by_client must be a mapping")
        normalized = {int(key): int(value) for key, value in explicit.items()}
        missing = [client_id for client_id in client_ids if client_id not in normalized]
        extra = sorted(set(normalized) - set(client_ids))
        if missing or extra:
            raise ValueError(
                "watermark.target_class_by_client must cover exactly watermark.clients; "
                f"missing={missing}, extra={extra}"
            )
        mapping = {client_id: normalized[client_id] for client_id in client_ids}
    else:
        assignment = getattr(cfg.watermark, "target_assignment", None)
        mode = str(getattr(assignment, "mode", "fixed")).strip().lower()
        seed = int(getattr(assignment, "seed", getattr(cfg, "seed", 0)))
        if mode in {"fixed", "global", "legacy"}:
            if not hasattr(cfg.watermark, "target_class"):
                raise ValueError("watermark.target_class is required for fixed target assignment")
            target_class = int(cfg.watermark.target_class)
            mapping = {client_id: target_class for client_id in client_ids}
        elif mode == "permuted_modulo":
            permutation = np.random.default_rng(seed).permutation(num_classes).tolist()
            mapping = {
                client_id: int(permutation[position % num_classes])
                for position, client_id in enumerate(client_ids)
            }
        else:
            raise ValueError(
                "watermark.target_assignment.mode must be one of: fixed, permuted_modulo"
            )

    invalid = {
        client_id: target
        for client_id, target in mapping.items()
        if target < 0 or target >= num_classes
    }
    if invalid:
        raise ValueError(
            f"watermark target classes must be in [0, {num_classes - 1}], got {invalid}"
        )
    return mapping


def build_ours_watermark_status(
    configured_client_ids: list[int],
    active_client_ids: list[int],
    target_class_by_client: dict[int, int],
    generation_round_by_client: dict[int, int],
) -> dict[str, object]:
    active_set = {int(client_id) for client_id in active_client_ids}
    pending = [client_id for client_id in configured_client_ids if client_id not in active_set]
    row: dict[str, object] = {
        "configured_watermark_client_count": len(configured_client_ids),
        "active_watermark_client_count": len(active_set),
        "pending_watermark_client_count": len(pending),
        "active_watermark_clients": " ".join(
            str(client_id) for client_id in configured_client_ids if client_id in active_set
        ),
        "pending_watermark_clients": " ".join(map(str, pending)),
        "watermark_status": "complete" if not pending else "incomplete",
        "watermark_evaluation_incomplete": int(bool(pending)),
    }
    for client_id in configured_client_ids:
        row[f"target_class_client_{client_id}"] = int(target_class_by_client[client_id])
        row[f"watermark_generation_round_client_{client_id}"] = (
            int(generation_round_by_client[client_id])
            if client_id in generation_round_by_client
            else ""
        )
    return row
