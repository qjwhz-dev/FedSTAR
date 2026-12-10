from __future__ import annotations
import random
from collections import OrderedDict
from typing import Any
import torch
import torch.nn as nn
StateDict = OrderedDict[str, torch.Tensor]

def get_trainable_state(model: nn.Module) -> StateDict:
    return OrderedDict(((k, v.detach().cpu().clone()) for (k, v) in model.state_dict().items()))

def state_delta(local_state: StateDict, global_state: StateDict) -> StateDict:
    delta = OrderedDict()
    for (key, local_value) in local_state.items():
        global_value = global_state[key]
        if torch.is_floating_point(local_value):
            delta[key] = local_value - global_value
        else:
            delta[key] = local_value.clone()
    return delta

def add_delta(global_state: StateDict, delta: StateDict, scale: float=1.0) -> StateDict:
    out = OrderedDict()
    for (key, value) in global_state.items():
        if torch.is_floating_point(value):
            out[key] = value + delta[key] * scale
        else:
            out[key] = value.clone()
    return out

def update_l2_norm(delta: StateDict) -> float:
    total = 0.0
    for value in delta.values():
        if torch.is_floating_point(value):
            total += float(value.float().pow(2).sum().item())
    return total ** 0.5

def clip_delta(delta: StateDict, max_norm: float | None) -> StateDict:
    if max_norm is None:
        return delta
    norm = update_l2_norm(delta)
    if norm <= max_norm or norm == 0:
        return delta
    scale = max_norm / norm
    out = OrderedDict()
    for (key, value) in delta.items():
        out[key] = value * scale if torch.is_floating_point(value) else value
    return out

def fedavg(global_state: StateDict, local_states: list[StateDict], weights: list[int]) -> StateDict:
    if len(local_states) != len(weights):
        raise ValueError('local_states and weights length mismatch')
    total_weight = float(sum(weights))
    if total_weight <= 0:
        raise ValueError('FedAvg requires positive total sample weight')
    assert_finite_state(global_state, 'FedAvg global state')
    for (index, state) in enumerate(local_states):
        assert_finite_state(state, f'FedAvg local state index={index}')
    new_state = OrderedDict()
    for key in global_state:
        first = local_states[0][key]
        if not torch.is_floating_point(first):
            new_state[key] = first.clone()
            continue
        acc = torch.zeros_like(first, dtype=torch.float32)
        for (state, weight) in zip(local_states, weights):
            acc += state[key].float() * (weight / total_weight)
        new_state[key] = acc.to(dtype=first.dtype)
    assert_finite_state(new_state, 'FedAvg aggregated state')
    return new_state

def assert_finite_state(state: StateDict, context: str) -> None:
    failures = []
    for (key, value) in state.items():
        if not torch.is_floating_point(value):
            continue
        finite = torch.isfinite(value)
        if bool(finite.all().item()):
            continue
        failures.append(f'{key}({int((~finite).sum().item())}/{value.numel()})')
        if len(failures) >= 8:
            break
    if failures:
        raise FloatingPointError(f'Non-finite tensor values detected in {context}: ' + ', '.join(failures))

def aggregate_with_defense(global_state: StateDict, local_states: list[StateDict], weights: list[int], defense_cfg: Any | None=None, client_ids: list[int] | None=None, total_clients: int | None=None, round_idx: int | None=None, mars_features: list[torch.Tensor | None] | None=None) -> tuple[StateDict, dict[str, Any]]:
    """Aggregate client models with optional server-side robust defenses.

    Most defenses operate on client updates relative to the current global model,
    then add the robustly aggregated update back to the global state. The default
    path intentionally calls the original FedAvg implementation to preserve the
    behavior of existing configs.
    """
    if len(local_states) != len(weights):
        raise ValueError('local_states and weights length mismatch')
    if not local_states:
        raise ValueError('Aggregation requires at least one local state')
    round_label = 'unknown' if round_idx is None else str(int(round_idx))
    assert_finite_state(global_state, f'pre-aggregation global state at round={round_label}')
    resolved_client_ids = client_ids if client_ids is not None else list(range(len(local_states)))
    for (client_id, state) in zip(resolved_client_ids, local_states):
        assert_finite_state(state, f'client upload at round={round_label}, client_id={int(client_id)}')
    name = _defense_name(defense_cfg)
    stats: dict[str, Any] = {'defense_name': name, 'defense_selected_count': len(local_states), 'defense_clip_norm': '', 'defense_noise_std': '', 'defense_fallback': ''}
    if name in {'none', 'fedavg'}:
        stats['defense_name'] = 'fedavg'
        new_state = fedavg(global_state, local_states, weights)
        assert_finite_state(new_state, f'post-aggregation fedavg state at round={round_label}')
        return (new_state, stats)
    deltas = [state_delta(local_state, global_state) for local_state in local_states]
    if name in {'norm_clipping', 'clipping', 'clip'}:
        (new_state, extra) = _aggregate_norm_clipping(global_state, deltas, weights, defense_cfg)
    elif name in {'trimmed_mean', 'trimmedmean'}:
        (new_state, extra) = _aggregate_trimmed_mean(global_state, deltas, defense_cfg)
    elif name in {'multi_krum', 'multikrum'}:
        (new_state, extra) = _aggregate_krum(global_state, deltas, weights, defense_cfg, multi=True)
    elif name == 'bulyan':
        (new_state, extra) = _aggregate_bulyan(global_state, deltas, defense_cfg)
    elif name in {'rfa', 'geometric_median', 'geomedian'}:
        (new_state, extra) = _aggregate_rfa(global_state, deltas, weights, defense_cfg)
    elif name == 'flame':
        (new_state, extra) = _aggregate_flame(global_state, deltas, weights, defense_cfg)
    elif name == 'mars':
        (new_state, extra) = _aggregate_mars(global_state, local_states, deltas, weights, defense_cfg, total_clients, mars_features)
    else:
        raise ValueError(f'Unsupported defense.name: {name}')
    stats.update(extra)
    assert_finite_state(new_state, f'post-aggregation {name} state at round={round_label}')
    return (new_state, stats)

def _defense_name(defense_cfg: Any | None) -> str:
    if defense_cfg is None:
        return 'fedavg'
    return str(_cfg_get(defense_cfg, 'name', 'fedavg')).lower()

def _cfg_get(cfg: Any | None, key: str, default: Any) -> Any:
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)

def _cfg_float(cfg: Any | None, key: str, default: float | None) -> float | None:
    value = _cfg_get(cfg, key, default)
    if value is None:
        return default
    return float(value)

def _cfg_int(cfg: Any | None, key: str, default: int) -> int:
    value = _cfg_get(cfg, key, default)
    if value is None:
        return int(default)
    return int(value)

def _flatten_delta(delta: StateDict) -> torch.Tensor:
    pieces = [value.float().reshape(-1) for value in delta.values() if torch.is_floating_point(value)]
    if not pieces:
        return torch.empty(0, dtype=torch.float32)
    return torch.cat(pieces)

def _is_trainable_delta_key(key: str, value: torch.Tensor) -> bool:
    if not torch.is_floating_point(value):
        return False
    return not (key.endswith('running_mean') or key.endswith('running_var') or key.endswith('num_batches_tracked'))

def _flatten_trainable_delta(delta: StateDict) -> torch.Tensor:
    pieces = [value.float().reshape(-1) for (key, value) in delta.items() if _is_trainable_delta_key(key, value)]
    if not pieces:
        return torch.empty(0, dtype=torch.float32)
    return torch.cat(pieces)

def _unflatten_delta(template: StateDict, vector: torch.Tensor) -> StateDict:
    out = OrderedDict()
    offset = 0
    for (key, value) in template.items():
        if torch.is_floating_point(value):
            numel = value.numel()
            out[key] = vector[offset:offset + numel].view_as(value).to(dtype=value.dtype).clone()
            offset += numel
        else:
            out[key] = value.clone()
    if offset != int(vector.numel()):
        raise ValueError('Flattened update length does not match model state')
    return out

def _stack_deltas(deltas: list[StateDict]) -> torch.Tensor:
    return torch.stack([_flatten_delta(delta) for delta in deltas], dim=0)

def _stack_trainable_deltas(deltas: list[StateDict]) -> torch.Tensor:
    return torch.stack([_flatten_trainable_delta(delta) for delta in deltas], dim=0)

def _weighted_average_deltas(deltas: list[StateDict], weights: list[int] | list[float]) -> StateDict:
    if len(deltas) != len(weights):
        raise ValueError('deltas and weights length mismatch')
    total_weight = float(sum((float(weight) for weight in weights)))
    if total_weight <= 0:
        raise ValueError('Update averaging requires positive total weight')
    out = OrderedDict()
    for key in deltas[0]:
        first = deltas[0][key]
        if not torch.is_floating_point(first):
            out[key] = first.clone()
            continue
        acc = torch.zeros_like(first, dtype=torch.float32)
        for (delta, weight) in zip(deltas, weights):
            acc += delta[key].float() * (float(weight) / total_weight)
        out[key] = acc.to(dtype=first.dtype)
    return out

def _sum_deltas(deltas: list[StateDict]) -> StateDict:
    if not deltas:
        raise ValueError('Update summation requires at least one delta')
    out = OrderedDict()
    for key in deltas[0]:
        first = deltas[0][key]
        if not torch.is_floating_point(first):
            out[key] = first.clone()
            continue
        acc = torch.zeros_like(first, dtype=torch.float32)
        for delta in deltas:
            acc += delta[key].float()
        out[key] = acc.to(dtype=first.dtype)
    return out

def _vector_weighted_average(vectors: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    total = weights.sum()
    if float(total.item()) <= 0:
        raise ValueError('Vector averaging requires positive total weight')
    return (vectors * (weights / total).view(-1, 1)).sum(dim=0)

def _auto_clip_norm(deltas: list[StateDict], configured: float | None) -> float:
    if configured is not None and configured > 0:
        return configured
    norms = torch.tensor([update_l2_norm(delta) for delta in deltas], dtype=torch.float32)
    if norms.numel() == 0:
        return 0.0
    return float(norms.median().item())

def _aggregate_norm_clipping(global_state: StateDict, deltas: list[StateDict], weights: list[int], defense_cfg: Any | None) -> tuple[StateDict, dict[str, Any]]:
    clip_norm = _auto_clip_norm(deltas, _cfg_float(defense_cfg, 'clip_norm', None))
    clipped = [clip_delta(delta, clip_norm) for delta in deltas]
    clipped_count = sum((update_l2_norm(delta) > clip_norm for delta in deltas)) if clip_norm > 0 else 0
    avg_delta = _weighted_average_deltas(clipped, weights)
    return (add_delta(global_state, avg_delta), {'defense_clip_norm': round(clip_norm, 6), 'defense_clipped_count': clipped_count})

def _aggregate_trimmed_mean(global_state: StateDict, deltas: list[StateDict], defense_cfg: Any | None) -> tuple[StateDict, dict[str, Any]]:
    n = len(deltas)
    f = _resolve_byzantine_f(defense_cfg, n)
    if n <= 2 * f:
        raise ValueError(f'Trimmed mean requires clients_per_round > 2f, got n={n}, f={f}')
    stacked = _stack_deltas(deltas)
    (sorted_updates, _) = stacked.sort(dim=0)
    trimmed = sorted_updates[f:n - f]
    agg_delta = _unflatten_delta(deltas[0], trimmed.mean(dim=0))
    return (add_delta(global_state, agg_delta), {'defense_byzantine_f': f, 'defense_selected_count': int(trimmed.shape[0])})

def _resolve_byzantine_f(defense_cfg: Any | None, n: int) -> int:
    f = _cfg_int(defense_cfg, 'byzantine_f', 1)
    if f < 0:
        raise ValueError('defense.byzantine_f must be non-negative')
    if f >= n:
        raise ValueError(f'defense.byzantine_f must be smaller than clients_per_round, got f={f}, n={n}')
    return f

def _pairwise_squared_distances(stacked: torch.Tensor) -> torch.Tensor:
    squared_norms = stacked.pow(2).sum(dim=1)
    distances = squared_norms[:, None] + squared_norms[None, :] - 2.0 * (stacked @ stacked.t())
    distances.clamp_(min=0.0)
    distances.fill_diagonal_(0.0)
    return distances

def _krum_scores(stacked: torch.Tensor, f: int) -> torch.Tensor:
    n = int(stacked.shape[0])
    neighbor_count = n - f - 2
    if neighbor_count <= 0:
        raise ValueError(f'Krum requires clients_per_round > f + 2, got n={n}, f={f}')
    distances = _pairwise_squared_distances(stacked)
    (nearest, _) = distances.sort(dim=1)
    return nearest[:, 1:neighbor_count + 1].sum(dim=1)

def _krum_scores_and_order(stacked: torch.Tensor, f: int, m: int) -> tuple[torch.Tensor, torch.Tensor]:
    n = int(stacked.shape[0])
    if n <= 2 * f + 2:
        raise ValueError(f'Krum/Multi-Krum requires clients_per_round > 2f + 2, got n={n}, f={f}')
    if m <= 0 or m > n:
        raise ValueError(f'Invalid Multi-Krum selected count m={m} for n={n}')
    scores = _krum_scores(stacked, f)
    (_, order) = torch.sort(scores)
    return (scores, order)

def _aggregate_krum(global_state: StateDict, deltas: list[StateDict], weights: list[int], defense_cfg: Any | None, multi: bool) -> tuple[StateDict, dict[str, Any]]:
    n = len(deltas)
    f = _resolve_byzantine_f(defense_cfg, n)
    stacked = _stack_deltas(deltas)
    if multi:
        default_m = max(1, n - f - 2)
        m = _cfg_int(defense_cfg, 'krum_m', default_m)
    else:
        m = 1
    (scores, order) = _krum_scores_and_order(stacked, f, m)
    selected = [int(index) for index in order[:m].tolist()]
    ranks = torch.empty_like(order)
    ranks[order] = torch.arange(1, n + 1, dtype=order.dtype, device=order.device)
    selected_deltas = [deltas[index] for index in selected]
    avg_delta = _weighted_average_deltas(selected_deltas, [1.0] * len(selected_deltas))
    return (add_delta(global_state, avg_delta), {'defense_byzantine_f': f, 'defense_selected_count': len(selected), 'defense_selected_indices': ' '.join(map(str, selected)), 'defense_krum_scores_by_index': [float(value) for value in scores.detach().cpu().tolist()], 'defense_krum_ranks_by_index': [int(value) for value in ranks.detach().cpu().tolist()]})

def _aggregate_bulyan(global_state: StateDict, deltas: list[StateDict], defense_cfg: Any | None) -> tuple[StateDict, dict[str, Any]]:
    n = len(deltas)
    f = _resolve_byzantine_f(defense_cfg, n)
    if n < 4 * f + 3:
        raise ValueError(f'Bulyan requires clients_per_round >= 4f + 3, got n={n}, f={f}')
    stacked = _stack_trainable_deltas(deltas)
    theta = n - 2 * f
    candidates: list[int] = []
    remaining = list(range(n))
    while len(candidates) < theta:
        current = stacked[remaining]
        cur_n = int(current.shape[0])
        cur_neighbors = max(cur_n - f - 2, 1)
        distances = _pairwise_squared_distances(current)
        (nearest, _) = distances.sort(dim=1)
        scores = nearest[:, 1:1 + cur_neighbors].sum(dim=1)
        selected_local = int(torch.argmin(scores).item())
        selected_global = remaining.pop(selected_local)
        candidates.append(selected_global)
    beta = theta - 2 * f
    if beta <= 0:
        raise ValueError(f'Bulyan beta must be positive, got beta={beta}, theta={theta}, f={f}')
    agg_delta = OrderedDict()
    for (key, value) in deltas[0].items():
        if not torch.is_floating_point(value):
            agg_delta[key] = value.clone()
            continue
        selected_values = torch.stack([deltas[index][key].float() for index in candidates], dim=0)
        if _is_trainable_delta_key(key, value):
            (sorted_values, _) = selected_values.sort(dim=0)
            trimmed = sorted_values[f:theta - f]
            agg_delta[key] = trimmed.mean(dim=0).to(dtype=value.dtype)
        else:
            agg_delta[key] = selected_values.mean(dim=0).to(dtype=value.dtype)
    return (add_delta(global_state, agg_delta), {'defense_byzantine_f': f, 'defense_selected_count': len(candidates), 'defense_selected_indices': ' '.join(map(str, candidates))})

def _aggregate_rfa(global_state: StateDict, deltas: list[StateDict], weights: list[int], defense_cfg: Any | None) -> tuple[StateDict, dict[str, Any]]:
    stacked = _stack_deltas(deltas)
    weight_tensor = torch.tensor(weights, dtype=torch.float32)
    max_iter = _cfg_int(defense_cfg, 'rfa_iters', 10)
    eps = float(_cfg_float(defense_cfg, 'rfa_eps', 1e-06))
    current = _vector_weighted_average(stacked, weight_tensor)
    iters_done = 0
    for iters_done in range(1, max_iter + 1):
        distances = (stacked - current).norm(dim=1).clamp_min(eps)
        adjusted = weight_tensor / distances
        next_current = _vector_weighted_average(stacked, adjusted)
        if (next_current - current).norm().item() <= eps:
            current = next_current
            break
        current = next_current
    agg_delta = _unflatten_delta(deltas[0], current)
    return (add_delta(global_state, agg_delta), {'defense_selected_count': len(deltas), 'defense_rfa_iters_done': iters_done})

def _aggregate_flame(global_state: StateDict, deltas: list[StateDict], weights: list[int], defense_cfg: Any | None) -> tuple[StateDict, dict[str, Any]]:
    stacked = _stack_deltas(deltas)
    threshold = float(_cfg_float(defense_cfg, 'flame_cosine_threshold', 0.0))
    selected = _largest_cosine_component(stacked, threshold)
    selected_deltas = [deltas[index] for index in selected]
    selected_weights = [weights[index] for index in selected]
    clip_norm = _auto_clip_norm(selected_deltas, _cfg_float(defense_cfg, 'clip_norm', None))
    clipped = [clip_delta(delta, clip_norm) for delta in selected_deltas]
    avg_delta = _weighted_average_deltas(clipped, selected_weights)
    avg_vec = _flatten_delta(avg_delta)
    noise_std = float(_cfg_float(defense_cfg, 'flame_noise_std', 0.0))
    if noise_std > 0:
        generator = torch.Generator(device=avg_vec.device)
        generator.manual_seed(_cfg_int(defense_cfg, 'flame_noise_seed', 0))
        avg_vec = avg_vec + torch.randn(avg_vec.shape, generator=generator, dtype=avg_vec.dtype) * noise_std
        avg_delta = _unflatten_delta(avg_delta, avg_vec)
    return (add_delta(global_state, avg_delta), {'defense_clip_norm': round(clip_norm, 6), 'defense_noise_std': noise_std, 'defense_selected_count': len(selected), 'defense_selected_indices': ' '.join(map(str, selected))})

def _largest_cosine_component(stacked: torch.Tensor, threshold: float) -> list[int]:
    n = int(stacked.shape[0])
    if n <= 1:
        return list(range(n))
    norms = stacked.norm(dim=1, keepdim=True).clamp_min(1e-12)
    normalized = stacked / norms
    cosine = normalized @ normalized.t()
    visited = [False] * n
    components: list[list[int]] = []
    for start in range(n):
        if visited[start]:
            continue
        queue = [start]
        visited[start] = True
        component: list[int] = []
        while queue:
            node = queue.pop()
            component.append(node)
            neighbors = torch.nonzero(cosine[node] >= threshold, as_tuple=False).flatten().tolist()
            for neighbor in neighbors:
                neighbor = int(neighbor)
                if not visited[neighbor]:
                    visited[neighbor] = True
                    queue.append(neighbor)
        components.append(component)
    return sorted(max(components, key=lambda item: (len(item), [-x for x in item])))

def _aggregate_mars(global_state: StateDict, local_states: list[StateDict], deltas: list[StateDict], weights: list[int], defense_cfg: Any | None, total_clients: int | None, mars_features: list[torch.Tensor | None] | None=None) -> tuple[StateDict, dict[str, Any]]:
    """MARS malignity-aware filtering using CBE features.

    Ported from the MARS reference implementation without its file-based saved
    update loading. Each local model state is scored by concentrated backdoor
    energy (CBE), clustered by Wasserstein-distance features, and only the
    non-anomalous updates are summed and scaled by eta / total participants,
    matching the reference repository's update_global_model rule.
    """
    (features, precomputed_count) = _mars_resolve_features(local_states, defense_cfg, mars_features)
    feature_dim = int(features[0].numel()) if features else 0
    if not features or any((int(feature.numel()) == 0 for feature in features)):
        return _mars_fallback(global_state, deltas, weights, defense_cfg, 'no_cbe_features')
    feature_arrays = _mars_feature_arrays(features)
    distance_matrix = _mars_wasserstein_distance_matrix(feature_arrays)
    kmeans = _mars_kmeans(distance_matrix)
    labels = kmeans.labels_
    threshold = _cfg_float(defense_cfg, 'mars_threshold', _cfg_float(defense_cfg, 'epsilon', 0.03))
    if threshold is None:
        threshold = 0.03
    center_distance = 0.0
    anomaly_cluster = -1
    if len(set((int(label) for label in labels.tolist()))) < 2:
        selected = list(range(len(deltas)))
    else:
        anomaly_labels = _mars_detect_anomaly(feature_arrays, labels, float(threshold))
        selected = [index for (index, label) in enumerate(anomaly_labels.tolist()) if int(label) != -1]
        centers = _mars_cluster_centers(feature_arrays, labels, 2)
        center_distance = _mars_wasserstein_distance(centers[0], centers[1])
        if center_distance > float(threshold):
            anomaly_cluster = int(_mars_np().argmax([_mars_np().linalg.norm(center, ord=1) for center in centers]))
    if not selected:
        return _mars_fallback(global_state, deltas, weights, defense_cfg, 'empty_selection')
    selected_deltas = [deltas[index] for index in selected]
    aggregation = _mars_aggregation_mode(defense_cfg)
    mars_eta: float | str = ''
    mars_total_participants: int | str = ''
    if aggregation == 'fedavg':
        selected_weights = [weights[index] for index in selected]
        aggregate_delta = _weighted_average_deltas(selected_deltas, selected_weights)
        update_scale = 1.0
    else:
        aggregate_delta = _sum_deltas(selected_deltas)
        (update_scale, mars_eta, mars_total_participants) = _mars_update_scale(defense_cfg, total_clients, len(deltas))
    return (add_delta(global_state, aggregate_delta, update_scale), {'defense_selected_count': len(selected), 'defense_selected_indices': ' '.join(map(str, selected)), 'defense_mars_rejected_count': len(deltas) - len(selected), 'defense_mars_threshold': round(float(threshold), 6), 'defense_mars_center_distance': round(float(center_distance), 6), 'defense_mars_anomaly_cluster': anomaly_cluster, 'defense_mars_feature_dim': feature_dim, 'defense_mars_labels': ' '.join(map(str, labels.tolist())), 'defense_mars_aggregation': aggregation, 'defense_mars_eta': round(float(mars_eta), 6) if mars_eta != '' else '', 'defense_mars_total_participants': int(mars_total_participants) if mars_total_participants != '' else '', 'defense_mars_update_scale': round(float(update_scale), 8), 'defense_mars_device': str(_mars_cbe_device(defense_cfg)), 'defense_mars_precomputed_count': int(precomputed_count)})

def _mars_fallback(global_state: StateDict, deltas: list[StateDict], weights: list[int], defense_cfg: Any | None, reason: str) -> tuple[StateDict, dict[str, Any]]:
    fallback = str(_cfg_get(defense_cfg, 'mars_fallback', 'fedavg')).lower()
    if fallback == 'error':
        raise ValueError(f'MARS fallback triggered: {reason}')
    if fallback in {'zero', 'zero_update', 'skip'}:
        return (global_state, {'defense_selected_count': 0, 'defense_selected_indices': '', 'defense_fallback': f'mars_{reason}_zero_update'})
    avg_delta = _weighted_average_deltas(deltas, weights)
    selected = list(range(len(deltas)))
    return (add_delta(global_state, avg_delta), {'defense_selected_count': len(deltas), 'defense_selected_indices': ' '.join(map(str, selected)), 'defense_fallback': f'mars_{reason}_fedavg'})

def _mars_update_scale(defense_cfg: Any | None, total_clients: int | None, clients_this_round: int) -> tuple[float, float, int]:
    eta = _cfg_float(defense_cfg, 'mars_eta', _cfg_float(defense_cfg, 'fl_eta', 0.8))
    if eta is None:
        eta = 0.8
    configured_total = _cfg_get(defense_cfg, 'mars_total_participants', _cfg_get(defense_cfg, 'fl_total_participants', None))
    participant_count = int(configured_total if configured_total is not None else total_clients or clients_this_round)
    if participant_count <= 0:
        raise ValueError('MARS requires a positive total participant count')
    return (float(eta) / float(participant_count), float(eta), participant_count)

def _mars_aggregation_mode(defense_cfg: Any | None) -> str:
    mode = str(_cfg_get(defense_cfg, 'mars_aggregation', 'paper')).lower()
    aliases = {'paper': 'paper', 'reference': 'paper', 'source': 'paper', 'original': 'paper', 'mars': 'paper', 'fedavg': 'fedavg', 'average': 'fedavg', 'mean': 'fedavg', 'selected_fedavg': 'fedavg'}
    if mode not in aliases:
        raise ValueError('defense.mars_aggregation must be one of: paper, fedavg')
    return aliases[mode]

def _mars_cbe_features(local_state: StateDict, defense_cfg: Any | None) -> torch.Tensor:
    top_fraction = _cfg_float(defense_cfg, 'mars_top_fraction', _cfg_float(defense_cfg, 'mars_cbe_fraction', 0.05))
    if top_fraction is None:
        top_fraction = 0.05
    if not 0.0 < float(top_fraction) <= 1.0:
        raise ValueError(f'defense.mars_top_fraction must be in (0, 1], got {top_fraction}')
    bn_eps = float(_cfg_float(defense_cfg, 'mars_bn_eps', 1e-05))
    compute_device = _mars_cbe_device(defense_cfg)
    spectral_method = str(_cfg_get(defense_cfg, 'mars_spectral_method', 'gram')).strip().lower()
    features: list[torch.Tensor] = []
    last_conv_weight: torch.Tensor | None = None
    for (key, value) in local_state.items():
        if torch.is_floating_point(value) and key.endswith('.weight') and (value.ndim == 4):
            last_conv_weight = value.float()
            continue
        if not key.endswith('.running_var') or last_conv_weight is None:
            continue
        prefix = key[:-len('.running_var')]
        channel_scale = _mars_channel_scale(local_state, prefix)
        running_var = value
        if channel_scale is None or not torch.is_floating_point(channel_scale) or (not torch.is_floating_point(running_var)) or (channel_scale.ndim != 1) or (running_var.ndim != 1) or (int(last_conv_weight.shape[0]) != int(running_var.numel())) or (int(channel_scale.numel()) != int(running_var.numel())):
            continue
        channel_lips = _mars_channel_lips(last_conv_weight, channel_scale, running_var, bn_eps, compute_device, spectral_method)
        last_conv_weight = None
        if int(channel_lips.numel()) == 0:
            continue
        threshold = torch.quantile(channel_lips, 1.0 - float(top_fraction))
        top_lips = channel_lips[channel_lips >= threshold]
        if int(top_lips.numel()) == 0:
            top_lips = torch.topk(channel_lips, k=1, largest=True, sorted=True).values
        features.append(top_lips.sort(descending=True).values)
    if not features:
        return torch.empty(0, dtype=torch.float32)
    return torch.cat(features).float().cpu()

def _mars_channel_scale(local_state: StateDict, bn_prefix: str) -> torch.Tensor | None:
    """Return the CBE affine scale: FedIPR passport scale, else ordinary BN gamma."""
    if bn_prefix.endswith('.bn'):
        passport_scale = local_state.get(f"{bn_prefix[:-len('.bn')]}.scale")
        if passport_scale is not None:
            return passport_scale
    return local_state.get(f'{bn_prefix}.weight')

def mars_cbe_features(local_state: StateDict, defense_cfg: Any | None) -> torch.Tensor:
    """Public wrapper used by Ray client actors to precompute MARS CBE features."""
    return _mars_cbe_features(local_state, defense_cfg)

def _mars_resolve_features(local_states: list[StateDict], defense_cfg: Any | None, mars_features: list[torch.Tensor | None] | None) -> tuple[list[torch.Tensor], int]:
    if mars_features is None:
        return ([_mars_cbe_features(local_state, defense_cfg) for local_state in local_states], 0)
    if len(mars_features) != len(local_states):
        raise ValueError('mars_features and local_states length mismatch')
    features: list[torch.Tensor] = []
    precomputed_count = 0
    for (local_state, feature) in zip(local_states, mars_features):
        if feature is not None and int(feature.numel()) > 0:
            features.append(feature.detach().float().cpu())
            precomputed_count += 1
        else:
            features.append(_mars_cbe_features(local_state, defense_cfg))
    return (features, precomputed_count)

def _mars_channel_lips(conv_weight: torch.Tensor, bn_weight: torch.Tensor, running_var: torch.Tensor, bn_eps: float, compute_device: torch.device, spectral_method: str='gram') -> torch.Tensor:
    device = compute_device
    running_var = torch.nan_to_num(running_var.to(device=device, dtype=torch.float32), nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
    std = (running_var + bn_eps).sqrt().clamp_min(1e-12)
    scales = (bn_weight.to(device=device, dtype=torch.float32) / std).abs()
    matrices = conv_weight.to(device=device, dtype=torch.float32).reshape(int(conv_weight.shape[0]), int(conv_weight.shape[1]), -1)
    spectral_norms = _mars_channel_spectral_norms(matrices, spectral_method)
    return (spectral_norms * scales).float()

def _mars_channel_spectral_norms(matrices: torch.Tensor, spectral_method: str='gram') -> torch.Tensor:
    method = str(spectral_method or 'gram').strip().lower()
    if method in {'gram', 'eig', 'eigh', 'auto'}:
        try:
            return _mars_channel_spectral_norms_gram(matrices)
        except RuntimeError:
            if method not in {'gram', 'auto'}:
                raise
            method = 'svd'
    if method not in {'svd', 'svdvals', 'auto'}:
        raise ValueError('defense.mars_spectral_method must be one of: gram, auto, svd')
    try:
        return torch.linalg.svdvals(matrices).amax(dim=1)
    except RuntimeError:
        return torch.stack([torch.linalg.svdvals(matrix).amax() for matrix in matrices])

def _mars_channel_spectral_norms_gram(matrices: torch.Tensor) -> torch.Tensor:
    row_count = int(matrices.shape[1])
    col_count = int(matrices.shape[2])
    if row_count <= 0 or col_count <= 0:
        return torch.empty(int(matrices.shape[0]), dtype=matrices.dtype, device=matrices.device)
    if col_count <= row_count:
        gram = torch.bmm(matrices.transpose(1, 2), matrices)
    else:
        gram = torch.bmm(matrices, matrices.transpose(1, 2))
    largest = torch.linalg.eigvalsh(gram).amax(dim=1).clamp_min(0.0)
    return largest.sqrt()

def _mars_cbe_device(defense_cfg: Any | None) -> torch.device:
    mode = str(_cfg_get(defense_cfg, 'mars_device', 'auto')).strip().lower()
    if mode in {'', 'auto'}:
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if mode in {'gpu', 'cuda'}:
        if not torch.cuda.is_available():
            raise RuntimeError('defense.mars_device=cuda requested but CUDA is not available')
        return torch.device('cuda')
    if mode == 'cpu':
        return torch.device('cpu')
    device = torch.device(mode)
    if device.type == 'cuda' and (not torch.cuda.is_available()):
        raise RuntimeError(f'defense.mars_device={mode} requested but CUDA is not available')
    return device

def _mars_np():
    try:
        import numpy as np
    except ImportError as exc:
        raise ImportError('MARS defense requires numpy') from exc
    return np

def _mars_kmeans(distance_matrix):
    try:
        from sklearn.cluster import KMeans
    except ImportError as exc:
        raise ImportError('MARS defense requires scikit-learn. Install scikit-learn or use another defense.') from exc
    return KMeans(n_clusters=2, random_state=0).fit(distance_matrix)

def _mars_wasserstein_distance(left, right) -> float:
    try:
        from scipy.stats import wasserstein_distance
    except ImportError as exc:
        raise ImportError('MARS defense requires scipy. Install scipy or use another defense.') from exc
    return float(wasserstein_distance(left, right))

def _mars_feature_arrays(features: list[torch.Tensor]):
    np = _mars_np()
    return [feature.detach().cpu().numpy().astype(np.float64, copy=False) for feature in features]

def _mars_wasserstein_distance_matrix(features) -> Any:
    np = _mars_np()
    n = len(features)
    distances = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            distance = _mars_wasserstein_distance(features[i], features[j])
            distances[i, j] = distance
            distances[j, i] = distance
    return distances

def _mars_cluster_centers(features, labels, k: int):
    np = _mars_np()
    target_len = max((int(len(feature)) for feature in features), default=0)
    clusters = [[] for _ in range(k)]
    for (index, label) in enumerate(labels):
        clusters[int(label)].append(_mars_resample_feature(features[index], target_len))
    return [np.mean(np.stack(cluster, axis=0), axis=0) if cluster else np.array([], dtype=np.float64) for cluster in clusters]

def _mars_resample_feature(feature, target_len: int):
    np = _mars_np()
    array = np.asarray(feature, dtype=np.float64).reshape(-1)
    if target_len <= 0 or array.size == 0:
        return np.array([], dtype=np.float64)
    if array.size == target_len:
        return array
    if array.size == 1:
        return np.full(target_len, float(array[0]), dtype=np.float64)
    source_x = np.linspace(0.0, 1.0, num=int(array.size))
    target_x = np.linspace(0.0, 1.0, num=int(target_len))
    return np.interp(target_x, source_x, array).astype(np.float64, copy=False)

def _mars_detect_anomaly(features, labels, threshold: float):
    np = _mars_np()
    if len(set((int(label) for label in labels.tolist()))) < 2:
        return np.zeros_like(labels)
    centers = _mars_cluster_centers(features, labels, k=2)
    if any((len(center) == 0 for center in centers)):
        return np.zeros_like(labels)
    center_distance = _mars_wasserstein_distance(centers[0], centers[1])
    if center_distance <= threshold:
        return np.zeros_like(labels)
    center_norms = [np.linalg.norm(center, ord=1) for center in centers]
    anomaly_cluster = np.argmax(center_norms)
    return np.where(labels == anomaly_cluster, -1, 0)

def select_clients(num_clients: int, clients_per_round: int, round_idx: int, seed: int, always_include: list[int] | None=None, exclude: list[int] | None=None) -> list[int]:
    rng = random.Random(seed + round_idx)
    clients = list(range(num_clients))
    always = sorted(set(always_include or []))
    excluded = set(exclude or []) - set(always)
    remaining = [client for client in clients if client not in always and client not in excluded]
    sample_count = max(0, clients_per_round - len(always))
    selected = always + rng.sample(remaining, min(sample_count, len(remaining)))
    return sorted(selected)
