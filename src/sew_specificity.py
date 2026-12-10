from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import _parse_index_list


def _specificity_cfg(cfg):
    watermark_cfg = getattr(cfg, "watermark", None)
    return getattr(watermark_cfg, "specificity", None)


def _specificity_enabled(cfg) -> bool:
    spec_cfg = _specificity_cfg(cfg)
    return bool(spec_cfg is not None and getattr(spec_cfg, "enabled", False))


def _specificity_float(cfg, key: str, default: float) -> float:
    spec_cfg = _specificity_cfg(cfg)
    value = getattr(spec_cfg, key, default) if spec_cfg is not None else default
    return float(default if value is None else value)


def _specificity_int(cfg, key: str, default: int) -> int:
    spec_cfg = _specificity_cfg(cfg)
    value = getattr(spec_cfg, key, default) if spec_cfg is not None else default
    return int(default if value is None else value)


def _specificity_optional_int(cfg, key: str) -> int | None:
    spec_cfg = _specificity_cfg(cfg)
    value = getattr(spec_cfg, key, None) if spec_cfg is not None else None
    return None if value is None else int(value)


def _specificity_bool(cfg, key: str, default: bool) -> bool:
    spec_cfg = _specificity_cfg(cfg)
    value = getattr(spec_cfg, key, default) if spec_cfg is not None else default
    return bool(default if value is None else value)


def _specificity_str(cfg, key: str, default: str) -> str:
    spec_cfg = _specificity_cfg(cfg)
    value = getattr(spec_cfg, key, default) if spec_cfg is not None else default
    return str(default if value is None else value)


def _as_float_list(value) -> list[float]:
    if value is None:
        return []
    if isinstance(value, str):
        return [float(item.strip()) for item in value.split(",") if item.strip()]
    if isinstance(value, (int, float)):
        return [float(value)]
    return [float(item) for item in value]


def _section(cfg, key: str):
    return getattr(cfg, key, None) if cfg is not None else None


def _section_bool(cfg, key: str, default: bool) -> bool:
    value = getattr(cfg, key, default) if cfg is not None else default
    return bool(default if value is None else value)


def _section_int(cfg, key: str, default: int) -> int:
    value = getattr(cfg, key, default) if cfg is not None else default
    return int(default if value is None else value)


def _section_float(cfg, key: str, default: float) -> float:
    value = getattr(cfg, key, default) if cfg is not None else default
    return float(default if value is None else value)


def _section_str(cfg, key: str, default: str) -> str:
    value = getattr(cfg, key, default) if cfg is not None else default
    return str(default if value is None else value)


def _layerwise_update_control_cfg(cfg):
    watermark_cfg = getattr(cfg, "watermark", None)
    return getattr(watermark_cfg, "layerwise_update_control", None)


def _layerwise_update_control_enabled(cfg) -> bool:
    return _section_bool(_layerwise_update_control_cfg(cfg), "enabled", False)


def _layerwise_update_control_bool(cfg, key: str, default: bool) -> bool:
    return _section_bool(_layerwise_update_control_cfg(cfg), key, default)


def _layerwise_update_control_float(cfg, key: str, default: float) -> float:
    return _section_float(_layerwise_update_control_cfg(cfg), key, default)


def _layerwise_update_control_reference(cfg) -> str:
    reference = _section_str(_layerwise_update_control_cfg(cfg), "reference", "clean").lower()
    if reference not in {"clean", "clean_update"}:
        raise ValueError("watermark.layerwise_update_control.reference must be clean")
    return "clean"


def _layerwise_update_control_apply_after_local_epoch(cfg) -> bool:
    return _layerwise_update_control_enabled(cfg) and _layerwise_update_control_bool(
        cfg, "apply_after_local_epoch", False
    )


def _layerwise_update_control_apply_before_upload(cfg) -> bool:
    return _layerwise_update_control_enabled(cfg) and _layerwise_update_control_bool(
        cfg, "apply_before_upload", False
    )


def _layerwise_update_control_uses_clean_reference(cfg) -> bool:
    return _layerwise_update_control_enabled(cfg)


def _specificity_initial_sigma(cfg) -> float:
    sigma = _specificity_float(cfg, "sigma", 0.05)
    if sigma < 0.0:
        raise ValueError("watermark.specificity.sigma must be >= 0")
    return sigma


def _specificity_state_sigma_radius(
    cfg, state: dict[str, float] | None
) -> tuple[float, float, float]:
    sigma = _specificity_initial_sigma(cfg)
    return sigma, _specificity_float(cfg, "cover_loss_weight", 1.0), sigma


def _specificity_cover_label_mode(cfg) -> str:
    mode = _specificity_str(cfg, "cover_label_mode", "non_target").lower()
    aliases = {
        "original": "original",
        "clean": "original",
        "non_target": "non_target",
        "not_target": "non_target",
        "exclude_target": "non_target",
    }
    if mode not in aliases:
        raise ValueError("watermark.specificity.cover_label_mode must be original or non_target")
    return aliases[mode]


def _specificity_cover_loss_weight(
    cfg, round_idx: int, specificity_state: dict[str, float] | None = None
) -> float:
    weight = _specificity_float(cfg, "cover_loss_weight", 1.0)
    if weight < 0.0:
        raise ValueError("watermark.specificity.cover_loss_weight must be >= 0")
    if specificity_state is not None:
        specificity_state["last_cover_loss_weight"] = weight
    return weight


def _cover_weighting_cfg(cfg):
    return _section(_specificity_cfg(cfg), "cover_weighting")


def _specificity_cover_weighting_mode(cfg) -> str:
    raw = _section_str(_cover_weighting_cfg(cfg), "mode", "exact_target_prob").lower()
    aliases = {
        "exact_target_prob": "exact_target_prob",
        "exact_prob": "exact_target_prob",
        "uniform": "uniform_fixed",
        "uniform_fixed": "uniform_fixed",
        "hard_success": "hard_success_fixed",
        "hard_success_fixed": "hard_success_fixed",
    }
    if raw not in aliases:
        raise ValueError(
            "watermark.specificity.cover_weighting.mode must be "
            "exact_target_prob, uniform_fixed, or hard_success_fixed"
        )
    return aliases[raw]


def _specificity_cover_weighting_temperature(cfg) -> float:
    value = _section_float(_cover_weighting_cfg(cfg), "temperature", 1.0)
    if value <= 0.0:
        raise ValueError("cover_weighting.temperature must be > 0")
    return value


def _specificity_cover_weighting_stop_gradient(cfg) -> bool:
    return _section_bool(_cover_weighting_cfg(cfg), "stop_gradient", True)


def _specificity_cover_weighting_log_gradient_norm(cfg) -> bool:
    return _section_bool(_cover_weighting_cfg(cfg), "log_gradient_norm", False)


def _specificity_fixed_cover_weighting(cfg) -> bool:
    return _specificity_cover_weighting_mode(cfg) in {
        "exact_target_prob",
        "uniform_fixed",
        "hard_success_fixed",
    }


def _candidate_pool_cfg(cfg):
    return _section(_specificity_cfg(cfg), "candidate_pool")


def _specificity_candidate_pool_mode(cfg) -> str:
    raw = _section_str(_candidate_pool_cfg(cfg), "mode", "per_base_topk").lower()
    aliases = {
        "per_base_topk": "per_base_topk",
        "topk": "per_base_topk",
        "per_base_mean": "per_base_mean",
        "mean": "per_base_mean",
        "all": "per_base_mean",
    }
    if raw not in aliases:
        raise ValueError("candidate_pool.mode must be per_base_topk or per_base_mean")
    return aliases[raw]


def _specificity_candidate_pool_candidates(cfg) -> int:
    candidates = _section_int(_candidate_pool_cfg(cfg), "candidates", 10)
    if candidates < 1:
        raise ValueError("candidate_pool.candidates must be >= 1")
    return candidates


def _specificity_candidate_pool_top_k(cfg, candidates: int) -> int:
    top_k = _section_int(_candidate_pool_cfg(cfg), "top_k", 3)
    if not 1 <= top_k <= candidates:
        raise ValueError("candidate_pool.top_k must be in [1, candidates]")
    return top_k


def init_specificity_states(
    cfg,
    wm_client_ids: list[int],
    specificity_states: dict[int, dict[str, float]],
    target_class_by_client: dict[int, int] | None = None,
) -> None:
    if not _specificity_enabled(cfg):
        return
    sigma = _specificity_initial_sigma(cfg)
    targets = target_class_by_client or {}
    for client_id in wm_client_ids:
        state = specificity_states.setdefault(int(client_id), {})
        state.update(
            {
                "client_id": float(client_id),
                "target_class": int(targets.get(client_id, cfg.watermark.target_class)),
                "sigma": sigma,
                "radius": sigma,
                "steps": float(state.get("steps", 0.0)),
                "last_cover_loss_weight": _specificity_float(cfg, "cover_loss_weight", 1.0),
                "last_cover_weighting_mode": _specificity_cover_weighting_mode(cfg),
                "last_cover_weighting_stop_gradient": _specificity_cover_weighting_stop_gradient(cfg),
                "last_candidate_pool_mode": _specificity_candidate_pool_mode(cfg),
            }
        )


def make_specificity_noise(
    cfg,
    like: torch.Tensor,
    scale: float | torch.Tensor,
    specificity_state: dict[str, float] | None,
    sample_indices: torch.Tensor | None = None,
    noise_sample_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    if like.size(0) == 0:
        return torch.zeros_like(like)
    if isinstance(scale, torch.Tensor):
        scales = scale.detach().cpu().float().view(-1)
        if scales.numel() != like.size(0):
            raise ValueError("Per-sample noise scale must match the batch size")
    else:
        scales = torch.full((like.size(0),), float(scale), dtype=torch.float32)
    if not bool(scales.gt(0.0).any().item()):
        return torch.zeros_like(like)

    client_id = int(float((specificity_state or {}).get("client_id", 0.0)))
    base_seed = int(cfg.seed) + 70000 + client_id * 1_000_003
    indices = (
        sample_indices.detach().cpu().long().view(-1)
        if sample_indices is not None
        else torch.arange(like.size(0), dtype=torch.long)
    )
    noise_ids = (
        noise_sample_ids.detach().cpu().long().view(-1)
        if noise_sample_ids is not None
        else torch.zeros(like.size(0), dtype=torch.long)
    )
    if indices.numel() != like.size(0) or noise_ids.numel() != like.size(0):
        raise ValueError("Noise identifiers must match the batch size")

    rows = []
    modulo = 2**63 - 1
    for sample_index, noise_id in zip(indices.tolist(), noise_ids.tolist()):
        seed = (base_seed + int(sample_index) * 917_611 + int(noise_id) * 104_729) % modulo
        generator = torch.Generator(device="cpu").manual_seed(seed)
        rows.append(torch.randn(tuple(like.shape[1:]), generator=generator))
    noise = torch.stack(rows).to(device=like.device, dtype=like.dtype, non_blocking=True)
    scale_view = scales.to(device=like.device, dtype=like.dtype).view(
        -1, *([1] * (like.ndim - 1))
    )
    return noise * scale_view


def excluded_class_set_loss(
    logits: torch.Tensor, excluded_mask: torch.Tensor, mode_name: str
) -> torch.Tensor:
    allowed_mask = ~excluded_mask
    if not bool(allowed_mask.any(dim=1).all().item()):
        raise ValueError(f"cover_label_mode={mode_name} leaves no allowed class")
    allowed_logits = logits.masked_fill(~allowed_mask, float("-inf"))
    return torch.logsumexp(logits, dim=1) - torch.logsumexp(allowed_logits, dim=1)


def cover_label_training_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    target_class: int,
    cover_label_mode: str,
) -> torch.Tensor:
    mode = _specificity_cover_label_mode_from_value(cover_label_mode)
    if mode == "original":
        return F.cross_entropy(logits, targets, reduction="none")
    excluded_mask = torch.zeros_like(logits, dtype=torch.bool)
    excluded_mask[:, int(target_class)] = True
    return excluded_class_set_loss(logits, excluded_mask, mode)


def _specificity_cover_label_mode_from_value(value: str) -> str:
    value = str(value).lower()
    if value in {"original", "clean"}:
        return "original"
    if value in {"non_target", "not_target", "exclude_target"}:
        return "non_target"
    raise ValueError("cover_label_mode must be original or non_target")


def weighted_training_loss(
    cfg,
    logits: torch.Tensor,
    targets: torch.Tensor,
    flags: torch.Tensor | None,
    poison_loss_weight: float,
    cover_loss_weight: float,
    sample_loss_weights: torch.Tensor | None = None,
    cover_label_mode: str = "original",
    target_class: int | None = None,
    specificity_state: dict[str, float] | None = None,
) -> torch.Tensor:
    per_sample = F.cross_entropy(logits, targets, reduction="none")
    if flags is not None and bool(flags.eq(2).any().item()):
        if target_class is None:
            raise ValueError("target_class is required for specificity training")
        cover_mask = flags.eq(2)
        per_sample = per_sample.clone()
        per_sample[cover_mask] = cover_label_training_loss(
            logits[cover_mask], targets[cover_mask], target_class, cover_label_mode
        )
    weights = (
        torch.ones_like(per_sample)
        if sample_loss_weights is None
        else sample_loss_weights.to(device=per_sample.device, dtype=per_sample.dtype)
    )
    if flags is not None:
        weights = torch.where(flags.eq(1), weights * float(poison_loss_weight), weights)
        weights = torch.where(flags.eq(2), weights * float(cover_loss_weight), weights)
    return (per_sample * weights).sum() / weights.sum().clamp_min(1e-12)


def split_fixed_cover_weighting_losses(
    cfg,
    logits: torch.Tensor,
    targets: torch.Tensor,
    flags: torch.Tensor,
    poison_loss_weight: float,
    cover_loss_weight: float,
    sample_loss_weights: torch.Tensor | None,
    specificity_batch_context: dict[str, object],
    cover_label_mode: str,
    target_class: int,
    specificity_state: dict[str, object] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    clean_mask = flags.eq(0)
    watermark_mask = flags.eq(1)
    cover_mask = flags.eq(2)
    zero = logits.sum() * 0.0
    clean_loss = F.cross_entropy(logits[clean_mask], targets[clean_mask]) if clean_mask.any() else zero
    exact_loss = (
        F.cross_entropy(logits[watermark_mask], targets[watermark_mask])
        if watermark_mask.any()
        else zero
    )
    cover_loss = zero
    base_count = int(specificity_batch_context.get("requested_base_count", 0))
    if cover_mask.any():
        if sample_loss_weights is None:
            raise ValueError("fixed specificity objective requires cover weights")
        per_cover = cover_label_training_loss(
            logits[cover_mask], targets[cover_mask], target_class, cover_label_mode
        )
        cover_weights = sample_loss_weights.to(per_cover)[cover_mask]
        cover_loss = (per_cover * cover_weights).sum() / float(max(base_count, 1))
        if specificity_state is not None:
            specificity_state["last_cover_weighting_unweighted_loss"] = float(
                per_cover.detach().mean().item()
            )
            specificity_state["last_cover_weighting_weighted_loss"] = float(
                cover_loss.detach().item()
            )
    return (
        clean_loss,
        exact_loss * float(poison_loss_weight),
        cover_loss * float(cover_loss_weight),
    )


def maybe_record_cover_weighting_gradient_norm(
    cfg,
    model: nn.Module,
    weighted_cover_loss: torch.Tensor,
    specificity_state: dict[str, object] | None,
) -> None:
    if (
        specificity_state is None
        or not _specificity_cover_weighting_log_gradient_norm(cfg)
        or not weighted_cover_loss.requires_grad
    ):
        return
    grads = torch.autograd.grad(
        weighted_cover_loss,
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        retain_graph=True,
        allow_unused=True,
    )
    norm_sq = sum(float(grad.detach().float().pow(2).sum().item()) for grad in grads if grad is not None)
    specificity_state["last_cover_weighting_gradient_norm"] = math.sqrt(max(norm_sq, 0.0))


def _target_margin(logits: torch.Tensor, target_class: int) -> torch.Tensor:
    target_scores = logits[:, int(target_class)]
    mask = F.one_hot(
        torch.full(
            (logits.size(0),), int(target_class), dtype=torch.long, device=logits.device
        ),
        num_classes=logits.size(1),
    ).bool()
    other_scores = logits.masked_fill(mask, float("-inf")).max(dim=1).values
    return target_scores - other_scores


def _record_activation_stats(
    state: dict[str, object],
    exact_probs: torch.Tensor,
    exact_logits: torch.Tensor,
    clean_probs: torch.Tensor,
    clean_logits: torch.Tensor,
    base_weights: torch.Tensor,
    candidate_risks: torch.Tensor,
    selected_risks: torch.Tensor,
) -> None:
    state["last_cover_weighting_exact_prob_mean"] = float(exact_probs.detach().mean().item())
    state["last_cover_weighting_exact_margin_mean"] = float(
        _target_margin(exact_logits.detach(), int(state["target_class"])).mean().item()
    )
    state["last_cover_weighting_hard_success_rate"] = float(
        exact_logits.detach().argmax(1).eq(int(state["target_class"])).float().mean().item()
    )
    state["last_cover_weighting_clean_target_prob_mean"] = float(clean_probs.mean().item())
    state["last_cover_weighting_clean_target_rate"] = float(
        clean_logits.detach().argmax(1).eq(int(state["target_class"])).float().mean().item()
    )
    state["last_cover_weighting_effective_mass"] = float(base_weights.detach().sum().item())
    weight_sq = float(base_weights.detach().float().pow(2).sum().item())
    mass = float(state["last_cover_weighting_effective_mass"])
    state["last_cover_weighting_effective_sample_size"] = mass * mass / weight_sq if weight_sq else 0.0
    state["last_cover_weighting_candidate_risk_mean"] = float(candidate_risks.mean().item())
    state["last_cover_weighting_candidate_risk_max"] = float(candidate_risks.max().item())
    state["last_cover_weighting_selected_risk_mean"] = float(selected_risks.mean().item())
    state["last_cover_weighting_selected_risk_max"] = float(selected_risks.max().item())


def apply_specificity_training_batch(
    cfg,
    model: nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    flags: torch.Tensor,
    specificity_state: dict[str, object] | None,
    watermark_delta: torch.Tensor | None,
    device: torch.device,
    sample_indices: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, object] | None]:
    if not _specificity_enabled(cfg):
        return inputs, targets, flags, torch.ones(inputs.size(0), device=device), None
    if specificity_state is None or watermark_delta is None:
        raise ValueError("specificity training requires client state and watermark delta")

    cover_mask = flags.eq(2)
    base_count = int(cover_mask.sum().item())
    if base_count == 0:
        return (
            inputs,
            targets,
            flags,
            torch.ones(inputs.size(0), device=device),
            {"fixed_objective": True, "requested_base_count": 0},
        )

    sigma = _specificity_initial_sigma(cfg)
    target_class = int(specificity_state.get("target_class", cfg.watermark.target_class))
    base_inputs = inputs[cover_mask]
    base_targets = targets[cover_mask]
    base_indices = sample_indices[cover_mask] if sample_indices is not None else None
    delta = watermark_delta.to(device).view(1, *watermark_delta.shape)
    exact_inputs = torch.clamp(base_inputs + delta, 0.0, 1.0)

    stop_gradient = _specificity_cover_weighting_stop_gradient(cfg)
    was_training = model.training
    model.eval()
    if stop_gradient:
        with torch.no_grad():
            activation_logits = model(torch.cat([exact_inputs, base_inputs], dim=0))
            exact_logits = activation_logits[:base_count]
            clean_logits = activation_logits[base_count:]
    else:
        exact_logits = model(exact_inputs)
        with torch.no_grad():
            clean_logits = model(base_inputs)
    temperature = _specificity_cover_weighting_temperature(cfg)
    exact_probs = (exact_logits / temperature).softmax(1)[:, target_class]
    if stop_gradient:
        exact_probs = exact_probs.detach()
    clean_probs = clean_logits.detach().softmax(1)[:, target_class]
    success_mask = exact_logits.detach().argmax(1).eq(target_class)

    weighting_mode = _specificity_cover_weighting_mode(cfg)
    if weighting_mode == "uniform_fixed":
        base_weights = torch.ones_like(exact_probs)
    elif weighting_mode == "hard_success_fixed":
        base_weights = success_mask.to(exact_probs)
    else:
        base_weights = exact_probs

    candidates = _specificity_candidate_pool_candidates(cfg)
    candidate_inputs = exact_inputs.repeat_interleave(candidates, dim=0)
    candidate_targets = base_targets.repeat_interleave(candidates, dim=0)
    candidate_base_ids = torch.arange(base_count, device=device).repeat_interleave(candidates)
    noise_ids = torch.arange(candidates, device=device).repeat(base_count)
    candidate_indices = (
        base_indices.repeat_interleave(candidates) if base_indices is not None else None
    )
    candidate_inputs = torch.clamp(
        candidate_inputs
        + make_specificity_noise(
            cfg,
            candidate_inputs,
            sigma,
            specificity_state,
            candidate_indices,
            noise_ids,
        ),
        0.0,
        1.0,
    )
    with torch.no_grad():
        candidate_logits = model(candidate_inputs)
        risks = cover_label_training_loss(
            candidate_logits, candidate_targets, target_class, "non_target"
        ).view(base_count, candidates)
    model.train(was_training)

    pool_mode = _specificity_candidate_pool_mode(cfg)
    selected_per_base = (
        candidates
        if pool_mode == "per_base_mean"
        else _specificity_candidate_pool_top_k(cfg, candidates)
    )
    if pool_mode == "per_base_mean":
        local_indices = torch.arange(candidates, device=device).expand(base_count, -1)
    else:
        local_indices = risks.topk(selected_per_base, dim=1, largest=True, sorted=False).indices
    selected_flat = (
        torch.arange(base_count, device=device).view(-1, 1) * candidates + local_indices
    ).reshape(-1)
    selected_base_ids = candidate_base_ids[selected_flat]
    selected_inputs = candidate_inputs[selected_flat]
    selected_targets = candidate_targets[selected_flat]
    selected_weights = base_weights[selected_base_ids] / float(selected_per_base)

    non_cover = ~cover_mask
    output_inputs = torch.cat([inputs[non_cover], selected_inputs], dim=0)
    output_targets = torch.cat([targets[non_cover], selected_targets], dim=0)
    output_flags = torch.cat(
        [
            flags[non_cover],
            torch.full((selected_inputs.size(0),), 2, dtype=flags.dtype, device=device),
        ],
        dim=0,
    )
    output_weights = torch.cat(
        [
            torch.ones(int(non_cover.sum().item()), device=device),
            selected_weights.float(),
        ],
        dim=0,
    )

    specificity_state.update(
        {
            "sigma": sigma,
            "radius": sigma,
            "last_radius": sigma,
            "last_requested_cover_count": float(base_count),
            "last_success_cover_count": float(success_mask.sum().item()),
            "last_actual_cover_count": float(selected_inputs.size(0)),
            "last_success_cover_rate": float(success_mask.float().mean().item()),
            "last_noise_samples": float(candidates),
            "last_cover_weighting_mode": weighting_mode,
            "last_cover_weighting_stop_gradient": stop_gradient,
            "last_candidate_pool_mode": pool_mode,
            "last_cover_weighting_candidate_count": float(risks.numel()),
            "last_cover_weighting_selected_candidate_count": float(selected_flat.numel()),
        }
    )
    _record_activation_stats(
        specificity_state,
        exact_probs,
        exact_logits,
        clean_probs,
        clean_logits,
        base_weights,
        risks.reshape(-1),
        risks.reshape(-1)[selected_flat],
    )
    specificity_state["steps"] = float(specificity_state.get("steps", 0.0)) + 1.0
    return (
        output_inputs,
        output_targets,
        output_flags,
        output_weights,
        {"fixed_objective": True, "requested_base_count": base_count},
    )


def build_specificity_trace_values(
    wm_train_sets,
    specificity_states: dict[int, dict[str, float]],
    wm_client_ids: list[int],
) -> dict[str, object]:
    row: dict[str, object] = {}
    for client_id in wm_client_ids:
        state = specificity_states.get(client_id)
        if state is None:
            continue
        dataset = wm_train_sets.get(client_id)
        prefix = f"_client_{client_id}"
        row[f"sew_sigma{prefix}"] = round(float(state.get("sigma", 0.0)), 6)
        row[f"sew_radius{prefix}"] = round(float(state.get("radius", 0.0)), 6)
        row[f"sew_cover_loss_weight{prefix}"] = round(
            float(state.get("last_cover_loss_weight", 1.0)), 6
        )
        row[f"sew_poison_count{prefix}"] = int(getattr(dataset, "poison_count", 0))
        row[f"sew_cover_count{prefix}"] = int(getattr(dataset, "cover_count", 0))
        for key in (
            "requested_cover_count",
            "success_cover_count",
            "actual_cover_count",
            "cover_weighting_candidate_count",
            "cover_weighting_selected_candidate_count",
        ):
            row[f"sew_{key}{prefix}"] = int(float(state.get(f"last_{key}", 0.0)))
        for key in (
            "success_cover_rate",
            "cover_weighting_exact_prob_mean",
            "cover_weighting_exact_margin_mean",
            "cover_weighting_hard_success_rate",
            "cover_weighting_clean_target_prob_mean",
            "cover_weighting_clean_target_rate",
            "cover_weighting_effective_mass",
            "cover_weighting_effective_sample_size",
            "cover_weighting_candidate_risk_mean",
            "cover_weighting_candidate_risk_max",
            "cover_weighting_selected_risk_mean",
            "cover_weighting_selected_risk_max",
            "cover_weighting_unweighted_loss",
            "cover_weighting_weighted_loss",
            "cover_weighting_gradient_norm",
        ):
            row[f"sew_{key}{prefix}"] = round(float(state.get(f"last_{key}", 0.0)), 6)
        row[f"sew_cover_weighting_mode{prefix}"] = str(
            state.get("last_cover_weighting_mode", "")
        )
        row[f"sew_cover_weighting_stop_gradient{prefix}"] = int(
            bool(state.get("last_cover_weighting_stop_gradient", True))
        )
        row[f"sew_candidate_pool_mode{prefix}"] = str(
            state.get("last_candidate_pool_mode", "")
        )
        row[f"sew_last_krum_kept{prefix}"] = int(float(state.get("last_krum_kept", 1.0)))
        for key in (
            "layerwise_update_control_enabled",
            "layerwise_update_control_layer_count",
            "layerwise_update_control_clipped_layer_count",
            "layerwise_update_control_mean_update_ratio",
            "layerwise_update_control_max_update_ratio",
            "layerwise_update_control_mean_scale",
            "layerwise_update_control_min_scale",
            "layerwise_update_control_residual_orthogonal_layer_count",
            "layerwise_update_control_residual_orthogonal_clipped_layer_count",
            "layerwise_update_control_residual_orthogonal_mean_ratio",
            "layerwise_update_control_residual_orthogonal_max_ratio",
        ):
            row[f"sew_{key}{prefix}"] = round(float(state.get(f"last_{key}", 0.0)), 6)
    return row


def build_specificity_round_trace_values(
    cfg,
    round_idx: int,
    specificity_states: dict[int, dict[str, float]] | None = None,
    wm_client_ids: list[int] | None = None,
) -> dict[str, object]:
    return {
        "sew_cover_loss_weight": round(
            _specificity_cover_loss_weight(cfg, round_idx), 6
        )
    }


def update_specificity_feedback_state(
    specificity_states: dict[int, dict[str, float]],
    wm_client_ids: list[int],
    selected_clients: list[int],
    round_update_norms: list[float],
    trace_row: dict[str, object],
    geometry_stats_list: list[dict[str, object]],
) -> None:
    selected_index = {client_id: index for index, client_id in enumerate(selected_clients)}
    kept_clients = set(_parse_index_list(trace_row.get("defense_selected_clients", "")))
    benign_mean = float(trace_row.get("benign_mean_update_norm", 0.0) or 0.0)
    for client_id in wm_client_ids:
        state = specificity_states.get(client_id)
        if state is None or client_id not in selected_index:
            continue
        update_norm = float(round_update_norms[selected_index[client_id]])
        state["last_krum_kept"] = float(client_id in kept_clients)
        state["last_watermark_update_norm"] = update_norm
        state["last_benign_mean_update_norm"] = benign_mean
        state["last_update_norm_ratio"] = update_norm / benign_mean if benign_mean > 0.0 else 0.0
