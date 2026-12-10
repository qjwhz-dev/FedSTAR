from __future__ import annotations

import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from .common import preserve_torch_rng
from .data import make_loader
from .federated import get_trainable_state
from .models import build_model
from .sew_specificity import (
    _layerwise_update_control_apply_after_local_epoch,
    _layerwise_update_control_bool,
    _layerwise_update_control_enabled,
    _layerwise_update_control_float,
    _layerwise_update_control_reference,
    _specificity_cover_label_mode,
    _specificity_cover_loss_weight,
    _specificity_enabled,
    _specificity_fixed_cover_weighting,
    apply_specificity_training_batch,
    maybe_record_cover_weighting_gradient_norm,
    split_fixed_cover_weighting_losses,
    weighted_training_loss,
)


def _client_max_train_batches(cfg) -> int:
    runtime_cfg = getattr(cfg, "runtime", None)
    value = int(getattr(runtime_cfg, "client_max_train_batches", 0) or 0)
    if value < 0:
        raise ValueError("runtime.client_max_train_batches must be >= 0")
    return value


def build_optimizer(model: nn.Module, cfg) -> optim.Optimizer:
    if str(cfg.optimizer.name).lower() != "sgd":
        raise ValueError("The supplementary implementation uses SGD")
    return optim.SGD(
        model.parameters(),
        lr=float(cfg.optimizer.lr),
        momentum=float(cfg.optimizer.momentum),
        weight_decay=float(cfg.optimizer.weight_decay),
    )


def train_clean_geometry_reference(
    cfg,
    global_model: nn.Module,
    bundle,
    partitions: list[list[int]],
    client_id: int,
    device: torch.device,
    round_idx: int,
    output_dir: Path,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    control_cfg = cfg.watermark.layerwise_update_control
    clean_epochs = int(
        getattr(control_cfg, "clean_local_epochs", cfg.federated.local_epochs)
    )
    with preserve_torch_rng():
        clean_loader = make_loader(
            bundle.train_set,
            partitions[client_id],
            int(cfg.dataset.batch_size),
            True,
            int(cfg.dataset.num_workers),
            bool(cfg.dataset.pin_memory),
            getattr(cfg.dataset, "persistent_workers", None),
            getattr(cfg.dataset, "prefetch_factor", None),
        )
        clean_model = build_model(
            cfg.model.arch, bundle.num_classes, bundle.in_channels
        ).to(device)
        clean_model.load_state_dict(global_model.state_dict())
        stats = train_local(
            cfg,
            clean_model,
            clean_loader,
            build_optimizer(clean_model, cfg),
            device,
            round_idx,
            client_id,
            output_dir,
            watermark_active=False,
            local_epochs_override=clean_epochs,
        )
    return get_trainable_state(clean_model), stats


def _watermark_lr_multiplier(cfg, watermark_active: bool) -> float:
    if not watermark_active:
        return 1.0
    multiplier = float(getattr(cfg.watermark, "lr_multiplier", 1.0) or 1.0)
    if multiplier <= 0.0:
        raise ValueError("watermark.lr_multiplier must be > 0")
    return multiplier


def _apply_optimizer_lr_multiplier(
    optimizer: optim.Optimizer, multiplier: float
) -> list[float]:
    original = []
    for group in optimizer.param_groups:
        value = float(group["lr"])
        original.append(value)
        group["lr"] = value * multiplier
    return original


def _restore_optimizer_lrs(
    optimizer: optim.Optimizer, original_lrs: list[float]
) -> None:
    for group, value in zip(optimizer.param_groups, original_lrs):
        group["lr"] = value


def _floating_parameter_names(model: nn.Module) -> set[str]:
    return {name for name, parameter in model.named_parameters() if parameter.is_floating_point()}


def _stabilize_batchnorm_running_vars(
    state: dict[str, torch.Tensor],
    fallback_state: dict[str, torch.Tensor],
    min_variance: float = 1e-6,
) -> int:
    repaired = 0
    for key, value in state.items():
        if not key.endswith("running_var") or not torch.is_floating_point(value):
            continue
        fallback = fallback_state[key].to(value)
        finite = torch.isfinite(value)
        repaired += int((~finite).sum().item())
        stabilized = torch.where(finite, value, fallback)
        repaired += int((stabilized < min_variance).sum().item())
        state[key] = stabilized.clamp_min(min_variance).clone()
    return repaired


def _record_layerwise_update_control_stats(
    state: dict[str, float] | None,
    stats: dict[str, object],
    position: str,
) -> None:
    if state is None or not int(stats.get("enabled", 0)):
        return
    prefix = str(position).replace("-", "_")
    keys = (
        "enabled",
        "layer_count",
        "clipped_layer_count",
        "mean_update_ratio",
        "max_update_ratio",
        "mean_scale",
        "min_scale",
        "residual_orthogonal_layers",
        "residual_orthogonal_clipped_layers",
        "residual_orthogonal_mean_ratio",
        "residual_orthogonal_max_ratio",
    )
    for key in keys:
        state[f"last_layerwise_update_control_{prefix}_{key}"] = float(
            stats.get(key, 0.0)
        )
    state["last_layerwise_update_control_enabled"] = 1.0
    state["last_layerwise_update_control_layer_count"] = float(
        stats.get("layer_count", 0)
    )
    state["last_layerwise_update_control_clipped_layer_count"] = float(
        stats.get("clipped_layer_count", 0)
    )
    state["last_layerwise_update_control_mean_update_ratio"] = float(
        stats.get("mean_update_ratio", 0.0)
    )
    state["last_layerwise_update_control_max_update_ratio"] = float(
        stats.get("max_update_ratio", 0.0)
    )
    state["last_layerwise_update_control_mean_scale"] = float(
        stats.get("mean_scale", 1.0)
    )
    state["last_layerwise_update_control_min_scale"] = float(
        stats.get("min_scale", 1.0)
    )
    state["last_layerwise_update_control_residual_orthogonal_layer_count"] = float(
        stats.get("residual_orthogonal_layers", 0)
    )
    state[
        "last_layerwise_update_control_residual_orthogonal_clipped_layer_count"
    ] = float(stats.get("residual_orthogonal_clipped_layers", 0))
    state["last_layerwise_update_control_residual_orthogonal_mean_ratio"] = float(
        stats.get("residual_orthogonal_mean_ratio", 0.0)
    )
    state["last_layerwise_update_control_residual_orthogonal_max_ratio"] = float(
        stats.get("residual_orthogonal_max_ratio", 0.0)
    )


def apply_layerwise_update_control_to_state(
    cfg,
    global_state: dict[str, torch.Tensor],
    watermark_state: dict[str, torch.Tensor],
    clean_state: dict[str, torch.Tensor] | None,
    client_id: int,
    position: str,
    parameter_names: set[str] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, object]]:
    if not _layerwise_update_control_enabled(cfg):
        return watermark_state, {"enabled": 0, "client_id": client_id, "position": position}
    if clean_state is None:
        raise ValueError("Layer-wise update control requires a current-round clean reference")
    _layerwise_update_control_reference(cfg)

    norm_clip_enabled = _layerwise_update_control_bool(cfg, "norm_clip_enabled", True)
    rho = _layerwise_update_control_float(cfg, "max_norm_ratio", 1.2)
    orthogonal_enabled = _layerwise_update_control_bool(
        cfg, "residual_orthogonal_clip", True
    )
    kappa = _layerwise_update_control_float(
        cfg, "max_residual_orthogonal_ratio", 0.8
    )
    min_reference_norm = _layerwise_update_control_float(
        cfg, "min_reference_norm", 1e-6
    )
    include_buffers = _layerwise_update_control_bool(cfg, "include_buffers", True)
    if norm_clip_enabled and rho <= 0.0:
        raise ValueError("max_norm_ratio must be > 0")
    if orthogonal_enabled and kappa < 0.0:
        raise ValueError("max_residual_orthogonal_ratio must be >= 0")

    controlled = set(watermark_state)
    if not include_buffers:
        controlled = parameter_names or set()
    output = type(watermark_state)()
    ratios: list[float] = []
    scales: list[float] = []
    reference_norms: list[float] = []
    orthogonal_ratios: list[float] = []
    layer_count = 0
    clipped_count = 0
    orthogonal_layers = 0
    orthogonal_clipped = 0

    for key, value in watermark_state.items():
        base = global_state[key]
        clean_value = clean_state[key]
        if (
            key not in controlled
            or not torch.is_floating_point(value)
            or not torch.is_floating_point(base)
            or not torch.is_floating_point(clean_value)
        ):
            output[key] = value.clone()
            continue
        update = value - base
        clean_update = clean_value.to(base) - base
        clean_norm = float(clean_update.float().norm().item())
        if clean_norm <= min_reference_norm:
            output[key] = value.clone()
            continue

        layer_count += 1
        reference_norms.append(clean_norm)
        modified = False
        if orthogonal_enabled:
            residual = update - clean_update
            clean_float = clean_update.float()
            residual_float = residual.float()
            denominator = clean_float.pow(2).sum().clamp_min(1e-12)
            coefficient = (residual_float * clean_float).sum() / denominator
            parallel = coefficient.to(update.dtype) * clean_update
            orthogonal = residual - parallel
            orthogonal_norm = float(orthogonal.float().norm().item())
            orthogonal_ratio = orthogonal_norm / clean_norm
            orthogonal_layers += 1
            orthogonal_ratios.append(orthogonal_ratio)
            if orthogonal_norm > 0.0 and orthogonal_ratio > kappa:
                orthogonal = orthogonal * (kappa * clean_norm / orthogonal_norm)
                update = clean_update + parallel + orthogonal
                orthogonal_clipped += 1
                modified = True

        update_norm = float(update.float().norm().item())
        ratio = update_norm / clean_norm
        scale = 1.0
        if norm_clip_enabled and ratio > rho and update_norm > 0.0:
            scale = rho * clean_norm / update_norm
            update = update * scale
            modified = True
        ratios.append(ratio)
        scales.append(scale)
        clipped_count += int(modified)
        output[key] = base + update

    pre_control_update_norm = _state_update_norm(global_state, watermark_state)
    repaired = _stabilize_batchnorm_running_vars(output, global_state)
    post_control_update_norm = _state_update_norm(global_state, output)
    stats = {
        "enabled": 1,
        "client_id": int(client_id),
        "position": str(position),
        "reference": "clean",
        "norm_clip_enabled": int(norm_clip_enabled),
        "layer_count": layer_count,
        "clipped_layer_count": clipped_count,
        "mean_update_ratio": sum(ratios) / max(len(ratios), 1),
        "max_update_ratio": max(ratios, default=0.0),
        "mean_scale": sum(scales) / max(len(scales), 1),
        "min_scale": min(scales, default=1.0),
        "mean_reference_norm": sum(reference_norms) / max(len(reference_norms), 1),
        "pre_control_update_norm": pre_control_update_norm,
        "post_control_update_norm": post_control_update_norm,
        "residual_orthogonal_layers": orthogonal_layers,
        "residual_orthogonal_clipped_layers": orthogonal_clipped,
        "residual_orthogonal_mean_ratio": sum(orthogonal_ratios)
        / max(len(orthogonal_ratios), 1),
        "residual_orthogonal_max_ratio": max(orthogonal_ratios, default=0.0),
        "repaired_batchnorm_running_var_values": repaired,
    }
    return output, stats


def apply_layerwise_update_control_to_model(
    cfg,
    model: nn.Module,
    global_state: dict[str, torch.Tensor],
    clean_state: dict[str, torch.Tensor] | None,
    client_id: int,
    position: str,
    specificity_state: dict[str, float] | None = None,
) -> dict[str, object]:
    projected, stats = apply_layerwise_update_control_to_state(
        cfg,
        global_state,
        get_trainable_state(model),
        clean_state,
        client_id,
        position,
        parameter_names=_floating_parameter_names(model),
    )
    model.load_state_dict(projected)
    _record_layerwise_update_control_stats(specificity_state, stats, position)
    return stats


def scheduler_rounds(cfg) -> set[int]:
    if str(cfg.lr_scheduler.name).lower() != "multistep":
        return set()
    return {int(value) for value in cfg.lr_scheduler.milestones}


def decay_global_lr(cfg) -> None:
    cfg.optimizer.lr = float(cfg.optimizer.lr) * float(cfg.lr_scheduler.gamma)


def _watermark_float(cfg, key: str, default: float) -> float:
    value = getattr(getattr(cfg, "watermark", None), key, default)
    return float(default if value is None else value)


def _watermark_optional_int(cfg, key: str) -> int | None:
    value = getattr(getattr(cfg, "watermark", None), key, None)
    return None if value is None else int(value)


def _local_epochs_for_client(cfg, watermark_active: bool) -> int:
    if watermark_active and getattr(cfg.watermark, "local_epochs", None) is not None:
        return int(cfg.watermark.local_epochs)
    return int(cfg.federated.local_epochs)


def _state_update_norm(
    before: dict[str, torch.Tensor], after: dict[str, torch.Tensor]
) -> float:
    total = 0.0
    for key, value in before.items():
        if torch.is_floating_point(value):
            total += float((after[key].float() - value.float()).pow(2).sum().item())
    return total**0.5


def train_local(
    cfg,
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: optim.Optimizer,
    device: torch.device,
    round_idx: int,
    client_id: int,
    output_dir: Path,
    watermark_active: bool,
    specificity_state: dict[str, float] | None = None,
    watermark_delta: torch.Tensor | None = None,
    local_epochs_override: int | None = None,
    geometry_reference_state: dict[str, torch.Tensor] | None = None,
    target_class: int | None = None,
) -> dict[str, float]:
    model.train()
    train_start = time.perf_counter()
    state_before = get_trainable_state(model)
    local_epochs = (
        int(local_epochs_override)
        if local_epochs_override is not None
        else _local_epochs_for_client(cfg, watermark_active)
    )
    poison_weight = _watermark_float(cfg, "poison_loss_weight", 1.0)
    cover_weight = _specificity_cover_loss_weight(
        cfg, round_idx, specificity_state if watermark_active else None
    )
    cover_label_mode = (
        _specificity_cover_label_mode(cfg)
        if watermark_active and _specificity_enabled(cfg)
        else "original"
    )
    if target_class is None and specificity_state is not None:
        target_class = int(specificity_state.get("target_class", cfg.watermark.target_class))
    if specificity_state is not None:
        specificity_state["round_idx"] = float(round_idx)
        if target_class is not None:
            specificity_state["target_class"] = int(target_class)

    lr_multiplier = _watermark_lr_multiplier(cfg, watermark_active)
    original_lrs = _apply_optimizer_lr_multiplier(optimizer, lr_multiplier)
    max_batches = _client_max_train_batches(cfg)
    total_loss = 0.0
    total_seen = 0
    processed = 0
    epoch_times: list[float] = []
    batches_per_epoch: list[int] = []
    layerwise_stats: dict[str, object] | None = None
    layerwise_count = 0

    for _ in range(local_epochs):
        epoch_start = time.perf_counter()
        epoch_batches = 0
        for batch in train_loader:
            if max_batches > 0 and epoch_batches >= max_batches:
                break
            if len(batch) == 4:
                inputs, targets, flags, sample_indices = batch
            elif len(batch) == 3:
                inputs, targets, flags = batch
                sample_indices = None
            else:
                inputs, targets = batch
                flags = None
                sample_indices = None
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            if flags is not None:
                flags = flags.to(device, non_blocking=True)
            if sample_indices is not None:
                sample_indices = torch.as_tensor(
                    sample_indices, dtype=torch.long, device=device
                )

            loss_weights = None
            batch_context = None
            if flags is not None:
                inputs, targets, flags, loss_weights, batch_context = apply_specificity_training_batch(
                    cfg,
                    model,
                    inputs,
                    targets,
                    flags,
                    specificity_state,
                    watermark_delta,
                    device,
                    sample_indices,
                )

            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            if batch_context is not None and _specificity_fixed_cover_weighting(cfg):
                clean_loss, exact_loss, cover_loss = split_fixed_cover_weighting_losses(
                    cfg,
                    logits,
                    targets,
                    flags,
                    poison_weight,
                    cover_weight,
                    loss_weights,
                    batch_context,
                    cover_label_mode,
                    int(target_class),
                    specificity_state,
                )
                maybe_record_cover_weighting_gradient_norm(
                    cfg, model, cover_loss, specificity_state
                )
                loss = clean_loss + exact_loss + cover_loss
            else:
                loss = weighted_training_loss(
                    cfg,
                    logits,
                    targets,
                    flags,
                    poison_weight,
                    cover_weight,
                    loss_weights,
                    cover_label_mode,
                    target_class,
                    specificity_state,
                )

            loss.backward()
            optimizer.step()
            batch_size = int(inputs.size(0))
            total_loss += float(loss.detach().item()) * batch_size
            total_seen += batch_size
            epoch_batches += 1
            processed += 1

        if watermark_active and _layerwise_update_control_apply_after_local_epoch(cfg):
            layerwise_stats = apply_layerwise_update_control_to_model(
                cfg,
                model,
                state_before,
                geometry_reference_state,
                client_id,
                "after_local_epoch",
                specificity_state,
            )
            layerwise_count += 1
        batches_per_epoch.append(epoch_batches)
        epoch_times.append(time.perf_counter() - epoch_start)

    _restore_optimizer_lrs(optimizer, original_lrs)
    update_norm = _state_update_norm(state_before, get_trainable_state(model))
    return {
        "loss": total_loss / max(total_seen, 1),
        "update_norm": update_norm,
        "local_epochs": local_epochs,
        "train_time_sec": time.perf_counter() - train_start,
        "epoch_times_sec": " ".join(f"{value:.6f}" for value in epoch_times),
        "epoch_time_mean_sec": sum(epoch_times) / max(len(epoch_times), 1),
        "epoch_time_max_sec": max(epoch_times, default=0.0),
        "train_batches_processed": processed,
        "train_batches_per_epoch": " ".join(map(str, batches_per_epoch)),
        "train_batch_limit_per_epoch": max_batches,
        "train_batch_limit_hit": float(max_batches > 0),
        "poison_loss_weight": poison_weight,
        "cover_loss_weight": cover_weight,
        "lr_multiplier": lr_multiplier,
        "base_lr": original_lrs[0] if original_lrs else 0.0,
        "effective_lr": (original_lrs[0] if original_lrs else 0.0) * lr_multiplier,
        "layerwise_epoch_control_count": float(layerwise_count),
        "layerwise_epoch_control_enabled": float(
            (layerwise_stats or {}).get("enabled", 0)
        ),
        "layerwise_epoch_control_reference": str(
            (layerwise_stats or {}).get("reference", "")
        ),
        "layerwise_epoch_control_norm_clip_enabled": float(
            (layerwise_stats or {}).get("norm_clip_enabled", 0)
        ),
        "layerwise_epoch_control_layer_count": float(
            (layerwise_stats or {}).get("layer_count", 0)
        ),
        "layerwise_epoch_control_clipped_layer_count": float(
            (layerwise_stats or {}).get("clipped_layer_count", 0)
        ),
        "layerwise_epoch_control_mean_update_ratio": float(
            (layerwise_stats or {}).get("mean_update_ratio", 0.0)
        ),
        "layerwise_epoch_control_max_update_ratio": float(
            (layerwise_stats or {}).get("max_update_ratio", 0.0)
        ),
        "layerwise_epoch_control_mean_scale": float(
            (layerwise_stats or {}).get("mean_scale", 1.0)
        ),
        "layerwise_epoch_control_min_scale": float(
            (layerwise_stats or {}).get("min_scale", 1.0)
        ),
        "layerwise_epoch_control_mean_reference_norm": float(
            (layerwise_stats or {}).get("mean_reference_norm", 0.0)
        ),
        "layerwise_epoch_control_pre_update_norm": float(
            (layerwise_stats or {}).get("pre_control_update_norm", 0.0)
        ),
        "layerwise_epoch_control_post_update_norm": float(
            (layerwise_stats or {}).get("post_control_update_norm", 0.0)
        ),
        "layerwise_epoch_control_residual_orthogonal_layers": float(
            (layerwise_stats or {}).get("residual_orthogonal_layers", 0)
        ),
        "layerwise_epoch_control_residual_orthogonal_clipped_layers": float(
            (layerwise_stats or {}).get("residual_orthogonal_clipped_layers", 0)
        ),
        "layerwise_epoch_control_residual_orthogonal_mean_ratio": float(
            (layerwise_stats or {}).get("residual_orthogonal_mean_ratio", 0.0)
        ),
        "layerwise_epoch_control_residual_orthogonal_max_ratio": float(
            (layerwise_stats or {}).get("residual_orthogonal_max_ratio", 0.0)
        ),
    }
