from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .common import preserve_torch_rng
from .data import clamp_to_input_bounds
from .federated import get_trainable_state
from .sew_specificity import (
    _as_float_list,
    _specificity_bool,
    _specificity_enabled,
    _specificity_float,
    _specificity_int,
    _specificity_state_sigma_radius,
)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(inputs)
        correct += int(logits.argmax(dim=1).eq(targets).sum().item())
        total += int(targets.numel())
    return 100.0 * correct / max(total, 1)


def evaluate_specificity_clients(
    cfg,
    model: nn.Module,
    source_verify_loaders: dict[int, DataLoader],
    deltas: dict[int, torch.Tensor],
    specificity_states: dict[int, dict[str, float]],
    device: torch.device,
    run_final_spec: bool,
) -> dict[str, dict[str, object]]:
    if not _specificity_enabled(cfg):
        return {"row": {}}

    with preserve_torch_rng():
        return _evaluate_specificity_clients_impl(
            cfg,
            model,
            source_verify_loaders,
            deltas,
            specificity_states,
            device,
            run_final_spec,
        )


def _evaluate_specificity_clients_impl(
    cfg,
    model: nn.Module,
    source_verify_loaders: dict[int, DataLoader],
    deltas: dict[int, torch.Tensor],
    specificity_states: dict[int, dict[str, float]],
    device: torch.device,
    run_final_spec: bool,
) -> dict[str, dict[str, object]]:
    row: dict[str, object] = {}
    approx_rates: list[float] = []
    cover_accs: list[float] = []
    approx_other_rates: list[float] = []
    specs: list[float] = []
    spec_eval_target_rates: list[float] = []
    spec_eval_target_counts: list[int] = []
    spec_eval_totals: list[int] = []
    for client_id, loader in source_verify_loaders.items():
        state = specificity_states.get(client_id, {})
        target_class = int(state.get("target_class", cfg.watermark.target_class))
        sigma, lambda_value, radius = _specificity_state_sigma_radius(cfg, state)
        noise_std = radius
        approx_rate, cover_acc, approx_other_rate = evaluate_approx_key_behavior(
            cfg,
            model,
            loader,
            deltas[client_id],
            target_class,
            noise_std,
            device,
        )
        row[f"approx_key_target_rate_client_{client_id}"] = round(approx_rate, 4)
        row[f"cover_acc_client_{client_id}"] = round(cover_acc, 4)
        row[f"approx_key_other_rate_client_{client_id}"] = round(approx_other_rate, 4)
        row[f"sew_sigma_client_{client_id}"] = round(sigma, 6)
        row[f"sew_lambda_client_{client_id}"] = round(lambda_value, 6)
        row[f"sew_radius_client_{client_id}"] = round(radius, 6)
        approx_rates.append(approx_rate)
        cover_accs.append(cover_acc)
        approx_other_rates.append(approx_other_rate)

        response_radii = _key_response_eval_radii(cfg)
        if response_radii:
            response_rates = evaluate_key_response_curve(
                cfg,
                model,
                loader,
                deltas[client_id],
                target_class,
                response_radii,
                device,
            )
            row[f"key_response_radii_client_{client_id}"] = " ".join(
                f"{float(value):.6g}" for value in response_radii
            )
            row[f"key_response_target_rates_client_{client_id}"] = " ".join(
                f"{float(value):.4f}" for value in response_rates
            )

        if run_final_spec:
            spec, target_count, total_count = calculate_specificity_eps_stats(
                cfg,
                model,
                loader,
                deltas[client_id],
                target_class,
                device,
            )
            row[f"spec_client_{client_id}"] = round(spec, 6)
            target_rate = 100.0 * float(target_count) / max(float(total_count), 1.0)
            row[f"spec_eval_target_rate_client_{client_id}"] = round(target_rate, 4)
            row[f"spec_eval_target_count_client_{client_id}"] = int(target_count)
            row[f"spec_eval_total_client_{client_id}"] = int(total_count)
            specs.append(spec)
            spec_eval_target_rates.append(target_rate)
            spec_eval_target_counts.append(int(target_count))
            spec_eval_totals.append(int(total_count))

    row["mean_approx_key_target_rate"] = round(sum(approx_rates) / max(len(approx_rates), 1), 4)
    row["mean_cover_acc"] = round(sum(cover_accs) / max(len(cover_accs), 1), 4)
    row["mean_approx_key_other_rate"] = round(
        sum(approx_other_rates) / max(len(approx_other_rates), 1),
        4,
    )
    if specs:
        row["mean_spec"] = round(sum(specs) / len(specs), 6)
        row["mean_spec_eval_target_rate"] = round(
            sum(spec_eval_target_rates) / max(len(spec_eval_target_rates), 1),
            4,
        )
        row["mean_spec_eval_target_count"] = int(sum(spec_eval_target_counts))
        row["mean_spec_eval_total"] = int(sum(spec_eval_totals))
    return {"row": row}


def _specificity_subsection(cfg, name: str):
    if not hasattr(cfg, "watermark") or not hasattr(cfg.watermark, "specificity"):
        return None
    return getattr(cfg.watermark.specificity, name, None)


def _key_response_eval_radii(cfg) -> list[float]:
    if not hasattr(cfg, "watermark") or not hasattr(cfg.watermark, "specificity"):
        return []
    key_cfg = _specificity_subsection(cfg, "key_response")
    enabled = bool(getattr(key_cfg, "eval_enabled", False)) if key_cfg is not None else False
    radii = _as_float_list(getattr(key_cfg, "eval_radii", None)) if key_cfg is not None else []
    if not radii and hasattr(cfg.watermark.specificity, "eval_noise_radii"):
        radii = _as_float_list(getattr(cfg.watermark.specificity, "eval_noise_radii"))
        enabled = bool(radii)
    if not enabled:
        return []
    return [max(0.0, float(radius)) for radius in radii]


def _key_response_eval_draws(cfg) -> int:
    key_cfg = _specificity_subsection(cfg, "key_response")
    draws = int(getattr(key_cfg, "eval_draws", 10)) if key_cfg is not None else 10
    if draws < 1:
        raise ValueError("watermark.specificity.key_response.eval_draws must be >= 1")
    return draws


@torch.no_grad()
def evaluate_key_response_curve(
    cfg,
    model: nn.Module,
    loader: DataLoader,
    delta: torch.Tensor,
    target_class: int,
    radii: list[float],
    device: torch.device,
) -> list[float]:
    """Estimate R_cond(r) over exact-trigger successes with repeated draws."""
    model.eval()
    delta = delta.to(device).view(1, *delta.shape)
    hits = [0 for _ in radii]
    exact_successes = 0
    draws = _key_response_eval_draws(cfg)
    for inputs, _ in loader:
        inputs = inputs.to(device, non_blocking=True)
        exact_samples = clamp_to_input_bounds(inputs + delta, cfg)
        exact_mask = model(exact_samples).argmax(dim=1).eq(int(target_class))
        if not bool(exact_mask.any().item()):
            continue
        exact_samples = exact_samples[exact_mask]
        exact_successes += int(exact_samples.size(0))
        for index, radius in enumerate(radii):
            for _ in range(draws):
                samples = exact_samples
                if radius > 0:
                    samples = samples + torch.randn_like(samples) * float(radius)
                logits = model(clamp_to_input_bounds(samples, cfg))
                hits[index] += int(logits.argmax(dim=1).eq(target_class).sum().item())
    denominator = max(exact_successes * draws, 1)
    return [100.0 * hit / denominator for hit in hits]


@torch.no_grad()
def evaluate_approx_key_behavior(
    cfg,
    model: nn.Module,
    loader: DataLoader,
    delta: torch.Tensor,
    target_class: int,
    noise_std: float,
    device: torch.device,
) -> tuple[float, float, float]:
    model.eval()
    delta = delta.to(device).view(1, *delta.shape)
    target_hits = 0
    true_hits = 0
    other_hits = 0
    total = 0
    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        triggered = inputs + delta
        base_logits = model(clamp_to_input_bounds(triggered, cfg))
        success_mask = base_logits.argmax(dim=1).eq(int(target_class))
        if not bool(success_mask.any().item()):
            continue

        triggered = triggered[success_mask]
        targets = targets[success_mask]
        noisy = triggered
        if noise_std > 0:
            noisy = noisy + torch.randn_like(noisy) * noise_std
        logits = model(clamp_to_input_bounds(noisy, cfg))
        pred = logits.argmax(dim=1)
        target_hits += int(pred.eq(target_class).sum().item())
        true_hits += int(pred.eq(targets).sum().item())
        other_hits += int(pred.ne(target_class).logical_and(pred.ne(targets)).sum().item())
        total += int(targets.numel())
    return (
        100.0 * target_hits / max(total, 1),
        100.0 * true_hits / max(total, 1),
        100.0 * other_hits / max(total, 1),
    )


@torch.no_grad()
def calculate_specificity_eps(
    cfg,
    model: nn.Module,
    loader: DataLoader,
    delta: torch.Tensor,
    target_class: int,
    device: torch.device,
    input_bounds: str | None = None,
) -> float:
    spec, _, _ = calculate_specificity_eps_stats(
        cfg,
        model,
        loader,
        delta,
        target_class,
        device,
        input_bounds=input_bounds,
    )
    return spec


@torch.no_grad()
def calculate_specificity_eps_stats(
    cfg,
    model: nn.Module,
    loader: DataLoader,
    delta: torch.Tensor,
    target_class: int,
    device: torch.device,
    input_bounds: str | None = None,
) -> tuple[float, int, int]:
    model.eval()
    spec_init = _specificity_float(cfg, "spec_init", 0.0)
    spec_lr = _specificity_float(cfg, "spec_lr", 0.01)
    spec_min = _specificity_float(cfg, "spec_min", 0.0)
    spec_max = _specificity_float(cfg, "spec_max", 1.0)
    steps = max(1, _specificity_int(cfg, "spec_steps", 50))
    delta = delta.to(device).view(1, *delta.shape)
    spec_sum = 0.0
    success_total = 0
    total = 0

    for inputs, _ in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = torch.full((inputs.size(0),), target_class, dtype=torch.long, device=device)
        samples = inputs + delta
        base_logits = model(clamp_to_input_bounds(samples, cfg, input_bounds=input_bounds))
        success_mask = base_logits.argmax(dim=1).eq(targets)
        total += int(inputs.size(0))
        if not bool(success_mask.any().item()):
            continue

        samples = samples[success_mask]
        targets = targets[success_mask]
        eps = torch.full((samples.size(0),), float(spec_init), dtype=torch.float32, device=device)

        for _ in range(steps):
            noise_scale = eps.view(-1, *([1] * (samples.ndim - 1))) + 1e-7
            noisy_samples = samples + torch.randn_like(samples) * noise_scale
            logits = F.normalize(
                model(clamp_to_input_bounds(noisy_samples, cfg, input_bounds=input_bounds)),
                dim=-1,
            )
            target_scores = logits[torch.arange(targets.size(0), device=device), targets]
            target_mask = F.one_hot(targets, num_classes=logits.size(1)).bool()
            other_scores = logits.masked_fill(target_mask, float("-inf")).max(dim=1).values
            margins = target_scores - other_scores
            eps = torch.clamp(eps + float(spec_lr) * margins, min=float(spec_min), max=float(spec_max))

        spec_sum += float(eps.sum().item())
        success_total += int(eps.numel())
    return spec_sum / max(success_total, 1), success_total, total


def _should_eval(round_idx: int, cfg) -> bool:
    every = int(cfg.evaluation.eval_every)
    return (
        round_idx == 0
        or (round_idx + 1) % every == 0
        or round_idx + 1 == int(cfg.federated.rounds)
        or _should_run_final_spec(round_idx, cfg)
    )


def _checkpoint_saving_enabled(cfg) -> bool:
    return bool(getattr(cfg.evaluation, "save_checkpoints", False))


def _should_save_last_checkpoint(round_idx: int, cfg) -> bool:
    save_every = int(getattr(cfg.evaluation, "save_every", 0))
    if round_idx + 1 == int(cfg.federated.rounds):
        return True
    return save_every > 0 and (round_idx + 1) % save_every == 0


def build_checkpoint(
    cfg,
    model: nn.Module,
    round_idx: int,
    val_acc: float,
    test_acc: float,
    mean_wsr: float,
    mean_clean_target_rate: float,
    mean_wm_lift: float,
    specificity_row: dict[str, object],
) -> dict[str, object]:
    model_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    return {
        "round": int(round_idx),
        "model": model_state,
        "model_state": model_state,
        "config": cfg.to_dict(),
        "metrics": {
            "val_acc": float(val_acc),
            "test_acc": float(test_acc),
            "mean_wsr": float(mean_wsr),
            "mean_clean_target_rate": float(mean_clean_target_rate),
            "mean_wm_lift": float(mean_wm_lift),
            **specificity_row,
        },
    }


def _should_run_final_spec(round_idx: int, cfg) -> bool:
    if not _specificity_bool(cfg, "eval_spec", False):
        return False

    round_number = round_idx + 1
    total_rounds = int(cfg.federated.rounds)
    if round_number == total_rounds:
        return True

    interval = _specificity_int(cfg, "eval_spec_interval", _specificity_int(cfg, "eval_spec_every", 0))
    if interval <= 0:
        return False

    start_round = _specificity_int(cfg, "eval_spec_start_round", 0)
    if start_round <= 0:
        last_rounds = _specificity_int(cfg, "eval_spec_last_rounds", 0)
        if last_rounds <= 0:
            return False
        start_round = max(1, total_rounds - last_rounds + 1)

    if round_number < start_round or (round_number - start_round) % interval != 0:
        return False

    max_evals = _specificity_int(cfg, "eval_spec_max_evals", 0)
    if max_evals <= 0:
        return True
    return ((round_number - start_round) // interval) < max_evals

