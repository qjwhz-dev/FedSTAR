"""Run FedSTAR on a local, simulated federation from random initialization."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.common import _watermark_active
from src.config import apply_overrides, build_arg_parser, load_config, save_config
from src.data import build_datasets, dataloader_kwargs_from_cfg, make_loader, partition_indices
from src.evaluation import (
    _should_eval,
    _should_run_final_spec,
    build_checkpoint,
    evaluate,
    evaluate_specificity_clients,
)
from src.federated import aggregate_with_defense, get_trainable_state, select_clients
from src.local_training import (
    _watermark_optional_int,
    apply_layerwise_update_control_to_state,
    build_optimizer,
    decay_global_lr,
    scheduler_rounds,
    train_clean_geometry_reference,
    train_local,
)
from src.models import build_model
from src.ours_multi_client import resolve_ours_target_classes, resolve_ours_watermark_clients
from src.sew_specificity import (
    _layerwise_update_control_apply_before_upload,
    _layerwise_update_control_uses_clean_reference,
    _specificity_enabled,
    _specificity_float,
    _specificity_optional_int,
    _specificity_str,
    init_specificity_states,
)
from src.utils import append_csv, safe_torch_save, set_seed
from src.watermark import (
    WatermarkSourceDataset,
    WatermarkVerifyDataset,
    WatermarkedClientDataset,
    build_delta_path,
    generate_configured_trigger,
    make_upgd_loader,
)


AGGREGATORS = {
    "fedavg", "norm_clipping", "trimmed_mean", "multi_krum", "bulyan",
    "rfa", "flame", "mars",
}
METRIC_FIELDS = ("round", "test_acc", "mean_wsr", "mean_spec")


def normalize_paths(cfg):
    cfg.dataset.root = str(Path(cfg.dataset.root).expanduser().resolve())
    cfg.output_dir = str(Path(cfg.output_dir).expanduser().resolve())


def validate_config(cfg):
    if cfg.dataset.name not in {"cifar10", "cifar100", "svhn"} or cfg.model.arch != "resnet18":
        raise ValueError("Supported benchmarks: CIFAR-10, CIFAR-100 and SVHN with ResNet-18.")
    if cfg.defense.name not in AGGREGATORS:
        raise ValueError(f"Unknown aggregation rule: {cfg.defense.name}")
    if int(cfg.runtime.client_parallelism) != 1 or cfg.runtime.client_parallel_backend != "serial":
        raise ValueError("This release supports serial clients in one local process.")
    if getattr(cfg.watermark, "baseline", None) or cfg.watermark.delta_paths or getattr(cfg.model, "pretrained_path", None):
        raise ValueError("Use random initialization and newly generated FedSTAR keys with this entry point.")
    n, k = int(cfg.federated.num_clients), int(cfg.federated.clients_per_round)
    f = int(cfg.defense.byzantine_f)
    minimum = {"trimmed_mean": 2 * f + 1, "multi_krum": 2 * f + 3, "bulyan": 4 * f + 3, "mars": 2}
    if f < 0 or not minimum.get(cfg.defense.name, 1) <= k <= n:
        raise ValueError("Invalid client count or Byzantine budget for this aggregation rule.")
    if int(cfg.federated.rounds) <= 0:
        raise ValueError("Set a positive number of communication rounds.")
    if cfg.watermark.enabled:
        if not resolve_ours_watermark_clients(cfg, n):
            raise ValueError("A watermark run requires at least one watermark client.")
        start = max(int(cfg.upgd.warmup_rounds), int(cfg.watermark.embed_start_round))
        if not 0 <= start < int(cfg.federated.rounds):
            raise ValueError("A watermark run must leave training rounds after warm-up.")


def client_loader(cfg, dataset, indices=None, shuffle=False, batch_size=None):
    return make_loader(
        dataset, indices,
        int(batch_size if batch_size is not None else cfg.dataset.eval_batch_size),
        shuffle, int(cfg.dataset.num_workers), bool(cfg.dataset.pin_memory),
        getattr(cfg.dataset, "persistent_workers", None),
        getattr(cfg.dataset, "prefetch_factor", None),
    )


def train(cfg):
    validate_config(cfg)
    device = torch.device(cfg.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Install a CUDA build of PyTorch or select device=cpu.")
    torch.set_num_threads(int(cfg.runtime.torch_num_threads))
    torch.set_num_interop_threads(int(cfg.runtime.torch_num_interop_threads))
    torch.set_float32_matmul_precision(str(cfg.runtime.matmul_precision))
    torch.backends.cudnn.benchmark = bool(cfg.runtime.cudnn_benchmark)
    torch.backends.cuda.matmul.allow_tf32 = bool(cfg.runtime.allow_tf32)
    torch.backends.cudnn.allow_tf32 = bool(cfg.runtime.allow_tf32)
    seed = int(cfg.seed)
    set_seed(seed)

    output = Path(cfg.output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    bundle = build_datasets(cfg, seed)
    cfg.model.num_classes = int(bundle.num_classes)
    save_config(cfg, output / "resolved_config.yaml")
    partitions = partition_indices(bundle.train_set, cfg, seed)
    clients = resolve_ours_watermark_clients(cfg, len(partitions))
    targets = resolve_ours_target_classes(cfg, clients, bundle.num_classes)
    global_model = build_model(cfg.model.arch, bundle.num_classes, bundle.in_channels).to(device)
    test_loader = client_loader(cfg, bundle.test_set)
    val_loader = client_loader(cfg, bundle.val_set)
    deltas, train_sets, verify, clean_verify, sources, specificity = {}, {}, {}, {}, {}, {}
    total_rounds = int(cfg.federated.rounds)

    for round_idx in range(total_rounds):
        selected = select_clients(len(partitions), int(cfg.federated.clients_per_round), round_idx, seed)
        watermark_round = _watermark_active(cfg, round_idx)
        if watermark_round and round_idx >= int(cfg.upgd.warmup_rounds):
            for client in selected:
                if client not in clients or client in deltas:
                    continue
                target = targets[client]
                gen_seed = seed + client * 1009 + target * 100003
                loader = client_loader(cfg, bundle.train_set, partitions[client], True, cfg.upgd.batch_size)
                if bool(getattr(cfg.upgd.augmentation, "enabled", False)):
                    loader = make_upgd_loader(loader.dataset, int(cfg.upgd.batch_size),
                                             int(cfg.dataset.num_workers), bool(cfg.dataset.pin_memory),
                                             seed=gen_seed)
                delta, _ = generate_configured_trigger(
                    global_model, loader, target, bundle.image_shape, cfg, device, generation_seed=gen_seed,
                )
                deltas[client] = delta
                safe_torch_save(delta, build_delta_path(output, client, target))
                append_csv(output / "key_generation.csv", {"round": round_idx, "client": client, "target": target},
                           ("round", "client", "target"))
                enabled = _specificity_enabled(cfg)
                train_sets[client] = WatermarkedClientDataset(
                    bundle.train_set, partitions[client], delta, target, float(cfg.watermark.train_poison_rate),
                    seed + client, str(cfg.watermark.label_mode), specificity_enabled=enabled,
                    cover_rate=_specificity_float(cfg, "cover_rate", 1.0) if enabled else 0.0,
                    cover_candidate_mode=_specificity_str(cfg, "cover_candidate_mode", "non_target"),
                    poison_count=_watermark_optional_int(cfg, "train_poison_count"),
                    cover_count=_specificity_optional_int(cfg, "cover_count"),
                )
                if not train_sets[client].poison_count:
                    raise ValueError(f"Watermark client {client} has no eligible local training samples.")
                count = int(cfg.watermark.verify_samples)
                exclude_target = bool(cfg.watermark.exclude_target_from_verify)
                verify_seed = seed + 10000 + client
                exact = WatermarkVerifyDataset(bundle.test_set, delta, target, count, verify_seed, exclude_target)
                verify[client] = client_loader(cfg, exact)
                clean_verify[client] = client_loader(cfg, WatermarkVerifyDataset(
                    bundle.test_set, delta, target, count, verify_seed, exclude_target,
                    apply_delta=False, indices=exact.indices,
                ))
                if enabled:
                    sources[client] = client_loader(cfg, WatermarkSourceDataset(
                        bundle.test_set, target, count, verify_seed, exclude_target, indices=exact.indices,
                    ))
                init_specificity_states(cfg, [client], specificity, target_class_by_client=targets)

        start_state = get_trainable_state(global_model)
        uploads = []
        for client in selected:
            active = watermark_round and client in train_sets
            if active:
                loader = DataLoader(train_sets[client], batch_size=int(cfg.dataset.batch_size),
                                    shuffle=True, **dataloader_kwargs_from_cfg(cfg))
            else:
                loader = client_loader(cfg, bundle.train_set, partitions[client], True, cfg.dataset.batch_size)
            local = build_model(cfg.model.arch, bundle.num_classes, bundle.in_channels).to(device)
            local.load_state_dict(start_state)
            optimizer = build_optimizer(local, cfg)
            clean_state = None
            if active and _layerwise_update_control_uses_clean_reference(cfg):
                clean_state, _ = train_clean_geometry_reference(
                    cfg, global_model, bundle, partitions, client, device, round_idx, output,
                )
            train_local(
                cfg, local, loader, optimizer, device, round_idx, client, output, active,
                specificity_state=specificity.get(client) if active else None,
                watermark_delta=deltas[client] if active and _specificity_enabled(cfg) else None,
                geometry_reference_state=clean_state, target_class=targets.get(client),
            )
            state = get_trainable_state(local)
            if active and _layerwise_update_control_apply_before_upload(cfg):
                state, _ = apply_layerwise_update_control_to_state(
                    cfg, global_state=start_state, watermark_state=state, clean_state=clean_state,
                    client_id=client, position="before_upload",
                    parameter_names={name for name, _ in local.named_parameters()},
                )
            uploads.append(state)
            del optimizer, local, clean_state
        state, defense = aggregate_with_defense(
            start_state, uploads, [len(partitions[c]) for c in selected],
            defense_cfg=cfg.defense, client_ids=selected, total_clients=len(partitions), round_idx=round_idx,
        )
        global_model.load_state_dict(state)
        del uploads, state, start_state
        if round_idx in scheduler_rounds(cfg):
            decay_global_lr(cfg)

        if fallback := defense.get("defense_fallback"):
            print(f"Round {round_idx + 1}/{total_rounds} | aggregation fallback: {fallback}", flush=True)
        if _should_eval(round_idx, cfg):
            acc = evaluate(global_model, test_loader, device)
            val = evaluate(global_model, val_loader, device)
            wsr = sum(evaluate(global_model, l, device) for l in verify.values()) / max(len(verify), 1)
            clean = sum(evaluate(global_model, l, device) for l in clean_verify.values()) / max(len(verify), 1)
            spec = evaluate_specificity_clients(
                cfg, global_model, sources, deltas, specificity, device, _should_run_final_spec(round_idx, cfg),
            )["row"]
            row = {
                "round": round_idx, "test_acc": acc, "mean_wsr": wsr if verify else "",
                "mean_spec": spec.get("mean_spec", ""),
            }
            append_csv(output / "metrics.csv", row, METRIC_FIELDS)
            if round_idx + 1 == total_rounds:
                if set(deltas) != set(clients):
                    raise RuntimeError("The run ended before all configured watermark clients generated keys.")
                checkpoint = build_checkpoint(cfg, global_model, round_idx, val, acc, wsr, clean, wsr-clean, spec)
                safe_torch_save(checkpoint, output / "checkpoint_last.pt")
            print(f"Round {round_idx + 1}/{total_rounds} | ACC={acc:.2f}% | WSR={row['mean_wsr']}", flush=True)
    with (output / "run_complete.json").open("x", encoding="utf-8") as handle:
        json.dump({"rounds_completed": total_rounds, "seed": seed, "dataset": cfg.dataset.name,
                   "aggregation": cfg.defense.name, "initialized_from_scratch": True}, handle, indent=2)


def main():
    parser = build_arg_parser()
    parser.add_argument("--check-config", action="store_true", help="Validate and print the resolved settings without training.")
    args = parser.parse_args()
    cfg = apply_overrides(load_config(args.config), args.set)
    normalize_paths(cfg)
    validate_config(cfg)
    if args.check_config:
        print(json.dumps(cfg.to_dict(), indent=2))
        return
    train(cfg)


if __name__ == "__main__":
    main()
