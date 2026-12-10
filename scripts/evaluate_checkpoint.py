from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import Config, apply_overrides, load_config
from src.data import build_datasets
from src.evaluation import calculate_specificity_eps_stats, evaluate, evaluate_key_response_curve
from src.models import build_model
from src.ours_multi_client import resolve_ours_target_classes, resolve_ours_watermark_clients
from src.utils import get_device, load_model_state, set_seed
from src.watermark import WatermarkSourceDataset, WatermarkVerifyDataset, load_delta_if_exists
from train_fedstar import normalize_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate FedSTAR ACC, WSR, Spec, and R_cond from a saved checkpoint.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--run-dir", default=None, help="Directory containing deltas/client_<id>_target_<class>.pt.")
    parser.add_argument("--radii", default="0.05,0.10")
    parser.add_argument("--draws", type=int, default=10)
    parser.add_argument("--output", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--set", action="append", default=[])
    return parser.parse_args()


def resolve_delta(cfg: Config, run_dir: Path, client_id: int, target_class: int) -> torch.Tensor:
    configured = getattr(cfg.watermark, "delta_paths", {}).get(str(client_id))
    path = Path(str(configured)) if configured else run_dir / "deltas" / f"client_{client_id}_target_{target_class}.pt"
    delta = load_delta_if_exists(path)
    if delta is None:
        raise FileNotFoundError(f"Missing delta for client {client_id}: {path}")
    return delta


def main() -> int:
    args = parse_args()
    if args.draws < 1:
        raise ValueError("--draws must be >= 1")
    radii = [float(value) for value in args.radii.split(",") if value.strip()]
    cfg = apply_overrides(load_config(args.config), args.set)
    if args.device is not None:
        cfg.device = args.device
    normalize_paths(cfg)
    cfg.watermark.specificity.key_response = Config({
        "eval_enabled": True,
        "eval_radii": radii,
        "eval_draws": int(args.draws),
    })
    device = get_device(str(cfg.device))
    set_seed(int(cfg.seed))
    bundle = build_datasets(cfg, int(cfg.seed))
    model = build_model(str(cfg.model.arch), bundle.num_classes, bundle.in_channels).to(device)
    load_model_state(model, args.checkpoint, device)
    test_loader = DataLoader(bundle.test_set, batch_size=int(cfg.dataset.eval_batch_size), shuffle=False, num_workers=0)
    test_acc = evaluate(model, test_loader, device)
    run_dir = Path(args.run_dir) if args.run_dir else Path(args.checkpoint).resolve().parent
    clients = resolve_ours_watermark_clients(cfg, int(cfg.federated.num_clients))
    targets = resolve_ours_target_classes(cfg, clients, int(bundle.num_classes))
    rows: list[dict[str, object]] = []
    for client_id in clients:
        target_class = int(targets[client_id])
        delta = resolve_delta(cfg, run_dir, client_id, target_class)
        source = WatermarkSourceDataset(
            bundle.test_set, target_class, int(cfg.watermark.verify_samples),
            int(cfg.seed) + 10000 + client_id,
            exclude_target=bool(cfg.watermark.exclude_target_from_verify),
        )
        verify = WatermarkVerifyDataset(
            bundle.test_set, delta, target_class, len(source),
            int(cfg.seed) + 10000 + client_id,
            exclude_target=bool(cfg.watermark.exclude_target_from_verify),
            indices=source.indices,
        )
        source_loader = DataLoader(source, batch_size=int(cfg.dataset.eval_batch_size), shuffle=False, num_workers=0)
        verify_loader = DataLoader(verify, batch_size=int(cfg.dataset.eval_batch_size), shuffle=False, num_workers=0)
        wsr = evaluate(model, verify_loader, device)
        spec, success_count, total_count = calculate_specificity_eps_stats(
            cfg, model, source_loader, delta, target_class, device
        )
        rcond = evaluate_key_response_curve(cfg, model, source_loader, delta, target_class, radii, device)
        row: dict[str, object] = {
            "client_id": client_id,
            "target_class": target_class,
            "test_acc": round(test_acc, 6),
            "wsr": round(wsr, 6),
            "spec": round(spec, 8) if success_count else "",
            "exact_success_count": success_count,
            "evaluated_base_count": total_count,
        }
        for radius, rate in zip(radii, rcond):
            row[f"rcond_{radius:g}"] = round(rate, 6) if success_count else ""
        rows.append(row)
    output = Path(args.output) if args.output else run_dir / "checkpoint_specificity.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0])
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    mean_wsr = float(np.mean([float(row["wsr"]) for row in rows]))
    specs = [float(row["spec"]) for row in rows if row["spec"] != ""]
    mean_spec = f"{np.mean(specs):.6f}" if specs else "undefined"
    print(f"test_acc={test_acc:.4f} clients={len(rows)} mean_wsr={mean_wsr:.4f} mean_spec={mean_spec} output={output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
