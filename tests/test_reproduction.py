import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import TensorDataset

from src.config import apply_overrides, load_config
from src.data import DatasetBundle
from src.federated import aggregate_with_defense, get_trainable_state
from train_fedstar import AGGREGATORS, train, validate_config


class TinyDataset(TensorDataset):
    def __init__(self):
        gen = torch.Generator().manual_seed(0)
        self.targets = (torch.arange(24) % 4).tolist()
        super().__init__(torch.rand(24, 3, 4, 4, generator=gen), torch.tensor(self.targets))


def tiny_model(_arch, classes, channels=3):
    return nn.Sequential(
        nn.Conv2d(channels, 4, kernel_size=1),
        nn.BatchNorm2d(4), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4, classes),
    )


class ReproductionTests(unittest.TestCase):
    def test_paper_config_matrix(self):
        for dataset in ("cifar10", "cifar100", "svhn"):
            for rule in sorted(AGGREGATORS):
                with self.subTest(dataset=dataset, rule=rule):
                    cfg = apply_overrides(load_config(f"configs/ours_{dataset}.yaml"),
                                          [f"defense.name={rule}"])
                    validate_config(cfg)
                    self.assertEqual(cfg.seed, 0)
                    self.assertEqual(cfg.dataset.name, dataset)
                    self.assertEqual(cfg.federated.rounds, 400)
                    self.assertEqual(cfg.federated.clients_per_round, 20)
                    self.assertEqual(cfg.federated.num_clients, 40)
                    self.assertEqual(cfg.federated.partition.alpha, 0.9)
                    self.assertEqual(cfg.upgd.warmup_rounds, 100)
                    self.assertEqual(cfg.watermark.layerwise_update_control.reference, "clean")

    def test_aggregators_on_small_model(self):
        cfg = load_config("configs/ours_cifar10.yaml")
        global_state = get_trainable_state(tiny_model("resnet18", 4))
        clients = []
        for offset in range(1, 9):
            clients.append({
                name: x + (offset * 0.0001 if x.is_floating_point() else 0)
                for name, x in global_state.items()
            })
        for rule in sorted(AGGREGATORS):
            with self.subTest(rule=rule):
                cfg.defense.name = rule
                cfg.defense.mars_device = "cpu"
                state, _ = aggregate_with_defense(global_state, clients, [1] * len(clients),
                                                  defense_cfg=cfg.defense, total_clients=len(clients))
                self.assertEqual(set(global_state), set(state))
                self.assertTrue(all(torch.isfinite(x).all() for x in state.values()))

    def test_400_round_loop_with_generated_key_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "smoke"
            cfg = apply_overrides(load_config("configs/ours_cifar10.yaml"), [
                "device=cpu", "federated.num_clients=2", "federated.clients_per_round=2",
                "federated.partition.type=iid", "federated.local_epochs=1", "dataset.num_workers=0",
                "dataset.batch_size=8", "dataset.eval_batch_size=16", "dataset.pin_memory=false",
                "runtime.client_max_train_batches=1", "watermark.local_epochs=1",
                "watermark.layerwise_update_control.clean_local_epochs=1",
                "watermark.specificity.spec_steps=2", "watermark.verify_samples=8",
                "upgd.steps=1", "upgd.batch_size=8", "upgd.augmentation.enabled=false",
                "evaluation.eval_every=100",
            ])
            cfg.output_dir = str(out)
            bundle = DatasetBundle(TinyDataset(), TinyDataset(), TinyDataset(), 4, 3, (3, 4, 4))
            with (
                patch("train_fedstar.build_datasets", return_value=bundle),
                patch("train_fedstar.build_model", side_effect=tiny_model),
                patch("src.local_training.build_model", side_effect=tiny_model),
                patch("train_fedstar.aggregate_with_defense", wraps=aggregate_with_defense) as aggregate,
            ):
                train(cfg)
            self.assertEqual([call.kwargs["round_idx"] for call in aggregate.call_args_list], list(range(400)))
            with (out / "metrics.csv").open(newline="") as handle:
                reader = csv.DictReader(handle)
                rows = list(reader)
            self.assertEqual(reader.fieldnames, ["round", "test_acc", "mean_wsr", "mean_spec"])
            self.assertEqual([int(row["round"]) for row in rows], [0, 99, 199, 299, 399])
            self.assertEqual(rows[0]["mean_wsr"], "")
            self.assertTrue(all(row["mean_spec"] == "" for row in rows[:-1]))
            self.assertNotEqual(rows[-1]["mean_spec"], "")
            self.assertEqual({p.name for p in out.glob("*.csv")}, {"metrics.csv", "key_generation.csv"})
            self.assertTrue((out / "deltas" / "client_0_target_2.pt").is_file())
            with (out / "key_generation.csv").open(newline="") as handle:
                gen = list(csv.DictReader(handle))
            self.assertEqual([int(row["round"]) for row in gen], [100])
            self.assertEqual(json.loads((out / "run_complete.json").read_text())["rounds_completed"], 400)
            checkpoint = torch.load(out / "checkpoint_last.pt", map_location="cpu", weights_only=True)
            self.assertEqual(checkpoint["round"], 399)


if __name__ == "__main__":
    unittest.main()
