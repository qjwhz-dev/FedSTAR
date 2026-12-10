# FedSTAR: from-scratch training

Companion code for **Survival Is Not Enough: Trigger-Specific Federated
Watermarking under Robust Aggregation** (AAAI-27).

Train FedSTAR on a local, simulated federation using CIFAR-10, CIFAR-100, or
SVHN with ResNet-18. The provided presets are derived from the submitted
supplement. The serial runner reuses the training, server aggregation, and
evaluation routines, but omits other methods, Ray, and auxiliary diagnostics.
Results need not be bitwise identical to the original runs.

## Setup

Use Python 3.10 or 3.12 with matching PyTorch and torchvision builds. For GPU
training, install a CUDA-enabled build for your machine before installing the
remaining requirements. The smoke check used Python 3.10.20, PyTorch 2.7.1
and torchvision 0.22.1 (CUDA 11.8). Run commands from this directory.

```sh
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests -v
```

## Train for 400 rounds from random initialization

```sh
python -B -u train_fedstar.py --config configs/ours_cifar10.yaml --set dataset.download=true --set defense.name=fedavg --set output_dir=runs/cifar10/fedavg
```

No pretrained model, checkpoint or key is needed. The dataset is downloaded
with torchvision. To use a local copy, omit `dataset.download=true` and set
`dataset.root` to the directory holding the official data. SVHN uses the
train and test splits only. Set `device=cpu` for CPU execution; a full run
is substantially slower on CPU. Use a new output directory for every run.

| Dataset | Config | Default data directory |
| --- | --- | --- |
| CIFAR-10 | `configs/ours_cifar10.yaml` | `data/cifar10` |
| CIFAR-100 | `configs/ours_cifar100.yaml` | `data/cifar100` |
| SVHN | `configs/ours_svhn.yaml` | `data/svhn` |

Set `defense.name` to `fedavg`, `norm_clipping`, `trimmed_mean`,
`multi_krum`, `bulyan`, `rfa`, `flame`, or `mars`. A preset runs one
dataset-aggregation pair. Defaults are seed 0, 40 clients with 20 sampled per
round, Dirichlet alpha 0.9, 100 warm-up rounds, and 400 communication rounds.
Run with `--check-config` to validate the resolved preset without touching
the dataset or starting training.

`metrics.csv` contains only `round,test_acc,mean_wsr,mean_spec`. ACC and WSR
are percentages; Spec is a scale. Evaluation is normally every 10 rounds
(override with `--set evaluation.eval_every=5`), plus the first and last
round. WSR is blank before any verification key exists, and Spec is only
computed in the last round by default. No server defense trace CSV is written.

`run_complete.json` records successful completion. For a full run it reports
`rounds_completed: 400`; the final metrics row and checkpoint have round
index 399. The run directory also contains `resolved_config.yaml`,
`checkpoint_last.pt`, and the generated verification key in `deltas/`.
No resume entry point is provided.

## Evaluate the final checkpoint

```sh
python -B scripts/evaluate_checkpoint.py --config runs/cifar10/fedavg/resolved_config.yaml --checkpoint runs/cifar10/fedavg/checkpoint_last.pt --device cuda
```

This writes `checkpoint_specificity.csv`: clean test ACC, exact-key WSR,
Spec, and conditional near-key activation for radii 0.05 and 0.10. ACC, WSR
and conditional rates are percentages; Spec is a scale, not a percentage.
Spec and conditional activation are left blank when there is no exact-key
success. The verification keys and checkpoints are experiment outputs, not
included with the public source.

## Scope and checks

Use the code for self-contained benchmark training and verification on models
you control. The release targets the FedSTAR experimental conditions, not the
baseline comparison columns. The automated tests exercise all eight server
rules on a tiny model and run the 400-round schedule with synthetic data.
Neither the synthetic test nor a short real-data smoke run validates the
paper's numerical results on a full run.
