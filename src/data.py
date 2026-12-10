from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms


@dataclass
class DatasetBundle:
    train_set: Dataset
    val_set: Dataset
    test_set: Dataset
    num_classes: int
    in_channels: int
    image_shape: tuple[int, int, int]


def transform_view(dataset: Dataset, transform) -> Dataset:
    """Return a shallow transform view that reuses the dataset's raw storage."""

    if not hasattr(dataset, "transform"):
        raise TypeError(f"Dataset does not expose a transform attribute: {type(dataset).__name__}")
    view = copy.copy(dataset)
    view.transform = transform
    return view


def normalization_stats(dataset_name: str, transform_profile: str = "default") -> tuple[tuple[float, ...], tuple[float, ...]] | None:
    name = dataset_name.lower()
    profile = str(transform_profile).lower()
    if profile in {"fedipr", "fedipr_official", "w01_fedipr"} and name in {"cifar10", "cifar100"}:
        return (0.507, 0.487, 0.441), (0.267, 0.256, 0.276)
    if profile in {"b04", "b04_official", "bc_layers", "backdoor_critical_layers"} and name == "cifar10":
        return (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)
    return None


def clamp_to_input_bounds(inputs: torch.Tensor, cfg, input_bounds: str | None = None) -> torch.Tensor:
    mode = "" if input_bounds is None else str(input_bounds).lower()
    if mode in {"none", "raw", "unbounded", "no_clip", "no_clamp"}:
        return inputs
    if mode in {"unit", "image", "0_1", "[0,1]"}:
        return torch.clamp(inputs, 0.0, 1.0)

    dataset_cfg = getattr(cfg, "dataset", None)
    dataset_name = getattr(dataset_cfg, "name", "cifar10") if dataset_cfg is not None else "cifar10"
    profile = getattr(dataset_cfg, "transform_profile", "default") if dataset_cfg is not None else "default"
    stats = normalization_stats(str(dataset_name), str(profile))
    if stats is None:
        return torch.clamp(inputs, 0.0, 1.0)

    mean, std = stats
    channel_count = int(inputs.shape[-3]) if inputs.ndim >= 3 else len(mean)
    if channel_count != len(mean):
        return torch.clamp(inputs, 0.0, 1.0)
    prefix_dims = max(0, inputs.ndim - 3)
    view_shape = (1,) * prefix_dims + (channel_count, 1, 1)
    mean_t = torch.as_tensor(mean, dtype=inputs.dtype, device=inputs.device).view(view_shape)
    std_t = torch.as_tensor(std, dtype=inputs.dtype, device=inputs.device).view(view_shape)
    lower = (0.0 - mean_t) / std_t
    upper = (1.0 - mean_t) / std_t
    return torch.minimum(torch.maximum(inputs, lower), upper)


def build_transforms(dataset_name: str, transform_profile: str = "default") -> tuple[transforms.Compose, transforms.Compose]:
    name = dataset_name.lower()
    profile = str(transform_profile).lower()
    if name == "svhn":
        train_tf = transforms.Compose(
            [
                transforms.RandomAffine(
                    degrees=8,
                    translate=(0.08, 0.08),
                    scale=(0.95, 1.05),
                ),
                transforms.ColorJitter(
                    brightness=0.15,
                    contrast=0.15,
                    saturation=0.10,
                    hue=0.02,
                ),
                transforms.ToTensor(),
            ]
        )
        test_tf = transforms.Compose([transforms.ToTensor()])
        return train_tf, test_tf
    if profile in {"totensor"} and name in {"cifar10", "cifar100"}:
        train_tf = transforms.Compose([transforms.ToTensor()])
        test_tf = transforms.Compose([transforms.ToTensor()])
        return train_tf, test_tf
    if profile in {"fedipr", "fedipr_official", "w01_fedipr"} and name in {"cifar10", "cifar100"}:
        normalize = transforms.Normalize(mean=[0.507, 0.487, 0.441], std=[0.267, 0.256, 0.276])
        train_tf = transforms.Compose(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.25, contrast=0.8),
                transforms.ToTensor(),
                normalize,
            ]
        )
        test_tf = transforms.Compose(
            [
                transforms.CenterCrop(32),
                transforms.ToTensor(),
                normalize,
            ]
        )
        return train_tf, test_tf
    if profile in {"b04", "b04_official", "bc_layers", "backdoor_critical_layers"} and name == "cifar10":
        normalize = transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        train_tf = transforms.Compose([transforms.ToTensor(), normalize])
        test_tf = transforms.Compose([transforms.ToTensor(), normalize])
        return train_tf, test_tf
    if name in {"cifar10", "cifar100"}:
        train_tf = transforms.Compose(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
            ]
        )
        test_tf = transforms.Compose([transforms.ToTensor()])
        return train_tf, test_tf
    raise ValueError(f"Unsupported dataset: {dataset_name}")


def build_datasets(cfg, seed: int) -> DatasetBundle:
    root_path = Path(cfg.dataset.root)
    root_path.mkdir(parents=True, exist_ok=True)
    root = str(root_path)
    name = cfg.dataset.name.lower()
    train_tf, test_tf = build_transforms(name, getattr(cfg.dataset, "transform_profile", "default"))
    download = _should_download(name, root_path, bool(cfg.dataset.download))

    if name == "cifar10":
        full_train = datasets.CIFAR10(root, train=True, transform=train_tf, download=download)
        val_source = transform_view(full_train, test_tf)
        test_set = datasets.CIFAR10(root, train=False, transform=test_tf, download=download)
        num_classes, in_channels, image_shape = 10, 3, (3, 32, 32)
    elif name == "cifar100":
        imagefolder_root = root_path / "cifar100"
        imagefolder_train = imagefolder_root / "train"
        imagefolder_test = imagefolder_root / "test"
        if imagefolder_train.exists() and imagefolder_test.exists():
            full_train = datasets.ImageFolder(str(imagefolder_train), transform=train_tf)
            val_source = transform_view(full_train, test_tf)
            test_set = datasets.ImageFolder(str(imagefolder_test), transform=test_tf)
        else:
            full_train = datasets.CIFAR100(root, train=True, transform=train_tf, download=download)
            val_source = transform_view(full_train, test_tf)
            test_set = datasets.CIFAR100(root, train=False, transform=test_tf, download=download)
        num_classes, in_channels, image_shape = 100, 3, (3, 32, 32)
    elif name == "svhn":
        full_train = datasets.SVHN(root, split="train", transform=train_tf, download=download)
        val_source = transform_view(full_train, test_tf)
        test_set = datasets.SVHN(root, split="test", transform=test_tf, download=download)
        num_classes, in_channels, image_shape = 10, 3, (3, 32, 32)
    else:
        raise ValueError(f"Unsupported dataset: {cfg.dataset.name}")

    val_size = int(cfg.dataset.val_size)
    rng = np.random.default_rng(seed)
    indices = np.arange(len(full_train))
    rng.shuffle(indices)
    val_indices = indices[:val_size]
    train_indices = indices[val_size:]

    train_set = Subset(full_train, train_indices.tolist())
    val_set = Subset(val_source, val_indices.tolist())
    return DatasetBundle(train_set, val_set, test_set, num_classes, in_channels, image_shape)


def _should_download(dataset_name: str, root: Path, requested: bool) -> bool:
    if not requested:
        return False
    name = dataset_name.lower()
    if name == "svhn":
        return not (
            (root / "train_32x32.mat").is_file()
            and (root / "test_32x32.mat").is_file()
        )
    known_dirs = {
        "cifar10": root / "cifar-10-batches-py",
        "cifar100": root / "cifar-100-python",
    }
    existing = known_dirs.get(name)
    if existing is not None and existing.exists():
        return False
    return True


def get_targets(dataset: Dataset) -> np.ndarray:
    if isinstance(dataset, Subset):
        targets = get_targets(dataset.dataset)
        return targets[np.asarray(dataset.indices)]
    if hasattr(dataset, "targets"):
        return np.asarray(dataset.targets)
    if hasattr(dataset, "labels"):
        return np.asarray(dataset.labels)
    raise ValueError("Dataset does not expose targets/labels")


def partition_indices(dataset: Dataset, cfg, seed: int) -> list[list[int]]:
    num_clients = int(cfg.federated.num_clients)
    part_cfg = cfg.federated.partition
    targets = get_targets(dataset)
    partition_type = str(part_cfg.type).lower()

    if partition_type == "iid":
        return _partition_iid(len(dataset), num_clients, seed)
    if partition_type == "dirichlet":
        return _partition_dirichlet(targets, num_clients, float(part_cfg.alpha), seed)
    raise ValueError(f"Unsupported partition type: {part_cfg.type}")


def _partition_iid(num_samples: int, num_clients: int, seed: int) -> list[list[int]]:
    rng = np.random.default_rng(seed)
    indices = np.arange(num_samples)
    rng.shuffle(indices)
    return [part.tolist() for part in np.array_split(indices, num_clients)]


def _partition_dirichlet(
    targets: np.ndarray,
    num_clients: int,
    alpha: float,
    seed: int,
    min_size: int = 10,
) -> list[list[int]]:
    rng = np.random.default_rng(seed)
    num_classes = int(targets.max()) + 1

    for _ in range(100):
        client_indices = [[] for _ in range(num_clients)]
        for cls in range(num_classes):
            cls_indices = np.where(targets == cls)[0]
            rng.shuffle(cls_indices)
            proportions = rng.dirichlet(np.repeat(alpha, num_clients))
            cuts = (np.cumsum(proportions) * len(cls_indices)).astype(int)[:-1]
            for client_id, split in enumerate(np.split(cls_indices, cuts)):
                client_indices[client_id].extend(split.tolist())
        sizes = [len(v) for v in client_indices]
        if min(sizes) >= min_size:
            for values in client_indices:
                rng.shuffle(values)
            return client_indices

    raise RuntimeError("Dirichlet partition failed to satisfy min_size; increase alpha or reduce clients")


def make_loader(
    dataset: Dataset,
    indices: list[int] | None,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool = True,
    persistent_workers: bool | None = None,
    prefetch_factor: int | None = None,
) -> DataLoader:
    subset = dataset if indices is None else Subset(dataset, indices)
    return DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=shuffle,
        **dataloader_worker_kwargs(num_workers, pin_memory, persistent_workers, prefetch_factor),
    )


def dataloader_worker_kwargs(
    num_workers: int,
    pin_memory: bool = True,
    persistent_workers: bool | None = None,
    prefetch_factor: int | None = None,
) -> dict:
    workers = int(num_workers)
    kwargs = {
        "num_workers": workers,
        "pin_memory": bool(pin_memory),
    }
    if workers > 0:
        if persistent_workers is not None:
            kwargs["persistent_workers"] = bool(persistent_workers)
        if prefetch_factor is not None:
            kwargs["prefetch_factor"] = max(1, int(prefetch_factor))
    return kwargs


def dataloader_kwargs_from_cfg(cfg) -> dict:
    dataset_cfg = getattr(cfg, "dataset", None)
    persistent_workers = getattr(dataset_cfg, "persistent_workers", None)
    prefetch_factor = getattr(dataset_cfg, "prefetch_factor", None)
    return dataloader_worker_kwargs(
        int(dataset_cfg.num_workers),
        bool(dataset_cfg.pin_memory),
        persistent_workers,
        prefetch_factor,
    )
