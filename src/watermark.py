from __future__ import annotations
import math
from pathlib import Path
from typing import Iterator
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF
from tqdm import tqdm
from .data import get_targets

class LinfStep:

    def __init__(self, origin: torch.Tensor, eps: float, step_size: float):
        self.origin = origin
        self.eps = eps
        self.step_size = step_size

    def step(self, x: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
        return x - torch.sign(grad) * self.step_size

    def project(self, x: torch.Tensor) -> torch.Tensor:
        diff = torch.clamp(x - self.origin, -self.eps, self.eps)
        return self.origin + diff

class WatermarkedClientDataset(Dataset):
    """Client local dataset with selected samples replaced by x + UPGD."""

    def __init__(self, base_dataset: Dataset, candidate_indices: list[int], delta: torch.Tensor, target_class: int, poison_rate: float, seed: int, label_mode: str='clean', specificity_enabled: bool=False, cover_rate: float=0.0, cover_candidate_mode: str='non_target', poison_count: int | None=None, cover_count: int | None=None):
        label_mode = str(label_mode).lower()
        if label_mode not in {'clean', 'dirty'}:
            raise ValueError(f'Unsupported watermark label_mode: {label_mode}')
        cover_candidate_mode = str(cover_candidate_mode).lower()
        if cover_candidate_mode not in {'non_target', 'target', 'all', 'poison_candidates'}:
            raise ValueError(f'Unsupported specificity cover_candidate_mode: {cover_candidate_mode}')
        targets = get_targets(base_dataset)
        if label_mode == 'clean':
            poison_candidates = [idx for idx in candidate_indices if int(targets[idx]) == target_class]
        else:
            poison_candidates = [idx for idx in candidate_indices if int(targets[idx]) != target_class]
        rng = np.random.default_rng(seed)
        if poison_count is None:
            count = int(round(poison_rate * len(poison_candidates)))
        else:
            count = int(poison_count)
        count = max(0, min(count, len(poison_candidates)))
        if count > 0:
            selected = rng.choice(np.asarray(poison_candidates), size=count, replace=False).tolist()
        else:
            selected = []
        poison_index_set = set((int(idx) for idx in selected))
        cover_selected: list[int] = []
        requested_cover_count = 0 if cover_count is None else int(cover_count)
        if specificity_enabled and (cover_rate > 0 or requested_cover_count > 0):
            if cover_candidate_mode == 'non_target':
                cover_candidates = [idx for idx in candidate_indices if int(targets[idx]) != target_class]
            elif cover_candidate_mode == 'target':
                cover_candidates = [idx for idx in candidate_indices if int(targets[idx]) == target_class]
            elif cover_candidate_mode == 'poison_candidates':
                cover_candidates = list(poison_candidates)
            else:
                cover_candidates = list(candidate_indices)
            cover_candidates = [int(idx) for idx in cover_candidates if int(idx) not in poison_index_set]
            if cover_count is None:
                total_cover_count = int(round(float(cover_rate) * len(selected)))
            else:
                total_cover_count = requested_cover_count
            total_cover_count = max(0, min(total_cover_count, len(cover_candidates)))
            if total_cover_count > 0:
                cover_selected = rng.choice(np.asarray(cover_candidates), size=total_cover_count, replace=False).tolist()
        self.base_dataset = base_dataset
        self.indices = list(candidate_indices)
        self.poison_indices = poison_index_set
        self.cover_indices = set((int(idx) for idx in cover_selected))
        self.entries: list[tuple[int, str]] = []
        for idx in self.indices:
            int_idx = int(idx)
            if int_idx in self.poison_indices:
                role = 'poison'
            elif int_idx in self.cover_indices:
                role = 'cover'
            else:
                role = 'clean'
            self.entries.append((int_idx, role))
        self.delta = delta.detach().cpu()
        self.target_class = int(target_class)
        self.label_mode = label_mode
        self.seed = int(seed)
        self.specificity_enabled = bool(specificity_enabled)

    @property
    def poison_count(self) -> int:
        return len(self.poison_indices)

    @property
    def cover_count(self) -> int:
        return len(self.cover_indices)

    def __len__(self) -> int:
        return len(self.entries)

    def portable_state(self) -> dict[str, object]:
        """Serialize only watermark metadata, not the shared base dataset."""
        return {'indices': list(self.indices), 'poison_indices': sorted(self.poison_indices), 'cover_indices': sorted(self.cover_indices), 'entries': list(self.entries), 'delta': self.delta.detach().cpu(), 'target_class': int(self.target_class), 'label_mode': str(self.label_mode), 'seed': int(self.seed), 'specificity_enabled': bool(self.specificity_enabled)}

    @classmethod
    def from_portable_state(cls, base_dataset: Dataset, state: dict[str, object]) -> 'WatermarkedClientDataset':
        """Rebind a portable watermark descriptor to a process-local shared base dataset."""
        instance = cls.__new__(cls)
        instance.base_dataset = base_dataset
        instance.indices = [int(index) for index in state['indices']]
        instance.poison_indices = {int(index) for index in state['poison_indices']}
        instance.cover_indices = {int(index) for index in state['cover_indices']}
        instance.entries = [(int(index), str(role)) for (index, role) in state['entries']]
        instance.delta = state['delta'].detach().cpu()
        instance.target_class = int(state['target_class'])
        instance.label_mode = str(state['label_mode'])
        instance.seed = int(state['seed'])
        instance.specificity_enabled = bool(state['specificity_enabled'])
        return instance

    def __getitem__(self, item: int):
        (index, role) = self.entries[item]
        (image, label) = self.base_dataset[index]
        flag = 0
        if role == 'poison':
            image = torch.clamp(image + self.delta, 0.0, 1.0)
            if self.label_mode == 'dirty':
                label = self.target_class
            flag = 1
        elif role == 'cover':
            flag = 2
        if self.specificity_enabled:
            return (image, int(label), flag, int(index))
        return (image, int(label))

class WatermarkVerifyDataset(Dataset):
    """Black-box verification set: x + delta should be classified as target_class."""

    def __init__(self, base_dataset: Dataset, delta: torch.Tensor, target_class: int, max_samples: int, seed: int, exclude_target: bool=True, apply_delta: bool=True, indices: list[int] | None=None):
        if indices is None:
            targets = get_targets(base_dataset)
            if exclude_target:
                candidates = np.where(targets != target_class)[0]
            else:
                candidates = np.arange(len(targets))
            rng = np.random.default_rng(seed)
            rng.shuffle(candidates)
            self.indices = candidates[:max_samples].tolist()
        else:
            self.indices = list(indices)
        self.base_dataset = base_dataset
        self.delta = delta.detach().cpu()
        self.target_class = int(target_class)
        self.apply_delta = bool(apply_delta)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, int]:
        (image, _) = self.base_dataset[self.indices[item]]
        if self.apply_delta:
            image = torch.clamp(image + self.delta, 0.0, 1.0)
        return (image, self.target_class)

class WatermarkSourceDataset(Dataset):
    """Clean source samples used for approximate-key specificity evaluation."""

    def __init__(self, base_dataset: Dataset, target_class: int, max_samples: int, seed: int, exclude_target: bool=True, indices: list[int] | None=None):
        if indices is None:
            targets = get_targets(base_dataset)
            if exclude_target:
                candidates = np.where(targets != target_class)[0]
            else:
                candidates = np.arange(len(targets))
            rng = np.random.default_rng(seed)
            rng.shuffle(candidates)
            self.indices = candidates[:max_samples].tolist()
        else:
            self.indices = list(indices)
        self.base_dataset = base_dataset

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, int]:
        (image, label) = self.base_dataset[self.indices[item]]
        return (image, int(label))

def generate_upgd(model: nn.Module, loader: DataLoader, target_class: int, image_shape: tuple[int, int, int], eps: float, steps: int, step_size: float | None, device: torch.device, progress: bool=True, diagnostics: dict[str, object] | None=None, augmentation: dict[str, object] | None=None, augmentation_seed: int=0) -> torch.Tensor:
    """Generate the paper's private-data universal perturbation."""
    model.eval()
    step_size = float(eps / 5.0 if step_size is None else step_size)
    if step_size <= 0.0:
        raise ValueError('upgd.step_size must be positive')
    delta = torch.zeros(1, *image_shape, device=device)
    stepper = LinfStep(delta.clone(), eps, step_size)
    iterator: Iterator | None = iter(loader)
    loop = range(int(steps))
    if progress:
        loop = tqdm(loop, desc=f'UPGD target={target_class}', leave=False)
    augmentation = augmentation or {'enabled': False}
    generator = torch.Generator().manual_seed(int(augmentation_seed) + 17)
    loss_sum = 0.0
    augmentation_change_sum = 0.0
    augmented_steps = 0
    for _ in loop:
        delta = delta.detach().clone().requires_grad_(True)
        (inputs, iterator) = _next_upgd_batch(loader, iterator, 'local')
        if bool(augmentation.get('enabled', False)):
            (inputs, change) = _augment_upgd_inputs(inputs, augmentation, generator)
            augmentation_change_sum += change
            augmented_steps += 1
        inputs = inputs.to(device, non_blocking=True)
        targets = torch.full((inputs.size(0),), int(target_class), dtype=torch.long, device=device)
        logits = model(torch.clamp(inputs + delta, 0.0, 1.0))
        loss = F.cross_entropy(logits, targets)
        grad = torch.autograd.grad(loss, [delta])[0]
        with torch.no_grad():
            delta = stepper.project(stepper.step(delta, grad))
        loss_sum += float(loss.detach().item())
    if diagnostics is not None:
        diagnostics.clear()
        diagnostics.update({'optimizer': 'sign', 'loss_mode': 'ce', 'base_step_size': step_size, 'mean_local_loss': loss_sum / max(int(steps), 1), 'augmentation_enabled': bool(augmentation.get('enabled', False)), 'augmentation_profile': str(augmentation.get('profile', 'color_erase')), 'augmentation_seed': int(augmentation_seed), 'local_augmented_steps': int(augmented_steps), 'mean_local_augmentation_l1': augmentation_change_sum / augmented_steps if augmented_steps else ''})
    return delta.detach().squeeze(0).cpu()

def upgd_augmentation_settings_from_config(cfg) -> dict[str, object]:
    section = getattr(cfg.upgd, 'augmentation', None)
    enabled = bool(getattr(section, 'enabled', False)) if section is not None else False
    profile = str(getattr(section, 'profile', 'color_erase')).lower()
    if profile not in {'basic', 'color', 'color_erase'}:
        raise ValueError('upgd.augmentation.profile must be basic, color, or color_erase')
    color = getattr(section, 'color_jitter', None) if section is not None else None
    erase = getattr(section, 'random_erasing', None) if section is not None else None
    settings = {'enabled': enabled, 'profile': profile, 'seed': int(getattr(section, 'seed', 0)) if section is not None else 0, 'brightness': float(getattr(color, 'brightness', 0.15)) if color is not None else 0.15, 'contrast': float(getattr(color, 'contrast', 0.15)) if color is not None else 0.15, 'saturation': float(getattr(color, 'saturation', 0.1)) if color is not None else 0.1, 'hue': float(getattr(color, 'hue', 0.02)) if color is not None else 0.02, 'erase_probability': float(getattr(erase, 'probability', 0.25)) if erase is not None else 0.25, 'erase_scale': list(getattr(erase, 'scale', [0.02, 0.1])) if erase is not None else [0.02, 0.1], 'erase_ratio': list(getattr(erase, 'ratio', [0.5, 2.0])) if erase is not None else [0.5, 2.0], 'erase_value': float(getattr(erase, 'value', 0.5)) if erase is not None else 0.5}
    if any((float(settings[key]) < 0.0 for key in ('brightness', 'contrast', 'saturation', 'hue'))):
        raise ValueError('UPGD color-jitter strengths must be non-negative')
    if float(settings['hue']) > 0.5:
        raise ValueError('upgd.augmentation.color_jitter.hue must be <= 0.5')
    if not 0.0 <= float(settings['erase_probability']) <= 1.0:
        raise ValueError('UPGD random-erasing probability must be in [0, 1]')
    return settings

def _uniform(generator: torch.Generator, low: float, high: float) -> float:
    return low + (high - low) * float(torch.rand((), generator=generator).item())

def _augment_upgd_inputs(inputs, settings, generator):
    original = inputs
    augmented = inputs.clone()
    profile = str(settings['profile'])
    if profile in {'color', 'color_erase'}:
        for index in range(augmented.size(0)):
            image = augmented[index]
            for (key, fn) in (('brightness', TF.adjust_brightness), ('contrast', TF.adjust_contrast), ('saturation', TF.adjust_saturation)):
                strength = float(settings[key])
                if strength > 0.0:
                    image = fn(image, _uniform(generator, 1.0 - strength, 1.0 + strength))
            hue = float(settings['hue'])
            if hue > 0.0:
                image = TF.adjust_hue(image, _uniform(generator, -hue, hue))
            augmented[index] = image.clamp(0.0, 1.0)
    if profile == 'color_erase':
        (_, _, height, width) = augmented.shape
        area = height * width
        scale = [float(x) for x in settings['erase_scale']]
        ratio = [float(x) for x in settings['erase_ratio']]
        for index in range(augmented.size(0)):
            if float(torch.rand((), generator=generator).item()) >= float(settings['erase_probability']):
                continue
            erase_area = _uniform(generator, scale[0], scale[1]) * area
            aspect = _uniform(generator, ratio[0], ratio[1])
            erase_h = min(height, max(1, int(round(math.sqrt(erase_area / aspect)))))
            erase_w = min(width, max(1, int(round(math.sqrt(erase_area * aspect)))))
            top = int(torch.randint(0, height - erase_h + 1, (), generator=generator).item())
            left = int(torch.randint(0, width - erase_w + 1, (), generator=generator).item())
            augmented[index, :, top:top + erase_h, left:left + erase_w] = float(settings['erase_value'])
    return (augmented, float((augmented - original).abs().mean().item()))

def _next_upgd_batch(loader: DataLoader, iterator: Iterator | None, source_name: str) -> tuple[torch.Tensor, Iterator]:
    if iterator is None:
        iterator = iter(loader)
    try:
        batch = next(iterator)
    except StopIteration:
        iterator = iter(loader)
        try:
            batch = next(iterator)
        except StopIteration as exc:
            raise ValueError(f'The {source_name} UPGD loader is empty') from exc
    inputs = batch[0] if isinstance(batch, (tuple, list)) else batch
    return (inputs, iterator)

def trigger_method_from_config(cfg) -> str:
    method = str(getattr(cfg.upgd, 'method', 'pixel_upgd')).strip().lower()
    aliases = {'upgd': 'pixel_upgd', 'pixel': 'pixel_upgd', 'legacy': 'pixel_upgd', 'pixel_upgd': 'pixel_upgd'}
    if method not in aliases:
        raise ValueError('upgd.method supports only pixel_upgd')
    return aliases[method]

def generate_configured_trigger(model: nn.Module, train_loader: DataLoader, target_class: int, image_shape: tuple[int, int, int], cfg, device: torch.device, steps_override: int | None=None, progress: bool=True, generation_seed: int | None=None) -> tuple[torch.Tensor, dict[str, object]]:
    method = trigger_method_from_config(cfg)
    steps = int(cfg.upgd.steps) if steps_override is None else int(steps_override)
    eps = eps_from_config(cfg)
    diagnostics: dict[str, object] = {}
    augmentation = upgd_augmentation_settings_from_config(cfg)
    if generation_seed is None:
        generation_seed = int(cfg.seed) + int(target_class) * 100003
    delta = generate_upgd(model, train_loader, int(target_class), image_shape, eps, steps, getattr(cfg.upgd, 'step_size', None), device, progress=progress, diagnostics=diagnostics, augmentation=augmentation, augmentation_seed=int(generation_seed) + int(augmentation['seed']))
    stats = _basic_trigger_stats(delta, method, steps)
    stats.update(diagnostics)
    stats['local_size'] = int(len(train_loader.dataset))
    return (delta, stats)

def _basic_trigger_stats(delta: torch.Tensor, method: str, steps_run: int) -> dict[str, object]:
    delta_float = delta.detach().float()
    rms = float(delta_float.pow(2).mean().sqrt().item())
    psnr = float('inf') if rms <= 0.0 else 20.0 * math.log10(1.0 / rms)
    return {'method': str(method), 'steps_run': int(steps_run), 'delta_linf': float(delta_float.abs().amax().item()), 'delta_rms': rms, 'delta_psnr': psnr}

def eps_from_config(cfg) -> float:
    eps = float(cfg.upgd.eps)
    if bool(cfg.upgd.eps_is_pixels):
        eps /= 255.0
    return eps

def build_delta_path(output_dir: Path, client_id: int, target_class: int) -> Path:
    return output_dir / 'deltas' / f'client_{client_id}_target_{target_class}.pt'

def load_delta_if_exists(path: str | Path) -> torch.Tensor | None:
    path = Path(path)
    if not path.exists():
        return None
    delta = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(delta, torch.Tensor):
        raise ValueError(f'Expected a tensor in {path}')
    return delta

def make_upgd_loader(dataset: Dataset, batch_size: int, num_workers: int, pin_memory: bool=True, drop_last: bool=False, seed: int | None=None) -> DataLoader:
    generator = None if seed is None else torch.Generator().manual_seed(int(seed))
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory, drop_last=drop_last, generator=generator)
