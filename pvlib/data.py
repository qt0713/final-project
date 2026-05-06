import os
import random
from collections import defaultdict
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import datasets, transforms

from pvlib.augmentations import AUG_TYPES, get_aug_transform
from pvlib.data_viz import make_grid_from_loader, show_batch


class RandomAugImageFolder(Dataset):
    def __init__(
        self,
        samples: Sequence[Tuple[str, int]],
        aug_types: Sequence[str],
        num_classes: int,
        img_size: int,
        crop_size: int,
    ):
        self.samples = list(samples)
        self.aug_types = list(aug_types)
        self.num_classes = num_classes
        self.img_size = img_size
        self.crop_size = crop_size
        self.normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.samples)

    def _one_hot(self, label: int) -> np.ndarray:
        y = np.zeros(self.num_classes, dtype=np.float32)
        y[label] = 1.0
        return y

    def __getitem__(self, idx: int):
        img_path, label = self.samples[idx]
        aug_type = random.choice(self.aug_types)
        img1 = Image.open(img_path).convert("RGB")

        if aug_type == "mixup":
            lam = np.random.beta(0.4, 0.4)
            idx2 = random.randint(0, len(self.samples) - 1)
            img2_path, label2 = self.samples[idx2]
            img2 = Image.open(img2_path).convert("RGB")
            x1 = np.array(get_aug_transform("original", self.img_size, self.crop_size)(img1)).astype(np.float32)
            x2 = np.array(get_aug_transform("original", self.img_size, self.crop_size)(img2)).astype(np.float32)
            mixed = (lam * x1 + (1 - lam) * x2).astype(np.uint8)
            x = transforms.ToTensor()(Image.fromarray(mixed))
            y = np.zeros(self.num_classes, dtype=np.float32)
            y[label] = lam
            y[label2] = 1 - lam
            return x, y

        if aug_type == "cutmix":
            lam = np.random.beta(1.0, 1.0)
            idx2 = random.randint(0, len(self.samples) - 1)
            img2_path, label2 = self.samples[idx2]
            img2 = Image.open(img2_path).convert("RGB")
            x1 = np.array(get_aug_transform("original", self.img_size, self.crop_size)(img1))
            x2 = np.array(get_aug_transform("original", self.img_size, self.crop_size)(img2))
            h, w, _ = x1.shape
            cut_rat = np.sqrt(1.0 - lam)
            cut_w = int(w * cut_rat)
            cut_h = int(h * cut_rat)
            cx = np.random.randint(w)
            cy = np.random.randint(h)
            x1_min = np.clip(cx - cut_w // 2, 0, w)
            y1_min = np.clip(cy - cut_h // 2, 0, h)
            x1_max = np.clip(cx + cut_w // 2, 0, w)
            y1_max = np.clip(cy + cut_h // 2, 0, h)
            x1[y1_min:y1_max, x1_min:x1_max, :] = x2[y1_min:y1_max, x1_min:x1_max, :]
            area = (x1_max - x1_min) * (y1_max - y1_min)
            lam_area = 1 - area / (h * w)
            x = transforms.ToTensor()(Image.fromarray(x1))
            y = np.zeros(self.num_classes, dtype=np.float32)
            y[label] = lam_area
            y[label2] = 1 - lam_area
            return x, y

        img = get_aug_transform(aug_type, self.img_size, self.crop_size)(img1)
        x = transforms.ToTensor()(img)
        x = self.normalize(x)
        return x, self._one_hot(label)


def _select_class_balanced_samples(
    samples: Sequence[Tuple[str, int]],
    num_classes: int,
    total_samples: int,
    min_samples_per_class: int,
    seed: int,
) -> List[Tuple[str, int]]:
    grouped = defaultdict(list)
    for path, label in samples:
        grouped[label].append((path, label))

    if num_classes == 0:
        return []

    for label in range(num_classes):
        if len(grouped[label]) == 0:
            raise ValueError(f"Class index {label} has no images and cannot be sampled.")

    if total_samples < num_classes * min_samples_per_class:
        raise ValueError(
            "total_samples is too small: must be >= num_classes * min_samples_per_class "
            f"({num_classes} * {min_samples_per_class})."
        )

    rng = random.Random(seed)
    for label in grouped:
        rng.shuffle(grouped[label])

    counts = {}
    capacities = {}
    for label in range(num_classes):
        available = len(grouped[label])
        base_take = min(min_samples_per_class, available)
        counts[label] = base_take
        capacities[label] = available - base_take

    selected_total = sum(counts.values())
    max_possible = selected_total + sum(capacities.values())
    target_total = min(total_samples, max_possible)
    remaining = target_total - selected_total

    labels = list(range(num_classes))
    while remaining > 0:
        active = [lbl for lbl in labels if capacities[lbl] > 0]
        if not active:
            break
        rng.shuffle(active)
        for lbl in active:
            if remaining == 0:
                break
            counts[lbl] += 1
            capacities[lbl] -= 1
            remaining -= 1

    selected = []
    for label in range(num_classes):
        selected.extend(grouped[label][: counts[label]])

    rng.shuffle(selected)
    return selected


def load_base_dataset(
    data_path: str,
    total_samples: Optional[int] = None,
    min_samples_per_class: int = 1,
    seed: int = 42,
):
    if not data_path or not os.path.isdir(data_path):
        raise RuntimeError("DATA_PATH does not exist. Set data_path to a folder containing class subfolders.")
    base_dataset = datasets.ImageFolder(root=data_path)

    if total_samples is not None:
        sampled = _select_class_balanced_samples(
            samples=base_dataset.samples,
            num_classes=len(base_dataset.classes),
            total_samples=total_samples,
            min_samples_per_class=min_samples_per_class,
            seed=seed,
        )
        base_dataset.samples = sampled
        base_dataset.imgs = sampled
        base_dataset.targets = [label for _, label in sampled]

    return base_dataset, base_dataset.classes


def split_dataset(aug_dataset: Dataset, seed: int = 42, val_ratio: float = 0.2, test_ratio: float = 0.1):
    dataset_size = len(aug_dataset)
    test_size = int(test_ratio * dataset_size)
    val_size = int(val_ratio * dataset_size)
    train_size = dataset_size - val_size - test_size
    return random_split(
        aug_dataset,
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(seed),
    )


def create_dataloaders(train_dataset, val_dataset, test_dataset, batch_size: int, num_workers: int, device):
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    return train_loader, val_loader, test_loader


def subset_samples_from_aug_dataset(subset_obj, full_aug_dataset):
    """Recover sample tuples from a torch.utils.data.Subset generated on aug dataset."""
    if not hasattr(subset_obj, "indices"):
        raise TypeError("Expected Subset with indices attribute.")
    return [full_aug_dataset.samples[i] for i in subset_obj.indices]


def create_deterministic_eval_datasets(
    val_subset,
    test_subset,
    full_aug_dataset,
    num_classes: int,
    img_size: int,
    crop_size: int,
):
    """Build deterministic eval datasets using only original transform."""
    val_eval_dataset = RandomAugImageFolder(
        samples=subset_samples_from_aug_dataset(val_subset, full_aug_dataset),
        aug_types=["original"],
        num_classes=num_classes,
        img_size=img_size,
        crop_size=crop_size,
    )
    test_eval_dataset = RandomAugImageFolder(
        samples=subset_samples_from_aug_dataset(test_subset, full_aug_dataset),
        aug_types=["original"],
        num_classes=num_classes,
        img_size=img_size,
        crop_size=crop_size,
    )
    return val_eval_dataset, test_eval_dataset


def create_deterministic_eval_loaders(
    val_subset,
    test_subset,
    full_aug_dataset,
    num_classes: int,
    img_size: int,
    crop_size: int,
    batch_size: int,
    num_workers: int,
    device,
):
    """Build deterministic eval datasets/loaders for fair evaluation."""
    val_eval_dataset, test_eval_dataset = create_deterministic_eval_datasets(
        val_subset=val_subset,
        test_subset=test_subset,
        full_aug_dataset=full_aug_dataset,
        num_classes=num_classes,
        img_size=img_size,
        crop_size=crop_size,
    )

    val_loader_eval = DataLoader(
        val_eval_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    test_loader_eval = DataLoader(
        test_eval_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    return val_eval_dataset, test_eval_dataset, val_loader_eval, test_loader_eval


