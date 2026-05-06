from typing import List, Tuple

import torch

from pvlib.data import (
    AUG_TYPES,
    RandomAugImageFolder,
    create_dataloaders,
    create_deterministic_eval_loaders,
    load_base_dataset,
    make_grid_from_loader,
    show_batch,
    split_dataset,
)


def prepare_training_data(cfg, device):
    base_dataset, classes = load_base_dataset(
        cfg.data_path,
        total_samples=cfg.total_samples,
        min_samples_per_class=cfg.min_samples_per_class,
        seed=cfg.seed,
    )

    aug_types = getattr(cfg, "aug_types", AUG_TYPES)
    val_ratio = float(getattr(cfg, "val_ratio", 0.2))
    test_ratio = float(getattr(cfg, "test_ratio", 0.1))

    aug_dataset = RandomAugImageFolder(
        samples=base_dataset.samples,
        aug_types=aug_types,
        num_classes=len(classes),
        img_size=cfg.img_size,
        crop_size=cfg.crop_size,
    )

    train_dataset, val_dataset, test_dataset = split_dataset(
        aug_dataset,
        seed=cfg.seed,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
    )

    train_loader, val_loader, test_loader = create_dataloaders(
        train_dataset,
        val_dataset,
        test_dataset,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        device=device,
    )

    return (
        base_dataset,
        classes,
        aug_dataset,
        train_dataset,
        val_dataset,
        test_dataset,
        train_loader,
        val_loader,
        test_loader,
    )


def build_deterministic_eval_loaders(cfg, device, aug_dataset, val_dataset, test_dataset):
    num_classes = int(getattr(cfg, "num_classes", 0))
    if num_classes <= 0:
        samples = getattr(aug_dataset, "samples", [])
        labels = [lbl for _, lbl in samples]
        num_classes = len(set(labels))

    return create_deterministic_eval_loaders(
        val_subset=val_dataset,
        test_subset=test_dataset,
        full_aug_dataset=aug_dataset,
        num_classes=num_classes,
        img_size=cfg.img_size,
        crop_size=cfg.crop_size,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        device=device,
    )


def preview_augmented_batch(train_loader, n: int = 24, title: str = "Augmented batch preview") -> None:
    grid = make_grid_from_loader(train_loader, n=n)
    show_batch(grid, title=title)


def collect_calibration_batches(train_loader, num_batches: int) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    calib_items = []
    for bi, batch in enumerate(train_loader):
        calib_items.append(batch)
        if bi + 1 >= num_batches:
            break
    return calib_items
