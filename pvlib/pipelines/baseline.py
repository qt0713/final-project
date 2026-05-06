import os
from typing import Dict, Tuple

import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from pvlib.models import get_model
from pvlib.train import eval_model, plot_train_curves, train_and_record, visualize_predictions


def run_baseline_training(
    selected_model: str,
    cfg,
    device,
    train_loader,
    val_loader,
    test_loader,
    classes,
    export_dir: str = "artifacts",
    show_predictions: bool = True,
) -> Tuple[torch.nn.Module, Dict[str, list], float, float, str, str]:
    model = get_model(selected_model, num_classes=len(classes), crop_size=cfg.crop_size).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    history = train_and_record(
        model,
        train_loader,
        val_loader,
        criterion,
        optimizer,
        scheduler,
        cfg.num_epochs,
        selected_model,
        device,
    )
    plot_train_curves(history, selected_model)

    model.load_state_dict(torch.load(f"best_model_{selected_model}.pth", map_location=device))
    test_loss, test_acc = eval_model(model, test_loader, criterion, device)
    print(f"Test Loss: {test_loss:.4f} Acc: {test_acc:.4f}")

    if show_predictions:
        visualize_predictions(model, val_loader, classes, device, num_images=8)

    os.makedirs(export_dir, exist_ok=True)
    epochs = list(range(1, len(history["train_losses"]) + 1))
    baseline_curve_df = pd.DataFrame(
        {
            "epoch": epochs,
            "train_loss": history["train_losses"],
            "val_loss": history["val_losses"],
            "train_acc": history["train_accs"],
            "val_acc": history["val_accs"],
        }
    )
    baseline_curve_csv = os.path.join(export_dir, "baseline_training_curves.csv")
    baseline_curve_df.to_csv(baseline_curve_csv, index=False)

    baseline_summary_df = pd.DataFrame(
        [
            {
                "model": selected_model,
                "data_path": cfg.data_path,
                "total_samples": cfg.total_samples,
                "test_loss": float(test_loss),
                "test_acc": float(test_acc),
                "best_val_acc": float(history["best_val_acc"]),
            }
        ]
    )
    baseline_summary_csv = os.path.join(export_dir, "baseline_summary.csv")
    baseline_summary_df.to_csv(baseline_summary_csv, index=False)

    print(f"Saved baseline curve CSV: {baseline_curve_csv}")
    print(f"Saved baseline summary CSV: {baseline_summary_csv}")

    return model, history, float(test_loss), float(test_acc), baseline_curve_csv, baseline_summary_csv
