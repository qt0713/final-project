from typing import Dict, List

import torch
import torch.nn as nn
import torch.optim as optim

from pvlib.models import get_model
from pvlib.train import eval_model, train_and_record


def run_retrain_models(
    model_names: List[str],
    num_classes: int,
    cfg,
    device,
    train_loader,
    val_loader,
    test_loader,
    retrain_epochs: int = 50,
    retrain_lr: float = 1e-3,
) -> Dict[str, Dict[str, float]]:
    results: Dict[str, Dict[str, float]] = {}

    for model_name in model_names:
        print(f"\n=== Retrain {model_name} ===")
        model = get_model(model_name, num_classes=num_classes, crop_size=cfg.crop_size).to(device)

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=retrain_lr)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

        history = train_and_record(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            optimizer=optimizer,
            scheduler=scheduler,
            num_epochs=retrain_epochs,
            model_name=model_name,
            device=device,
        )

        model.load_state_dict(torch.load(f"best_model_{model_name}.pth", map_location=device))
        test_loss, test_acc = eval_model(model, test_loader, criterion, device)
        print(
            f"[{model_name}] best_val_acc={history['best_val_acc']:.4f} | "
            f"test_loss={test_loss:.4f} | test_acc={test_acc:.4f}"
        )

        results[model_name] = {
            "best_val_acc": float(history["best_val_acc"]),
            "test_loss": float(test_loss),
            "test_acc": float(test_acc),
        }

    return results
