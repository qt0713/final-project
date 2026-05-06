import copy
from typing import Callable, Dict, List, Optional

import pandas as pd
import torch
import torch.optim as optim


def run_epoch_finetune(
    model,
    train_loader,
    val_loader,
    criterion,
    device,
    num_epochs: int,
    lr: float,
    train_one_epoch_fn: Callable,
    eval_model_fn: Callable,
):
    """Run standard epoch-wise finetune and return validation accuracies."""
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
    val_accs: List[float] = []

    for _ in range(num_epochs):
        _ = train_one_epoch_fn(model, train_loader, criterion, optimizer, device)
        scheduler.step()
        _, val_acc = eval_model_fn(model, val_loader, criterion, device)
        val_accs.append(float(val_acc))

    return val_accs


def run_continue_only_control(
    model_base_ref,
    train_loader,
    val_loader,
    test_loader,
    criterion,
    device,
    num_epochs: int,
    lr: float,
    stage_name: str,
    finetune_model_fn: Callable,
    eval_model_fn: Callable,
    train_one_epoch_fn: Callable,
) -> Dict[str, float]:
    """Run continue-only control branch for fair comparison."""
    model_control = model_base_ref
    optimizer_ctrl = optim.Adam(model_control.parameters(), lr=lr)
    scheduler_ctrl = optim.lr_scheduler.StepLR(optimizer_ctrl, step_size=5, gamma=0.5)

    control_accs = finetune_model_fn(
        model=model_control,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer_ctrl,
        scheduler=scheduler_ctrl,
        num_epochs=num_epochs,
        train_one_epoch_fn=train_one_epoch_fn,
        eval_model_fn=eval_model_fn,
        device=device,
        stage_name=stage_name,
        conv_masks=None,
    )
    control_test_loss, control_test_acc = eval_model_fn(model_control, test_loader, criterion, device)

    return {
        "test_loss": float(control_test_loss),
        "test_acc": float(control_test_acc),
        "best_val_acc": float(max(control_accs) if control_accs else 0.0),
        "val_accs": control_accs,
    }


def build_fair_compare_df(
    baseline_loss: float,
    baseline_acc: float,
    continue_loss: float,
    continue_acc: float,
    compressed_loss: float,
    compressed_acc: float,
    continue_epochs: int,
    compressed_epochs: int,
):
    """Build a standard fair-comparison table with unified schema."""
    return pd.DataFrame(
        [
            {
                "method": "baseline",
                "test_loss": float(baseline_loss),
                "test_acc": float(baseline_acc),
                "extra_epochs": 0,
            },
            {
                "method": "continue_only",
                "test_loss": float(continue_loss),
                "test_acc": float(continue_acc),
                "extra_epochs": int(continue_epochs),
            },
            {
                "method": "compression",
                "test_loss": float(compressed_loss),
                "test_acc": float(compressed_acc),
                "extra_epochs": int(compressed_epochs),
            },
        ]
    )


def run_deep_compression_single_model(
    model_name: str,
    weight_path: str,
    num_classes: int,
    crop_size: int,
    device,
    train_loader,
    val_loader_eval,
    test_loader_eval,
    prune_amount: float,
    n_clusters: int,
    finetune_epochs: int,
    run_fair_control: bool,
    fair_control_extra_epochs: int,
    get_model_fn: Callable,
    eval_model_fn: Callable,
    train_one_epoch_fn: Callable,
    finetune_model_fn: Callable,
    apply_conv_pruning_fn: Callable,
    collect_conv_zero_masks_fn: Callable,
    collect_conv_sparsity_fn: Callable,
    summarize_conv_sparsity_fn: Callable,
    build_quantized_dict_fn: Callable,
    load_quantized_weights_fn: Callable,
    compute_storage_breakdown_fn: Callable,
):
    """Run full deep-compression pipeline for one model with fair control."""
    criterion = torch.nn.CrossEntropyLoss()

    model_base_ref = get_model_fn(model_name, num_classes=num_classes, crop_size=crop_size).to(device)
    model_base_ref.load_state_dict(torch.load(weight_path, map_location=device))
    model_base_ref.eval()
    base_test_loss, base_test_acc = eval_model_fn(model_base_ref, test_loader_eval, criterion, device)

    control_test_loss = float("nan")
    control_test_acc = float("nan")
    control_best_val_acc = float("nan")
    control_val_accs = []
    if run_fair_control:
        control_out = run_continue_only_control(
            model_base_ref=copy.deepcopy(model_base_ref).to(device),
            train_loader=train_loader,
            val_loader=val_loader_eval,
            test_loader=test_loader_eval,
            criterion=criterion,
            device=device,
            num_epochs=fair_control_extra_epochs,
            lr=1e-3,
            stage_name=f"{model_name} Continue-only Finetune",
            finetune_model_fn=finetune_model_fn,
            eval_model_fn=eval_model_fn,
            train_one_epoch_fn=train_one_epoch_fn,
        )
        control_test_loss = control_out["test_loss"]
        control_test_acc = control_out["test_acc"]
        control_best_val_acc = control_out["best_val_acc"]
        control_val_accs = control_out["val_accs"]

    model_comp = copy.deepcopy(model_base_ref).to(device)
    model_original_ref = copy.deepcopy(model_comp).to(device)

    apply_conv_pruning_fn(model_comp, amount=prune_amount)
    conv_masks = collect_conv_zero_masks_fn(model_comp)
    sparsity_stats_after_prune = collect_conv_sparsity_fn(model_comp)
    global_sparse_after_prune = summarize_conv_sparsity_fn(sparsity_stats_after_prune)

    optimizer_p = optim.Adam(model_comp.parameters(), lr=1e-3)
    scheduler_p = optim.lr_scheduler.StepLR(optimizer_p, step_size=5, gamma=0.5)
    prune_accs = finetune_model_fn(
        model=model_comp,
        train_loader=train_loader,
        val_loader=val_loader_eval,
        criterion=criterion,
        optimizer=optimizer_p,
        scheduler=scheduler_p,
        num_epochs=finetune_epochs,
        train_one_epoch_fn=train_one_epoch_fn,
        eval_model_fn=eval_model_fn,
        device=device,
        stage_name=f"{model_name} Prune Finetune",
        conv_masks=conv_masks,
    )
    prune_test_loss, prune_test_acc = eval_model_fn(model_comp, test_loader_eval, criterion, device)

    sparsity_stats_after_prune_ft = collect_conv_sparsity_fn(model_comp)
    global_sparse_after_prune_ft = summarize_conv_sparsity_fn(sparsity_stats_after_prune_ft)
    model_pruned_ref = copy.deepcopy(model_comp).to(device)

    quantized_dict = build_quantized_dict_fn(model_comp, n_clusters=n_clusters)
    load_quantized_weights_fn(model_comp, quantized_dict)
    optimizer_q = optim.Adam(model_comp.parameters(), lr=1e-3)
    scheduler_q = optim.lr_scheduler.StepLR(optimizer_q, step_size=5, gamma=0.5)
    quant_accs = finetune_model_fn(
        model=model_comp,
        train_loader=train_loader,
        val_loader=val_loader_eval,
        criterion=criterion,
        optimizer=optimizer_q,
        scheduler=scheduler_q,
        num_epochs=finetune_epochs,
        train_one_epoch_fn=train_one_epoch_fn,
        eval_model_fn=eval_model_fn,
        device=device,
        stage_name=f"{model_name} Quant Finetune",
    )
    quant_test_loss, quant_test_acc = eval_model_fn(model_comp, test_loader_eval, criterion, device)

    storage_df = compute_storage_breakdown_fn(
        model=model_comp,
        quantized_dict=quantized_dict,
        original_model=model_original_ref,
        pruned_model=model_pruned_ref,
    )

    return {
        "model_final": model_comp,
        "quantized_dict": quantized_dict,
        "original_model_ref": model_original_ref,
        "baseline_test_loss": float(base_test_loss),
        "baseline_test_acc": float(base_test_acc),
        "control_test_loss": float(control_test_loss),
        "control_test_acc": float(control_test_acc),
        "control_best_val_acc": float(control_best_val_acc),
        "control_val_accs": control_val_accs,
        "prune_test_loss": float(prune_test_loss),
        "prune_test_acc": float(prune_test_acc),
        "quant_test_loss": float(quant_test_loss),
        "quant_test_acc": float(quant_test_acc),
        "prune_accs": prune_accs,
        "quant_accs": quant_accs,
        "global_sparse_after_prune": global_sparse_after_prune,
        "global_sparse_after_prune_ft": global_sparse_after_prune_ft,
        "storage_df": storage_df,
    }


def run_channel_pruning_fair_single_model(
    model_name: str,
    weight_path: str,
    num_classes: int,
    crop_size: int,
    device,
    train_loader,
    calib_items,
    val_loader_eval,
    test_loader_eval,
    fair_prune_ratio: float,
    fair_lasso_alpha: float,
    fair_min_keep_channels: int,
    fair_extra_epochs: int,
    fair_lr: float,
    get_model_fn: Callable,
    eval_model_fn: Callable,
    train_one_epoch_fn: Callable,
    collect_standard_features_fn: Callable,
    build_channel_prune_plan_fn: Callable,
    apply_channel_pruning_with_ls_fn: Callable,
):
    """Run baseline/continue-only/channel-pruned fair control for one model."""
    criterion = torch.nn.CrossEntropyLoss()

    m_base = get_model_fn(model_name, num_classes=num_classes, crop_size=crop_size).to(device)
    m_base.load_state_dict(torch.load(weight_path, map_location=device))
    m_base.eval()
    base_loss, base_acc = eval_model_fn(m_base, test_loader_eval, criterion, device)

    m_ctrl = copy.deepcopy(m_base).to(device)
    ctrl_val_accs = run_epoch_finetune(
        model=m_ctrl,
        train_loader=train_loader,
        val_loader=val_loader_eval,
        criterion=criterion,
        device=device,
        num_epochs=fair_extra_epochs,
        lr=fair_lr,
        train_one_epoch_fn=train_one_epoch_fn,
        eval_model_fn=eval_model_fn,
    )
    ctrl_loss, ctrl_acc = eval_model_fn(m_ctrl, test_loader_eval, criterion, device)

    m_pruned = copy.deepcopy(m_base).to(device)
    feat_scores = collect_standard_features_fn(m_pruned, calib_items, device)
    prune_plan = build_channel_prune_plan_fn(
        m_pruned,
        feat_scores,
        prune_ratio=fair_prune_ratio,
        lasso_alpha=fair_lasso_alpha,
        min_keep=fair_min_keep_channels,
    )
    ex_inp = torch.randn(1, 3, crop_size, crop_size, device=device)
    m_pruned, prune_stats = apply_channel_pruning_with_ls_fn(m_pruned, prune_plan, example_inputs=ex_inp)

    pr_val_accs = run_epoch_finetune(
        model=m_pruned,
        train_loader=train_loader,
        val_loader=val_loader_eval,
        criterion=criterion,
        device=device,
        num_epochs=fair_extra_epochs,
        lr=fair_lr,
        train_one_epoch_fn=train_one_epoch_fn,
        eval_model_fn=eval_model_fn,
    )
    pr_loss, pr_acc = eval_model_fn(m_pruned, test_loader_eval, criterion, device)

    return {
        "base_loss": float(base_loss),
        "base_acc": float(base_acc),
        "ctrl_loss": float(ctrl_loss),
        "ctrl_acc": float(ctrl_acc),
        "pr_loss": float(pr_loss),
        "pr_acc": float(pr_acc),
        "ctrl_val_accs": ctrl_val_accs,
        "pr_val_accs": pr_val_accs,
        "prune_stats": prune_stats,
        "m_pruned": m_pruned,
    }


def extract_storage_kb(storage_df: pd.DataFrame):
    """Extract standard storage metrics from storage breakdown dataframe."""
    huffman_kb = float(storage_df.loc["huffman", "storage_kb"]) if "huffman" in storage_df.index else float("nan")
    original_kb = float(storage_df.loc["original", "storage_kb"]) if "original" in storage_df.index else float("nan")
    prune_kb = float(storage_df.loc["prune", "storage_kb"]) if "prune" in storage_df.index else float("nan")
    quant_kb = float(storage_df.loc["quantization", "storage_kb"]) if "quantization" in storage_df.index else float("nan")
    return {
        "huffman_kb": huffman_kb,
        "original_kb": original_kb,
        "prune_kb": prune_kb,
        "quant_kb": quant_kb,
    }


def build_deep_compression_summary_row(
    model_name: str,
    weight_path: str,
    comp_weight_path: str,
    base_test_loss: float,
    base_test_acc: float,
    control_test_loss: float,
    control_test_acc: float,
    prune_test_loss: float,
    prune_test_acc: float,
    quant_test_loss: float,
    quant_test_acc: float,
    control_best_val_acc: float,
    prune_accs: List[float],
    quant_accs: List[float],
    global_sparse_after_prune: Dict[str, float],
    global_sparse_after_prune_ft: Dict[str, float],
    storage_kb: Dict[str, float],
    fair_extra_epochs: int,
):
    """Build one standardized deep-compression summary row."""
    return {
        "model": model_name,
        "baseline_weight": weight_path,
        "compressed_weight": comp_weight_path,
        "baseline_test_loss": float(base_test_loss),
        "baseline_test_acc": float(base_test_acc),
        "continue_only_test_loss": float(control_test_loss),
        "continue_only_test_acc": float(control_test_acc),
        "original_test_loss": float(base_test_loss),
        "original_test_acc": float(base_test_acc),
        "prune_test_loss": float(prune_test_loss),
        "prune_test_acc": float(prune_test_acc),
        "compressed_test_loss": float(quant_test_loss),
        "compressed_test_acc": float(quant_test_acc),
        "quant_test_loss": float(quant_test_loss),
        "quant_test_acc": float(quant_test_acc),
        "best_continue_only_val_acc": float(control_best_val_acc),
        "best_prune_val_acc": float(max(prune_accs) if prune_accs else 0.0),
        "best_quant_val_acc": float(max(quant_accs) if quant_accs else 0.0),
        "prune_global_sparsity": float(global_sparse_after_prune["sparsity"]),
        "prune_finetune_global_sparsity": float(global_sparse_after_prune_ft["sparsity"]),
        "original_storage_kb": float(storage_kb["original_kb"]),
        "prune_storage_kb": float(storage_kb["prune_kb"]),
        "quant_storage_kb": float(storage_kb["quant_kb"]),
        "compressed_huffman_storage_kb": float(storage_kb["huffman_kb"]),
        "fair_extra_epochs": int(fair_extra_epochs),
    }


def build_channel_pruning_fair_outputs(
    model_name: str,
    base_loss: float,
    base_acc: float,
    ctrl_loss: float,
    ctrl_acc: float,
    pr_loss: float,
    pr_acc: float,
    fair_extra_epochs: int,
):
    """Build fair summary and delta tables for one channel-pruning model."""
    fair_model_df = pd.DataFrame(
        [
            {
                "model": model_name,
                "method": "baseline",
                "test_loss": float(base_loss),
                "test_acc": float(base_acc),
                "extra_epochs": 0,
            },
            {
                "model": model_name,
                "method": "continue_only",
                "test_loss": float(ctrl_loss),
                "test_acc": float(ctrl_acc),
                "extra_epochs": int(fair_extra_epochs),
            },
            {
                "model": model_name,
                "method": "channel_pruned",
                "test_loss": float(pr_loss),
                "test_acc": float(pr_acc),
                "extra_epochs": int(fair_extra_epochs),
            },
        ]
    )

    fair_delta_df = pd.DataFrame(
        [
            {
                "model": model_name,
                "stage": "continue_only - baseline",
                "delta_acc": float(ctrl_acc - base_acc),
                "delta_loss": float(ctrl_loss - base_loss),
            },
            {
                "model": model_name,
                "stage": "channel_pruned - continue_only",
                "delta_acc": float(pr_acc - ctrl_acc),
                "delta_loss": float(pr_loss - ctrl_loss),
            },
        ]
    )

    return fair_model_df, fair_delta_df
