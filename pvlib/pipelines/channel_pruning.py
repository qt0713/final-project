import os
import time
from typing import Dict, List

import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

import pvlib.compression as compression_mod
from pvlib.channel_pruning import (
    apply_channel_pruning_with_ls,
    build_channel_prune_plan,
    collect_standard_features,
    estimate_state_dict_kb,
)


def run_multi_model_channel_pruning(
    cfg,
    device,
    classes,
    train_loader,
    val_loader_eval,
    test_loader_eval,
    calib_items,
    model_names: List[str],
    prune_ratio: float,
    lasso_alpha: float,
    min_keep_channels: int,
    finetune_epochs: int,
    finetune_lr: float,
    get_model_fn,
    eval_model_fn,
    train_one_epoch_fn,
    export_dir: str = "artifacts",
) -> pd.DataFrame:
    os.makedirs(export_dir, exist_ok=True)

    collect_conv_weight_values = compression_mod.collect_conv_weight_values
    collect_channel_keep_indices = compression_mod.collect_channel_keep_indices
    plot_weight_index_bar_distribution = compression_mod.plot_weight_index_bar_distribution
    plot_multi_model_weight_index_trend = compression_mod.plot_multi_model_weight_index_trend
    plot_multi_model_weight_bar_distribution = compression_mod.plot_multi_model_weight_bar_distribution
    plot_acc_storage_with_edge_baseline = compression_mod.plot_acc_storage_with_edge_baseline

    criterion = nn.CrossEntropyLoss()
    multi_rows = []
    weight_dist_map: Dict[str, object] = {}
    index_dist_map: Dict[str, object] = {}

    for model_name in model_names:
        print(f"\n=== Channel Pruning for {model_name} ===")
        weight_path = f"best_model_{model_name}.pth"
        if not os.path.exists(weight_path):
            raise FileNotFoundError(
                f"Missing baseline weight: {weight_path}. Please train and save the model first."
            )

        model = get_model_fn(model_name, num_classes=len(classes), crop_size=cfg.crop_size).to(device)
        model.load_state_dict(torch.load(weight_path, map_location=device))
        model.eval()
        base_param_count = int(sum(p.numel() for p in model.parameters()))

        base_test_loss, base_test_acc = eval_model_fn(model, test_loader_eval, criterion, device)
        base_storage_kb = estimate_state_dict_kb(model)
        print(f"[{model_name}] Baseline Test Loss: {base_test_loss:.4f} Acc: {base_test_acc:.4f}")

        feature_scores = collect_standard_features(model, calib_items, device)
        prune_plan = build_channel_prune_plan(
            model,
            feature_scores,
            prune_ratio=prune_ratio,
            lasso_alpha=lasso_alpha,
            min_keep=min_keep_channels,
        )
        print(f"[{model_name}] Planned prunable layers: {len(prune_plan)}")

        example_inputs = torch.randn(1, 3, cfg.crop_size, cfg.crop_size, device=device)
        start_prune = time.time()
        model, prune_stats = apply_channel_pruning_with_ls(model, prune_plan, example_inputs=example_inputs)
        prune_time_sec = time.time() - start_prune
        print(f"[{model_name}] Pruning stats: {prune_stats} | prune_time={prune_time_sec:.1f}s")

        optimizer_cp = optim.Adam(model.parameters(), lr=finetune_lr)
        scheduler_cp = optim.lr_scheduler.StepLR(optimizer_cp, step_size=5, gamma=0.5)
        ft_val_accs = []

        for ep in range(finetune_epochs):
            train_loss_ep, train_acc_ep = train_one_epoch_fn(model, train_loader, criterion, optimizer_cp, device)
            scheduler_cp.step()
            val_loss_ep, val_acc_ep = eval_model_fn(model, val_loader_eval, criterion, device)
            ft_val_accs.append(float(val_acc_ep))

            if (ep + 1) == 1 or (ep + 1) % 10 == 0 or (ep + 1) == finetune_epochs:
                print(
                    f"[{model_name}] FT Epoch {ep + 1:03d}/{finetune_epochs} | "
                    f"train_loss={train_loss_ep:.4f} train_acc={train_acc_ep:.4f} | "
                    f"val_loss={val_loss_ep:.4f} val_acc={val_acc_ep:.4f}"
                )

        pruned_test_loss, pruned_test_acc = eval_model_fn(model, test_loader_eval, criterion, device)
        pruned_storage_kb = estimate_state_dict_kb(model)
        pruned_param_count = int(sum(p.numel() for p in model.parameters()))
        param_reduction_ratio = float((base_param_count - pruned_param_count) / max(base_param_count, 1e-9))
        print(f"[{model_name}] Channel-Pruned Test Loss: {pruned_test_loss:.4f} Acc: {pruned_test_acc:.4f}")

        weight_values = collect_conv_weight_values(model)
        kept_index_values = collect_channel_keep_indices(prune_plan)
        weight_dist_map[model_name] = weight_values
        index_dist_map[model_name] = kept_index_values
        dist_fig_path = os.path.join(export_dir, f"channel_prune_weight_index_distribution_{model_name}.png")
        plot_weight_index_bar_distribution(
            weight_values=weight_values,
            index_values=kept_index_values,
            model_name=model_name,
            method_name="Channel Pruning",
            index_label="Kept Channel Index",
            save_path=dist_fig_path,
            weight_bins=40,
            max_index_bars=48,
        )

        pruned_weight_path = f"channel_pruned_model_{model_name}.pth"
        torch.save(model.state_dict(), pruned_weight_path)

        curve_csv = os.path.join(export_dir, f"channel_prune_finetune_curves_{model_name}.csv")
        curve_df = pd.DataFrame(
            {
                "epoch": list(range(1, len(ft_val_accs) + 1)),
                "channel_prune_finetune_val_acc": ft_val_accs,
            }
        )
        curve_df.to_csv(curve_csv, index=False)

        stage_compare_csv = os.path.join(export_dir, f"channel_prune_stage_compare_{model_name}.csv")
        stage_compare_df = pd.DataFrame(
            [
                {
                    "stage": "original",
                    "test_acc": float(base_test_acc),
                    "test_loss": float(base_test_loss),
                    "storage_kb": float(base_storage_kb),
                },
                {
                    "stage": "channel_pruned",
                    "test_acc": float(pruned_test_acc),
                    "test_loss": float(pruned_test_loss),
                    "storage_kb": float(pruned_storage_kb),
                },
            ]
        )
        stage_compare_df.to_csv(stage_compare_csv, index=False)

        summary_one_csv = os.path.join(export_dir, f"channel_prune_summary_{model_name}.csv")
        summary_one_df = pd.DataFrame(
            [
                {
                    "model": model_name,
                    "baseline_weight": weight_path,
                    "channel_pruned_weight": pruned_weight_path,
                    "baseline_test_loss": float(base_test_loss),
                    "baseline_test_acc": float(base_test_acc),
                    "channel_pruned_test_loss": float(pruned_test_loss),
                    "channel_pruned_test_acc": float(pruned_test_acc),
                    "compressed_test_loss": float(pruned_test_loss),
                    "compressed_test_acc": float(pruned_test_acc),
                    "best_finetune_val_acc": float(max(ft_val_accs) if ft_val_accs else 0.0),
                    "baseline_params": int(base_param_count),
                    "channel_pruned_params": int(pruned_param_count),
                    "parameter_reduction_ratio": float(param_reduction_ratio),
                    "baseline_storage_kb": float(base_storage_kb),
                    "channel_pruned_storage_kb": float(pruned_storage_kb),
                    "storage_reduction_ratio": float((base_storage_kb - pruned_storage_kb) / max(base_storage_kb, 1e-9)),
                    "requested_prune_layers": int(prune_stats["requested_layers"]),
                    "applied_prune_layers": int(prune_stats["applied_layers"]),
                    "requested_prune_channels": int(prune_stats["requested_channels"]),
                    "applied_prune_channels": int(prune_stats["pruned_channels"]),
                    "prune_time_sec": float(prune_time_sec),
                    "prune_ratio": float(prune_ratio),
                    "lasso_alpha": float(lasso_alpha),
                }
            ]
        )
        summary_one_df.to_csv(summary_one_csv, index=False)

        curve_fig_path = os.path.join(export_dir, f"channel_prune_curve_{model_name}.png")
        plt.figure(figsize=(9, 5))
        plt.plot(
            curve_df["epoch"],
            curve_df["channel_prune_finetune_val_acc"],
            marker="o",
            linewidth=2,
            label=f"{model_name} channel-prune finetune",
        )
        plt.xlabel("Epoch")
        plt.ylabel("Validation Accuracy")
        plt.title(f"Channel Pruning Finetune Curve - {model_name}")
        plt.ylim(0, 1)
        plt.legend()
        plt.tight_layout()
        plt.savefig(curve_fig_path, dpi=300)
        plt.show()

        stage_fig_path = os.path.join(export_dir, f"channel_prune_stage_compare_{model_name}.png")
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))

        x_main = stage_compare_df["stage"].tolist()
        x_idx = list(range(len(x_main)))
        bw = 0.35

        bars_acc = axes[0].bar([i - bw / 2 for i in x_idx], stage_compare_df["test_acc"], width=bw, label="Test Acc", color="tab:blue")
        bars_loss = axes[0].bar([i + bw / 2 for i in x_idx], stage_compare_df["test_loss"], width=bw, label="Test Loss", color="tab:orange")
        axes[0].set_xticks(x_idx)
        axes[0].set_xticklabels(x_main, rotation=10)
        axes[0].set_title(f"{model_name}: Original vs Channel-Pruned")
        axes[0].set_ylabel("Metric Value")
        axes[0].legend()
        for b in bars_acc:
            h = b.get_height()
            axes[0].text(b.get_x() + b.get_width() / 2, h + 0.01, f"{h:.3f}", ha="center", va="bottom", fontsize=8)
        for b in bars_loss:
            h = b.get_height()
            axes[0].text(b.get_x() + b.get_width() / 2, h + 0.01, f"{h:.3f}", ha="center", va="bottom", fontsize=8)

        bars_storage = axes[1].bar(x_idx, stage_compare_df["storage_kb"], label="Storage (KB)", color="tab:blue")
        axes[1].set_xticks(x_idx)
        axes[1].set_xticklabels(x_main, rotation=10)
        axes[1].set_title(f"{model_name}: Storage Comparison")
        axes[1].set_ylabel("Storage (KB)")
        axes[1].legend()
        for b in bars_storage:
            h = b.get_height()
            axes[1].text(b.get_x() + b.get_width() / 2, h + max(0.01 * h, 0.5), f"{h:.1f}", ha="center", va="bottom", fontsize=8)

        plt.suptitle(f"Channel Pruning Before/After Comparison - {model_name}", y=1.02)
        plt.tight_layout()
        plt.savefig(stage_fig_path, dpi=300)
        plt.show()

        print(f"[{model_name}] Saved curve CSV: {curve_csv}")
        print(f"[{model_name}] Saved stage compare CSV: {stage_compare_csv}")
        print(f"[{model_name}] Saved summary CSV: {summary_one_csv}")
        print(f"[{model_name}] Saved weight-index distribution figure: {dist_fig_path}")
        print(f"[{model_name}] Saved curve figure: {curve_fig_path}")
        print(f"[{model_name}] Saved stage compare figure: {stage_fig_path}")

        multi_rows.append(
            {
                "model": model_name,
                "baseline_weight": weight_path,
                "channel_pruned_weight": pruned_weight_path,
                "baseline_test_loss": float(base_test_loss),
                "baseline_test_acc": float(base_test_acc),
                "channel_pruned_test_loss": float(pruned_test_loss),
                "channel_pruned_test_acc": float(pruned_test_acc),
                "compressed_test_loss": float(pruned_test_loss),
                "compressed_test_acc": float(pruned_test_acc),
                "best_finetune_val_acc": float(max(ft_val_accs) if ft_val_accs else 0.0),
                "baseline_params": int(base_param_count),
                "channel_pruned_params": int(pruned_param_count),
                "parameter_reduction_ratio": float(param_reduction_ratio),
                "baseline_storage_kb": float(base_storage_kb),
                "channel_pruned_storage_kb": float(pruned_storage_kb),
                "storage_reduction_ratio": float((base_storage_kb - pruned_storage_kb) / max(base_storage_kb, 1e-9)),
                "requested_prune_layers": int(prune_stats["requested_layers"]),
                "applied_prune_layers": int(prune_stats["applied_layers"]),
                "requested_prune_channels": int(prune_stats["requested_channels"]),
                "applied_prune_channels": int(prune_stats["pruned_channels"]),
                "prune_time_sec": float(prune_time_sec),
                "prune_ratio": float(prune_ratio),
                "lasso_alpha": float(lasso_alpha),
                "curve_csv": curve_csv,
                "stage_compare_csv": stage_compare_csv,
                "summary_csv": summary_one_csv,
                "weight_index_figure_path": dist_fig_path,
                "curve_figure_path": curve_fig_path,
                "stage_compare_figure_path": stage_fig_path,
            }
        )

    trend_fig_path = os.path.join(export_dir, "channel_prune_weight_index_trend_multi_models.png")
    plot_multi_model_weight_index_trend(
        model_weight_values=weight_dist_map,
        model_index_values=index_dist_map,
        method_name="Channel Pruning",
        index_label="Kept Channel Index",
        save_path=trend_fig_path,
        weight_bins=40,
        max_index_points=64,
        model_order=model_names,
    )
    print(f"Saved multi-model weight/index trend figure: {trend_fig_path}")

    weight_bar_fig_path = os.path.join(export_dir, "channel_prune_weight_bar_multi_models.png")
    plot_multi_model_weight_bar_distribution(
        model_weight_values=weight_dist_map,
        method_name="Channel Pruning",
        save_path=weight_bar_fig_path,
        weight_bins=30,
        model_order=model_names,
    )
    print(f"Saved multi-model weight bar figure: {weight_bar_fig_path}")

    summary_csv = os.path.join(export_dir, "channel_prune_multi_summary.csv")
    summary_df = pd.DataFrame(multi_rows)
    summary_df.to_csv(summary_csv, index=False)
    print(f"\nSaved multi-model channel pruning summary: {summary_csv}")

    edge_device_name = "Raspberry Pi 4 (2GB)"
    edge_memory_kb = 131072.0
    points_rows = []
    for _, r in summary_df.iterrows():
        points_rows.extend(
            [
                {"model": r["model"], "stage": "baseline", "storage_kb": float(r["baseline_storage_kb"]), "test_acc": float(r["baseline_test_acc"])},
                {"model": r["model"], "stage": "channel_pruned", "storage_kb": float(r["channel_pruned_storage_kb"]), "test_acc": float(r["channel_pruned_test_acc"])},
            ]
        )
    acc_storage_df = pd.DataFrame(points_rows)
    acc_storage_fig = os.path.join(export_dir, "channel_prune_acc_storage_edge_baseline.png")
    plot_acc_storage_with_edge_baseline(
        points_df=acc_storage_df,
        method_name="Channel Pruning",
        edge_device_name=edge_device_name,
        edge_memory_kb=edge_memory_kb,
        macro_compression_ratio=0.20,
        save_path=acc_storage_fig,
        model_order=model_names,
        stage_order=["baseline", "channel_pruned"],
    )
    print(f"Saved acc-storage edge baseline figure: {acc_storage_fig}")

    paper_summary_csv = os.path.join(export_dir, "channel_prune_paper_summary.csv")
    paper_summary_df = pd.DataFrame(
        {
            "Model": summary_df["model"],
            "Parameter Reduction Rate": (summary_df["parameter_reduction_ratio"] * 100.0).map(lambda v: f"{v:.2f}%"),
            "Model Size Reduction": (summary_df["storage_reduction_ratio"] * 100.0).map(lambda v: f"{v:.2f}%"),
            "Accuracy Change": ((summary_df["channel_pruned_test_acc"] - summary_df["baseline_test_acc"]) * 100.0).map(lambda v: f"{v:+.2f}pp"),
        }
    )
    paper_summary_df.to_csv(paper_summary_csv, index=False)
    print(f"Saved paper summary CSV: {paper_summary_csv}")
    print(paper_summary_df)

    compare_csv = os.path.join(export_dir, "channel_prune_three_models_compare.csv")
    compare_png = os.path.join(export_dir, "channel_prune_three_models_compare.png")

    compare_df = summary_df[
        [
            "model",
            "channel_pruned_test_acc",
            "channel_pruned_test_loss",
            "channel_pruned_storage_kb",
            "storage_reduction_ratio",
        ]
    ].copy()
    compare_df = compare_df.rename(
        columns={
            "channel_pruned_test_acc": "compressed_test_acc",
            "channel_pruned_test_loss": "compressed_test_loss",
            "channel_pruned_storage_kb": "compressed_storage_kb",
        }
    )
    compare_df["model"] = pd.Categorical(compare_df["model"], categories=model_names, ordered=True)
    compare_df = compare_df.sort_values("model").reset_index(drop=True)
    compare_df.to_csv(compare_csv, index=False)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    x = compare_df["model"].astype(str).tolist()
    x_idx = list(range(len(x)))
    bw = 0.35

    bars_acc = axes[0].bar([i - bw / 2 for i in x_idx], compare_df["compressed_test_acc"], width=bw, color="tab:blue", label="Pruned Test Acc")
    bars_sr = axes[0].bar([i + bw / 2 for i in x_idx], compare_df["storage_reduction_ratio"], width=bw, color="tab:orange", label="Storage Reduction Ratio")
    axes[0].set_xticks(x_idx)
    axes[0].set_xticklabels(x)
    axes[0].set_ylabel("Score")
    axes[0].set_ylim(0, 1)
    axes[0].set_title("Accuracy and Compression Gain")
    axes[0].legend()
    for b in bars_acc:
        h = b.get_height()
        axes[0].text(b.get_x() + b.get_width() / 2, h + 0.01, f"{h:.3f}", ha="center", va="bottom", fontsize=8)
    for b in bars_sr:
        h = b.get_height()
        axes[0].text(b.get_x() + b.get_width() / 2, h + 0.01, f"{h:.3f}", ha="center", va="bottom", fontsize=8)

    ax2 = axes[1]
    ax2b = ax2.twinx()
    bars_storage = ax2.bar([i - bw / 2 for i in x_idx], compare_df["compressed_storage_kb"], width=bw, color="tab:blue", label="Pruned Storage (KB)")
    bars_loss = ax2b.bar([i + bw / 2 for i in x_idx], compare_df["compressed_test_loss"], width=bw, color="tab:red", label="Pruned Test Loss")
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(x)
    ax2.set_ylabel("Storage (KB)", color="tab:blue")
    ax2.tick_params(axis="y", labelcolor="tab:blue")
    ax2.set_title("Storage and Loss")
    ax2b.set_ylabel("Loss", color="tab:red")
    ax2b.tick_params(axis="y", labelcolor="tab:red")

    for b in bars_storage:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + max(0.01 * h, 0.5), f"{h:.1f}", ha="center", va="bottom", fontsize=8, color="tab:blue")
    for b in bars_loss:
        h = b.get_height()
        ax2b.text(b.get_x() + b.get_width() / 2, h + 0.01, f"{h:.3f}", ha="center", va="bottom", fontsize=8, color="tab:red")

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2b.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="best")

    plt.suptitle("Channel-Pruned Model Comparison: ResNet50 vs InceptionResNetV2 vs MobileNet", y=1.02)
    plt.tight_layout()
    plt.savefig(compare_png, dpi=300)
    plt.show()

    print(f"Saved three-model comparison CSV: {compare_csv}")
    print(f"Saved three-model comparison figure: {compare_png}")

    return summary_df
