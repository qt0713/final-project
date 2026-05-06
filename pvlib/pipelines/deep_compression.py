import os
from typing import Dict, List

import matplotlib.pyplot as plt
import pandas as pd
import torch

import pvlib.compression as compression_mod
from pvlib.experiments import (
    build_deep_compression_summary_row,
    build_fair_compare_df,
    extract_storage_kb,
    run_deep_compression_single_model,
)


def run_multi_model_deep_compression(
    cfg,
    device,
    classes,
    train_loader,
    val_loader_eval,
    test_loader_eval,
    model_names: List[str],
    prune_amount: float,
    n_clusters: int,
    finetune_epochs: int,
    run_fair_control: bool,
    fair_control_extra_epochs: int,
    get_model_fn,
    eval_model_fn,
    train_one_epoch_fn,
    export_dir: str = "artifacts",
) -> pd.DataFrame:
    os.makedirs(export_dir, exist_ok=True)

    apply_conv_pruning = compression_mod.apply_conv_pruning
    collect_conv_zero_masks = compression_mod.collect_conv_zero_masks
    collect_conv_sparsity = compression_mod.collect_conv_sparsity
    summarize_conv_sparsity = compression_mod.summarize_conv_sparsity
    build_quantized_dict = compression_mod.build_quantized_dict
    load_quantized_weights = compression_mod.load_quantized_weights
    finetune_model = compression_mod.finetune_model
    compute_storage_breakdown = compression_mod.compute_storage_breakdown
    collect_conv_weight_values = compression_mod.collect_conv_weight_values
    collect_quant_index_values = compression_mod.collect_quant_index_values
    plot_weight_index_bar_distribution = compression_mod.plot_weight_index_bar_distribution
    plot_multi_model_weight_index_trend = compression_mod.plot_multi_model_weight_index_trend
    plot_multi_model_weight_bar_distribution = compression_mod.plot_multi_model_weight_bar_distribution
    plot_acc_storage_with_edge_baseline = compression_mod.plot_acc_storage_with_edge_baseline
    compute_deep_compression_layer_stats = compression_mod.compute_deep_compression_layer_stats

    multi_rows = []
    fair_rows_all = []
    weight_dist_map: Dict[str, object] = {}
    index_dist_map: Dict[str, object] = {}

    for model_name in model_names:
        print(f"\n=== Fair Deep Compression for {model_name} ===")
        weight_path = f"best_model_{model_name}.pth"
        if not os.path.exists(weight_path):
            raise FileNotFoundError(
                f"Missing baseline weight: {weight_path}. Please train and save the model first."
            )

        out = run_deep_compression_single_model(
            model_name=model_name,
            weight_path=weight_path,
            num_classes=len(classes),
            crop_size=cfg.crop_size,
            device=device,
            train_loader=train_loader,
            val_loader_eval=val_loader_eval,
            test_loader_eval=test_loader_eval,
            prune_amount=prune_amount,
            n_clusters=n_clusters,
            finetune_epochs=finetune_epochs,
            run_fair_control=run_fair_control,
            fair_control_extra_epochs=fair_control_extra_epochs,
            get_model_fn=get_model_fn,
            eval_model_fn=eval_model_fn,
            train_one_epoch_fn=train_one_epoch_fn,
            finetune_model_fn=finetune_model,
            apply_conv_pruning_fn=apply_conv_pruning,
            collect_conv_zero_masks_fn=collect_conv_zero_masks,
            collect_conv_sparsity_fn=collect_conv_sparsity,
            summarize_conv_sparsity_fn=summarize_conv_sparsity,
            build_quantized_dict_fn=build_quantized_dict,
            load_quantized_weights_fn=load_quantized_weights,
            compute_storage_breakdown_fn=compute_storage_breakdown,
        )

        base_test_loss = out["baseline_test_loss"]
        base_test_acc = out["baseline_test_acc"]
        control_test_loss = out["control_test_loss"]
        control_test_acc = out["control_test_acc"]
        control_best_val_acc = out["control_best_val_acc"]
        control_val_accs = out["control_val_accs"]
        prune_test_loss = out["prune_test_loss"]
        prune_test_acc = out["prune_test_acc"]
        quant_test_loss = out["quant_test_loss"]
        quant_test_acc = out["quant_test_acc"]
        prune_accs = out["prune_accs"]
        quant_accs = out["quant_accs"]
        global_sparse_after_prune = out["global_sparse_after_prune"]
        global_sparse_after_prune_ft = out["global_sparse_after_prune_ft"]
        storage_df = out["storage_df"]
        model_final = out["model_final"]
        quantized_dict = out["quantized_dict"]
        original_model_ref = out["original_model_ref"]

        print(f"[{model_name}] Baseline Test Loss: {base_test_loss:.4f} Acc: {base_test_acc:.4f}")
        if run_fair_control:
            print(f"[{model_name}] Continue-only Test Loss: {control_test_loss:.4f} Acc: {control_test_acc:.4f}")
        print(f"[{model_name}] Prune Finetune Test Loss: {prune_test_loss:.4f} Acc: {prune_test_acc:.4f}")
        print(f"[{model_name}] Quant Finetune Test Loss: {quant_test_loss:.4f} Acc: {quant_test_acc:.4f}")

        comp_weight_path = f"compressed_model_{model_name}.pth"
        torch.save(model_final.state_dict(), comp_weight_path)
        print(f"[{model_name}] Saved compressed weight: {comp_weight_path}")

        weight_values = collect_conv_weight_values(model_final)
        quant_index_values = collect_quant_index_values(quantized_dict)
        weight_dist_map[model_name] = weight_values
        index_dist_map[model_name] = quant_index_values
        dist_fig_path = os.path.join(export_dir, f"compression_weight_index_distribution_{model_name}.png")
        plot_weight_index_bar_distribution(
            weight_values=weight_values,
            index_values=quant_index_values,
            model_name=model_name,
            method_name="Deep Compression",
            index_label="Codebook Index",
            save_path=dist_fig_path,
            weight_bins=40,
            max_index_bars=48,
        )

        curve_csv = os.path.join(export_dir, f"compression_finetune_curves_{model_name}.csv")
        curve_df = pd.DataFrame(
            {
                "epoch": list(range(1, len(prune_accs) + 1)),
                "prune_finetune_val_acc": prune_accs,
                "quant_finetune_val_acc": quant_accs,
            }
        )
        curve_df.to_csv(curve_csv, index=False)

        if run_fair_control:
            control_curve_csv = os.path.join(export_dir, f"continue_only_finetune_curves_{model_name}.csv")
            pd.DataFrame(
                {
                    "epoch": list(range(1, len(control_val_accs) + 1)),
                    "continue_only_val_acc": control_val_accs,
                }
            ).to_csv(control_curve_csv, index=False)
        else:
            control_curve_csv = None

        storage_csv = os.path.join(export_dir, f"compression_storage_breakdown_{model_name}.csv")
        storage_out_df = storage_df.reset_index().rename(columns={"index": "method"})
        storage_out_df.to_csv(storage_csv, index=False)

        storage_kb = extract_storage_kb(storage_df)
        huffman_kb = storage_kb["huffman_kb"]
        original_kb = storage_kb["original_kb"]
        prune_kb = storage_kb["prune_kb"]
        quant_kb = storage_kb["quant_kb"]

        summary_one_csv = os.path.join(export_dir, f"compression_summary_{model_name}.csv")
        summary_row = build_deep_compression_summary_row(
            model_name=model_name,
            weight_path=weight_path,
            comp_weight_path=comp_weight_path,
            base_test_loss=base_test_loss,
            base_test_acc=base_test_acc,
            control_test_loss=control_test_loss,
            control_test_acc=control_test_acc,
            prune_test_loss=prune_test_loss,
            prune_test_acc=prune_test_acc,
            quant_test_loss=quant_test_loss,
            quant_test_acc=quant_test_acc,
            control_best_val_acc=control_best_val_acc,
            prune_accs=prune_accs,
            quant_accs=quant_accs,
            global_sparse_after_prune=global_sparse_after_prune,
            global_sparse_after_prune_ft=global_sparse_after_prune_ft,
            storage_kb=storage_kb,
            fair_extra_epochs=fair_control_extra_epochs,
        )
        summary_one_df = pd.DataFrame([summary_row])
        summary_one_df.to_csv(summary_one_csv, index=False)

        layer_stats_csv = os.path.join(export_dir, f"compression_layer_stats_{model_name}.csv")
        layer_stats_df = compute_deep_compression_layer_stats(
            original_model=original_model_ref,
            quantized_dict=quantized_dict,
        )
        layer_stats_df.to_csv(layer_stats_csv, index=False)

        curve_fig_path = os.path.join(export_dir, f"compression_curve_{model_name}.png")
        plt.figure(figsize=(9, 5))
        plt.plot(
            curve_df["epoch"],
            curve_df["prune_finetune_val_acc"],
            marker="o",
            linewidth=2,
            label=f"{model_name} prune finetune",
        )
        plt.plot(
            curve_df["epoch"],
            curve_df["quant_finetune_val_acc"],
            marker="s",
            linewidth=2,
            label=f"{model_name} quant finetune",
        )
        plt.xlabel("Epoch")
        plt.ylabel("Validation Accuracy")
        plt.title(f"Deep Compression Curves - {model_name}")
        plt.ylim(0, 1)
        plt.legend()
        plt.tight_layout()
        plt.savefig(curve_fig_path, dpi=300)
        plt.show()

        fair_model_csv = os.path.join(export_dir, f"fair_compare_summary_{model_name}.csv")
        fair_model_df = build_fair_compare_df(
            baseline_loss=base_test_loss,
            baseline_acc=base_test_acc,
            continue_loss=control_test_loss,
            continue_acc=control_test_acc,
            compressed_loss=quant_test_loss,
            compressed_acc=quant_test_acc,
            continue_epochs=(fair_control_extra_epochs if run_fair_control else 0),
            compressed_epochs=(finetune_epochs * 2),
        )
        fair_model_df.to_csv(fair_model_csv, index=False)

        stage_compare_csv = os.path.join(export_dir, f"compression_stage_compare_{model_name}.csv")
        stage_compare_df = pd.DataFrame(
            [
                {"stage": "original", "test_acc": float(base_test_acc), "test_loss": float(base_test_loss), "storage_kb": original_kb},
                {"stage": "prune_finetune", "test_acc": float(prune_test_acc), "test_loss": float(prune_test_loss), "storage_kb": prune_kb},
                {"stage": "quant_finetune", "test_acc": float(quant_test_acc), "test_loss": float(quant_test_loss), "storage_kb": quant_kb},
                {"stage": "huffman_est", "test_acc": float("nan"), "test_loss": float("nan"), "storage_kb": huffman_kb},
            ]
        )
        stage_compare_df.to_csv(stage_compare_csv, index=False)

        stage_fig_path = os.path.join(export_dir, f"compression_stage_compare_{model_name}.png")
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))

        stage_main = stage_compare_df[stage_compare_df["stage"].isin(["original", "prune_finetune", "quant_finetune"])].copy()
        x_main = stage_main["stage"].tolist()
        x_idx = list(range(len(x_main)))
        bw = 0.35

        bars_acc = axes[0].bar([i - bw / 2 for i in x_idx], stage_main["test_acc"], width=bw, label="Test Acc", color="tab:blue")
        bars_loss = axes[0].bar([i + bw / 2 for i in x_idx], stage_main["test_loss"], width=bw, label="Test Loss", color="tab:orange")
        axes[0].set_xticks(x_idx)
        axes[0].set_xticklabels(x_main, rotation=10)
        axes[0].set_title(f"{model_name}: Original vs Prune vs Quant")
        axes[0].set_ylabel("Metric Value")
        axes[0].legend()
        for b in bars_acc:
            h = b.get_height()
            axes[0].text(b.get_x() + b.get_width() / 2, h + 0.01, f"{h:.3f}", ha="center", va="bottom", fontsize=8)
        for b in bars_loss:
            h = b.get_height()
            axes[0].text(b.get_x() + b.get_width() / 2, h + 0.01, f"{h:.3f}", ha="center", va="bottom", fontsize=8)

        x_storage = stage_compare_df["stage"].tolist()
        x_storage_idx = list(range(len(x_storage)))
        bars_storage = axes[1].bar(x_storage_idx, stage_compare_df["storage_kb"], label="Storage (KB)", color="tab:blue")
        axes[1].set_xticks(x_storage_idx)
        axes[1].set_xticklabels(x_storage, rotation=10)
        axes[1].set_title(f"{model_name}: Storage Comparison")
        axes[1].set_ylabel("Storage (KB)")
        axes[1].legend()
        for b in bars_storage:
            h = b.get_height()
            if pd.notna(h):
                axes[1].text(b.get_x() + b.get_width() / 2, h + max(0.01 * h, 0.5), f"{h:.1f}", ha="center", va="bottom", fontsize=8)

        plt.suptitle(f"Deep Compression Before/After Comparison - {model_name}", y=1.02)
        plt.tight_layout()
        plt.savefig(stage_fig_path, dpi=300)
        plt.show()

        print(f"[{model_name}] Saved curve CSV: {curve_csv}")
        print(f"[{model_name}] Saved storage CSV: {storage_csv}")
        print(f"[{model_name}] Saved summary CSV: {summary_one_csv}")
        print(f"[{model_name}] Saved fair compare CSV: {fair_model_csv}")
        print(f"[{model_name}] Saved layer stats CSV: {layer_stats_csv}")
        if control_curve_csv is not None:
            print(f"[{model_name}] Saved continue-only curve CSV: {control_curve_csv}")
        print(f"[{model_name}] Saved weight-index distribution figure: {dist_fig_path}")
        print(f"[{model_name}] Saved curve figure: {curve_fig_path}")
        print(f"[{model_name}] Saved stage compare CSV: {stage_compare_csv}")
        print(f"[{model_name}] Saved stage compare figure: {stage_fig_path}")

        summary_row["curve_csv"] = curve_csv
        summary_row["storage_csv"] = storage_csv
        summary_row["summary_csv"] = summary_one_csv
        summary_row["fair_compare_csv"] = fair_model_csv
        summary_row["layer_stats_csv"] = layer_stats_csv
        summary_row["weight_index_figure_path"] = dist_fig_path
        summary_row["curve_figure_path"] = curve_fig_path
        summary_row["stage_compare_csv"] = stage_compare_csv
        summary_row["stage_compare_figure_path"] = stage_fig_path
        multi_rows.append(summary_row)

        fair_rows_all.extend(
            [
                {
                    "model": model_name,
                    "method": "baseline",
                    "test_loss": float(base_test_loss),
                    "test_acc": float(base_test_acc),
                    "extra_epochs": 0,
                },
                {
                    "model": model_name,
                    "method": "continue_only",
                    "test_loss": float(control_test_loss),
                    "test_acc": float(control_test_acc),
                    "extra_epochs": int(fair_control_extra_epochs if run_fair_control else 0),
                },
                {
                    "model": model_name,
                    "method": "compression",
                    "test_loss": float(quant_test_loss),
                    "test_acc": float(quant_test_acc),
                    "extra_epochs": int(finetune_epochs * 2),
                },
            ]
        )

    trend_fig_path = os.path.join(export_dir, "compression_weight_index_trend_multi_models.png")
    plot_multi_model_weight_index_trend(
        model_weight_values=weight_dist_map,
        model_index_values=index_dist_map,
        method_name="Deep Compression",
        index_label="Codebook Index",
        save_path=trend_fig_path,
        weight_bins=40,
        max_index_points=64,
        model_order=model_names,
    )
    print(f"Saved multi-model weight/index trend figure: {trend_fig_path}")

    weight_bar_fig_path = os.path.join(export_dir, "compression_weight_bar_multi_models.png")
    plot_multi_model_weight_bar_distribution(
        model_weight_values=weight_dist_map,
        method_name="Deep Compression",
        save_path=weight_bar_fig_path,
        weight_bins=30,
        model_order=model_names,
    )
    print(f"Saved multi-model weight bar figure: {weight_bar_fig_path}")

    summary_csv = os.path.join(export_dir, "compression_multi_summary.csv")
    summary_df = pd.DataFrame(multi_rows)
    summary_df.to_csv(summary_csv, index=False)

    edge_device_name = "Raspberry Pi 4 (2GB)"
    edge_memory_kb = 131072.0
    points_rows = []
    for _, r in summary_df.iterrows():
        points_rows.extend(
            [
                {"model": r["model"], "stage": "baseline", "storage_kb": float(r["original_storage_kb"]), "test_acc": float(r["baseline_test_acc"])},
                {"model": r["model"], "stage": "prune", "storage_kb": float(r["prune_storage_kb"]), "test_acc": float(r["prune_test_acc"])},
                {"model": r["model"], "stage": "quant", "storage_kb": float(r["quant_storage_kb"]), "test_acc": float(r["quant_test_acc"])},
                {"model": r["model"], "stage": "huffman", "storage_kb": float(r["compressed_huffman_storage_kb"]), "test_acc": float(r["quant_test_acc"])},
            ]
        )
    acc_storage_df = pd.DataFrame(points_rows)
    acc_storage_fig = os.path.join(export_dir, "compression_acc_storage_edge_baseline.png")
    plot_acc_storage_with_edge_baseline(
        points_df=acc_storage_df,
        method_name="Deep Compression",
        edge_device_name=edge_device_name,
        edge_memory_kb=edge_memory_kb,
        macro_compression_ratio=0.20,
        save_path=acc_storage_fig,
        model_order=model_names,
        stage_order=["baseline", "prune", "quant", "huffman"],
    )
    print(f"Saved acc-storage edge baseline figure: {acc_storage_fig}")

    fair_all_csv = os.path.join(export_dir, "fair_compare_summary_multi_models.csv")
    pd.DataFrame(fair_rows_all).to_csv(fair_all_csv, index=False)
    print(f"\nSaved multi-model compression summary: {summary_csv}")
    print(f"Saved multi-model fair compare summary: {fair_all_csv}")

    return summary_df
