import os
import re
from typing import List, Optional

import matplotlib.pyplot as plt
import pandas as pd

import pvlib.compression as compression_mod


def plot_macro_tradeoff_from_csv(
    sweep_csv: str,
    out_png: str,
    method_name: str,
    edge_device_name: str,
    edge_memory_kb: float,
    model_order=None,
    smooth_method: str = "isotonic",
    even_x_spacing: bool = True,
    smooth_window: int | None = None,
    summary_csv: str | None = None,
    missing_msg: str | None = None,
    reload_module: bool = True,
) -> pd.DataFrame | None:
    if not os.path.exists(sweep_csv):
        msg = missing_msg or f"Missing sweep CSV: {sweep_csv}. Please run the macro sweep cell first."
        print(msg)
        return None

    if reload_module:
        mod = __import__("importlib").reload(compression_mod)
        plot_fn = mod.plot_macro_compression_tradeoff
    else:
        plot_fn = compression_mod.plot_macro_compression_tradeoff

    sweep_df = pd.read_csv(sweep_csv)
    summary_df = plot_fn(
        points_df=sweep_df,
        method_name=method_name,
        edge_device_name=edge_device_name,
        edge_memory_kb=edge_memory_kb,
        save_path=out_png,
        model_order=model_order,
        smooth_method=smooth_method,
        even_x_spacing=even_x_spacing,
        smooth_window=smooth_window,
    )
    if summary_csv is not None:
        summary_df.to_csv(summary_csv, index=False)
        print(f"Saved macro compression summary CSV: {summary_csv}")
    print(f"Saved plot: {out_png}")
    return summary_df


def plot_fair_multi_summary(
    fair_multi_csv: str,
    fair_multi_png: str,
    model_order: Optional[List[str]] = None,
    method_order: Optional[List[str]] = None,
) -> pd.DataFrame:
    if not os.path.exists(fair_multi_csv):
        raise FileNotFoundError(f"Missing required file: {fair_multi_csv}")

    df = pd.read_csv(fair_multi_csv)
    required_cols = ["model", "method", "test_acc", "test_loss"]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise KeyError(f"Missing columns: {missing_cols}. Current columns: {list(df.columns)}")

    if model_order is None:
        model_order = ["resnet50", "inception_resnet_v2", "mobilenet"]
    if method_order is None:
        method_order = ["baseline", "continue_only", "compression"]

    df = df[df["model"].isin(model_order) & df["method"].isin(method_order)].copy()
    if df.empty:
        raise ValueError("No data available for plotting.")

    df["model"] = pd.Categorical(df["model"], categories=model_order, ordered=True)
    df["method"] = pd.Categorical(df["method"], categories=method_order, ordered=True)
    df = df.sort_values(["model", "method"]).reset_index(drop=True)

    acc_pivot = df.pivot(index="model", columns="method", values="test_acc")
    loss_pivot = df.pivot(index="model", columns="method", values="test_loss")

    x = list(range(len(model_order)))
    bw = 0.24
    offsets = {"baseline": -bw, "continue_only": 0.0, "compression": bw}
    colors = {"baseline": "tab:gray", "continue_only": "tab:orange", "compression": "tab:blue"}

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for mt in method_order:
        vals = [float(acc_pivot.loc[m, mt]) for m in model_order]
        bars = axes[0].bar([i + offsets[mt] for i in x], vals, width=bw, label=mt, color=colors[mt])
        for b in bars:
            h = b.get_height()
            axes[0].text(b.get_x() + b.get_width() / 2, h + 0.01, f"{h:.3f}", ha="center", va="bottom", fontsize=8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(model_order)
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("Accuracy")
    axes[0].set_title("Fair Comparison Across Models: Test Accuracy")
    axes[0].legend(title="Method")

    for mt in method_order:
        vals = [float(loss_pivot.loc[m, mt]) for m in model_order]
        bars = axes[1].bar([i + offsets[mt] for i in x], vals, width=bw, label=mt, color=colors[mt])
        for b in bars:
            h = b.get_height()
            axes[1].text(b.get_x() + b.get_width() / 2, h + max(0.01 * h, 0.01), f"{h:.3f}", ha="center", va="bottom", fontsize=8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(model_order)
    axes[1].set_ylabel("Loss")
    axes[1].set_title("Fair Comparison Across Models: Test Loss")
    axes[1].legend(title="Method")

    plt.suptitle("Multi-model Fair Control Summary", y=1.02)
    plt.tight_layout()
    plt.savefig(fair_multi_png, dpi=300)
    plt.show()

    print(df[["model", "method", "test_acc", "test_loss", "extra_epochs"]])
    print(f"Saved multi-model fair comparison figure: {fair_multi_png}")
    return df


def plot_fair_multi_delta(
    fair_multi_csv: str,
    multi_delta_csv: str,
    multi_delta_png: str,
    model_order: Optional[List[str]] = None,
) -> pd.DataFrame:
    if not os.path.exists(fair_multi_csv):
        raise FileNotFoundError(f"Missing required file: {fair_multi_csv}")

    df = pd.read_csv(fair_multi_csv)
    required_cols = ["model", "method", "test_acc", "test_loss"]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise KeyError(f"Missing columns: {missing_cols}. Current columns: {list(df.columns)}")

    if model_order is None:
        model_order = ["resnet50", "inception_resnet_v2", "mobilenet"]
    method_order = ["baseline", "continue_only", "compression"]
    df = df[df["model"].isin(model_order) & df["method"].isin(method_order)].copy()

    if df.empty:
        raise ValueError("No data available for delta plot.")

    delta_rows = []
    for m in model_order:
        d = df[df["model"] == m].copy()
        rec = {row["method"]: row for _, row in d.iterrows()}
        for key in method_order:
            if key not in rec:
                raise KeyError(f"Model {m} is missing method {key}.")

        b = rec["baseline"]
        c = rec["continue_only"]
        q = rec["compression"]

        delta_rows.append(
            {
                "model": m,
                "stage": "continue_only - baseline",
                "delta_acc": float(c["test_acc"] - b["test_acc"]),
                "delta_loss": float(c["test_loss"] - b["test_loss"]),
            }
        )
        delta_rows.append(
            {
                "model": m,
                "stage": "compression - continue_only",
                "delta_acc": float(q["test_acc"] - c["test_acc"]),
                "delta_loss": float(q["test_loss"] - c["test_loss"]),
            }
        )

    delta_df = pd.DataFrame(delta_rows)
    delta_df.to_csv(multi_delta_csv, index=False)

    stage_order = ["continue_only - baseline", "compression - continue_only"]
    colors = {"continue_only - baseline": "tab:orange", "compression - continue_only": "tab:blue"}

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    x = list(range(len(model_order)))
    bw = 0.35
    offsets = {"continue_only - baseline": -bw / 2, "compression - continue_only": bw / 2}

    for st in stage_order:
        vals = [
            float(delta_df[(delta_df["model"] == m) & (delta_df["stage"] == st)]["delta_acc"].iloc[0])
            for m in model_order
        ]
        bars = axes[0].bar([i + offsets[st] for i in x], vals, width=bw, label=st, color=colors[st])
        for b in bars:
            h = b.get_height()
            off = 0.005 if h >= 0 else -0.005
            va = "bottom" if h >= 0 else "top"
            axes[0].text(b.get_x() + b.get_width() / 2, h + off, f"{h:+.3f}", ha="center", va=va, fontsize=8)
    axes[0].axhline(0, color="black", linewidth=1)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(model_order)
    axes[0].set_ylabel("Delta Accuracy")
    axes[0].set_title("Multi-model Gain Breakdown: Accuracy")
    axes[0].legend(title="Stage")

    for st in stage_order:
        vals = [
            float(delta_df[(delta_df["model"] == m) & (delta_df["stage"] == st)]["delta_loss"].iloc[0])
            for m in model_order
        ]
        bars = axes[1].bar([i + offsets[st] for i in x], vals, width=bw, label=st, color=colors[st])
        for b in bars:
            h = b.get_height()
            off = 0.005 if h >= 0 else -0.005
            va = "bottom" if h >= 0 else "top"
            axes[1].text(b.get_x() + b.get_width() / 2, h + off, f"{h:+.3f}", ha="center", va=va, fontsize=8)
    axes[1].axhline(0, color="black", linewidth=1)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(model_order)
    axes[1].set_ylabel("Delta Loss")
    axes[1].set_title("Multi-model Gain Breakdown: Loss")
    axes[1].legend(title="Stage")

    plt.suptitle("Where the Improvement Comes From (Across Models)", y=1.02)
    plt.tight_layout()
    plt.savefig(multi_delta_png, dpi=300)
    plt.show()

    print(delta_df)
    print(f"Saved multi-model delta CSV: {multi_delta_csv}")
    print(f"Saved multi-model delta figure: {multi_delta_png}")
    return delta_df


def plot_three_model_comparison(
    multi_summary_csv: str,
    compare_out_csv: str,
    compare_out_png: str,
    model_order: Optional[List[str]] = None,
) -> pd.DataFrame:
    if not os.path.exists(multi_summary_csv):
        raise FileNotFoundError(f"Missing required file: {multi_summary_csv}")

    compare_df = pd.read_csv(multi_summary_csv)
    compare_df.columns = [c.strip() for c in compare_df.columns]

    if "compressed_test_acc" not in compare_df.columns and "quant_test_acc" in compare_df.columns:
        compare_df["compressed_test_acc"] = compare_df["quant_test_acc"]
    if "compressed_test_loss" not in compare_df.columns and "quant_test_loss" in compare_df.columns:
        compare_df["compressed_test_loss"] = compare_df["quant_test_loss"]

    required_cols = [
        "model",
        "compressed_test_acc",
        "compressed_test_loss",
        "prune_finetune_global_sparsity",
        "compressed_huffman_storage_kb",
    ]
    missing_cols = [c for c in required_cols if c not in compare_df.columns]
    if missing_cols:
        raise KeyError(f"Missing columns: {missing_cols}. Current columns: {list(compare_df.columns)}")

    if model_order is None:
        model_order = ["resnet50", "inception_resnet_v2", "mobilenet"]
    compare_df = compare_df[compare_df["model"].isin(model_order)].copy()
    compare_df["model"] = pd.Categorical(compare_df["model"], categories=model_order, ordered=True)
    compare_df = compare_df.sort_values("model").reset_index(drop=True)

    if compare_df.empty:
        raise ValueError("No data available for three-model comparison.")

    compare_df = compare_df[required_cols]
    compare_df.to_csv(compare_out_csv, index=False)
    print(f"Saved comparison CSV: {compare_out_csv}")
    print(compare_df)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    x = compare_df["model"].astype(str).tolist()
    x_idx = list(range(len(x)))
    bw = 0.35

    bars_acc = axes[0].bar(
        [i - bw / 2 for i in x_idx],
        compare_df["compressed_test_acc"],
        width=bw,
        label="Compressed Test Acc",
        color="tab:blue",
    )
    bars_sp = axes[0].bar(
        [i + bw / 2 for i in x_idx],
        compare_df["prune_finetune_global_sparsity"],
        width=bw,
        label="Prune Finetune Sparsity",
        color="tab:orange",
    )
    axes[0].set_xticks(x_idx)
    axes[0].set_xticklabels(x)
    axes[0].set_ylabel("Score")
    axes[0].set_ylim(0, 1)
    axes[0].set_title("Accuracy and Sparsity")
    axes[0].legend()
    for b in bars_acc:
        h = b.get_height()
        axes[0].text(b.get_x() + b.get_width() / 2, h + 0.01, f"{h:.3f}", ha="center", va="bottom", fontsize=8)
    for b in bars_sp:
        h = b.get_height()
        axes[0].text(b.get_x() + b.get_width() / 2, h + 0.01, f"{h:.3f}", ha="center", va="bottom", fontsize=8)

    ax2 = axes[1]
    ax2b = ax2.twinx()
    bars_storage = ax2.bar(
        [i - bw / 2 for i in x_idx],
        compare_df["compressed_huffman_storage_kb"],
        width=bw,
        color="tab:blue",
        label="Compressed Storage (KB)",
    )
    bars_loss = ax2b.bar(
        [i + bw / 2 for i in x_idx],
        compare_df["compressed_test_loss"],
        width=bw,
        color="tab:red",
        label="Compressed Test Loss",
    )
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(x)
    ax2.set_ylabel("Storage (KB)", color="tab:blue")
    ax2.tick_params(axis="y", labelcolor="tab:blue")
    ax2.set_title("Storage and Loss")

    ax2b.set_ylabel("Loss", color="tab:red")
    ax2b.tick_params(axis="y", labelcolor="tab:red")

    for b in bars_storage:
        h = b.get_height()
        ax2.text(
            b.get_x() + b.get_width() / 2,
            h + max(0.01 * h, 0.5),
            f"{h:.1f}",
            ha="center",
            va="bottom",
            fontsize=8,
            color="tab:blue",
        )
    for b in bars_loss:
        h = b.get_height()
        ax2b.text(b.get_x() + b.get_width() / 2, h + 0.01, f"{h:.3f}", ha="center", va="bottom", fontsize=8, color="tab:red")

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2b.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="best")

    plt.suptitle("Compressed Model Comparison: ResNet50 vs InceptionResNetV2 vs MobileNet", y=1.02)
    plt.tight_layout()
    plt.savefig(compare_out_png, dpi=300)
    plt.show()
    print(f"Saved comparison figure: {compare_out_png}")
    return compare_df


def build_table4_style(
    table4_models: List[str],
    layer_stats_pattern: str,
    out_dir: str = "artifacts",
) -> pd.DataFrame | None:
    os.makedirs(out_dir, exist_ok=True)
    all_table4_rows = []

    def _layer_sort_key(layer_name: str):
        s = str(layer_name)
        if s.upper() == "TOTAL":
            return (10**9, s)
        nums = re.findall(r"\d+", s)
        if nums:
            return (int(nums[-1]), s)
        return (10**8, s)

    def _fmt_pct(v):
        return f"{float(v):.2f}%"

    def _fmt_x(v):
        return f"{float(v):.2f}x"

    for model_name in table4_models:
        src_csv = layer_stats_pattern.format(model=model_name)
        if not os.path.exists(src_csv):
            print(f"[WARN] Missing input CSV for {model_name}: {src_csv}")
            continue

        src_df = pd.read_csv(src_csv)
        required_cols = [
            "layer",
            "total_weights",
            "weight_percent_p",
            "weight_bits_pq",
            "index_bits_pq",
            "weight_bits_pqh",
            "index_bits_pqh",
            "compression_rate_pq",
            "compression_rate_pqh",
        ]
        missing_cols = [c for c in required_cols if c not in src_df.columns]
        if missing_cols:
            raise KeyError(f"{src_csv} missing columns: {missing_cols}. Current columns: {list(src_df.columns)}")

        work_df = src_df.copy()
        work_df["_sort_key"] = work_df["layer"].apply(_layer_sort_key)
        work_df = work_df.sort_values("_sort_key").drop(columns=["_sort_key"]).reset_index(drop=True)

        table4_df = pd.DataFrame(
            {
                "Layer": work_df["layer"].astype(str),
                "Num Weights": work_df["total_weights"].astype(int),
                "Weight Percent (P)": work_df["weight_percent_p"].map(_fmt_pct),
                "Weight Bits (P+Q)": work_df["weight_bits_pq"].round(2),
                "Index Bits (P+Q)": work_df["index_bits_pq"].round(2),
                "Weight Bits (P+Q+H)": work_df["weight_bits_pqh"].round(2),
                "Index Bits (P+Q+H)": work_df["index_bits_pqh"].round(2),
                "Compression Ratio (P+Q)": work_df["compression_rate_pq"].map(_fmt_x),
                "Compression Ratio (P+Q+H)": work_df["compression_rate_pqh"].map(_fmt_x),
            }
        )

        out_csv = os.path.join(out_dir, f"compression_table4_style_{model_name}.csv")
        table4_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
        print(f"[{model_name}] Saved table4-style CSV: {out_csv}")

        tmp = table4_df.copy()
        tmp.insert(0, "Model", model_name)
        all_table4_rows.append(tmp)

    if all_table4_rows:
        merged_df = pd.concat(all_table4_rows, ignore_index=True)
        merged_csv = os.path.join(out_dir, "compression_table4_style_all_models.csv")
        merged_df.to_csv(merged_csv, index=False, encoding="utf-8-sig")
        print(f"Saved merged table4-style CSV: {merged_csv}")
        return merged_df

    print("No table4-style CSV generated. Please run multi-model compression first.")
    return None
