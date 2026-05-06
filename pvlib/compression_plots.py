from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import torch
from sklearn.isotonic import IsotonicRegression

from pvlib.plotting import plot_confusion_matrix, set_academic_plot_style


def plot_storage_breakdown(df: pd.DataFrame) -> None:
    labels = df.index.tolist()
    values = df["storage_kb"].tolist()
    plt.figure(figsize=(8, 6))
    plt.bar(labels, values, color=["skyblue", "orange", "green", "slateblue"])
    plt.ylabel("Storage (KB)")
    plt.title("Model Storage Comparison")
    for i, v in enumerate(values):
        plt.text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=11)
    plt.show()


def plot_confusion(
    model,
    loader,
    classes,
    device,
    max_classes: Optional[int] = None,
    normalize: bool = True,
    title: str = "Confusion Matrix",
) -> None:
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels_idx = labels.argmax(dim=1).cpu().numpy()
            outputs = model(inputs)
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels_idx)

    plot_confusion_matrix(
        y_true=np.asarray(all_labels),
        y_pred=np.asarray(all_preds),
        classes=list(classes),
        title=title,
        max_classes=max_classes,
        normalize=normalize,
    )


def plot_quant_centers(quantized_dict: Dict[str, Dict[str, np.ndarray]]) -> None:
    centers_all = []
    for qinfo in quantized_dict.values():
        centers_all.extend(qinfo["centers"])
    plt.figure(figsize=(8, 4))
    plt.hist(centers_all, bins=50, color="slateblue")
    plt.title("Distribution of Quantization Centers")
    plt.xlabel("Center Value")
    plt.ylabel("Frequency")
    plt.show()


def plot_weight_index_bar_distribution(
    weight_values: np.ndarray,
    index_values: np.ndarray,
    model_name: str,
    method_name: str,
    index_label: str,
    save_path: Optional[str] = None,
    weight_bins: int = 40,
    max_index_bars: int = 48,
    show_value_labels: bool = False,
) -> None:
    if weight_values.size == 0:
        raise ValueError("weight_values is empty")
    if index_values.size == 0:
        raise ValueError("index_values is empty")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    weight_hist, weight_edges = np.histogram(weight_values, bins=weight_bins)
    weight_centers = (weight_edges[:-1] + weight_edges[1:]) / 2.0
    weight_width = (weight_edges[1] - weight_edges[0]) * 0.9
    bars_w = axes[0].bar(weight_centers, weight_hist, width=weight_width, color="tab:blue", edgecolor="white")
    axes[0].set_title(f"{model_name}: Compressed Weight Distribution")
    axes[0].set_xlabel("Weight Value")
    axes[0].set_ylabel("Count")

    uniq_idx, idx_counts = np.unique(index_values.astype(np.int64, copy=False), return_counts=True)
    order = np.argsort(idx_counts)[::-1]
    uniq_idx = uniq_idx[order]
    idx_counts = idx_counts[order]
    if uniq_idx.size > max_index_bars:
        uniq_idx = uniq_idx[:max_index_bars]
        idx_counts = idx_counts[:max_index_bars]
    order_by_index = np.argsort(uniq_idx)
    uniq_idx = uniq_idx[order_by_index]
    idx_counts = idx_counts[order_by_index]

    x = np.arange(len(uniq_idx))
    bars_i = axes[1].bar(x, idx_counts, color="tab:orange")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([str(i) for i in uniq_idx], rotation=70, fontsize=8)
    axes[1].set_title(f"{model_name}: {index_label} Distribution")
    axes[1].set_xlabel(index_label)
    axes[1].set_ylabel("Count")

    if show_value_labels:
        for bar in bars_w:
            h = bar.get_height()
            if h > 0:
                axes[0].text(
                    bar.get_x() + bar.get_width() / 2,
                    h + max(0.01 * h, 1.0),
                    f"{int(h)}",
                    ha="center",
                    va="bottom",
                    fontsize=6,
                    rotation=90,
                )
        for bar in bars_i:
            h = bar.get_height()
            if h > 0:
                axes[1].text(
                    bar.get_x() + bar.get_width() / 2,
                    h + max(0.01 * h, 1.0),
                    f"{int(h)}",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    rotation=90,
                )

    plt.suptitle(f"{method_name} Weight-Index Distribution - {model_name}", y=1.02)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
    plt.show()


def plot_multi_model_weight_index_trend(
    model_weight_values: Dict[str, np.ndarray],
    model_index_values: Dict[str, np.ndarray],
    method_name: str,
    index_label: str,
    save_path: Optional[str] = None,
    weight_bins: int = 40,
    max_index_points: int = 64,
    model_order: Optional[List[str]] = None,
) -> None:
    if not model_weight_values or not model_index_values:
        raise ValueError("model_weight_values/model_index_values cannot be empty")

    if model_order is None:
        model_order = [m for m in model_weight_values.keys() if m in model_index_values]
    else:
        model_order = [m for m in model_order if m in model_weight_values and m in model_index_values]

    if not model_order:
        raise ValueError("No overlapped models between weight/index inputs")

    marker_cycle = ["o", "^", "s", "D", "v", "P"]
    marker_map = {m: marker_cycle[i % len(marker_cycle)] for i, m in enumerate(model_order)}

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    all_weights = [np.asarray(model_weight_values[m]).ravel() for m in model_order if np.asarray(model_weight_values[m]).size > 0]
    if not all_weights:
        raise ValueError("All model weight arrays are empty")
    all_weights_concat = np.concatenate(all_weights)
    w_min, w_max = float(np.min(all_weights_concat)), float(np.max(all_weights_concat))
    if abs(w_max - w_min) < 1e-12:
        w_max = w_min + 1e-6
    w_edges = np.linspace(w_min, w_max, weight_bins + 1)
    w_centers = (w_edges[:-1] + w_edges[1:]) / 2.0

    for m in model_order:
        w = np.asarray(model_weight_values[m]).ravel()
        if w.size == 0:
            continue
        w_hist, _ = np.histogram(w, bins=w_edges)
        axes[0].plot(w_centers, w_hist, linewidth=2, label=m)
        axes[0].scatter(w_centers[-1], w_hist[-1], marker=marker_map[m], s=80, zorder=3)

    axes[0].set_title(f"{method_name}: Compressed Weight Trend")
    axes[0].set_xlabel("Weight Value")
    axes[0].set_ylabel("Count")
    axes[0].legend()

    idx_freq_total: Dict[int, int] = {}
    for m in model_order:
        idx = np.asarray(model_index_values[m]).astype(np.int64, copy=False).ravel()
        if idx.size == 0:
            continue
        uniq, cnt = np.unique(idx, return_counts=True)
        for u, c in zip(uniq.tolist(), cnt.tolist()):
            idx_freq_total[int(u)] = idx_freq_total.get(int(u), 0) + int(c)

    if not idx_freq_total:
        raise ValueError("All model index arrays are empty")

    top_items = sorted(idx_freq_total.items(), key=lambda kv: kv[1], reverse=True)[:max_index_points]
    selected_idx = sorted([k for k, _ in top_items])

    x = np.arange(len(selected_idx))
    for m in model_order:
        idx = np.asarray(model_index_values[m]).astype(np.int64, copy=False).ravel()
        if idx.size == 0:
            continue
        uniq, cnt = np.unique(idx, return_counts=True)
        freq_map = {int(u): int(c) for u, c in zip(uniq.tolist(), cnt.tolist())}
        y = [freq_map.get(i, 0) for i in selected_idx]
        axes[1].plot(x, y, linewidth=2, label=m)
        axes[1].scatter(x[-1], y[-1], marker=marker_map[m], s=80, zorder=3)

    axes[1].set_xticks(x)
    axes[1].set_xticklabels([str(i) for i in selected_idx], rotation=70, fontsize=8)
    axes[1].set_title(f"{method_name}: {index_label} Trend")
    axes[1].set_xlabel(index_label)
    axes[1].set_ylabel("Count")
    axes[1].legend()

    plt.suptitle(f"{method_name} Multi-model Weight/Index Trend", y=1.02)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
    plt.show()


def plot_multi_model_weight_bar_distribution(
    model_weight_values: Dict[str, np.ndarray],
    method_name: str,
    save_path: Optional[str] = None,
    weight_bins: int = 30,
    model_order: Optional[List[str]] = None,
) -> None:
    if not model_weight_values:
        raise ValueError("model_weight_values cannot be empty")

    if model_order is None:
        model_order = list(model_weight_values.keys())
    else:
        model_order = [m for m in model_order if m in model_weight_values]

    if not model_order:
        raise ValueError("No available models in model_weight_values")

    all_weights = [np.asarray(model_weight_values[m]).ravel() for m in model_order if np.asarray(model_weight_values[m]).size > 0]
    if not all_weights:
        raise ValueError("All model weight arrays are empty")

    all_weights_concat = np.concatenate(all_weights)
    w_min, w_max = float(np.min(all_weights_concat)), float(np.max(all_weights_concat))
    if abs(w_max - w_min) < 1e-12:
        w_max = w_min + 1e-6

    w_edges = np.linspace(w_min, w_max, weight_bins + 1)
    w_centers = (w_edges[:-1] + w_edges[1:]) / 2.0
    x = np.arange(weight_bins)

    fig, ax = plt.subplots(figsize=(13, 5))
    colors = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]
    bw = 0.82 / max(len(model_order), 1)

    for i, m in enumerate(model_order):
        w = np.asarray(model_weight_values[m]).ravel()
        if w.size == 0:
            continue
        hist, _ = np.histogram(w, bins=w_edges)
        offset = (i - (len(model_order) - 1) / 2.0) * bw
        ax.bar(x + offset, hist, width=bw, color=colors[i % len(colors)], alpha=0.9, label=m)

    tick_step = max(1, weight_bins // 10)
    tick_idx = x[::tick_step]
    tick_labels = [f"{w_centers[idx]:.3f}" for idx in tick_idx]
    ax.set_xticks(tick_idx)
    ax.set_xticklabels(tick_labels, rotation=35)
    ax.set_xlabel("Weight Value (Bin Center)")
    ax.set_ylabel("Count")
    ax.set_title(f"{method_name}: Multi-model Compressed Weight Distribution")
    ax.legend(title="Model")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
    plt.show()


def plot_acc_storage_with_edge_baseline(
    points_df: pd.DataFrame,
    method_name: str,
    edge_device_name: str = "Raspberry Pi 4 (2GB)",
    edge_memory_kb: float = 131072.0,
    macro_compression_ratio: Optional[float] = None,
    save_path: Optional[str] = None,
    model_order: Optional[List[str]] = None,
    stage_order: Optional[List[str]] = None,
    show_deployable_region: bool = True,
) -> None:
    required = {"model", "stage", "storage_kb", "test_acc"}
    missing = [c for c in required if c not in points_df.columns]
    if missing:
        raise ValueError(f"points_df is missing required columns: {missing}")

    df = points_df.copy()
    df = df.dropna(subset=["model", "stage", "storage_kb", "test_acc"])
    if df.empty:
        raise ValueError("points_df has no valid rows")

    if model_order is None:
        model_order = list(df["model"].drop_duplicates())
    else:
        model_order = [m for m in model_order if m in set(df["model"].unique())]

    if not model_order:
        raise ValueError("No available models after filtering")

    if stage_order is None:
        stage_order = list(df["stage"].drop_duplicates())

    stage_rank = {s: i for i, s in enumerate(stage_order)}
    df["_stage_rank"] = df["stage"].map(lambda s: stage_rank.get(s, 10**9))

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown"]
    markers = ["o", "^", "s", "D", "v", "P"]

    plotted_any = False
    for i, model_name in enumerate(model_order):
        mdf = df[df["model"] == model_name].sort_values("_stage_rank")
        if mdf.empty:
            continue
        x = mdf["storage_kb"].astype(float).to_numpy()
        y = mdf["test_acc"].astype(float).to_numpy()
        if x.size == 0:
            continue

        ax.plot(
            x,
            y,
            linewidth=2.0,
            marker=markers[i % len(markers)],
            markersize=7,
            color=colors[i % len(colors)],
            label=model_name,
        )
        plotted_any = True

        for j in range(len(x) - 1):
            ax.annotate(
                "",
                xy=(x[j + 1], y[j + 1]),
                xytext=(x[j], y[j]),
                arrowprops={
                    "arrowstyle": "->",
                    "color": colors[i % len(colors)],
                    "lw": 1.2,
                    "alpha": 0.75,
                },
                zorder=2,
            )

        for j, (xi, yi, st) in enumerate(zip(x.tolist(), y.tolist(), mdf["stage"].astype(str).tolist())):
            stage_text = st
            if macro_compression_ratio is not None and j > 0:
                stage_text = f"{st}\n{macro_compression_ratio:.0%} macro"
            ax.text(xi, yi + 0.006, stage_text, fontsize=8, ha="center", va="bottom")

    if not plotted_any:
        raise ValueError("No model curves could be plotted")

    ax.axvline(edge_memory_kb, linestyle="--", linewidth=2, color="black", alpha=0.8)

    if show_deployable_region:
        ax.axvspan(0.0, edge_memory_kb, color="tab:green", alpha=0.12, zorder=0)
        ax.text(
            edge_memory_kb * 0.5,
            0.985,
            "Deployable zone",
            ha="center",
            va="top",
            fontsize=9,
            color="tab:green",
        )

    ax.text(
        edge_memory_kb,
        0.02,
        f"{edge_device_name} memory budget ({edge_memory_kb / 1024.0:.1f} MB)",
        rotation=90,
        va="bottom",
        ha="right",
        fontsize=9,
    )

    x_vals = df["storage_kb"].astype(float).to_numpy()
    x_min_data = float(np.min(x_vals))
    x_max_data = float(np.max(x_vals))
    x_left = min(x_min_data, edge_memory_kb)
    x_right = max(x_max_data, edge_memory_kb)
    if x_right <= 0:
        x_right = 1.0
    ax.set_xlim(max(0.0, x_left * 0.90), x_right * 1.08)

    y_vals = df["test_acc"].astype(float).to_numpy()
    y_min = max(0.0, float(np.min(y_vals)) - 0.06)
    y_max = min(1.0, float(np.max(y_vals)) + 0.06)
    if y_max - y_min < 0.12:
        mid = (y_max + y_min) / 2.0
        y_min = max(0.0, mid - 0.06)
        y_max = min(1.0, mid + 0.06)
    ax.set_ylim(y_min, y_max)

    ax.set_xlabel("Storage (KB)")
    ax.set_ylabel("Test Accuracy")
    if macro_compression_ratio is None:
        title_suffix = "with Edge Memory Baseline"
    else:
        title_suffix = f"with Edge Memory Baseline | Macro Compression {macro_compression_ratio:.0%}"
    ax.set_title(f"{method_name}: Accuracy-Storage Trend {title_suffix}")
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(title="Model", loc="best")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
    plt.show()


def plot_macro_compression_tradeoff(
    points_df: pd.DataFrame,
    method_name: str,
    edge_device_name: str = "Raspberry Pi 4 (2GB)",
    edge_memory_kb: float = 131072.0,
    save_path: Optional[str] = None,
    model_order: Optional[List[str]] = None,
    show_deployable_region: bool = True,
    smooth_method: Optional[str] = "moving",
    smooth_window: int = 3,
    even_x_spacing: bool = False,
) -> pd.DataFrame:
    required = {"model", "macro_compression_ratio", "test_acc", "storage_kb"}
    missing = [c for c in required if c not in points_df.columns]
    if missing:
        raise ValueError(f"points_df is missing required columns: {missing}")

    set_academic_plot_style()

    df = points_df.copy()
    df = df.dropna(subset=["model", "macro_compression_ratio", "test_acc", "storage_kb"])
    if df.empty:
        raise ValueError("points_df has no valid rows")

    df["macro_compression_ratio"] = df["macro_compression_ratio"].astype(float)
    df["test_acc"] = df["test_acc"].astype(float)
    df["storage_kb"] = df["storage_kb"].astype(float)
    df["deployable"] = df["storage_kb"] <= float(edge_memory_kb)

    if {"baseline_test_acc", "baseline_storage_kb"}.issubset(df.columns):
        baseline_rows = []
        for model_name, mdf in df.groupby("model", dropna=False):
            has_zero = (mdf["macro_compression_ratio"].astype(float) <= 1e-6).any()
            if has_zero:
                continue
            base_acc = float(mdf["baseline_test_acc"].iloc[0])
            base_storage = float(mdf["baseline_storage_kb"].iloc[0])
            baseline_rows.append(
                {
                    "model": model_name,
                    "macro_compression_ratio": 0.0,
                    "test_acc": base_acc,
                    "storage_kb": base_storage,
                }
            )
        if baseline_rows:
            df = pd.concat([df, pd.DataFrame(baseline_rows)], ignore_index=True)
            df["deployable"] = df["storage_kb"] <= float(edge_memory_kb)

    if model_order is None:
        model_order = list(df["model"].drop_duplicates())
    else:
        model_order = [m for m in model_order if m in set(df["model"].unique())]
    if not model_order:
        raise ValueError("No available models after filtering")

    x_map = None
    x_tick_positions = None
    x_tick_labels = None
    if even_x_spacing:
        unique_x = np.sort(df["macro_compression_ratio"].astype(float).unique())
        if unique_x.size > 1:
            x_positions = np.linspace(0.0, 1.0, unique_x.size)
            x_map = {float(xv): float(xp) for xv, xp in zip(unique_x.tolist(), x_positions.tolist())}
            max_ticks = 7
            if unique_x.size <= max_ticks:
                tick_idx = np.arange(unique_x.size)
            else:
                tick_idx = np.linspace(0, unique_x.size - 1, max_ticks).round().astype(int)
            x_tick_positions = x_positions[tick_idx]
            x_tick_labels = [f"{unique_x[i]:.0%}" for i in tick_idx]

    fig, ax = plt.subplots(figsize=(10.5, 6))
    colors = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown"]
    markers = ["o", "^", "s", "D", "v", "P"]

    def _smooth_moving_average(values: np.ndarray, window: int) -> np.ndarray:
        if window <= 1 or values.size <= 2:
            return values
        w = int(window)
        if w % 2 == 0:
            w += 1
        pad = w // 2
        padded = np.pad(values, (pad, pad), mode="edge")
        kernel = np.ones(w, dtype=np.float64) / float(w)
        return np.convolve(padded, kernel, mode="valid")

    summary_rows: List[Dict[str, object]] = []
    for i, model_name in enumerate(model_order):
        mdf = df[df["model"] == model_name].sort_values("macro_compression_ratio")
        if mdf.empty:
            continue

        x_real = mdf["macro_compression_ratio"].to_numpy(dtype=float)
        if x_map is not None:
            x = np.array([x_map.get(float(v), float(v)) for v in x_real], dtype=float)
        else:
            x = x_real
        y = mdf["test_acc"].to_numpy(dtype=float)
        dep = mdf["deployable"].to_numpy(dtype=bool)
        st = mdf["storage_kb"].to_numpy(dtype=float)

        y_line = y
        if smooth_method is not None:
            method = str(smooth_method).lower()
            if method in {"moving", "ma", "moving_average"}:
                y_line = _smooth_moving_average(y, smooth_window)
            elif method in {"isotonic", "iso", "isotonic_decreasing"}:
                iso = IsotonicRegression(increasing=False, out_of_bounds="clip")
                y_line = iso.fit_transform(x, y)
            else:
                raise ValueError(f"Unsupported smooth_method: {smooth_method}")

        ax.plot(
            x,
            y_line,
            linewidth=2.0,
            color=colors[i % len(colors)],
            label=model_name,
            zorder=3,
        )

        deploy_idx = np.flatnonzero(dep)
        nondeploy_idx = np.flatnonzero(~dep)
        if nondeploy_idx.size > 0:
            ax.scatter(
                x[nondeploy_idx],
                y_line[nondeploy_idx],
                s=55,
                marker=markers[i % len(markers)],
                facecolors="white",
                edgecolors=colors[i % len(colors)],
                linewidths=1.5,
                zorder=4,
            )
        if deploy_idx.size > 0:
            ax.scatter(
                x[deploy_idx],
                y_line[deploy_idx],
                s=65,
                marker=markers[i % len(markers)],
                facecolors=colors[i % len(colors)],
                edgecolors="black",
                linewidths=0.8,
                zorder=5,
                label=None,
            )

        for j in range(len(x) - 1):
            ax.annotate(
                "",
                xy=(x[j + 1], y_line[j + 1]),
                xytext=(x[j], y_line[j]),
                arrowprops={
                    "arrowstyle": "->",
                    "color": colors[i % len(colors)],
                    "lw": 1.0,
                    "alpha": 0.7,
                },
                zorder=2,
            )

        first_deployable_ratio = None
        deploy_idx_nonzero = np.flatnonzero(dep & (x_real > 1e-6))
        if deploy_idx_nonzero.size > 0:
            first_deployable_ratio = float(x_real[deploy_idx_nonzero[0]])
            first_deployable_pos = float(x[deploy_idx_nonzero[0]])
            ax.axvline(first_deployable_pos, linestyle=":", linewidth=1.2, color=colors[i % len(colors)], alpha=0.75)
            ax.text(
                first_deployable_pos,
                min(1.0, float(np.max(y_line)) + 0.02),
                f"first deployable\n{first_deployable_ratio:.0%}",
                fontsize=8,
                ha="left",
                va="top",
                color=colors[i % len(colors)],
            )

        summary_rows.append(
            {
                "model": model_name,
                "first_deployable_macro_compression_ratio": first_deployable_ratio,
                "min_storage_kb": float(np.min(st)),
                "max_storage_kb": float(np.max(st)),
                "deployable_points": int(deploy_idx.size),
                "total_points": int(x.size),
            }
        )

    if show_deployable_region:
        ax.text(
            0.99,
            0.985,
            f"filled markers = deployable (storage <= {edge_device_name})",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=9,
            color="tab:green",
        )

    ax.set_xlabel("Macro Compression Rate")
    ax.set_ylabel("Test Accuracy")
    x_min = float(df["macro_compression_ratio"].min())
    x_max = float(df["macro_compression_ratio"].max())
    x_span = max(1e-6, x_max - x_min)
    x_pad = max(0.02, x_span * 0.12)
    x_left = 0.0
    x_right = min(1.0, x_max + x_pad)
    if x_right - x_left < 0.08:
        mid = (x_left + x_right) / 2.0
        x_left = max(0.0, mid - 0.04)
        x_right = min(1.0, mid + 0.04)
    ax.set_xlim(x_left, x_right)
    y_min_raw = float(df["test_acc"].min())
    y_max_raw = float(df["test_acc"].max())
    y_span = max(1e-6, y_max_raw - y_min_raw)
    y_pad = max(0.0015, y_span * 0.02)
    ax.set_ylim(max(0.0, y_min_raw - y_pad), min(1.0, y_max_raw + y_pad))
    if x_tick_positions is not None and x_tick_labels is not None:
        ax.set_xticks(x_tick_positions)
        ax.set_xticklabels(x_tick_labels)
    else:
        ax.xaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.yaxis.set_major_locator(mticker.MultipleLocator(0.005))
    ax.set_title(f"{method_name}: Accuracy vs Macro Compression Ratio")
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(title="Model", loc="best")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
    plt.show()

    return pd.DataFrame(summary_rows)


def plot_finetune_compare(prune_accs: List[float], quant_accs: List[float]) -> None:
    if not prune_accs or not quant_accs:
        return
    epochs = list(range(1, len(prune_accs) + 1))
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, prune_accs, "-o", label="Prune Finetune")
    plt.plot(epochs, quant_accs, "-o", label="Quantization Finetune")
    plt.xlabel("Epoch")
    plt.ylabel("Validation Accuracy")
    plt.title("Pruning vs Quantization Finetune")
    plt.ylim(0, 1)
    plt.legend()
    plt.show()
