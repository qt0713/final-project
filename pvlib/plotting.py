from typing import List, Optional

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix


def set_academic_plot_style(
    font_scale: float = 1.0,
    figure_dpi: int = 140,
    save_dpi: int = 300,
) -> None:
    """Apply a publication-friendly Matplotlib style globally."""
    mpl.style.use("classic")
    base_font = 11.0 * font_scale
    mpl.rcParams.update(
        {
            "figure.dpi": figure_dpi,
            "savefig.dpi": save_dpi,
            "savefig.bbox": "tight",
            "figure.figsize": (7.0, 4.8),
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.titlesize": base_font + 1,
            "axes.labelsize": base_font,
            "axes.titleweight": "semibold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.9,
            "axes.edgecolor": "#2b2b2b",
            "axes.grid": True,
            "grid.color": "#d9d9d9",
            "grid.linestyle": "-",
            "grid.linewidth": 0.8,
            "grid.alpha": 0.9,
            "axes.axisbelow": True,
            "xtick.labelsize": base_font - 1,
            "ytick.labelsize": base_font - 1,
            "xtick.major.size": 3.5,
            "ytick.major.size": 3.5,
            "legend.frameon": True,
            "legend.framealpha": 0.9,
            "legend.edgecolor": "#cfcfcf",
            "legend.fontsize": base_font - 1,
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif", "STIXGeneral"],
            "mathtext.fontset": "stix",
            "image.cmap": "viridis",
            "axes.prop_cycle": mpl.cycler(
                color=[
                    "#1f4e79",
                    "#2a9d8f",
                    "#e76f51",
                    "#6c757d",
                    "#b08968",
                    "#5e60ce",
                ]
            ),
        }
    )


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: List[str],
    title: str = "Confusion Matrix",
    max_classes: Optional[int] = None,
    normalize: bool = True,
) -> None:
    """Render a confusion matrix with optional top-k hard-class selection."""
    cm = confusion_matrix(y_true, y_pred)
    display_labels = list(classes)

    if max_classes is not None and max_classes > 0 and len(classes) > max_classes:
        row_sum = cm.sum(axis=1)
        diag = np.diag(cm)
        recall = np.divide(diag, row_sum, out=np.zeros_like(diag, dtype=float), where=row_sum > 0)
        hard_idx = np.argsort(recall)[:max_classes]
        hard_idx = np.sort(hard_idx)
        cm = cm[np.ix_(hard_idx, hard_idx)]
        display_labels = [classes[i] for i in hard_idx]
        title = f"{title} (Top {max_classes} Hard Classes)"

    if normalize:
        row_sum = cm.sum(axis=1, keepdims=True)
        cm = np.divide(cm, row_sum, out=np.zeros_like(cm, dtype=float), where=row_sum > 0)

    fig_size = 8 if len(display_labels) <= 12 else 10
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=display_labels)
    disp.plot(
        cmap="Blues",
        ax=ax,
        xticks_rotation=90,
        colorbar=False,
        values_format=(".2f" if normalize else "d"),
    )
    ax.set_title(title)
    plt.tight_layout()
    plt.show()
