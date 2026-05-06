import zlib
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
from sklearn.cluster import KMeans


def _safe_entropy_bits(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    uniq, counts = np.unique(values, return_counts=True)
    probs = counts.astype(np.float64) / float(counts.sum())
    probs = np.clip(probs, 1e-12, 1.0)
    return float(-np.sum(probs * np.log2(probs)))


def apply_conv_pruning(model: nn.Module, amount: float = 0.2) -> None:
    for _, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            prune.l1_unstructured(module, name="weight", amount=amount)
            prune.remove(module, "weight")


def collect_conv_zero_masks(model: nn.Module) -> Dict[str, torch.Tensor]:
    masks: Dict[str, torch.Tensor] = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            masks[name] = (module.weight.data != 0).to(module.weight.data.dtype)
    return masks


def apply_conv_zero_masks(model: nn.Module, masks: Dict[str, torch.Tensor]) -> None:
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d) and name in masks:
            module.weight.data.mul_(masks[name].to(module.weight.data.device))


def quantize_weights(weights: np.ndarray, n_clusters: int = 256) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    w_flat = weights.flatten().reshape(-1, 1)
    min_w, max_w = w_flat.min(), w_flat.max()
    init_centers = np.linspace(min_w, max_w, n_clusters).reshape(-1, 1)
    kmeans = KMeans(n_clusters=n_clusters, init=init_centers, n_init=1)
    labels = kmeans.fit_predict(w_flat)
    centers = kmeans.cluster_centers_.flatten()
    quantized = centers[labels].reshape(weights.shape)
    return quantized, centers, labels


def build_quantized_dict(model: nn.Module, n_clusters: int = 256) -> Dict[str, Dict[str, np.ndarray]]:
    result = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            w = module.weight.data.cpu().numpy()
            quantized_w, centers, labels = quantize_weights(w, n_clusters=n_clusters)
            result[name] = {
                "quantized_w": quantized_w,
                "centers": centers,
                "labels": labels,
            }
    return result


def load_quantized_weights(model: nn.Module, quantized_dict: Dict[str, Dict[str, np.ndarray]]) -> None:
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d) and name in quantized_dict:
            module.weight.data = torch.tensor(
                quantized_dict[name]["quantized_w"],
                dtype=module.weight.data.dtype,
                device=module.weight.data.device,
            )


def print_huffman_like_ratio(quantized_dict: Dict[str, Dict[str, np.ndarray]]) -> None:
    for name, qinfo in quantized_dict.items():
        indices = np.array(qinfo["labels"], dtype=np.uint8)
        compressed = zlib.compress(indices.tobytes())
        ratio = indices.nbytes / len(compressed)
        print(f"{name} compression ratio: {ratio:.2f}")


def collect_conv_sparsity(model: nn.Module) -> List[Dict[str, float]]:
    stats: List[Dict[str, float]] = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            w = module.weight.data.cpu().numpy()
            total = float(w.size)
            nonzero = float(np.count_nonzero(w))
            sparse = 1.0 - (nonzero / total)
            stats.append(
                {
                    "layer": name,
                    "nonzero": nonzero,
                    "total": total,
                    "sparsity": sparse,
                }
            )
    return stats


def summarize_conv_sparsity(stats: List[Dict[str, float]]) -> Dict[str, float]:
    if not stats:
        return {"nonzero": 0.0, "total": 0.0, "sparsity": 0.0}
    nonzero = float(sum(s["nonzero"] for s in stats))
    total = float(sum(s["total"] for s in stats))
    sparsity = 1.0 - (nonzero / total) if total > 0 else 0.0
    return {"nonzero": nonzero, "total": total, "sparsity": sparsity}


def finetune_model(
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    scheduler,
    num_epochs: int,
    train_one_epoch_fn,
    eval_model_fn,
    device,
    stage_name: str,
    conv_masks: Optional[Dict[str, torch.Tensor]] = None,
) -> List[float]:
    val_accs: List[float] = []
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        running_corrects = 0
        total = 0

        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            if conv_masks is not None:
                apply_conv_zero_masks(model, conv_masks)

            preds = outputs.argmax(dim=1)
            labels_idx = labels.argmax(dim=1)
            running_loss += loss.item() * inputs.size(0)
            running_corrects += (preds == labels_idx).sum().item()
            total += labels.size(0)

        train_loss = running_loss / total
        train_acc = running_corrects / total
        val_loss, val_acc = eval_model_fn(model, val_loader, criterion, device)
        val_accs.append(val_acc)
        print(
            f"[{stage_name}] Epoch {epoch + 1}/{num_epochs} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}"
        )
        scheduler.step()
    return val_accs


def compute_storage_breakdown(
    model: nn.Module,
    quantized_dict: Dict[str, Dict[str, np.ndarray]],
    original_model: Optional[nn.Module] = None,
    pruned_model: Optional[nn.Module] = None,
) -> pd.DataFrame:
    original_model = original_model if original_model is not None else model
    pruned_model = pruned_model if pruned_model is not None else model

    orig_total = 0.0
    pruned_total = 0.0

    for _, module in original_model.named_modules():
        if isinstance(module, nn.Conv2d):
            w = module.weight.data.cpu().numpy()
            orig_total += w.size * 4

    for _, module in pruned_model.named_modules():
        if isinstance(module, nn.Conv2d):
            w = module.weight.data.cpu().numpy()
            nonzero = np.count_nonzero(w)
            pruned_total += nonzero * 4

    quant_total = 0.0
    huffman_total = 0.0
    for qinfo in quantized_dict.values():
        labels = np.array(qinfo["labels"], dtype=np.uint8)
        centers = np.array(qinfo["centers"], dtype=np.float32)
        quant_total += labels.nbytes + centers.nbytes
        compressed = zlib.compress(labels.tobytes())
        huffman_total += len(compressed) + centers.nbytes

    storage_kb = [orig_total / 1024, pruned_total / 1024, quant_total / 1024, huffman_total / 1024]
    labels = ["original", "prune", "quantization", "huffman"]
    return pd.DataFrame({"storage_kb": storage_kb}, index=labels)


def compute_deep_compression_layer_stats(
    original_model: nn.Module,
    quantized_dict: Dict[str, Dict[str, np.ndarray]],
) -> pd.DataFrame:
    rows: List[Dict[str, float]] = []

    modules = dict(original_model.named_modules())
    for layer_name, qinfo in quantized_dict.items():
        if layer_name not in modules:
            continue
        module = modules[layer_name]
        if not isinstance(module, nn.Conv2d):
            continue

        w_orig = module.weight.detach().cpu().numpy().ravel()
        total_weights = int(w_orig.size)
        if total_weights <= 0:
            continue

        quantized_w = np.asarray(qinfo.get("quantized_w", []), dtype=np.float32).ravel()
        labels = np.asarray(qinfo.get("labels", []), dtype=np.int64).ravel()
        centers = np.asarray(qinfo.get("centers", []), dtype=np.float32).ravel()

        if quantized_w.size != total_weights or labels.size != total_weights:
            continue

        nz_mask = quantized_w != 0
        nz_idx = np.flatnonzero(nz_mask)
        nonzero_weights = int(nz_idx.size)
        weight_percent_p = float((nonzero_weights / total_weights) * 100.0)

        n_centers = max(int(centers.size), 1)
        weight_bits_per_pq = int(np.ceil(np.log2(n_centers))) if n_centers > 1 else 1
        index_bits_per_pq = int(np.ceil(np.log2(total_weights))) if total_weights > 1 else 1

        weight_bits_pq = float(nonzero_weights * weight_bits_per_pq)
        index_bits_pq = float(nonzero_weights * index_bits_per_pq)

        labels_nz = labels[nz_idx] if nonzero_weights > 0 else np.array([], dtype=np.int64)
        weight_bits_per_pqh = _safe_entropy_bits(labels_nz)

        if nonzero_weights <= 1:
            index_bits_per_pqh = 0.0
        else:
            deltas = np.diff(nz_idx)
            index_bits_per_pqh = _safe_entropy_bits(deltas.astype(np.int64))

        weight_bits_pqh = float(nonzero_weights * weight_bits_per_pqh)
        index_bits_pqh = float(nonzero_weights * index_bits_per_pqh)

        codebook_bits = float(centers.size * 32)
        original_bits = float(total_weights * 32)

        total_bits_pq = weight_bits_pq + index_bits_pq + codebook_bits
        total_bits_pqh = weight_bits_pqh + index_bits_pqh + codebook_bits

        compression_rate_pq = float(original_bits / max(total_bits_pq, 1e-9))
        compression_rate_pqh = float(original_bits / max(total_bits_pqh, 1e-9))

        rows.append(
            {
                "layer": layer_name,
                "total_weights": int(total_weights),
                "nonzero_weights": int(nonzero_weights),
                "weight_percent_p": float(weight_percent_p),
                "weight_bits_pq": float(weight_bits_pq),
                "index_bits_pq": float(index_bits_pq),
                "weight_bits_pqh": float(weight_bits_pqh),
                "index_bits_pqh": float(index_bits_pqh),
                "codebook_bits": float(codebook_bits),
                "total_bits_original": float(original_bits),
                "total_bits_pq": float(total_bits_pq),
                "total_bits_pqh": float(total_bits_pqh),
                "compression_rate_pq": float(compression_rate_pq),
                "compression_rate_pqh": float(compression_rate_pqh),
                "storage_kb_original": float(original_bits / 8.0 / 1024.0),
                "storage_kb_pq": float(total_bits_pq / 8.0 / 1024.0),
                "storage_kb_pqh": float(total_bits_pqh / 8.0 / 1024.0),
            }
        )

    if not rows:
        return pd.DataFrame(
            columns=[
                "layer",
                "total_weights",
                "nonzero_weights",
                "weight_percent_p",
                "weight_bits_pq",
                "index_bits_pq",
                "weight_bits_pqh",
                "index_bits_pqh",
                "codebook_bits",
                "total_bits_original",
                "total_bits_pq",
                "total_bits_pqh",
                "compression_rate_pq",
                "compression_rate_pqh",
                "storage_kb_original",
                "storage_kb_pq",
                "storage_kb_pqh",
            ]
        )

    df = pd.DataFrame(rows)
    total_row = {
        "layer": "TOTAL",
        "total_weights": int(df["total_weights"].sum()),
        "nonzero_weights": int(df["nonzero_weights"].sum()),
        "weight_percent_p": float(
            (df["nonzero_weights"].sum() / max(df["total_weights"].sum(), 1e-9)) * 100.0
        ),
        "weight_bits_pq": float(df["weight_bits_pq"].sum()),
        "index_bits_pq": float(df["index_bits_pq"].sum()),
        "weight_bits_pqh": float(df["weight_bits_pqh"].sum()),
        "index_bits_pqh": float(df["index_bits_pqh"].sum()),
        "codebook_bits": float(df["codebook_bits"].sum()),
        "total_bits_original": float(df["total_bits_original"].sum()),
        "total_bits_pq": float(df["total_bits_pq"].sum()),
        "total_bits_pqh": float(df["total_bits_pqh"].sum()),
        "compression_rate_pq": float(df["total_bits_original"].sum() / max(df["total_bits_pq"].sum(), 1e-9)),
        "compression_rate_pqh": float(df["total_bits_original"].sum() / max(df["total_bits_pqh"].sum(), 1e-9)),
        "storage_kb_original": float(df["storage_kb_original"].sum()),
        "storage_kb_pq": float(df["storage_kb_pq"].sum()),
        "storage_kb_pqh": float(df["storage_kb_pqh"].sum()),
    }
    return pd.concat([df, pd.DataFrame([total_row])], ignore_index=True)


def collect_conv_weight_values(model: nn.Module) -> np.ndarray:
    values = []
    for _, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            values.append(module.weight.detach().cpu().numpy().ravel())
    if not values:
        return np.array([], dtype=np.float32)
    return np.concatenate(values).astype(np.float32, copy=False)


def collect_quant_index_values(quantized_dict: Dict[str, Dict[str, np.ndarray]]) -> np.ndarray:
    values = []
    for qinfo in quantized_dict.values():
        labels = np.asarray(qinfo.get("labels", []))
        if labels.size > 0:
            values.append(labels.ravel())
    if not values:
        return np.array([], dtype=np.int64)
    return np.concatenate(values).astype(np.int64, copy=False)


def collect_channel_keep_indices(prune_plan: List[Dict[str, object]]) -> np.ndarray:
    values = []
    for item in prune_plan:
        keep_idx = item.get("keep_idx", [])
        if keep_idx:
            values.append(np.asarray(keep_idx, dtype=np.int64).ravel())
    if not values:
        return np.array([], dtype=np.int64)
    return np.concatenate(values)
