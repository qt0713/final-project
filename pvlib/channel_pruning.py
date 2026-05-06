import os
import tempfile
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import Lasso

try:
    import torch_pruning as tp
except ImportError as exc:
    raise ImportError("Missing dependency: torch-pruning. Install with: pip install torch-pruning") from exc


def estimate_state_dict_kb(model: nn.Module) -> float:
    with tempfile.NamedTemporaryFile(suffix=".pth", delete=True) as tmp:
        torch.save(model.state_dict(), tmp.name)
        size_bytes = os.path.getsize(tmp.name)
    return size_bytes / 1024.0


def collect_standard_features(model: nn.Module, calib_batches, device) -> Dict[str, torch.Tensor]:
    model.eval()
    conv_modules = {name: m for name, m in model.named_modules() if isinstance(m, nn.Conv2d)}
    feat_sums = {name: None for name in conv_modules.keys()}
    feat_counts = {name: 0 for name in conv_modules.keys()}
    hooks = []

    def _make_hook(layer_name: str):
        def _hook(_module, _inp, out):
            v = out.detach().abs().mean(dim=(0, 2, 3)).cpu()
            if feat_sums[layer_name] is None:
                feat_sums[layer_name] = v
            else:
                feat_sums[layer_name] += v
            feat_counts[layer_name] += 1
        return _hook

    for name, module in conv_modules.items():
        hooks.append(module.register_forward_hook(_make_hook(name)))

    with torch.no_grad():
        for batch in calib_batches:
            x = batch[0] if isinstance(batch, (tuple, list)) else batch
            x = x.to(device, non_blocking=True)
            _ = model(x)

    for h in hooks:
        h.remove()

    feature_scores: Dict[str, torch.Tensor] = {}
    for name in conv_modules.keys():
        if feat_sums[name] is None or feat_counts[name] == 0:
            c = conv_modules[name].out_channels
            feature_scores[name] = torch.ones(c)
            continue
        s = feat_sums[name] / feat_counts[name]
        s = s / (s.mean() + 1e-12)
        feature_scores[name] = s
    return feature_scores


def lasso_select_keep_idx(
    scores: torch.Tensor,
    prune_ratio: float,
    alpha: float = 1e-4,
    min_keep: int = 8,
) -> List[int]:
    c = int(scores.numel())
    if c <= min_keep:
        return list(range(c))
    keep_count = max(min_keep, int(round(c * (1.0 - prune_ratio))))
    keep_count = min(keep_count, c)

    s = scores.detach().cpu().numpy().astype(np.float64)
    x = np.diag(s + 1e-12)
    y = s.copy()
    try:
        lasso = Lasso(alpha=alpha, fit_intercept=False, max_iter=8000, positive=True)
        lasso.fit(x, y)
        coef = np.abs(lasso.coef_)
    except Exception:
        coef = s.copy()

    keep = np.where(coef > 1e-10)[0].tolist()

    if len(keep) < keep_count:
        topk = np.argsort(s)[-keep_count:]
        keep = sorted(set(keep).union(set(topk.tolist())))
    if len(keep) > keep_count:
        keep = sorted(keep, key=lambda i: coef[i], reverse=True)[:keep_count]

    keep = sorted(set(int(i) for i in keep))
    if len(keep) == 0:
        keep = np.argsort(s)[-keep_count:].tolist()
    return keep


def ls_reconstruct_kept_filters(weight_tensor: torch.Tensor, keep_idx: List[int]) -> torch.Tensor:
    w = weight_tensor.detach().cpu().numpy()
    c_out = w.shape[0]
    w_flat = w.reshape(c_out, -1)
    keep_idx = np.array(sorted(keep_idx), dtype=np.int64)
    k = keep_idx.shape[0]
    if k <= 0 or k >= c_out:
        return weight_tensor[keep_idx]

    w_keep0 = w_flat[keep_idx, :]
    a_t, *_ = np.linalg.lstsq(w_keep0.T, w_flat.T, rcond=None)
    a = a_t.T
    w_keep_new, *_ = np.linalg.lstsq(a, w_flat, rcond=None)

    w_keep_new = w_keep_new.reshape((k,) + tuple(weight_tensor.shape[1:]))
    return torch.tensor(w_keep_new, dtype=weight_tensor.dtype)


def build_channel_prune_plan(
    model: nn.Module,
    feature_scores: Dict[str, torch.Tensor],
    prune_ratio: float = 0.2,
    lasso_alpha: float = 1e-4,
    min_keep: int = 8,
) -> List[Dict[str, object]]:
    modules = dict(model.named_modules())
    plan: List[Dict[str, object]] = []
    for name, module in modules.items():
        if not isinstance(module, nn.Conv2d):
            continue
        c_out = module.out_channels
        if c_out <= min_keep or module.groups == c_out:
            continue
        if name not in feature_scores:
            continue

        keep_idx = lasso_select_keep_idx(
            feature_scores[name],
            prune_ratio=prune_ratio,
            alpha=lasso_alpha,
            min_keep=min_keep,
        )
        keep_set = set(keep_idx)
        prune_idx = [i for i in range(c_out) if i not in keep_set]
        if len(prune_idx) == 0:
            continue

        plan.append(
            {
                "name": name,
                "module": module,
                "keep_idx": keep_idx,
                "prune_idx": prune_idx,
                "orig_out_channels": c_out,
            }
        )
    return plan


def apply_channel_pruning_with_ls(model: nn.Module, prune_plan, example_inputs):
    model.eval()
    dg = tp.DependencyGraph().build_dependency(model, example_inputs=example_inputs)
    requested_layers = len(prune_plan)
    applied_layers = 0
    requested_channels = 0
    pruned_channels = 0
    skipped_layers = 0

    for item in prune_plan:
        module = item["module"]
        cur_out = int(module.weight.shape[0])

        keep_idx = sorted(set(int(i) for i in item["keep_idx"] if 0 <= int(i) < cur_out))
        if len(keep_idx) == 0 or len(keep_idx) >= cur_out:
            skipped_layers += 1
            continue

        keep_set = set(keep_idx)
        prune_idx = [i for i in range(cur_out) if i not in keep_set]
        if len(prune_idx) == 0:
            skipped_layers += 1
            continue

        requested_channels += len(prune_idx)

        with torch.no_grad():
            w_keep_new = ls_reconstruct_kept_filters(module.weight.data, keep_idx).to(module.weight.device)
            if int(w_keep_new.shape[0]) != len(keep_idx):
                w_keep_new = module.weight.data[keep_idx].detach().clone()

            keep_t = torch.as_tensor(keep_idx, dtype=torch.long, device=module.weight.device)
            module.weight.data.index_copy_(0, keep_t, w_keep_new)

            if module.weight.is_cuda:
                torch.cuda.synchronize(module.weight.device)

        try:
            group = dg.get_pruning_group(module, tp.prune_conv_out_channels, idxs=prune_idx)
            if dg.check_pruning_group(group):
                group.prune()
                applied_layers += 1
                pruned_channels += len(prune_idx)
            else:
                skipped_layers += 1
        except Exception as exc:
            skipped_layers += 1
            print(f"[WARN] Skip layer due to pruning error: {item.get('name', 'unknown')} | {exc}")

    stats = {
        "requested_layers": requested_layers,
        "applied_layers": applied_layers,
        "skipped_layers": skipped_layers,
        "requested_channels": requested_channels,
        "pruned_channels": pruned_channels,
    }
    return model, stats


def resolve_runtime_device(preferred_device):
    if preferred_device.type != "cuda":
        return preferred_device
    try:
        _t = torch.zeros(1, device=preferred_device)
        del _t
        torch.cuda.synchronize(preferred_device)
        return preferred_device
    except Exception as exc:
        print(f"[WARN] CUDA context is not healthy, fallback to CPU. detail: {exc}")
        return torch.device("cpu")
