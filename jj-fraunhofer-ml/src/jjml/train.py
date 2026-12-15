"""M4 训练与评估主流程（CPU）。

用法：
    python scripts/train_taskA.py --config configs/taskA.yaml
    python scripts/train_taskB.py --config configs/taskB.yaml
    python scripts/train_taskC.py --config configs/taskC.yaml

产物（输出目录由 config 的 output 指定）：
    best.pt           最佳模型权重
    metrics.json      测试集指标 + 训练历史
    history.png       损失曲线
    example_profiles.png（T-A）/ confusion.png（T-B）/ size_scatter.png（T-C）
    config.yaml       本次运行的配置快照

评估口径：
- 输入一律为数据集中的含噪曲线；T-A 额外报告"干净输入"指标（验收线用）；
- 基线（M3）：参数拟合≈上界，HIO 为中位 15–26% 的下界（v1.1 复评）。
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from .data.torch_data import load_task_dataset
from .models.cnn1d import build_classifier, build_ic_inverter, build_regressor
from .models.torch_forward import ICForward

SHAPE_NAMES = ["rect", "ellipse", "diamond", "trapezoid"]
BUILDERS = {"A": build_ic_inverter, "B": build_classifier, "C": build_regressor}


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def _predict(model: torch.nn.Module, x: np.ndarray, batch_size: int = 1024) -> np.ndarray:
    model.eval()
    outs = []
    with torch.no_grad():
        for start in range(0, x.shape[0], batch_size):
            xb = torch.from_numpy(x[start : start + batch_size])
            outs.append(model(xb).cpu())
    return torch.cat(outs).numpy()


def _rel_l2(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    return np.linalg.norm(pred - true, axis=1) / np.maximum(
        np.linalg.norm(true, axis=1), 1e-12
    )


def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    f1s = []
    for c in range(n_classes):
        tp = float(np.sum((y_true == c) & (y_pred == c)))
        fp = float(np.sum((y_true != c) & (y_pred == c)))
        fn = float(np.sum((y_true == c) & (y_pred != c)))
        precision = tp / (tp + fp) if tp + fp > 0 else 0.0
        recall = tp / (tp + fn) if tp + fn > 0 else 0.0
        f1s.append(2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0)
    return float(np.mean(f1s))


def _plot_history(history: dict, path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    ax.plot(history["train_loss"], label="train")
    ax.plot(history["val_loss"], label="val")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_profiles(ds: JJTaskDataset, pred: np.ndarray, path: Path, n: int = 3) -> None:
    idx = []
    for sid in range(len(SHAPE_NAMES)):
        candidates = np.where(ds.shape == sid)[0]
        if candidates.size:
            idx.append(int(candidates[0]))
    idx = idx[:n]
    fig, axes = plt.subplots(1, len(idx), figsize=(4.2 * len(idx), 3.4), squeeze=False)
    for ax, i in zip(axes[0], idx):
        ax.plot(ds.v, ds.rho[i], "k-", lw=2, label="true")
        ax.plot(ds.v, pred[i], "--", lw=1.5, label="pred")
        ax.set_title(f"{SHAPE_NAMES[int(ds.shape[i])]}  (rel-L2={_rel_l2(pred[i:i+1], ds.rho[i:i+1])[0]:.2%})")
        ax.set_xlabel("v = y/W")
        ax.set_ylabel("rho(v)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_confusion(y_true: np.ndarray, y_pred: np.ndarray, path: Path) -> None:
    n = len(SHAPE_NAMES)
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(n), SHAPE_NAMES, rotation=30)
    ax.set_yticks(range(n), SHAPE_NAMES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    for i in range(n):
        for j in range(n):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() * 0.5 else "black", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_size(ds: JJTaskDataset, pred: np.ndarray, path: Path) -> None:
    w_true = ds.W * 1e6
    w_pred = pred * 10.0
    err = np.abs(w_pred - w_true) / w_true
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    ax = axes[0]
    for sid, name in enumerate(SHAPE_NAMES):
        mask = ds.shape == sid
        ax.scatter(w_true[mask], w_pred[mask], s=6, alpha=0.6, label=name)
    lims = [w_true.min(), w_true.max()]
    ax.plot(lims, lims, "k--", lw=1, label="identity")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("true W (um)")
    ax.set_ylabel("predicted W (um)")
    ax.set_title("T-C size regression")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7, markerscale=2)
    ax = axes[1]
    bins = np.linspace(0, min(0.3, np.percentile(err, 99)), 40)
    for sid, name in enumerate(SHAPE_NAMES):
        mask = ds.shape == sid
        ax.hist(err[mask], bins=bins, alpha=0.45, label=name)
    ax.set_xlabel("relative error")
    ax.set_ylabel("count")
    ax.set_title("Size error distribution")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _evaluate(model, ds: JJTaskDataset, task: str, fwd: ICForward | None) -> dict:
    preds = _predict(model, ds.x)
    if task == "A":
        preds_clean = _predict(model, ds.x_clean)
        rel = _rel_l2(preds, ds.rho)
        rel_clean = _rel_l2(preds_clean, ds.rho)
        ic_pred = fwd(torch.from_numpy(preds)).numpy()
        curve_rel = np.linalg.norm(ic_pred - ds.clean, axis=1) / np.maximum(
            np.linalg.norm(ds.clean, axis=1), 1e-12
        )
        return {
            "n": int(len(rel)),
            "rel_l2_noisy_median": float(np.median(rel)),
            "rel_l2_noisy_mean": float(np.mean(rel)),
            "rel_l2_clean_median": float(np.median(rel_clean)),
            "rel_l2_clean_mean": float(np.mean(rel_clean)),
            "curve_rel_err_median": float(np.median(curve_rel)),
            "frac_within_5pct_clean": float(np.mean(rel_clean <= 0.05)),
        }
    if task == "B":
        logits = preds
        logits_clean = _predict(model, ds.x_clean)
        y_pred = np.argmax(logits, axis=1)
        y_pred_clean = np.argmax(logits_clean, axis=1)
        y_true = ds.shape
        return {
            "n": int(len(y_true)),
            "accuracy": float(np.mean(y_pred == y_true)),
            "macro_f1": _macro_f1(y_true, y_pred, len(SHAPE_NAMES)),
            "accuracy_clean": float(np.mean(y_pred_clean == y_true)),
            "macro_f1_clean": _macro_f1(y_true, y_pred_clean, len(SHAPE_NAMES)),
        }
    w_true = ds.W * 1e6
    w_pred = preds * 10.0
    err = np.abs(w_pred - w_true) / w_true
    by_shape = {}
    for sid, name in enumerate(SHAPE_NAMES):
        mask = ds.shape == sid
        if mask.any():
            by_shape[name] = float(np.median(err[mask]))
    return {
        "n": int(len(err)),
        "rel_err_median": float(np.median(err)),
        "rel_err_mean": float(np.mean(err)),
        "frac_within_5pct": float(np.mean(err <= 0.05)),
        "rel_err_median_by_shape": by_shape,
    }


def _eval_loss(model, loader, task: str, fwd: ICForward | None, loss_cfg: dict | None) -> float:
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for xb, yb in loader:
            if task == "A":
                pred = model(xb)
                loss = F.mse_loss(pred, yb)
                if fwd is not None and float(loss_cfg.get("forward_weight", 0.0)) > 0:
                    loss = loss + float(loss_cfg["forward_weight"]) * F.mse_loss(fwd(pred), fwd(yb))
            elif task == "B":
                loss = F.cross_entropy(model(xb), yb)
            else:
                loss = F.mse_loss(model(xb), yb)
            total += float(loss) * xb.shape[0]
            count += xb.shape[0]
    return total / max(count, 1)


def _deep_merge(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _load_config(path: str) -> dict:
    """读取 YAML 配置，支持 base 继承（相对当前配置文件所在目录）。"""
    cfg_path = Path(path)
    with open(cfg_path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    base = cfg.pop("base", None)
    if base is None:
        return cfg
    base_path = Path(base)
    if not base_path.is_absolute():
        base_path = cfg_path.parent / base_path
    return _deep_merge(_load_config(str(base_path)), cfg)


def train_task(config_path: str) -> dict:
    cfg = _load_config(config_path)
    task = str(cfg["task"]).upper()
    if task not in BUILDERS:
        raise ValueError(f"未知任务: {task!r}")
    train_cfg = cfg["training"]
    seed = int(train_cfg.get("seed", 0))
    _set_seed(seed)
    torch.set_num_threads(min(8, os.cpu_count() or 1))

    dataset_path = cfg["dataset"]
    aug_cfg = cfg.get("augmentation", {})
    augment = bool(aug_cfg.get("enabled", False))
    filters = cfg.get("data_filter", {})
    train_filter = dict(filters.get("train", {}))
    val_filter = dict(filters.get("val", train_filter))
    test_filter = dict(filters.get("test", {}))
    train_ds = load_task_dataset(
        task, dataset_path, 0, augment=augment, aug_cfg=aug_cfg, seed=seed, **train_filter
    )
    val_ds = load_task_dataset(task, dataset_path, 1, **val_filter)
    test_ds = load_task_dataset(task, dataset_path, 2, **test_filter)

    model = BUILDERS[task](cfg.get("model", {}))
    out_dir = Path(cfg["output"])
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "best.pt"

    fwd = ICForward(train_ds.u, train_ds.v) if task == "A" else None
    loss_cfg = cfg.get("loss", {})
    mse_weight = float(loss_cfg.get("mse_weight", 1.0))
    forward_weight = float(loss_cfg.get("forward_weight", 0.0))

    batch_size = int(train_cfg.get("batch_size", 256))
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=0,
        drop_last=len(train_ds) >= batch_size,
    )
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False, num_workers=0)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("lr", 1e-3)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )
    epochs = int(train_cfg.get("epochs", 50))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    patience_limit = int(train_cfg.get("early_stop_patience", 15))

    history = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    patience = 0
    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        running, count = 0.0, 0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            if task == "A":
                pred = model(xb)
                loss = mse_weight * F.mse_loss(pred, yb)
                if fwd is not None and forward_weight > 0:
                    loss = loss + forward_weight * F.mse_loss(fwd(pred), fwd(yb))
            elif task == "B":
                loss = F.cross_entropy(model(xb), yb)
            else:
                loss = F.mse_loss(model(xb), yb)
            loss.backward()
            optimizer.step()
            running += loss.item() * xb.shape[0]
            count += xb.shape[0]
        scheduler.step()
        train_loss = running / max(count, 1)
        val_loss = _eval_loss(model, val_loader, task, fwd, loss_cfg)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        print(f"epoch {epoch:3d}/{epochs}  train={train_loss:.6f}  val={val_loss:.6f}", flush=True)
        if val_loss < best_val - 1e-7:
            best_val = val_loss
            torch.save(model.state_dict(), best_path)
            patience = 0
        else:
            patience += 1
            if patience >= patience_limit:
                print(f"early stop at epoch {epoch}", flush=True)
                break
    train_seconds = time.perf_counter() - t0

    model.load_state_dict(torch.load(best_path, map_location="cpu"))
    metrics = _evaluate(model, test_ds, task, fwd)
    metrics.update({
        "task": task,
        "seed": seed,
        "epochs_run": len(history["train_loss"]),
        "best_val_loss": best_val,
        "train_seconds": round(train_seconds, 1),
        "dataset": dataset_path,
        "history": history,
    })
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "config.yaml").write_text(
        yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    _plot_history(history, out_dir / "history.png", f"task {task} loss")

    if task == "A":
        preds = _predict(model, test_ds.x)
        _plot_profiles(test_ds, preds, out_dir / "example_profiles.png")
    elif task == "B":
        y_pred = np.argmax(_predict(model, test_ds.x), axis=1)
        _plot_confusion(test_ds.shape, y_pred, out_dir / "confusion.png")
    else:
        preds = _predict(model, test_ds.x)
        _plot_size(test_ds, preds, out_dir / "size_scatter.png")
    return metrics
