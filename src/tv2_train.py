#!/usr/bin/env python3
"""Train 3 lightweight PyTorch MLPs (Zone, AHU, Plant) for TV2 and export to .npz.

Reads the rollout dataset produced by ``tv2_collect_data.py``, trains one small
2-hidden-layer MLP per control level on GPU (or CPU), plots Train/Val loss
curves for the report, and exports pure-NumPy weights ``tv2_weights.npz`` so
``TV2LearnedPolicy`` runs without PyTorch at submission time.

Example usage:
    python src/tv2_train.py --data data/tv2_rollout.npz --output src/tv2_weights.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[1]


class SimpleMLP(nn.Module):
    """Two-hidden-layer ReLU MLP matching ``_NumpyMLP`` in ``tv2_learned.py``."""

    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.fc0 = nn.Linear(in_dim, hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.relu(self.fc0(x))
        h = self.relu(self.fc1(h))
        return self.fc2(h)


def split_train_val(
    x: np.ndarray,
    y: np.ndarray,
    building_ids: np.ndarray | None,
    val_building_idx: int,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    """Hold out one unseen building for validation when available; else 85/15 split."""
    if building_ids is not None:
        unique_b = np.unique(building_ids)
        if len(unique_b) >= 2:
            target_b = unique_b[val_building_idx % len(unique_b)]
            val_mask = building_ids == target_b
            train_mask = ~val_mask
            if np.any(train_mask) and np.any(val_mask):
                return (
                    x[train_mask],
                    y[train_mask],
                    x[val_mask],
                    y[val_mask],
                    f"Leave-1-Building-Out (val_building_id={int(target_b)})",
                )

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(x))
    n_val = max(1, int(0.15 * len(x)))
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    return x[train_idx], y[train_idx], x[val_idx], y[val_idx], "Random 85/15 split"


def compute_sample_weights(
    x_raw: np.ndarray,
    err_col_idx: int | None,
    comfort_weight: float,
) -> np.ndarray:
    """Upweight samples where zones are outside comfort band (optional)."""
    weights = np.ones((len(x_raw), 1), dtype=np.float32)
    if comfort_weight > 1.0 and err_col_idx is not None:
        out_of_band = np.abs(x_raw[:, err_col_idx]) > 1e-4
        weights[out_of_band, 0] = float(comfort_weight)
    return weights


def train_one_model(
    prefix: str,
    x: np.ndarray,
    y: np.ndarray,
    building_ids: np.ndarray | None,
    err_col_idx: int | None,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[dict[str, np.ndarray], dict[str, list[float]]]:
    """Train one MLP and export standardized NumPy weights + loss history."""
    x_tr, y_tr, x_va, y_va, split_desc = split_train_val(
        x, y, building_ids, args.val_building_idx, seed=args.seed
    )

    # Compute standardization strictly on Train to prevent data leakage.
    x_mean = x_tr.mean(axis=0).astype(np.float32)
    x_std = np.maximum(x_tr.std(axis=0), 1e-6).astype(np.float32)

    x_tr_norm = ((x_tr - x_mean) / x_std).astype(np.float32)
    x_va_norm = ((x_va - x_mean) / x_std).astype(np.float32)
    w_tr = compute_sample_weights(x_tr, err_col_idx, args.comfort_weight)

    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(x_tr_norm),
            torch.from_numpy(y_tr.astype(np.float32)),
            torch.from_numpy(w_tr),
        ),
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_x_t = torch.from_numpy(x_va_norm).to(device)
    val_y_t = torch.from_numpy(y_va.astype(np.float32)).to(device)

    model = SimpleMLP(x.shape[1], y.shape[1], hidden_dim=args.hidden_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val = float("inf")
    best_state: dict[str, torch.Tensor] = {
        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
    }
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}

    print(
        f"\n[{prefix.upper()}] {split_desc} | train={len(x_tr):,} val={len(x_va):,} | "
        f"in={x.shape[1]} -> hidden={args.hidden_dim} -> out={y.shape[1]}"
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        n_seen = 0
        for bx, by, bw in train_loader:
            bx, by, bw = bx.to(device), by.to(device), bw.to(device)
            pred = model(bx)
            sq_err = (pred - by) ** 2
            loss = (sq_err * bw).mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            tr_loss_sum += float(sq_err.mean().item()) * len(bx)
            n_seen += len(bx)

        train_mse = tr_loss_sum / max(n_seen, 1)

        model.eval()
        with torch.no_grad():
            val_mse = float(((model(val_x_t) - val_y_t) ** 2).mean().item())

        history["train_loss"].append(train_mse)
        history["val_loss"].append(val_mse)

        if val_mse < best_val:
            best_val = val_mse
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(f"  Epoch {epoch:02d}/{args.epochs} | train_mse={train_mse:.5f} | val_mse={val_mse:.5f}")

    # Transpose PyTorch (out, in) weights to NumPy (in, out) for `_NumpyMLP`.
    exported = {
        f"{prefix}_x_mean": x_mean,
        f"{prefix}_x_std": x_std,
        f"{prefix}_W0": best_state["fc0.weight"].numpy().T.astype(np.float32),
        f"{prefix}_b0": best_state["fc0.bias"].numpy().astype(np.float32),
        f"{prefix}_W1": best_state["fc1.weight"].numpy().T.astype(np.float32),
        f"{prefix}_b1": best_state["fc1.bias"].numpy().astype(np.float32),
        f"{prefix}_W2": best_state["fc2.weight"].numpy().T.astype(np.float32),
        f"{prefix}_b2": best_state["fc2.bias"].numpy().astype(np.float32),
    }
    print(f"[{prefix.upper()}] Best val_mse = {best_val:.5f}")
    return exported, history


def plot_training_curves(
    histories: dict[str, dict[str, list[float]]],
    plot_path: Path,
) -> None:
    """Save a 1x3 Train/Val MSE curve figure for the BTL report."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (name, hist) in zip(axes, histories.items()):
        epochs = range(1, len(hist["train_loss"]) + 1)
        ax.plot(epochs, hist["train_loss"], label="Train MSE", linewidth=2)
        ax.plot(epochs, hist["val_loss"], label="Val MSE", linewidth=2, linestyle="--")
        ax.set_title(f"{name.upper()} MLP")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE Loss")
        ax.grid(alpha=0.3)
        ax.legend()

    plt.tight_layout()
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(plot_path, dpi=150)
    plt.close(fig)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train TV2 Zone/AHU/Plant MLPs.")
    parser.add_argument("--data", type=Path, default=REPO_ROOT / "data" / "tv2_rollout.npz")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "src" / "tv2_weights.npz")
    parser.add_argument("--plot-out", type=Path, default=REPO_ROOT / "docs" / "tv2_training_curves.png")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--comfort-weight", type=float, default=1.0)
    parser.add_argument("--val-building-idx", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | loading {args.data}")
    raw = np.load(args.data)

    # Error feature column indices in tv2_learned.py:
    # zone: deadband_err_norm (col 3), ahu: worst_signed_err_norm (col 3), plant: frac_zones_out (col 4)
    specs: list[tuple[str, str, str, str, int | None]] = [
        ("zone", "X_zone", "y_zone", "b_zone", 3),
        ("ahu", "X_ahu", "y_ahu", "b_ahu", 3),
        ("plant", "X_plant", "y_plant", "b_plant", 4),
    ]

    all_weights: dict[str, np.ndarray] = {}
    histories: dict[str, dict[str, list[float]]] = {}

    for prefix, x_key, y_key, b_key, err_col in specs:
        b_ids = raw[b_key] if b_key in raw.files else None
        exported, hist = train_one_model(
            prefix=prefix,
            x=raw[x_key],
            y=raw[y_key],
            building_ids=b_ids,
            err_col_idx=err_col,
            args=args,
            device=device,
        )
        all_weights.update(exported)
        histories[prefix] = hist

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **all_weights)
    plot_training_curves(histories, args.plot_out)

    size_kb = args.output.stat().st_size / 1024.0
    print(f"\nSaved weights to {args.output} ({size_kb:.1f} KB)")
    print(f"Saved training curves to {args.plot_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
