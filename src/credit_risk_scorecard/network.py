"""A small PyTorch network used as one voice in the final blend.

Trees split one column at a time. A network mixes all columns at once, so its mistakes
are different, and that is what a blend needs. It needs clean inputs, so every number is
turned into its rank on a bell curve, gaps become 0, and each pattern of gaps becomes a
yes or no column. The number of passes over the data is fixed in advance, so the check
fold is never used to decide when to stop.

PyTorch is optional. Nothing else in the package imports this file at the top.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from sklearn.preprocessing import QuantileTransformer

LIMIT = 3.0
BASE_CFG: dict[str, Any] = {
    "width": 512,
    "dropout": 0.4,
    "learning_rate": 0.002,
    "weight_decay": 0.02,
    "epochs": 10,
    "batch": 1024,
}


class Inputs:
    """Ranks and gap columns, learned from the rows given to `fit`. No outcome is used."""

    def fit(self, X: np.ndarray) -> Inputs:
        self.ranks = QuantileTransformer(
            n_quantiles=min(500, len(X)), output_distribution="normal", subsample=50_000
        ).fit(X)
        gaps = np.isnan(X)
        share = gaps.mean(axis=0)
        seen: dict[bytes, int] = {}
        for j in np.flatnonzero((share > 0.01) & (share < 0.99)):
            seen.setdefault(np.packbits(gaps[:, j]).tobytes(), int(j))
        self.gap_columns = sorted(seen.values())
        return self

    def apply(self, X: np.ndarray) -> np.ndarray:
        ranks = np.clip(np.nan_to_num(self.ranks.transform(X)), -LIMIT, LIMIT)
        gaps = np.isnan(X[:, self.gap_columns])
        return np.hstack([ranks, gaps]).astype(np.float32)


def _net(n_in: int, cfg: dict[str, Any]) -> torch.nn.Sequential:
    w, d = int(cfg["width"]), float(cfg["dropout"])
    # Hiding some inputs at random stops the network from leaning on a few strong columns.
    layers: list[torch.nn.Module] = [torch.nn.Dropout(float(cfg.get("input_dropout", 0.0)))]
    for a, b in ((n_in, w), (w, w // 2), (w // 2, w // 8)):
        layers += [torch.nn.Linear(a, b), torch.nn.BatchNorm1d(b), torch.nn.SiLU()]
        layers += [torch.nn.Dropout(d)]
    return torch.nn.Sequential(*layers, torch.nn.Linear(w // 8, 1))


def fit_network(
    Z: np.ndarray, y: np.ndarray, cfg: dict[str, Any], seed: int, device: str = "cpu"
) -> Callable[[np.ndarray], np.ndarray]:
    """Train on prepared inputs and return a function that gives log odds."""
    torch.manual_seed(seed)
    net = _net(Z.shape[1], cfg).to(device)
    X_t = torch.from_numpy(Z).to(device)
    y_t = torch.from_numpy(np.asarray(y, dtype=np.float32)).to(device)
    n, batch, epochs = len(Z), int(cfg["batch"]), int(cfg["epochs"])
    steps = max(n // batch, 1)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=float(cfg["weight_decay"]))
    plan = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=float(cfg["learning_rate"]), total_steps=steps * epochs
    )
    loss = torch.nn.BCEWithLogitsLoss()
    rng = torch.Generator(device=device).manual_seed(seed)
    for _ in range(epochs):
        net.train()
        order = torch.randperm(n, device=device, generator=rng)
        for i in range(steps):
            rows = order[i * batch : (i + 1) * batch]
            opt.zero_grad()
            loss(net(X_t[rows]).squeeze(1), y_t[rows]).backward()
            opt.step()
            plan.step()
    net.eval()

    def predict(Z_new: np.ndarray) -> np.ndarray:
        out = []
        with torch.no_grad():
            for i in range(0, len(Z_new), 20_000):
                part = torch.from_numpy(Z_new[i : i + 20_000]).to(device)
                out.append(net(part).squeeze(1).cpu().numpy())
        return np.concatenate(out).astype(np.float64)

    return predict
