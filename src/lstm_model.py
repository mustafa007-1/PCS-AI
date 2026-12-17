"""LSTM that predicts the next CPU burst from all earlier bursts of a process.

    python -m src.lstm_model        # trains and saves models/lstm_burst_predictor.pth

Processes, not single bursts, are split into training, validation and test sets,
so the test processes are completely new to the model.
"""

from __future__ import annotations

import argparse
import random
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.data_generator import ROOT, load_dataset
from src.predictors import DEFAULT_GUESS, ExponentialAverage, RunningMean

MODEL_PATH = ROOT / "models" / "lstm_burst_predictor.pth"
SPLIT_SEED = 42


class BurstLSTM(nn.Module):
    """Two LSTM layers of 64 units and one linear output, as in the first version."""

    def __init__(self, hidden: int = 64, layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.lstm = nn.LSTM(1, hidden, layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(batch, steps, 1) -> (batch, steps): one prediction after every burst."""
        return self.fc(self.lstm(x)[0])[..., 0]


def split_processes(sequences: Sequence, seed: int = SPLIT_SEED) -> tuple[list, list, list]:
    """Split whole processes 70 / 15 / 15 into train, validation and test."""
    order = np.random.default_rng(seed).permutation(len(sequences))
    a, b = int(0.70 * len(order)), int(0.85 * len(order))
    return tuple([sequences[i] for i in part] for part in (order[:a], order[a:b], order[b:]))


def _batch(sequences: Sequence[Sequence[float]], mean: float, std: float):
    """Pad to one tensor. The mask marks real targets, not padding."""
    longest = max(map(len, sequences))
    x = torch.zeros(len(sequences), longest)
    mask = torch.zeros(len(sequences), longest, dtype=torch.bool)
    for i, s in enumerate(sequences):
        x[i, :len(s)] = (torch.tensor(s, dtype=torch.float32) - mean) / std
        mask[i, :len(s)] = True
    return x[:, :-1, None], x[:, 1:], mask[:, 1:]


def train_model(sequences: Sequence[Sequence[float]] | None = None, path: str | Path | None = MODEL_PATH,
                epochs: int = 150, patience: int = 20, seed: int = 0,
                on_epoch: Callable[[int, float, float], None] | None = None) -> LSTMPredictor:
    """Train with early stopping on the validation processes and return the best model."""
    random.seed(seed), np.random.seed(seed), torch.manual_seed(seed)
    if sequences is None:
        sequences = list(load_dataset().bursts)
    train, val, _ = split_processes(sequences)
    if not train or not val:
        raise ValueError("Too few processes to train on: at least 7 are needed.")
    bursts = np.concatenate(train).astype(float)
    mean, std = float(bursts.mean()), float(bursts.std()) or 1.0
    net = BurstLSTM()
    opt = torch.optim.Adam(net.parameters(), lr=2e-3, weight_decay=1e-4)
    val_x, val_y, val_m = _batch(val, mean, std)
    best, best_state, waited = float("inf"), None, 0
    for epoch in range(1, epochs + 1):
        net.train()
        order, losses = np.random.permutation(len(train)), []
        for i in range(0, len(order), 64):
            x, y, m = _batch([train[j] for j in order[i:i + 64]], mean, std)
            # Squared error makes the model predict the expected burst, which is
            # the quantity SJF should sort by.
            loss = ((net(x) - y)[m] ** 2).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        net.eval()
        with torch.no_grad():
            val_loss = ((net(val_x) - val_y)[val_m] ** 2).mean().item()
        if on_epoch:
            on_epoch(epoch, float(np.mean(losses)), val_loss)
        if val_loss < best - 1e-5:
            best, waited = val_loss, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            waited += 1
            if waited >= patience:
                break
    net.load_state_dict(best_state)
    predictor = LSTMPredictor(net, mean, std)
    if path is not None:
        predictor.save(path)
    return predictor


class LSTMPredictor:
    """A trained model behind the same `predict(history)` call as the other methods."""

    def __init__(self, net: BurstLSTM, mean: float, std: float):
        self.net, self.mean, self.std = net.eval(), mean, std
        self._cache: dict[tuple, float] = {}

    def predict(self, history: Sequence[float]) -> float:
        if not history:
            return self.mean
        key = tuple(history)
        if key not in self._cache:
            x = (torch.tensor(key, dtype=torch.float32)[None, :, None] - self.mean) / self.std
            with torch.no_grad():
                out = self.net(x)[0, -1].item()
            self._cache[key] = max(1.0, out * self.std + self.mean)  # a burst is at least 1 ms
        return self._cache[key]

    def save(self, path: str | Path = MODEL_PATH) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": self.net.state_dict(), "mean": self.mean, "std": self.std}, path)

    @classmethod
    def load(cls, path: str | Path = MODEL_PATH) -> LSTMPredictor:
        if not Path(path).exists():
            raise FileNotFoundError(f"No trained model at {path}. Run: python -m src.lstm_model")
        ckpt = torch.load(path, weights_only=True)
        net = BurstLSTM()
        net.load_state_dict(ckpt["state_dict"])
        return cls(net, ckpt["mean"], ckpt["std"])


def prediction_errors(predictor, sequences: Sequence[Sequence[float]]) -> dict[str, float]:
    """MAE and RMSE in ms over every burst that has at least one burst before it."""
    err = np.array([predictor.predict(s[:k]) - s[k] for s in sequences for k in range(1, len(s))])
    return {"MAE": float(np.abs(err).mean()), "RMSE": float(np.sqrt((err ** 2).mean())), "Bursts": len(err)}


def main() -> None:
    p = argparse.ArgumentParser(description="Train the burst-time LSTM.")
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    def log(epoch, train_loss, val_loss):
        if epoch == 1 or epoch % 10 == 0:
            print(f"epoch {epoch:3d}  train {train_loss:.4f}  validation {val_loss:.4f}")

    sequences = list(load_dataset().bursts)
    model = train_model(sequences, epochs=a.epochs, seed=a.seed, on_epoch=log)
    test = split_processes(sequences)[2]
    print(f"\nSaved to {MODEL_PATH}\nError on {len(test)} test processes:")
    for name, pred in (("LSTM", model), ("Running mean", RunningMean()),
                       ("Exponential average", ExponentialAverage(initial=DEFAULT_GUESS))):
        e = prediction_errors(pred, test)
        print(f"  {name:20s} MAE {e['MAE']:5.2f} ms   RMSE {e['RMSE']:5.2f} ms")


if __name__ == "__main__":
    main()
