"""Ways to guess how long a process will hold the CPU next.

Every predictor sees only the bursts a process has already finished. Before the
first burst nothing is known, so all of them start from the same guess: the mean
burst of the training data.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

DEFAULT_GUESS = 22.5  # mean burst of the training processes, in ms


class Predictor(Protocol):
    def predict(self, history: Sequence[float]) -> float: ...


class ExponentialAverage:
    """The textbook method: tau_next = alpha * last_burst + (1 - alpha) * tau."""

    def __init__(self, alpha: float = 0.5, initial: float = DEFAULT_GUESS):
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be between 0 and 1")
        self.alpha, self.initial = alpha, initial

    def predict(self, history: Sequence[float]) -> float:
        tau = self.initial
        for burst in history:
            tau = self.alpha * burst + (1 - self.alpha) * tau
        return tau


class RunningMean:
    """The plain average of every burst so far. A simple rival for the LSTM."""

    def __init__(self, initial: float = DEFAULT_GUESS):
        self.initial = initial

    def predict(self, history: Sequence[float]) -> float:
        return sum(history) / len(history) if history else self.initial
