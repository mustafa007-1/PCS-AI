"""Draw the README figures from results/ (needs matplotlib):  python -m src.figures"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_generator import ROOT, DataGenerator
from src.experiment import LSTM, RESULTS, compare
from src.scheduler import to_processes

BLUE, ORANGE, GREY, INK, MUTED = "#257de0", "#f47230", "#c3c7ce", "#191919", "#666666"
DOCS = ROOT / "docs"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "text.color": INK,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": GREY})


def waiting_time() -> None:
    raw = pd.read_csv(RESULTS / "workloads.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True, layout="constrained")
    titles = {"backlog": "Backlog: everything arrives together", "steady": "Steady arrivals: CPU 85% busy"}
    for ax, (scenario, title) in zip(axes, titles.items()):
        wait = raw[raw.Scenario == scenario].groupby("Algorithm", sort=False)["Avg Waiting Time"].mean()
        ax.barh(wait.index, wait, height=0.62, color=[BLUE if n == LSTM else GREY for n in wait.index])
        for i, v in enumerate(wait):
            ax.text(v + wait.max() * 0.015, i, f"{v:,.0f}", va="center", color=INK)
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
        ax.set_xlabel("Average waiting time (ms), mean of 30 workloads")
        ax.set_xlim(0, wait.max() * 1.12)
        ax.tick_params(left=False)
        ax.spines["left"].set_visible(False)
    axes[0].invert_yaxis()
    fig.savefig(DOCS / "waiting_time.png", dpi=150)


def timeline(window: int = 900, processes: int = 14) -> None:
    df = DataGenerator(3).generate(processes)
    runs = compare(to_processes(df))
    cpu_bound = {r.process_id for r in df.itertuples() if np.mean(r.bursts) >= 22}
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True, layout="constrained")
    for ax, name in zip(axes, ["FCFS", LSTM]):
        for pid, start, end in runs[name].timeline:
            if start < window:
                ax.barh(pid, min(end, window) - start, left=start, height=0.7,
                        color=ORANGE if pid in cpu_bound else BLUE)
        ax.set_title(name, loc="left", fontsize=12, fontweight="bold")
        ax.set_ylabel("Process")
        ax.set_yticks(range(0, processes, 2))
        ax.invert_yaxis()
    axes[-1].set_xlabel("Time (ms)")
    axes[-1].set_xlim(0, window)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, ORANGE)]
    axes[0].legend(handles, ["I/O-bound (short bursts)", "CPU-bound (long bursts)"], ncols=2, frameon=False,
                   loc="lower right", bbox_to_anchor=(1, 1))
    fig.savefig(DOCS / "timeline.png", dpi=150)


if __name__ == "__main__":
    DOCS.mkdir(exist_ok=True)
    waiting_time()
    timeline()
    print("Saved figures to", DOCS)
