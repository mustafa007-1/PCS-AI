import json
import subprocess
import sys

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.data_generator import ROOT, DataGenerator
from src.experiment import EXP, LSTM, ORACLE, compare, paired_change, run_experiment
from src.scheduler import evaluate_results, to_processes

APP = str(ROOT / "frontend" / "app.py")


@pytest.fixture(scope="module")
def raw():
    return run_experiment(workloads=6, num_processes=60)


def test_order_of_the_policies(raw):
    wait = raw.groupby("Algorithm")["Avg Waiting Time"].mean()
    assert wait[ORACLE] < wait[LSTM] < wait[EXP] < wait["Round Robin"] < wait["FCFS"]


def test_no_result_is_a_fixed_multiple_of_another():
    """The first version printed `average burst * 1.95` as Round Robin."""
    ratios = []
    for seed in range(4):
        runs = compare(to_processes(DataGenerator(seed).generate(40)))
        waits = {k: evaluate_results(s)["Avg Waiting Time"] for k, s in runs.items()}
        ratios.append(round(waits["Round Robin"] / waits[LSTM], 3))
    assert len(set(ratios)) == 4


def test_paired_change_by_hand():
    raw = pd.DataFrame([dict(Scenario="s", Workload=w, Algorithm=a, **{"Avg Waiting Time": v})
                        for w, a, v in [(0, "A", 90), (0, "B", 100), (1, "A", 160), (1, "B", 200)]])
    c = paired_change(raw, "s", "A", "B")
    assert c["mean_pct"] == pytest.approx(-15) and c["better_on"] == 2 and c["low"] < -15 < c["high"]


def test_saved_results_agree_with_each_other():
    saved = json.loads((ROOT / "results" / "comparison.json").read_text())
    raw = pd.read_csv(ROOT / "results" / "workloads.csv")
    for scenario, entries in saved["waiting_time_change"].items():
        got = paired_change(raw, scenario, LSTM, EXP)["mean_pct"]
        assert got == pytest.approx(entries[f"{LSTM} vs {EXP}"]["mean_pct"], abs=0.01)


def test_main_runs_from_the_command_line():
    out = subprocess.run([sys.executable, "main.py", "--processes", "15"], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "Round Robin" in out.stdout and "SJF (LSTM)" in out.stdout
    bad = subprocess.run([sys.executable, "main.py", "--quantum", "0"], cwd=ROOT, capture_output=True, text=True)
    assert bad.returncode == 1 and "quantum" in bad.stderr and "Traceback" not in bad.stderr


def test_app_opens_and_follows_its_settings():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    before = at.dataframe[0].value["Avg waiting (ms)"].tolist()
    assert len(before) == 6
    at.number_input(key="seed").set_value(5).run()
    assert not at.exception
    assert at.dataframe[0].value["Avg waiting (ms)"].tolist() != before
    at.segmented_control(key="scenario").set_value("Steady arrivals").run()
    assert not at.exception


def test_app_predicts_the_bursts_the_user_types():
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.text_input(key="history").set_value("40, 35, 42").run()
    assert not at.exception
    assert {m.label for m in at.metric} >= {"LSTM", "Exponential average", "Running mean"}
    at.text_input(key="history").set_value("40, abc").run()
    assert not at.exception and at.warning


def test_app_trains_a_model_without_touching_the_shipped_one():
    model = ROOT / "models" / "lstm_burst_predictor.pth"
    before = model.read_bytes()
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.slider(key="epochs").set_value(5).run()
    at.button(key="train").click().run()
    assert not at.exception and at.success
    assert model.read_bytes() == before
