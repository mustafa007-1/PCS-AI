"""Streamlit dashboard:  streamlit run frontend/app.py"""

import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_generator import DataGenerator, load_dataset  # noqa: E402
from src.experiment import EXP, LSTM, compare, results_table  # noqa: E402
from src.lstm_model import LSTMPredictor, prediction_errors, split_processes, train_model  # noqa: E402
from src.predictors import ExponentialAverage, RunningMean  # noqa: E402
from src.scheduler import to_processes  # noqa: E402

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#b9bec6"
KINDS = alt.Scale(domain=["I/O-bound", "CPU-bound"], range=[BLUE, ORANGE])

st.set_page_config(page_title="Predictive CPU Scheduler", page_icon="🖥️", layout="wide")


@st.cache_resource
def shipped_model():
    return LSTMPredictor.load()


@st.cache_data(max_entries=20, show_spinner="Simulating six policies…")
def simulate(processes, seed, load, quantum, alpha, switch, model_id, _model):
    df = DataGenerator(seed).generate(processes, load=load)
    runs = compare(to_processes(df), _model, quantum, alpha, switch)
    kinds = {r.process_id: "I/O-bound" if np.mean(r.bursts) < 22 else "CPU-bound" for r in df.itertuples()}
    lines = {name: pd.DataFrame(s.timeline, columns=["pid", "start", "end"]).assign(
        kind=lambda t: t.pid.map(kinds)) for name, s in runs.items()}
    return results_table(runs), lines, df


st.title("Predictive CPU Scheduling")
st.markdown("Shortest Job First needs to know how long the next CPU burst will be. "
            "This dashboard lets an **LSTM** predict it and compares the schedule with five other policies.")

with st.sidebar:
    st.header("Workload")
    processes = st.slider("Processes", 10, 150, 80, 10, key="processes")
    scenario = st.segmented_control("Arrivals", ["Backlog", "Steady arrivals"], default="Backlog", key="scenario",
                                    help="Backlog: all processes arrive almost together. "
                                         "Steady: they arrive one after another.") or "Backlog"
    load = None
    if scenario != "Backlog":
        load = st.slider("CPU load", 0.3, 0.95, 0.85, 0.05, key="load")
    seed = int(st.number_input("Random seed", 0, 100000, 1, key="seed", help="Another seed gives another workload."))
    st.header("Policies")
    quantum = st.slider("Round Robin time slice (ms)", 1, 50, 10, key="quantum")
    alpha = st.slider("Exponential average α", 0.0, 1.0, 0.5, 0.05, key="alpha",
                      help="Weight of the latest burst. 0.5 is the textbook value.")
    switch = st.slider("Cost of a context switch (ms)", 0.0, 2.0, 0.0, 0.1, key="switch")

try:
    model = st.session_state.get("model") or shipped_model()
    table, timelines, workload = simulate(processes, seed, load, quantum, alpha, switch, id(model), model)
except (FileNotFoundError, ValueError) as e:
    st.error(str(e))
    st.stop()

compare_tab, timeline_tab, predict_tab, train_tab = st.tabs(
    ["Compare policies", "CPU timeline", "Predict a burst", "Train the LSTM"])

with compare_tab:
    waits = table.set_index("Algorithm")["Avg Waiting Time"]
    change = 100 * (waits[LSTM] / waits[EXP] - 1)
    a, b, c = st.columns(3)
    a.metric("Average wait with the LSTM", f"{waits[LSTM]:,.0f} ms")
    b.metric("Against the exponential average", f"{change:+.1f}%", help="Negative means a shorter wait.")
    c.metric("Against Round Robin", f"{100 * (waits[LSTM] / waits['Round Robin'] - 1):+.1f}%")
    base = alt.Chart(table).encode(
        y=alt.Y("Algorithm:N", sort=None, title=None, axis=alt.Axis(labelLimit=220, ticks=False, domain=False)),
        x=alt.X("Avg Waiting Time:Q", title="Average waiting time (ms), shorter is better",
                axis=alt.Axis(grid=True, tickCount=5)),
        tooltip=["Algorithm", alt.Tooltip("Avg Waiting Time:Q", format=",.0f"),
                 alt.Tooltip("Avg Turnaround Time:Q", format=",.0f"),
                 alt.Tooltip("Longest Wait:Q", format=",.0f")])
    bars = base.mark_bar(size=22, cornerRadiusEnd=4).encode(
        color=alt.condition(alt.datum.Algorithm == LSTM, alt.value(BLUE), alt.value(GREY)))
    labels = base.mark_text(align="left", dx=6, fontSize=13, color="#888").encode(
        text=alt.Text("Avg Waiting Time:Q", format=",.0f"))
    st.altair_chart((bars + labels).properties(height=260), width="stretch")
    shown = table.rename(columns={"Algorithm": "Policy", "Avg Waiting Time": "Avg waiting (ms)",
                                  "Avg Turnaround Time": "Avg turnaround (ms)",
                                  "Avg Response Time": "Avg response (ms)", "Longest Wait": "Longest wait (ms)",
                                  "CPU Utilisation %": "CPU busy (%)", "Context Switches": "Switches"})
    st.dataframe(shown.round(1), hide_index=True, width="stretch")
    st.caption("Every row is a full simulation of the same workload. The oracle is told the true next burst, which no "
               "real system knows. One workload can be lucky: the README has the averages of 30.")

with timeline_tab:
    policy = st.selectbox("Policy", list(timelines), index=list(timelines).index(LSTM), key="policy")
    line = timelines[policy]
    end = float(line.end.max())
    window = st.slider("Show the first … ms", 100, max(200, int(end)), min(1000, int(end)), 100, key="window")
    part = line[line.start < window].assign(end=lambda t: t.end.clip(upper=window))
    part["ms"] = part.end - part.start
    st.altair_chart(alt.Chart(part).mark_bar(height=8, cornerRadius=1).encode(
        x=alt.X("start:Q", title="Time (ms)", scale=alt.Scale(domain=[0, window])), x2="end:Q",
        y=alt.Y("pid:O", title="Process", sort="ascending", axis=alt.Axis(labelOverlap=True, ticks=False)),
        color=alt.Color("kind:N", scale=KINDS, legend=alt.Legend(title=None, orient="top")),
        tooltip=["pid", "kind", "start", "end", "ms"]).properties(height=420), width="stretch")
    st.caption("Each bar is one stretch on the CPU. Compare FCFS with an SJF policy: with SJF, short jobs stop "
               "waiting behind long ones.")

with predict_tab:
    text = st.text_input("CPU bursts of a process so far (ms, separated by commas)", "9, 12, 7, 11", key="history")
    try:
        history = [float(v) for v in text.replace(";", ",").split(",") if v.strip()]
        if not history or len(history) > 100 or not all(0 < v <= 10000 for v in history):
            raise ValueError
    except ValueError:
        st.warning("Please enter 1 to 100 numbers between 0 and 10,000, for example: 9, 12, 7, 11")
    else:
        methods = {"LSTM": model, "Exponential average": ExponentialAverage(alpha, model.mean),
                   "Running mean": RunningMean(model.mean)}
        for col, (name, m) in zip(st.columns(3), methods.items()):
            col.metric(name, f"{m.predict(history):.1f} ms")
        if max(history) > 110:
            st.info("The training bursts are 1 to 103 ms long, so predictions for much longer ones are guesses.")
    test = split_processes(list(load_dataset().bursts))[2]
    errors = pd.DataFrame({name: prediction_errors(m, test) for name, m in {
        "LSTM": model, "Running mean": RunningMean(model.mean),
        "Exponential average": ExponentialAverage(alpha, model.mean)}.items()}).T
    st.subheader("Average error on 90 processes the LSTM never saw")
    st.dataframe(errors[["MAE", "RMSE"]].round(2).rename(columns=lambda c: f"{c} (ms)"), width="stretch")

with train_tab:
    st.markdown("Train a new model on the 600 saved processes. It is used in this session only; the saved "
                "model stays as it is. To replace that one, run `python -m src.lstm_model`.")
    epochs = st.slider("Maximum epochs", 5, 150, 100, 5, key="epochs")
    if st.button("Train", type="primary", key="train"):
        bar, curve = st.progress(0.0, "Training…"), []

        def on_epoch(epoch, train_loss, val_loss):
            curve.append({"Epoch": epoch, "Training": train_loss, "Validation": val_loss})
            bar.progress(min(1.0, epoch / epochs), f"Epoch {epoch}")

        st.session_state.model = train_model(path=None, epochs=epochs, on_epoch=on_epoch)
        st.session_state.curve = pd.DataFrame(curve)
        st.rerun()
    if "curve" in st.session_state:
        curve = st.session_state.curve
        st.success(f"Trained for {len(curve)} epochs. The other tabs now use this model.")
        long = curve.melt("Epoch", var_name="Set", value_name="Loss")
        st.altair_chart(alt.Chart(long).mark_line(strokeWidth=2).encode(
            x="Epoch:Q", y=alt.Y("Loss:Q", title="Loss (scaled squared error)", scale=alt.Scale(zero=False)),
            color=alt.Color("Set:N", scale=alt.Scale(range=[BLUE, ORANGE]),
                            legend=alt.Legend(title=None, orient="top")),
            tooltip=["Epoch", "Set", alt.Tooltip("Loss:Q", format=".4f")]).properties(height=300), width="stretch")
