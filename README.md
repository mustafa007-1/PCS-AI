# Predictive CPU Scheduling

**An LSTM predicts how long each process will need the CPU, so Shortest Job First can be used in practice**

Shortest Job First (SJF) keeps waiting times low, but it needs to know the length of the next CPU burst, which no operating system does. This project predicts it with a neural network and measures, in a full simulation, how much that really helps.

[![tests](https://github.com/mustafa007-1/PCS-AI/actions/workflows/tests.yml/badge.svg)](https://github.com/mustafa007-1/PCS-AI/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.11%20to%203.14-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/LSTM-PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![SimPy](https://img.shields.io/badge/Simulation-SimPy-2E7D32)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)

Operating Systems project · BS Artificial Intelligence, Bahria University

![The dashboard comparing six scheduling policies](docs/dashboard.png)

---

## Contents

- [What it does](#what-it-does)
- [Key results](#key-results)
- [Why better predictions are not enough](#why-better-predictions-are-not-enough)
- [What changed since the first version](#what-changed-since-the-first-version)
- [System architecture](#system-architecture)
- [The six policies](#the-six-policies)
- [How the simulation works](#how-the-simulation-works)
- [Tech stack](#tech-stack)
- [Repository structure](#repository-structure)
- [Getting started](#getting-started)
- [Reproducing the results](#reproducing-the-results)
- [Testing](#testing)
- [Limitations and next steps](#limitations-and-next-steps)
- [Author](#author)
- [References](#references)

---

## What it does

A process alternates between **CPU bursts** and **I/O waits**. I/O-bound processes have short bursts (about 10 ms here) and CPU-bound ones have long bursts (about 38 ms). The scheduler decides who runs next.

| # | Question | How this project answers it |
|---|---|---|
| 1 | Can an LSTM predict the next burst better than the textbook formula? | Both are tested on 90 processes the LSTM never saw |
| 2 | Does that shorten the waiting time? | Six policies run the same 30 workloads in an event-driven simulation |
| 3 | How much is left to gain? | An **oracle** that knows the true next burst shows what perfect predictions would give |

---

## Key results

**Prediction.** Average error on 643 bursts of unseen processes:

| Method | Mean absolute error | RMSE |
|---|---|---|
| **LSTM** | **7.99 ms** | **10.95 ms** |
| Running mean of all earlier bursts | 8.97 ms | 12.20 ms |
| Exponential average, α = 0.5 (textbook) | 9.14 ms | 12.29 ms |

**Scheduling.** Average waiting time over 30 workloads of 80 processes each:

![Average waiting time of the six policies](docs/waiting_time.png)

| The LSTM compared with | Backlog | Steady arrivals |
|---|---|---|
| FCFS | **45.0% less waiting** | **34.4% less** |
| Round Robin (10 ms) | **30.7% less** | **22.2% less** |
| SJF with the exponential average | **3.5% less** (95% interval 2.7 to 4.2) | **8.0% less** (3.8 to 12.2) |
| SJF with the running mean | 3.0% **more** (2.2 to 3.8) | 5.0% **more** (0.5 to 9.4) |
| SJF with the oracle | 10.1% more | 11.4% more |

- **The LSTM beats the textbook method**, both in prediction and in scheduling. That held for five models trained with different seeds and for every α from 0.3 to 0.8.
- **A plain running mean schedules slightly better still**, although it predicts worse. So on this workload the LSTM is not the best choice. The next section explains why.
- **Most of the gain comes from SJF itself.** The step from Round Robin to any SJF is much larger than the step from one predictor to another.
- **SJF has a price.** With steady arrivals its longest wait is about twice that of FCFS, because long jobs keep being overtaken.

---

## Why better predictions are not enough

The bursts of one process vary randomly around a typical length, so the best possible prediction is close to 10 ms for every I/O-bound process and 38 ms for every CPU-bound one. The LSTM learns something very close to that. But then all processes of one kind look the same, and SJF lets them **take turns**, so they all finish late. The running mean keeps small differences between processes, so it tends to serve **the same ones first**, and those finish early.

A test supports this. Here the scheduler is told the true kind of every process, and only the order inside one kind changes:

| Waiting time against the exponential average | Backlog | Steady arrivals |
|---|---|---|
| LSTM | −3.5% | −8.0% |
| Running mean | −6.2% | −12.2% |
| True kind, processes take turns | +6.9% | −6.1% |
| **True kind, same process first** | **−22.4%** | **−29.7%** |

The last row even beats the oracle. SJF looks only at the **next burst**, while the average waiting time also depends on how soon a process finishes **completely**.

---

## What changed since the first version

| Problem in the first version | Now |
|---|---|
| The `src` folder was never uploaded, so nothing could start | The generator, the LSTM and the scheduler are in the repository |
| Round Robin and Traditional SJF were placeholders: the average burst time multiplied by fixed numbers such as 1.95 | Every policy is simulated on the same workload |
| The saved LSTM predicted worse than the exponential average, for every history length from 1 to 10 | A retrained model that reads the whole history, tested on processes it never saw |
| `requirements.txt` could not be installed | Fixed, and tested on every push |
| The dataset and scaler were pickle files, which can run code when opened | Plain JSON, and the scaling is stored inside the model file |
| No tests | 48 tests, with textbook examples worked out by hand |

> **The waiting times of the first version were not measurements. Please use the ones on this page.**

---

## System architecture

```mermaid
flowchart LR
    DATA[("600 saved processes")] --> SPLIT["Split by process<br/>70 / 15 / 15"]
    SPLIT -- "train, validate" --> LSTM["LSTM<br/>2 layers x 64"]
    SPLIT -- "test" --> ERR["Prediction error"]
    LSTM --> ERR

    GEN["Workload generator"] --> SIM

    subgraph SIM["SimPy simulation: one CPU"]
        Q["Ready queue"] --> PICK{"Policy"}
        PICK --> CPU["CPU burst"]
        CPU --> IO["I/O wait"]
        IO --> Q
    end

    LSTM -- "predicted burst" --> PICK
    SIM --> RES["Waiting, turnaround,<br/>response time"]
    RES --> APP["Dashboard and tables"]
    ERR --> APP
```

---

## The six policies

| Policy | Who runs next | Can a real system use it? |
|---|---|---|
| **FCFS** | Whoever has waited longest | Yes |
| **Round Robin** | Everyone in turn, for at most 10 ms | Yes |
| **SJF (exponential average)** | Shortest prediction: α × last burst + (1 − α) × old prediction | Yes |
| **SJF (running mean)** | Shortest average of all earlier bursts | Yes |
| **SJF (LSTM)** | Shortest burst predicted by the neural network | Yes, if the network is fast enough |
| **SJF (oracle)** | Shortest true burst | No, it is only a reference |

No SJF version here interrupts a running burst. Before a process has run for the first time, all predictors start from the same guess, the mean burst of the training data (23 ms).

| LSTM setting | Value |
|---|---|
| Input | Every earlier burst of the process, in order |
| Network | 2 LSTM layers of 64 units, 1 linear output |
| Training | Adam, squared error, early stopping on the validation processes |
| Training time | About 10 seconds on two CPU cores |

---

## How the simulation works

```mermaid
flowchart TD
    A(["Process arrives"]) --> B["Join the ready queue"]
    B --> C{"CPU free?"}
    C -- "No" --> B
    C -- "Yes" --> D["Policy picks a process"]
    D --> E["Run the burst,<br/>or one time slice"]
    E --> F{"Burst finished?"}
    F -- "No, slice used up" --> B
    F -- "Yes" --> G["Add it to the history<br/>for the next prediction"]
    G --> H{"More bursts?"}
    H -- "Yes" --> I["Do I/O,<br/>the CPU serves others"]
    I --> B
    H -- "No" --> J(["Finished: record the times"])
```

**Waiting time** is the total time a process spends in the ready queue. I/O is not counted as waiting.

The same 14 processes under two policies. With FCFS every short burst waits behind long ones. With SJF the short ones mostly go first and finish early:

![CPU timeline of FCFS and SJF with the LSTM](docs/timeline.png)

---

## Tech stack

| Layer | Tools |
|---|---|
| Prediction | PyTorch |
| Simulation | SimPy |
| Data | NumPy, pandas |
| Dashboard | Streamlit, Altair |
| Testing | pytest, Ruff, GitHub Actions |

---

## Repository structure

```text
PCS-AI/
├── main.py                       # all six policies on one workload
├── frontend/app.py               # Streamlit dashboard
├── src/
│   ├── data_generator.py         # synthetic workloads
│   ├── predictors.py             # exponential average and running mean
│   ├── lstm_model.py             # the LSTM: training, saving, testing
│   ├── scheduler.py              # the simulation and the policies
│   ├── experiment.py             # 30 workloads, two scenarios
│   ├── ablation.py               # why better predictions are not enough
│   └── figures.py                # draws the figures on this page
├── data/process_traces.json      # 600 processes, 4,502 bursts
├── models/                       # the trained LSTM
├── results/                      # every number on this page
├── docs/                         # images for this page
├── tests/                        # pytest suite (48 tests)
├── requirements.txt              # needed to run
├── requirements-dev.txt          # needed for tests and figures
└── .github/workflows/tests.yml   # runs the tests on every push
```

---

## Getting started

**Requirements:** Python 3.11 to 3.14. No graphics card needed.

```bash
git clone https://github.com/mustafa007-1/PCS-AI.git
cd PCS-AI
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

**Open the dashboard.** The trained model is included, so there is nothing to train first:

```bash
streamlit run frontend/app.py
```

| Tab | What you can do |
|---|---|
| Compare policies | Change the workload and see all six policies again |
| CPU timeline | See which process has the CPU at every moment |
| Predict a burst | Type the bursts of a process and compare three predictions |
| Train the LSTM | Train a new model and use it in the other tabs |

**Or use the command line:**

```bash
python main.py
python main.py --processes 60 --seed 7 --load 0.85 --quantum 8
```

---

## Reproducing the results

```bash
python -m src.lstm_model          # train again, about 10 seconds
python -m src.experiment          # 30 workloads in both scenarios
python -m src.ablation            # the test with the true kind of each process
python -m src.figures             # draw the figures (needs requirements-dev.txt)
```

| Scenario | Meaning |
|---|---|
| **Backlog** | All processes arrive almost together, as in the original dataset |
| **Steady arrivals** | Processes arrive one after another and keep the CPU about 85% busy |

The workloads are newly generated, so the LSTM has not seen them. Every policy gets exactly the same ones. Retraining can give slightly different numbers on other computers and library versions.

---

## Testing

```bash
pip install -r requirements-dev.txt
pytest
```

| Suite | What it checks | Tests |
|---|---|---|
| `test_scheduler.py` | Textbook schedules, I/O, context switches, and that SJF never sees the real burst | 23 |
| `test_prediction.py` | The formulas, the split by process, the LSTM on unseen processes, the dataset | 17 |
| `test_experiment_and_app.py` | The comparison, the saved results, the command line and the dashboard | 8 |
| **Total** | | **48** |

---

## Limitations and next steps

- **The workload is synthetic.** Its bursts have no pattern over time, which is what an LSTM is good at. Real traces, for example from Linux `perf sched`, would be a fairer test.
- **The time the LSTM needs is not counted.** A real scheduler decides within microseconds, and a neural network is slower than that.
- **Long processes can wait very long.** Ageing, which raises the priority of waiting processes, would limit this.
- **One CPU, and no interrupting.** Shortest Remaining Time First and several cores are natural additions.
- **Next idea:** combine the LSTM's prediction with "same process first", which the test above shows is promising.

---

## Author

**Mustafa Waheed** · 01-136232-101 · [@mustafa007-1](https://github.com/mustafa007-1) · BS Artificial Intelligence, Bahria University

---

## References

1. Silberschatz, A., Galvin, P. B. and Gagne, G. (2018) *Operating System Concepts*, 10th edition, chapter 5: CPU Scheduling. Wiley.
2. Hochreiter, S. and Schmidhuber, J. (1997) Long short-term memory. *Neural Computation*, 9(8), 1735–1780.
3. Smith, W. E. (1956) Various optimizers for single-stage production. *Naval Research Logistics Quarterly*, 3, 59–66.
