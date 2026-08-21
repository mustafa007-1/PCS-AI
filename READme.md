# Predictive CPU Scheduling using LSTM

## Project Title
**Predictive CPU Scheduling: Improving Shortest Job First (SJF) Performance using LSTM-Based Burst Time Prediction**

## Objective
To demonstrate how LSTM can predict CPU burst times more accurately than traditional exponential averaging and improve SJF scheduling performance.

## Features
- Realistic synthetic workload generation (CPU-bound & I/O-bound processes)
- LSTM Deep Learning model for burst time prediction
- Implementation of three schedulers:
  - Round Robin
  - Traditional SJF (Exponential Averaging)
  - Predictive SJF (LSTM-based)
- Interactive Streamlit Web Dashboard
- Performance comparison graphs

## Technologies Used
- **Python**, **PyTorch** (LSTM), **SimPy**, **Streamlit**
- **NumPy, Pandas, Scikit-learn**

## How to Run

Activate environment:
powershell
cd predictive-cpu-scheduler
venv\Scripts\activate
install -r requirements.txt
python src\data_generator.py
python src\lstm_model.py
python main.py
streamlit run frontend\app.py