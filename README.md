# End-to-End Data Engineering Lifecycle (Big Data 2026)

## Project Overview
This project implements a complete **Data Engineering Lifecycle** pipeline on real-world civil aviation telemetry data from the **US Bureau of Transportation Statistics (BTS)**, tracking flight delays across 425 airports and all major US carriers over 23 years (2003–2025).

The project spans three incremental milestones:
1. **Milestone 1:** Schema Discovery, DuckDB In-Process OLAP SQL Profiling, Anomaly Audit & Business Presentation.
2. **Milestone 2:** Polars Data Transformation, Apache Parquet Snappy Physical Layout, Hive Partitioning & Partition Pruning Benchmark.
3. **Milestone 3:** Feature Store Engineering & Predictive Machine Learning Model (Scikit-Learn).

---

## Repository Structure

```
big-data-exercise-2026/
├── .venv/                         # Virtual environment (dependencies installed)
├── data/
│   ├── raw/                       # Downloaded raw datasets (gitignored)
│   │   ├── Airline_Delay_Cause.csv
│   │   └── Download_Column_Definitions.xlsx
│   ├── processed/                 # Cleaned single-file Parquet (benchmark variant A)
│   ├── partitioned/               # Hive-partitioned Parquet store (benchmark variant B)
│   ├── benchmark/                 # Raw Milestone 2 tables (CSV) + scaled Parquet copies
│   ├── ml/sample_100k.parquet     # Milestone 3: reservoir sample of the feature matrix
│   ├── profiling_results.txt      # Milestone 1: narrative-free profiling dump (presentation input)
│   ├── cleaning_benchmark_results.txt # Milestone 2: narrative-free cleaning/partition/A-B dump
│   └── ml_results.txt             # Milestone 3: narrative-free model results dump
├── notebooks/
│   ├── 01_data_profiling.ipynb    # Milestone 1: Executed DuckDB profiling notebook
│   ├── 02_cleaning_partitioning.ipynb # Milestone 2: Polars cleaning, features, Parquet partitioning, A/B benchmark
│   └── 03_ml_model.ipynb          # Milestone 3: feature matrix, baseline vs improved model, diagnosis, simulator
├── models/                        # Milestone 3: trained model (gitignored, rebuilt by train-bts-model)
├── presentation/
│   ├── bts_flight_delays_profilowanie_i_audyt_danych.html             # Milestone 1 slides
│   ├── bts_flight_delays_czyszczenie_partycjonowanie_benchmark.html   # Milestone 2 slides
│   ├── bts_flight_delays_model_ml_prezentacja_koncowa.html            # Milestone 3 final presentation
│   ├── demo_screenshots/          # Plan B for the live demo
│   ├── figures/                   # Charts exported by notebook 02 (used by the Milestone 2 slides)
│   └── results/                   # Committed copy of cleaning_benchmark_results.txt (attachable artifact)
├── src/
│   ├── __init__.py
│   ├── config.py                  # Project paths and configuration
│   ├── download_data.py           # Ingestion script (BTS Flight Delays from Kaggle)
│   ├── profiling.py               # Reusable DuckDB SQL analytical profiling functions
│   ├── cleaning.py                # Milestone 2: Polars cleaning rules, feature engineering, partitioned Parquet writer
│   ├── benchmark.py               # Milestone 2: A/B benchmark (scenarios, warm/cold cache, I/O accounting, scale-up)
│   ├── results_export.py          # Shared CSV/TXT dump helpers for presentation inputs
│   ├── export_m2_from_notebook.py # Rebuild M2 result TXT/CSV from executed notebook outputs if data/ was wiped
│   ├── modeling.py                # Milestone 3: DuckDB feature matrix, reservoir sample, leakage guard, history lookup
│   ├── training.py                # Milestone 3: baseline / iteration 2 models, diagnosis, ablation, export
│   ├── simulator.py               # Milestone 3: predict_delay(carrier, airport, year, month, planned_flights)
│   ├── demo_app.py                # Milestone 3: Streamlit live demo
│   └── demo.py                    # Launcher for `uv run bts-demo`
├── pyproject.toml                 # Project metadata and dependencies (uv)
├── uv.lock                        # Locked dependency versions
└── README.md                      # Documentation
```

---

## Getting Started

### 1. Environment Setup
Install [uv](https://docs.astral.sh/uv/) if needed, then sync dependencies and activate the virtual environment:
```bash
uv sync
source .venv/bin/activate
```

On another machine, clone the repo and run `uv sync` (uses `pyproject.toml` and `uv.lock`).

### 2. Running Data Ingestion
To verify or redownload raw files:
```bash
uv run download-bts-data
# or: uv run python -m src.download_data
```

### 3. Cleaning & Partitioning (Milestone 2)
Writes `data/processed/bts_clean.parquet` and the Hive-partitioned `data/partitioned/bts_by_carrier/carrier=XX/` dataset (Snappy):
```bash
uv run clean-bts-data
# or: uv run python -m src.cleaning
```

### 4. Launching the Notebooks
Launch Jupyter or open VS Code / Jupyter Lab:
```bash
jupyter notebook notebooks/01_data_profiling.ipynb
jupyter notebook notebooks/02_cleaning_partitioning.ipynb
```
Select the **Python (Big Data .venv)** kernel. All cells have been pre-executed and contain hard numbers and visualizations.

Notebook 02 runs the full A/B benchmark (~4 minutes): 1,120 timed runs on the real data and a 1x-50x scale-up experiment that writes ~2.6 GB of temporary Parquet to `data/benchmark/`. It also re-exports the charts in `presentation/figures/` and dumps presentation inputs to `data/cleaning_benchmark_results.txt` (plus a copy under `presentation/results/`), same pattern as Milestone 1's `profiling_results.txt`. To re-execute it headlessly:
```bash
cd notebooks && uv run --with nbconvert jupyter nbconvert --to notebook --execute --inplace 02_cleaning_partitioning.ipynb
```

If `data/` was wiped but the notebook still contains executed outputs, rebuild the result artifacts with:
```bash
uv run export-m2-results-from-notebook
```

### 5. Viewing & Exporting the Presentations (PDF)
Open the slides in your web browser:
```bash
xdg-open presentation/bts_flight_delays_profilowanie_i_audyt_danych.html             # Milestone 1
xdg-open presentation/bts_flight_delays_czyszczenie_partycjonowanie_benchmark.html   # Milestone 2
```
Click **"🖨️ Save as PDF / Print"** at the top or press `Cmd + P` to export the slides as a PDF for the instructor.

---

## Milestone 3: Feature Matrix, Model and Live Demo

**Problem.** Predict `delay_rate` (share of arrivals delayed by at least 15 minutes) for a given carrier, destination airport and month, before the month happens.

| Step | What | Where |
|---|---|---|
| Feature matrix | DuckDB reads `data/partitioned/bts_by_carrier/*/*.parquet` (Hive), computes route history (lag 12, mean of t-12..t-1 over `month_idx` with `RANGE` frames), airport congestion, NYC / hub flags on the full 397k rows | `src/modeling.py: extract_feature_matrix()` |
| Sample | `USING SAMPLE reservoir(100000 ROWS) REPEATABLE (42)` from a sorted, materialised table; identical across 3 runs with 8 threads | `data/ml/sample_100k.parquet` |
| Leakage guard | `LEAKAGE_COLUMNS` (`arr_del15`, `arr_delay`, cause counts/minutes, cancellations, all `*_rate` / `*_share`) + `assert_no_leakage(X)` in every fit/evaluate | `src/modeling.py` |
| Iteration 1 | `HistGradientBoostingRegressor` on calendar features, `carrier`, `arr_flights`; 80/20 split, `random_state=42` | `src/training.py` |
| Iteration 2 | A: `arr_flights >= 30`; B: history + congestion + flags + `airport` via `TargetEncoder`; C: `RandomizedSearchCV` (3-fold, train only) | `src/training.py` |
| Simulator | `predict_delay(carrier, airport, year, month, planned_flights)` returns `delay_rate`, `expected_delayed_flights`, `baseline_delay_rate`, `features`, `notes`, `latency_ms` | `src/simulator.py` |

**Results (test set).**

| Step | Test rows | MAE | R² |
|---|---|---|---|
| Iteration 1: baseline | 20 000 | 0.0659 | 0.296 |
| Baseline scored on test ≥ 30 flights | 17 621 | 0.0573 | 0.411 |
| +A: filter ≥ 30 flights | 17 621 | 0.0558 | 0.436 |
| +A+B: history, congestion, airport | 17 621 | 0.0510 | 0.528 |
| +A+B+C: tuning | 17 621 | 0.0497 | 0.548 |

Time-based check (train 2003–2022, test 2023–2025): baseline R² 0.12, final model R² 0.26.

### Commands
```bash
uv sync                      # installs streamlit and the rest
uv run build-bts-features    # feature matrix + data/ml/sample_100k.parquet (~2 s)
uv run train-bts-model       # sample, all iterations, figures, ml_results.txt, models/bts_delay_model.joblib (~1 min)
uv run bts-demo              # Streamlit demo on http://localhost:8501
```

Re-execute the notebook headlessly:
```bash
cd notebooks && uv run jupyter nbconvert --to notebook --execute --inplace 03_ml_model.ipynb
```

The demo needs `models/bts_delay_model.joblib` (gitignored): run `uv run train-bts-model` once after cloning. Screenshots of the demo are in `presentation/demo_screenshots/` in case the live demo fails.

