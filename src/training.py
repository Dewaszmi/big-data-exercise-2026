"""Milestone 3, task 2: baseline vs improved model, diagnosis, ablation and model export.

Run end to end with ``uv run train-bts-model``. The notebook ``notebooks/03_ml_model.ipynb``
calls the same functions step by step.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, TargetEncoder

from src.config import (
    MODEL_PATH,
    ML_RESULTS_TXT_PATH,
    PRESENTATION_FIGURES_DIR,
    PRESENTATION_ML_RESULTS_TXT_PATH,
)
from src.modeling import (
    BASELINE_FEATURES,
    IMPROVED_FEATURES,
    MIN_FLIGHTS,
    TARGET,
    assert_no_leakage,
    flight_bin_expr,
    flight_bin_labels,
)

RANDOM_STATE = 42
TEST_SIZE = 0.2
BOOL_FEATURES = ["is_peak_travel_month", "is_covid_period", "is_nyc_airport", "is_hub"]

PARAM_DISTRIBUTIONS = {
    "model__learning_rate": [0.03, 0.05, 0.1],
    "model__max_leaf_nodes": [15, 31, 63],
    "model__min_samples_leaf": [20, 50, 100],
    "model__l2_regularization": [0.0, 0.1, 1.0],
    "model__max_iter": [300, 600],
}


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------

def to_pandas(sample: pl.DataFrame) -> pd.DataFrame:
    df = sample.to_pandas()
    for col in BOOL_FEATURES:
        if col in df:
            df[col] = df[col].astype(int)
    return df


def split(df: pd.DataFrame, test_size: float = TEST_SIZE, random_state: int = RANDOM_STATE):
    """One 80/20 split of the whole sample; every iteration reuses it (filters are applied afterwards)."""
    return train_test_split(df, test_size=test_size, random_state=random_state)


def apply_min_flights(df: pd.DataFrame, min_flights: int = MIN_FLIGHTS) -> pd.DataFrame:
    """Iteration 2A: drop months with too few flights for delay_rate to mean anything."""
    return df[df["arr_flights"] >= min_flights]


def xy(df: pd.DataFrame, features: Sequence[str]):
    X = df[list(features)]
    assert_no_leakage(X)
    return X, df[TARGET]


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def build_model(features: Sequence[str], **hgbr_params) -> Pipeline:
    """carrier -> native HGBR category (38 codes); airport -> TargetEncoder (420 codes > 255 limit)."""
    features = list(features)
    transformers = [
        (
            "carrier",
            OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan, encoded_missing_value=np.nan),
            ["carrier"],
        )
    ]
    if "airport" in features:
        transformers.append(("airport", TargetEncoder(target_type="continuous", cv=KFold(5, shuffle=True, random_state=RANDOM_STATE)), ["airport"]))
    numeric = [f for f in features if f not in ("carrier", "airport")]
    transformers.append(("num", "passthrough", numeric))

    prep = ColumnTransformer(transformers, verbose_feature_names_out=False).set_output(transform="pandas")
    params = {"random_state": RANDOM_STATE, "categorical_features": ["carrier"], "max_iter": 300}
    params.update(hgbr_params)
    return Pipeline([("prep", prep), ("model", HistGradientBoostingRegressor(**params))])


def evaluate(model: Pipeline, df: pd.DataFrame, features: Sequence[str]) -> Dict[str, float]:
    X, y = xy(df, features)
    pred = np.clip(model.predict(X), 0, 1)
    return {"MAE": mean_absolute_error(y, pred), "R2": r2_score(y, pred), "n_test": len(y)}


def fit(df: pd.DataFrame, features: Sequence[str], **params) -> Pipeline:
    X, y = xy(df, features)
    return build_model(features, **params).fit(X, y)


def tune(df: pd.DataFrame, features: Sequence[str], n_iter: int = 12, cv: int = 3):
    """Iteration 2C: randomized search, cross-validated on the TRAINING set only."""
    X, y = xy(df, features)
    search = RandomizedSearchCV(
        build_model(features),
        PARAM_DISTRIBUTIONS,
        n_iter=n_iter,
        cv=KFold(cv, shuffle=True, random_state=RANDOM_STATE),
        scoring="neg_mean_absolute_error",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    search.fit(X, y)
    return search


# ---------------------------------------------------------------------------
# Diagnosis
# ---------------------------------------------------------------------------

def metrics_by_flight_bin(models: Dict[str, tuple], test: pd.DataFrame) -> pl.DataFrame:
    """MAE / R2 per arr_flights bin. ``models`` maps a label to (pipeline, features)."""
    bins = pl.from_pandas(test[["arr_flights"]]).select(flight_bin_expr()).to_series().to_numpy()
    rows = []
    for label in flight_bin_labels():
        mask = bins == label
        part = test[mask]
        row = {"flights_bin": label, "n_test": int(mask.sum())}
        for name, (model, feats) in models.items():
            m = evaluate(model, part, feats)
            row[f"{name}_MAE"] = round(m["MAE"], 4)
            row[f"{name}_R2"] = round(m["R2"], 4)
        rows.append(row)
    return pl.DataFrame(rows)


def covid_impact(model: Pipeline, test: pd.DataFrame, features: Sequence[str]) -> pl.DataFrame:
    rows = []
    for label, part in (("covid III 2020-XII 2021", test[test["is_covid_period"] == 1]),
                        ("poza covid", test[test["is_covid_period"] == 0])):
        m = evaluate(model, part, features)
        rows.append({"period": label, "n_test": m["n_test"], "mean_delay_rate": round(part[TARGET].mean(), 4),
                     "MAE": round(m["MAE"], 4), "R2": round(m["R2"], 4)})
    return pl.DataFrame(rows)


def importance(model: Pipeline, test: pd.DataFrame, features: Sequence[str], n_repeats: int = 5) -> pl.DataFrame:
    X, y = xy(test, features)
    r = permutation_importance(model, X, y, scoring="neg_mean_absolute_error", n_repeats=n_repeats,
                               random_state=RANDOM_STATE, n_jobs=-1)
    return (
        pl.DataFrame({"feature": list(features), "mae_increase": r.importances_mean, "std": r.importances_std})
        .with_columns(pl.col("mae_increase", "std").round(5))
        .sort("mae_increase", descending=True)
    )


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _save(fig, name: str):
    path = PRESENTATION_FIGURES_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path


def plot_residuals(model: Pipeline, test: pd.DataFrame, features: Sequence[str], name: str = "m3_residuals_baseline.png"):
    X, y = xy(test, features)
    resid = y - np.clip(model.predict(X), 0, 1)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.scatter(test["arr_flights"], resid, s=3, alpha=0.15, color="#3b82f6")
    ax.axvline(MIN_FLIGHTS, color="#f43f5e", ls="--", lw=1.5, label=f"próg {MIN_FLIGHTS} lotów")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("arr_flights (skala log)")
    ax.set_ylabel("reszta: rzeczywiste − predykcja")
    ax.set_title("Iteracja 1: reszty względem liczby lotów")
    ax.legend()
    return fig, _save(fig, name)


def plot_yearly(yearly: pl.DataFrame, name: str = "m3_covid_yearly.png"):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(yearly["year"], yearly["delay_rate"] * 100, marker="o", color="#3b82f6")
    ax.axvspan(2020, 2021.99, color="#f59e0b", alpha=0.2, label="okres COVID")
    ax.set_xlabel("rok")
    ax.set_ylabel("opóźnione loty (%)")
    ax.set_title("Udział opóźnionych lotów w latach 2003–2025")
    ax.legend()
    return fig, _save(fig, name)


def plot_ablation(ablation: pl.DataFrame, name: str = "m3_ablation.png"):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
    labels = ablation["step"].to_list()
    palette = {"baseline": "#9ca3af", "baseline_on_a": "#9ca3af", "b_only": "#f59e0b"}
    colors = [palette.get(k, "#3b82f6") for k in ablation["key"]]
    ax1.barh(labels, ablation["MAE"], color=colors)
    ax1.invert_yaxis()
    ax1.set_xlabel("MAE (błąd udziału opóźnionych lotów)")
    ax1.set_title("MAE (mniej = lepiej)")
    ax2.barh(labels, ablation["R2"], color=colors)
    ax2.invert_yaxis()
    ax2.set_yticklabels([])
    ax2.set_xlabel("R²")
    ax2.set_title("R² (więcej = lepiej)")
    fig.tight_layout()
    return fig, _save(fig, name)


def plot_importance(imp: pl.DataFrame, name: str = "m3_permutation_importance.png", top: int = 12):
    imp = imp.head(top)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.barh(imp["feature"], imp["mae_increase"], xerr=imp["std"], color="#10b981")
    ax.invert_yaxis()
    ax.set_xlabel("wzrost MAE po przetasowaniu cechy")
    ax.set_title("Permutation importance – model końcowy")
    fig.tight_layout()
    return fig, _save(fig, name)


def plot_pred_vs_actual(model: Pipeline, test: pd.DataFrame, features: Sequence[str], name: str = "m3_pred_vs_actual.png"):
    X, y = xy(test, features)
    pred = np.clip(model.predict(X), 0, 1)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.scatter(y, pred, s=3, alpha=0.15, color="#6366f1")
    ax.plot([0, 1], [0, 1], color="#f43f5e", lw=1)
    ax.set_xlim(0, 0.8)
    ax.set_ylim(0, 0.8)
    ax.set_xlabel("rzeczywisty delay_rate")
    ax.set_ylabel("przewidziany delay_rate")
    ax.set_title("Model końcowy: predykcja vs rzeczywistość")
    return fig, _save(fig, name)


# ---------------------------------------------------------------------------
# Experiment
# ---------------------------------------------------------------------------

@dataclass
class Experiment:
    train: pd.DataFrame
    test: pd.DataFrame
    models: Dict[str, Pipeline] = field(default_factory=dict)
    features: Dict[str, List[str]] = field(default_factory=dict)
    rows: List[dict] = field(default_factory=list)
    best_params: Optional[dict] = None
    fit_seconds: Dict[str, float] = field(default_factory=dict)
    final_key: str = "ab"

    @property
    def train_a(self) -> pd.DataFrame:
        return apply_min_flights(self.train)

    @property
    def test_a(self) -> pd.DataFrame:
        return apply_min_flights(self.test)

    def add(self, key: str, step: str, model: Pipeline, features, test: pd.DataFrame, train_rows: int, note: str = ""):
        self.models[key] = model
        self.features[key] = list(features)
        m = evaluate(model, test, features)
        self.rows.append({"key": key, "step": step, "train_rows": train_rows, "test_rows": m["n_test"],
                          "n_features": len(features), "MAE": round(m["MAE"], 4), "R2": round(m["R2"], 4),
                          "note": note})
        return m

    def ablation(self) -> pl.DataFrame:
        return pl.DataFrame(self.rows)


def _timed_fit(exp: Experiment, key: str, df: pd.DataFrame, features, **params) -> Pipeline:
    t0 = time.perf_counter()
    model = fit(df, features, **params)
    exp.fit_seconds[key] = round(time.perf_counter() - t0, 2)
    return model


def run_iteration1(exp: Experiment) -> Pipeline:
    model = _timed_fit(exp, "baseline", exp.train, BASELINE_FEATURES)
    exp.add("baseline", "Iteracja 1: baseline", model, BASELINE_FEATURES, exp.test, len(exp.train),
            "cechy kalendarzowe + carrier + arr_flights, pełny test")
    # Same model scored on the filtered test set: otherwise +A would look better only
    # because its test set is easier.
    m = evaluate(model, exp.test_a, BASELINE_FEATURES)
    exp.rows.append({"key": "baseline_on_a", "step": "Baseline, test ≥30 lotów", "train_rows": len(exp.train),
                     "test_rows": m["n_test"], "n_features": len(BASELINE_FEATURES), "MAE": round(m["MAE"], 4),
                     "R2": round(m["R2"], 4), "note": "ten sam model, test przefiltrowany"})
    return model


def run_iteration2(exp: Experiment, tune_c: bool = True, n_iter: int = 12):
    train_a, test_a = exp.train_a, exp.test_a
    m_a = _timed_fit(exp, "a", train_a, BASELINE_FEATURES)
    exp.add("a", "+A: filtr ≥30 lotów", m_a, BASELINE_FEATURES, test_a, len(train_a), "baseline cechy, trening ≥30")

    m_b_only = _timed_fit(exp, "b_only", exp.train, IMPROVED_FEATURES)
    exp.add("b_only", "+B bez A (kontrola)", m_b_only, IMPROVED_FEATURES, exp.test, len(exp.train),
            "nowe cechy, pełny zbiór")

    m_ab = _timed_fit(exp, "ab", train_a, IMPROVED_FEATURES)
    exp.add("ab", "+A+B: historia, ruch, lotnisko", m_ab, IMPROVED_FEATURES, test_a, len(train_a),
            "TargetEncoder(airport) + 9 cech z zadania 1")

    final_key = "ab"
    if tune_c:
        t0 = time.perf_counter()
        search = tune(train_a, IMPROVED_FEATURES, n_iter=n_iter)
        exp.fit_seconds["abc_search"] = round(time.perf_counter() - t0, 2)
        exp.best_params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
        exp.best_params["cv_MAE"] = round(-search.best_score_, 4)
        m_abc = search.best_estimator_
        exp.add("abc", "+A+B+C: strojenie (CV 3×)", m_abc, IMPROVED_FEATURES, test_a, len(train_a),
                "RandomizedSearchCV tylko na treningu")
        if exp.rows[-1]["MAE"] <= next(r for r in exp.rows if r["key"] == "ab")["MAE"]:
            final_key = "abc"
    exp.models["final"] = exp.models[final_key]
    exp.features["final"] = list(IMPROVED_FEATURES)
    exp.final_key = final_key
    return exp.models["final"]


def temporal_holdout(df: pd.DataFrame, best_params: Optional[dict] = None, last_train_year: int = 2022) -> pl.DataFrame:
    """Robustness check: train on years <= 2022, test on 2023+ (the random split mixes months)."""
    params = {k: v for k, v in (best_params or {}).items() if k != "cv_MAE"}
    train = apply_min_flights(df[df["year"] <= last_train_year])
    test = apply_min_flights(df[df["year"] > last_train_year])
    rows = []
    for name, feats, kw in (("baseline (cechy iteracji 1)", BASELINE_FEATURES, {}),
                            ("model końcowy (A+B+C)", IMPROVED_FEATURES, params)):
        m = evaluate(fit(train, feats, **kw), test, feats)
        rows.append({"model": name, "train_years": f"2003-{last_train_year}", "test_years": f"{last_train_year + 1}-2025",
                     "train_rows": len(train), "test_rows": m["n_test"], "MAE": round(m["MAE"], 4), "R2": round(m["R2"], 4)})
    return pl.DataFrame(rows)


def params_table(exp: Experiment) -> pl.DataFrame:
    defaults = {"learning_rate": 0.1, "max_leaf_nodes": 31, "min_samples_leaf": 20, "l2_regularization": 0.0, "max_iter": 300}
    best = exp.best_params or {}
    return pl.DataFrame([{"param": k, "default": str(v), "tuned": str(best.get(k, v))} for k, v in defaults.items()]
                        + [{"param": "cv_MAE (3-fold, train)", "default": "", "tuned": str(best.get("cv_MAE", ""))},
                           {"param": "search_seconds", "default": "", "tuned": str(exp.fit_seconds.get("abc_search", ""))}])


def split_table(exp: Experiment) -> pl.DataFrame:
    return pl.DataFrame([
        {"set": "train", "rows": len(exp.train), "rows_ge_30_flights": len(exp.train_a)},
        {"set": "test", "rows": len(exp.test), "rows_ge_30_flights": len(exp.test_a)},
    ])


def save_model(exp: Experiment, path=MODEL_PATH, extra: Optional[dict] = None):
    from src.modeling import data_max_month_idx

    max_idx = data_max_month_idx()
    payload = {
        "model": exp.models["final"],
        "features": exp.features["final"],
        "baseline_model": exp.models["baseline"],
        "baseline_features": list(BASELINE_FEATURES),
        "final_step": next(r["step"] for r in exp.rows if r["key"] == exp.final_key),
        "min_flights": MIN_FLIGHTS,
        "metrics": exp.ablation().to_dicts(),
        "best_params": exp.best_params,
        "data_end": f"{max_idx // 12}-{max_idx % 12 + 1:02d}",
        "trained_at": time.strftime("%Y-%m-%d %H:%M"),
    }
    if extra:
        payload.update(extra)
    joblib.dump(payload, path, compress=3)
    return path


def save_results(tables: Dict[str, pl.DataFrame]):
    from src.results_export import save_tables_to_txt

    primary = save_tables_to_txt(tables, ML_RESULTS_TXT_PATH, title="Milestone 3 raw results (no narrative)")
    PRESENTATION_ML_RESULTS_TXT_PATH.write_text(primary.read_text(encoding="utf-8"), encoding="utf-8")
    return primary, PRESENTATION_ML_RESULTS_TXT_PATH


def simulator_examples() -> pl.DataFrame:
    from src.simulator import predict_delay

    cases = [("DL", "ATL", 2025, 7, 2000), ("DL", "ATL", 2025, 2, 2000), ("B6", "JFK", 2025, 7, 1200),
             ("AA", "ORD", 2025, 12, 1500), ("WN", "LAS", 2025, 3, 2500), ("UA", "EWR", 2025, 7, 1800),
             ("AS", "SEA", 2025, 10, 1500)]
    rows = []
    for c in cases:
        r = predict_delay(*c)
        rows.append({"carrier": c[0], "airport": c[1], "year": c[2], "month": c[3], "planned_flights": c[4],
                     "pred_delay_rate": round(r["delay_rate"], 4), "baseline_delay_rate": round(r["baseline_delay_rate"], 4),
                     "route_prev12m": None if r["features"]["route_delay_rate_prev12m"] is None
                     else round(r["features"]["route_delay_rate_prev12m"], 4),
                     "expected_delayed_flights": round(r["expected_delayed_flights"], 1),
                     "latency_ms": round(r["latency_ms"], 1)})
    return pl.DataFrame(rows)


def main() -> None:
    from src.modeling import (
        SAMPLE_PATH,
        check_sample_determinism,
        column_roles,
        extract_feature_matrix,
        noise_by_flights,
        sample_feature_matrix,
        yearly_delay_rate,
    )

    plt.switch_backend("Agg")
    con = extract_feature_matrix()
    sample = sample_feature_matrix(con)
    sample.write_parquet(SAMPLE_PATH, compression="snappy")
    print(f"Sample: {sample.height:,} rows -> {SAMPLE_PATH}")

    df = to_pandas(sample)
    train, test = split(df)
    exp = Experiment(train, test)
    run_iteration1(exp)
    run_iteration2(exp)
    ablation = exp.ablation()
    print(ablation)
    save_model(exp)
    print(f"Model saved: {MODEL_PATH}")

    final, feats = exp.models["final"], exp.features["final"]
    plot_residuals(exp.models["baseline"], test, BASELINE_FEATURES)
    plot_yearly(yearly_delay_rate(con))
    plot_ablation(ablation)
    imp = importance(final, exp.test_a, feats)
    plot_importance(imp)
    plot_pred_vs_actual(final, exp.test_a, feats)

    tables = {
        "column_roles": column_roles(sample),
        "sample_determinism": check_sample_determinism(con),
        "noise_by_flights_full_data": noise_by_flights(con),
        "split_80_20": split_table(exp),
        "ablation": ablation,
        "tuning_params": params_table(exp),
        "temporal_holdout": temporal_holdout(df, exp.best_params),
        "metrics_by_flight_bin": metrics_by_flight_bin(
            {"baseline": (exp.models["baseline"], BASELINE_FEATURES), "final": (final, feats)}, test),
        "covid_impact_baseline": covid_impact(exp.models["baseline"], test, BASELINE_FEATURES),
        "covid_impact_final": covid_impact(final, exp.test_a, feats),
        "permutation_importance_final": imp,
        "simulator_examples": simulator_examples(),
    }
    print(save_results(tables))


if __name__ == "__main__":
    main()
