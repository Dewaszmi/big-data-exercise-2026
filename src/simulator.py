"""Milestone 3: real-time simulator on top of the trained model.

Contract shared with the Streamlit demo (task 3)::

    predict_delay(carrier: str, airport: str, year: int, month: int, planned_flights: int) -> dict
    {
        "delay_rate": float,               # improved model, share of flights delayed >= 15 min (0..1)
        "expected_delayed_flights": float, # delay_rate * planned_flights
        "baseline_delay_rate": float,      # iteration 1 model, same inputs
        "features": dict,                  # exact feature row fed to the model
        "notes": list[str],                # fallbacks / warnings in Polish, shown in the demo
        "latency_ms": float,               # feature lookup + prediction time
    }
"""

from __future__ import annotations

import time
from functools import lru_cache
from typing import Dict

import joblib
import numpy as np
import pandas as pd

from src.config import MODEL_PATH
from src.modeling import fetch_history_features


@lru_cache(maxsize=1)
def load_bundle(path: str = str(MODEL_PATH)) -> Dict[str, object]:
    try:
        return joblib.load(path)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Brak modelu {path}. Uruchom najpierw: uv run train-bts-model") from exc


def _row(features: Dict[str, object], columns) -> pd.DataFrame:
    row = {c: features[c] for c in columns}
    for c, v in row.items():
        if isinstance(v, bool):
            row[c] = int(v)
        elif v is None:
            row[c] = np.nan
    return pd.DataFrame([row], columns=list(columns))


def predict_delay(carrier: str, airport: str, year: int, month: int, planned_flights: int) -> Dict[str, object]:
    t0 = time.perf_counter()
    bundle = load_bundle()
    features = fetch_history_features(carrier, airport, int(year), int(month), float(planned_flights))
    notes = list(features.pop("notes"))
    if planned_flights < bundle["min_flights"]:
        notes.append(
            f"Model uczono na miesiącach z co najmniej {bundle['min_flights']} lotami; "
            "przy mniejszej liczbie wynik jest mało wiarygodny."
        )

    rate = float(np.clip(bundle["model"].predict(_row(features, bundle["features"]))[0], 0, 1))
    base = float(np.clip(bundle["baseline_model"].predict(_row(features, bundle["baseline_features"]))[0], 0, 1))
    return {
        "delay_rate": rate,
        "expected_delayed_flights": rate * planned_flights,
        "baseline_delay_rate": base,
        "features": features,
        "notes": notes,
        "latency_ms": (time.perf_counter() - t0) * 1000,
    }


if __name__ == "__main__":
    import json

    print(json.dumps(predict_delay("DL", "ATL", 2025, 7, 2000), indent=2, default=str, ensure_ascii=False))
