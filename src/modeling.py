"""Milestone 3, task 1: feature matrix extraction from the Hive-partitioned lakehouse.

Every feature is computed in DuckDB on the FULL cleaned dataset (397k rows) and only then
sampled with reservoir sampling. Rolling-window features must see the whole history of a
route, otherwise a 100k sample would leave holes in the 12-month windows.

Unit of observation: one (carrier, airport, year, month) row. Target: ``delay_rate``
(share of arrivals delayed >= 15 min).
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

import duckdb
import pandas as pd
import polars as pl

from src.config import BTS_PARTITIONED_GLOB, SAMPLE_PATH

SAMPLE_SIZE = 100_000
SAMPLE_SEED = 42
MIN_FLIGHTS = 30  # Iteration 2A noise threshold (used by training and simulator)

NYC_AIRPORTS = ("JFK", "LGA", "EWR")
# FAA "large hub" airports (>= 1% of US enplanements). A fixed list, so the flag does not
# depend on traffic computed from the target period.
HUB_AIRPORTS = (
    "ATL", "DFW", "DEN", "ORD", "LAX", "JFK", "LAS", "MCO", "MIA", "CLT", "SEA", "PHX",
    "EWR", "SFO", "IAH", "BOS", "FLL", "MSP", "LGA", "DTW", "PHL", "SLC", "BWI", "DCA",
    "SAN", "IAD", "TPA", "BNA", "AUS", "MDW", "HNL", "DAL",
)

TARGET = "delay_rate"
KEY_COLUMNS = ["year", "month", "month_idx", "carrier", "airport"]
LABEL_COLUMNS = ["carrier_name", "airport_name"]

CALENDAR_FEATURES = ["year", "month", "quarter", "is_peak_travel_month", "is_covid_period"]
BASELINE_FEATURES = CALENDAR_FEATURES + ["carrier", "arr_flights"]
HISTORY_FEATURES = [
    "route_delay_rate_lag12",      # same route, same calendar month one year earlier
    "route_delay_rate_prev12m",    # same route, flight-weighted mean of months t-12 .. t-1
    "route_months_prev12m",        # how many of those 12 months the route actually flew
    "airport_delay_rate_prev12m",  # all carriers at the airport, months t-12 .. t-1
    "carrier_delay_rate_prev12m",  # carrier network-wide, months t-12 .. t-1
]
CONGESTION_FEATURES = ["airport_total_flights", "carrier_share_at_airport"]
FLAG_FEATURES = ["is_nyc_airport", "is_hub"]
IMPROVED_FEATURES = BASELINE_FEATURES + ["airport"] + HISTORY_FEATURES + CONGESTION_FEATURES + FLAG_FEATURES

# Everything measured AFTER the month happened. The target is derived from these columns
# (delay_rate = arr_del15 / arr_flights), so any of them in X is the BTS analogue of using
# total_amount to predict tip_amount.
LEAKAGE_COLUMNS = [
    "arr_del15", "carrier_ct", "weather_ct", "nas_ct", "security_ct", "late_aircraft_ct",
    "arr_cancelled", "arr_diverted", "arr_delay", "carrier_delay", "weather_delay", "nas_delay",
    "security_delay", "late_aircraft_delay", "operated_flights", "arr_delay_hours",
    "cancellation_rate", "diversion_rate", "avg_delay_minutes_per_delayed_flight",
    "avg_delay_minutes_per_operated_flight", "carrier_delay_share", "weather_delay_share",
    "nas_delay_share", "security_delay_share", "late_aircraft_delay_share", "dominant_delay_cause",
    TARGET,
]

FLIGHT_BINS = [(1, 9), (10, 29), (30, 99), (100, 499), (500, None)]


def _parquet_source(glob: Path | str = BTS_PARTITIONED_GLOB) -> str:
    return f"read_parquet('{glob}', hive_partitioning = true)"


def _hub_list_sql(codes) -> str:
    return ", ".join(f"'{c}'" for c in codes)


def feature_matrix_sql(glob: Path | str = BTS_PARTITIONED_GLOB) -> str:
    """SQL that builds the full feature matrix (one row per carrier-airport-month)."""
    leak = ", ".join(c for c in LEAKAGE_COLUMNS if c not in ("arr_del15", TARGET))
    return f"""
    WITH base AS (
        SELECT
            year, month, (year * 12 + month - 1) AS month_idx,
            carrier, carrier_name, airport, airport_name,
            quarter, is_peak_travel_month, is_covid_period,
            arr_flights, arr_del15, delay_rate,
            {leak}
        FROM {_parquet_source(glob)}
    ),
    -- Window frames use RANGE over month_idx, not ROWS: a route that skipped some months
    -- must not reach back further than 12 calendar months.
    route_hist AS (
        SELECT
            carrier, airport, month_idx,
            SUM(arr_del15) OVER w / NULLIF(SUM(arr_flights) OVER w, 0) AS route_delay_rate_prev12m,
            COUNT(*) OVER w AS route_months_prev12m
        FROM base
        WINDOW w AS (PARTITION BY carrier, airport ORDER BY month_idx
                     RANGE BETWEEN 12 PRECEDING AND 1 PRECEDING)
    ),
    airport_month AS (
        SELECT airport, month_idx, SUM(arr_flights) AS flights, SUM(arr_del15) AS delayed
        FROM base GROUP BY airport, month_idx
    ),
    airport_hist AS (
        SELECT
            airport, month_idx,
            flights AS airport_total_flights,
            SUM(delayed) OVER w / NULLIF(SUM(flights) OVER w, 0) AS airport_delay_rate_prev12m
        FROM airport_month
        WINDOW w AS (PARTITION BY airport ORDER BY month_idx RANGE BETWEEN 12 PRECEDING AND 1 PRECEDING)
    ),
    carrier_month AS (
        SELECT carrier, month_idx, SUM(arr_flights) AS flights, SUM(arr_del15) AS delayed
        FROM base GROUP BY carrier, month_idx
    ),
    carrier_hist AS (
        SELECT
            carrier, month_idx,
            SUM(delayed) OVER w / NULLIF(SUM(flights) OVER w, 0) AS carrier_delay_rate_prev12m
        FROM carrier_month
        WINDOW w AS (PARTITION BY carrier ORDER BY month_idx RANGE BETWEEN 12 PRECEDING AND 1 PRECEDING)
    )
    SELECT
        b.*,
        lag12.delay_rate AS route_delay_rate_lag12,
        rh.route_delay_rate_prev12m,
        rh.route_months_prev12m,
        ah.airport_delay_rate_prev12m,
        ch.carrier_delay_rate_prev12m,
        ah.airport_total_flights,
        b.arr_flights / ah.airport_total_flights AS carrier_share_at_airport,
        b.airport IN ({_hub_list_sql(NYC_AIRPORTS)}) AS is_nyc_airport,
        b.airport IN ({_hub_list_sql(HUB_AIRPORTS)}) AS is_hub
    FROM base b
    LEFT JOIN base lag12
        ON lag12.carrier = b.carrier AND lag12.airport = b.airport AND lag12.month_idx = b.month_idx - 12
    JOIN route_hist rh ON rh.carrier = b.carrier AND rh.airport = b.airport AND rh.month_idx = b.month_idx
    JOIN airport_hist ah ON ah.airport = b.airport AND ah.month_idx = b.month_idx
    JOIN carrier_hist ch ON ch.carrier = b.carrier AND ch.month_idx = b.month_idx
    ORDER BY b.carrier, b.airport, b.month_idx
    """


def extract_feature_matrix(
    con: Optional[duckdb.DuckDBPyConnection] = None,
    glob: Path | str = BTS_PARTITIONED_GLOB,
    table: str = "feature_matrix",
) -> duckdb.DuckDBPyConnection:
    """Materialise the full feature matrix as a DuckDB table (sorted, so sampling is stable)."""
    con = con or duckdb.connect()
    con.execute(f"CREATE OR REPLACE TABLE {table} AS {feature_matrix_sql(glob)}")
    return con


def sample_feature_matrix(
    con: duckdb.DuckDBPyConnection,
    n_rows: int = SAMPLE_SIZE,
    seed: int = SAMPLE_SEED,
    table: str = "feature_matrix",
    single_thread: bool = True,
) -> pl.DataFrame:
    """Reservoir sample from the materialised feature table.

    ``REPEATABLE`` fixes the seed, but with several threads the order in which rows reach
    the reservoir can change between runs. ``single_thread=True`` makes the sample stable
    (see :func:`check_sample_determinism`).
    """
    if single_thread:
        previous = con.execute("SELECT current_setting('threads')").fetchone()[0]
        con.execute("SET threads = 1")
    try:
        df = con.execute(
            f"SELECT * FROM {table} USING SAMPLE reservoir({n_rows} ROWS) REPEATABLE ({seed})"
        ).pl()
    finally:
        if single_thread:
            con.execute(f"SET threads = {previous}")
    return df.sort("carrier", "airport", "month_idx")


def sample_fingerprint(df: pl.DataFrame) -> str:
    keys = df.select(KEY_COLUMNS).sort("carrier", "airport", "month_idx")
    return hashlib.sha256(keys.write_csv().encode()).hexdigest()[:16]


def check_sample_determinism(
    con: duckdb.DuckDBPyConnection, runs: int = 3, threads: int = 8, table: str = "feature_matrix"
) -> pl.DataFrame:
    """Draw the same REPEATABLE(42) sample several times with many threads and with one thread."""
    rows = []
    for mode, single in (("multi_thread", False), ("single_thread", True)):
        con.execute(f"SET threads = {threads}")
        prints = [sample_fingerprint(sample_feature_matrix(con, table=table, single_thread=single)) for _ in range(runs)]
        rows.append(
            {
                "mode": mode,
                "threads": 1 if single else threads,
                "runs": runs,
                "distinct_samples": len(set(prints)),
                "fingerprints": " ".join(prints),
            }
        )
    return pl.DataFrame(rows)


def build_sample(path: Path | str = SAMPLE_PATH, con: Optional[duckdb.DuckDBPyConnection] = None) -> pl.DataFrame:
    con = extract_feature_matrix(con)
    sample = sample_feature_matrix(con)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sample.write_parquet(path, compression="snappy")
    return sample


def load_sample(path: Path | str = SAMPLE_PATH) -> pl.DataFrame:
    path = Path(path)
    if not path.exists():
        return build_sample(path)
    return pl.read_parquet(path)


def column_roles(df: pl.DataFrame) -> pl.DataFrame:
    """Contract between task 1 and task 2: what every column in the sample is."""
    descriptions = {
        "year": "calendar", "month": "calendar", "quarter": "calendar",
        "is_peak_travel_month": "calendar flag (VI-VIII, XII)", "is_covid_period": "calendar flag (III 2020-XII 2021)",
        "carrier": "categorical, 38 codes (native HGBR category)", "airport": "categorical, 420 codes (TargetEncoder)",
        "arr_flights": "scheduled arrivals, known before the month (simulator input)",
        "route_delay_rate_lag12": "route delay_rate 12 months earlier",
        "route_delay_rate_prev12m": "route delay_rate over months t-12..t-1 (flight-weighted)",
        "route_months_prev12m": "months with data in t-12..t-1",
        "airport_delay_rate_prev12m": "airport delay_rate over t-12..t-1, all carriers",
        "carrier_delay_rate_prev12m": "carrier delay_rate over t-12..t-1, whole network",
        "airport_total_flights": "all carriers' arrivals at the airport that month",
        "carrier_share_at_airport": "arr_flights / airport_total_flights",
        "is_nyc_airport": "JFK, LGA, EWR", "is_hub": "FAA large hub (32 airports)",
        TARGET: "arr_del15 / arr_flights",
    }
    rows = []
    for name, dtype in df.schema.items():
        if name == TARGET:
            role = "target"
        elif name in LEAKAGE_COLUMNS:
            role = "leakage"
        elif name in BASELINE_FEATURES:
            role = "feature_baseline"
        elif name in IMPROVED_FEATURES:
            role = "feature_iteration2"
        elif name in LABEL_COLUMNS:
            role = "label_only"
        else:
            role = "key"
        rows.append({"column": name, "dtype": str(dtype), "role": role, "description": descriptions.get(name, "")})
    return pl.DataFrame(rows)


def assert_no_leakage(X: pd.DataFrame | pl.DataFrame) -> None:
    leaked = sorted(set(X.columns) & set(LEAKAGE_COLUMNS))
    assert not leaked, f"Data leakage: {leaked} must not be used as features"


def _bin_label(lo: int, hi: Optional[int]) -> str:
    return f"{lo}+" if hi is None else f"{lo}-{hi}"


def flight_bin_expr(col: str = "arr_flights") -> pl.Expr:
    expr = pl.when(False).then(pl.lit(None, dtype=pl.String))
    for lo, hi in FLIGHT_BINS:
        cond = pl.col(col) >= lo if hi is None else pl.col(col).is_between(lo, hi)
        expr = expr.when(cond).then(pl.lit(_bin_label(lo, hi)))
    return expr


def flight_bin_labels() -> List[str]:
    return [_bin_label(lo, hi) for lo, hi in FLIGHT_BINS]


def noise_by_flights(con: duckdb.DuckDBPyConnection, table: str = "feature_matrix") -> pl.DataFrame:
    """How noisy is delay_rate when only a handful of flights are behind it? (full dataset)"""
    df = con.execute(f"SELECT arr_flights, delay_rate FROM {table}").pl()
    total = df.height
    order = {label: i for i, label in enumerate(flight_bin_labels())}
    return (
        df.with_columns(flights_bin=flight_bin_expr())
        .group_by("flights_bin")
        .agg(
            rows=pl.len(),
            mean_delay_rate=pl.col(TARGET).mean().round(4),
            std_delay_rate=pl.col(TARGET).std().round(4),
            share_rate_0=(pl.col(TARGET) == 0).mean().round(4),
            share_rate_1=(pl.col(TARGET) == 1).mean().round(4),
        )
        .with_columns(
            share_rows=(pl.col("rows") / total).round(4),
            share_rate_0_or_1=(pl.col("share_rate_0") + pl.col("share_rate_1")).round(4),
        )
        .sort(pl.col("flights_bin").replace_strict(order, return_dtype=pl.Int32))
        .select("flights_bin", "rows", "share_rows", "mean_delay_rate", "std_delay_rate",
                "share_rate_0", "share_rate_1", "share_rate_0_or_1")
    )


def yearly_delay_rate(con: duckdb.DuckDBPyConnection, table: str = "feature_matrix") -> pl.DataFrame:
    return con.execute(
        f"""SELECT year, SUM(arr_del15) / SUM(arr_flights) AS delay_rate, SUM(arr_flights) AS flights
            FROM {table} GROUP BY year ORDER BY year"""
    ).pl()


# ---------------------------------------------------------------------------
# Historical features for a single (carrier, airport, year, month): used by the simulator
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _history_connection() -> duckdb.DuckDBPyConnection:
    return duckdb.connect()


@lru_cache(maxsize=1)
def data_max_month_idx(glob: str = str(BTS_PARTITIONED_GLOB)) -> int:
    return _history_connection().execute(f"SELECT MAX(year * 12 + month - 1) FROM {_parquet_source(glob)}").fetchone()[0]


def _weighted_rate(df: pd.DataFrame) -> Optional[float]:
    flights = df["arr_flights"].sum()
    return float(df["arr_del15"].sum() / flights) if len(df) and flights > 0 else None


def route_history(carrier: str, airport: str, glob: str = str(BTS_PARTITIONED_GLOB)) -> pd.DataFrame:
    """Monthly history of one route. The carrier filter hits only one Hive partition."""
    return _history_connection().execute(
        f"""SELECT year, month, year * 12 + month - 1 AS month_idx, arr_flights, arr_del15,
                   arr_del15 / arr_flights AS delay_rate
            FROM {_parquet_source(glob)}
            WHERE carrier = ? AND airport = ? ORDER BY month_idx""",
        [carrier, airport],
    ).df()


def fetch_history_features(
    carrier: str,
    airport: str,
    year: int,
    month: int,
    planned_flights: Optional[float] = None,
    glob: str = str(BTS_PARTITIONED_GLOB),
) -> Dict[str, object]:
    """Same features as :func:`feature_matrix_sql`, computed for one (possibly future) month.

    Data ends in January 2025. For a later target month the 12-month windows are anchored at
    the last available month and ``lag12``/airport traffic fall back to the most recent
    year with the same calendar month. Every fallback is reported in ``notes``.
    """
    con = _history_connection()
    target_idx = year * 12 + month - 1
    max_idx = data_max_month_idx(glob)
    notes: List[str] = []

    route = route_history(carrier, airport, glob)
    airport_df = con.execute(
        f"""SELECT carrier, year * 12 + month - 1 AS month_idx, month, arr_flights, arr_del15
            FROM {_parquet_source(glob)} WHERE airport = ?""",
        [airport],
    ).df()
    carrier_df = con.execute(
        f"""SELECT year * 12 + month - 1 AS month_idx, SUM(arr_flights) AS arr_flights, SUM(arr_del15) AS arr_del15
            FROM {_parquet_source(glob)} WHERE carrier = ? GROUP BY ALL""",
        [carrier],
    ).df()

    anchor = min(target_idx, max_idx + 1)
    if anchor < target_idx:
        notes.append(
            f"Dane kończą się na {max_idx // 12}-{max_idx % 12 + 1:02d}: historia 12 mies. liczona do tego miesiąca."
        )

    def window(df: pd.DataFrame) -> pd.DataFrame:
        return df[(df["month_idx"] >= anchor - 12) & (df["month_idx"] <= anchor - 1)]

    route_window = window(route)

    # lag 12: same calendar month one year earlier, or the latest available same calendar month
    lag_idx = target_idx - 12
    if lag_idx > max_idx:
        same_month = route[(route["month"] == month) & (route["month_idx"] <= max_idx)]
        lag_idx = int(same_month["month_idx"].max()) if len(same_month) else None
        if lag_idx is not None:
            notes.append(f"lag12 wzięty z {lag_idx // 12}-{month:02d} (najnowszy dostępny ten sam miesiąc).")
    lag_row = route[route["month_idx"] == lag_idx] if lag_idx is not None else route.iloc[0:0]
    lag12 = float(lag_row["delay_rate"].iloc[0]) if len(lag_row) else None

    # airport traffic in the target month: other carriers' flights + planned flights of this carrier
    traffic_idx = target_idx
    if target_idx > max_idx or not (airport_df["month_idx"] == target_idx).any():
        same = airport_df.loc[airport_df["month"] == month, "month_idx"]
        # closest year with the same calendar month (the latest one for a future target)
        traffic_idx = int(same.iloc[(same - target_idx).abs().argmin()]) if len(same) else None
        if traffic_idx is not None and traffic_idx != target_idx:
            notes.append(f"Ruch innych przewoźników na lotnisku wzięty z {traffic_idx // 12}-{month:02d}.")
    at_idx = airport_df[airport_df["month_idx"] == traffic_idx] if traffic_idx is not None else airport_df.iloc[0:0]
    other_flights = float(at_idx.loc[at_idx["carrier"] != carrier, "arr_flights"].sum())
    own_actual = at_idx.loc[at_idx["carrier"] == carrier, "arr_flights"]
    if planned_flights is None:
        planned_flights = float(own_actual.iloc[0]) if len(own_actual) else float("nan")
    airport_total = other_flights + planned_flights

    if route.empty:
        notes.append("Przewoźnik nie latał na to lotnisko w danych: brak historii trasy.")
    elif route_window.empty:
        notes.append("Brak lotów na tej trasie w 12 poprzednich miesiącach: model opiera się na kalendarzu i lotnisku.")

    return {
        "carrier": carrier,
        "airport": airport,
        "year": year,
        "month": month,
        "quarter": (month - 1) // 3 + 1,
        "is_peak_travel_month": month in (6, 7, 8, 12),
        "is_covid_period": (2020, 3) <= (year, month) <= (2021, 12),
        "arr_flights": planned_flights,
        "route_delay_rate_lag12": lag12,
        "route_delay_rate_prev12m": _weighted_rate(route_window),
        "route_months_prev12m": int(len(route_window)),
        "airport_delay_rate_prev12m": _weighted_rate(
            window(airport_df.groupby("month_idx", as_index=False)[["arr_flights", "arr_del15"]].sum())
        ),
        "carrier_delay_rate_prev12m": _weighted_rate(window(carrier_df)),
        "airport_total_flights": airport_total,
        "carrier_share_at_airport": planned_flights / airport_total if airport_total else None,
        "is_nyc_airport": airport in NYC_AIRPORTS,
        "is_hub": airport in HUB_AIRPORTS,
        "notes": notes,
    }


def available_routes(glob: str = str(BTS_PARTITIONED_GLOB)) -> pd.DataFrame:
    """Carrier-airport pairs with names and volume, for the demo's select boxes."""
    return _history_connection().execute(
        f"""SELECT carrier, ANY_VALUE(carrier_name) AS carrier_name, airport, ANY_VALUE(airport_name) AS airport_name,
                   SUM(arr_flights) AS flights, MAX(year) AS last_year
            FROM {_parquet_source(glob)} GROUP BY carrier, airport ORDER BY carrier, flights DESC"""
    ).df()


def main() -> None:
    con = extract_feature_matrix()
    n = con.execute("SELECT COUNT(*) FROM feature_matrix").fetchone()[0]
    print(f"Feature matrix: {n:,} rows")
    sample = sample_feature_matrix(con)
    sample.write_parquet(SAMPLE_PATH, compression="snappy")
    print(f"Sample written: {SAMPLE_PATH} ({sample.height:,} rows x {sample.width} cols)")
    print(check_sample_determinism(con))
    print(noise_by_flights(con))


if __name__ == "__main__":
    main()
