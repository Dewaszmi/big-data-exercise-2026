"""Milestone 3 live demo: Streamlit front-end for predict_delay(). Start with ``uv run bts-demo``."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import altair as alt
import pandas as pd
import streamlit as st

from src.modeling import available_routes, route_history
from src.simulator import load_bundle, predict_delay

MONTHS = ["styczeń", "luty", "marzec", "kwiecień", "maj", "czerwiec", "lipiec", "sierpień", "wrzesień",
          "październik", "listopad", "grudzień"]

st.set_page_config(page_title="BTS: symulator opóźnień", page_icon="✈️", layout="wide")


@st.cache_data
def routes() -> pd.DataFrame:
    return available_routes()


@st.cache_data
def history(carrier: str, airport: str) -> pd.DataFrame:
    df = route_history(carrier, airport)
    df["okres"] = pd.to_datetime(dict(year=df["year"], month=df["month"], day=1))
    return df


bundle = load_bundle()
all_routes = routes()

st.title("✈️ Symulator opóźnień lotów BTS")
st.caption(
    "Jaki odsetek przylotów przewoźnika na lotnisko będzie opóźniony o ≥ 15 min w danym miesiącu? "
    f"Model: {bundle['final_step']} · dane do {bundle['data_end']} · trening {bundle['trained_at']}"
)

# One carrier code can carry several historical names (mergers, rebranding): keep one label per code
carriers = (
    all_routes.groupby("carrier", as_index=False)
    .agg(carrier_name=("carrier_name", "first"), flights=("flights", "sum"))
    .sort_values("flights", ascending=False)
)
carrier_names = dict(zip(carriers["carrier"], carriers["carrier_name"]))
c1, c2, c3, c4 = st.columns([2.2, 3, 1.3, 1])
carrier = c1.selectbox(
    "Przewoźnik",
    carriers["carrier"].tolist(),
    index=carriers["carrier"].tolist().index("DL"),
    format_func=lambda c: f"{c} · {carrier_names[c]}",
)
airports = all_routes[all_routes["carrier"] == carrier].sort_values("flights", ascending=False)
airport_names = dict(zip(airports["airport"], airports["airport_name"]))
airport = c2.selectbox(
    "Lotnisko docelowe (tylko te, na które przewoźnik latał)",
    airports["airport"].tolist(),
    format_func=lambda a: f"{a} · {airport_names[a]}",
)
month = c3.selectbox("Miesiąc", range(1, 13), index=6, format_func=lambda m: MONTHS[m - 1])
year = c4.selectbox("Rok", list(range(2026, 2003, -1)), index=1)

hist = history(carrier, airport)
same_month = hist[hist["month"] == month]
default_flights = int(same_month["arr_flights"].iloc[-1]) if len(same_month) else 100
max_flights = int(max(hist["arr_flights"].max() * 1.5, 200)) if len(hist) else 2000
planned = st.slider(
    "Planowana liczba przylotów w miesiącu",
    min_value=1,
    max_value=max_flights,
    value=min(default_flights, max_flights),
    help=f"Domyślnie: liczba lotów w tym samym miesiącu w ostatnim roku z danymi. Model uczony na ≥ {bundle['min_flights']} lotach.",
)

result = predict_delay(carrier, airport, year, month, planned)
f = result["features"]

m1, m2, m3, m4 = st.columns(4)
m1.metric("Model końcowy: opóźnione loty", f"{result['delay_rate']:.1%}",
          delta=f"{(result['delay_rate'] - result['baseline_delay_rate']) * 100:+.1f} pp vs baseline", delta_color="off")
m2.metric("Oczekiwana liczba opóźnionych", f"{result['expected_delayed_flights']:.0f} z {planned}")
m3.metric("Model bazowy (iteracja 1)", f"{result['baseline_delay_rate']:.1%}")
prev = f["route_delay_rate_prev12m"]
m4.metric("Trasa: ostatnie 12 mies.", "brak danych" if prev is None else f"{prev:.1%}")

for note in result["notes"]:
    st.info(note)

left, right = st.columns([2.2, 1])
with left:
    st.subheader("Historia trasy i predykcja")
    if hist.empty:
        st.warning("Brak historii tej pary przewoźnik–lotnisko.")
    else:
        recent = hist[hist["year"] >= 2015]
        point = pd.DataFrame(
            {"okres": [pd.Timestamp(year=year, month=month, day=1)] * 2,
             "delay_rate": [result["delay_rate"], result["baseline_delay_rate"]],
             "model": ["model końcowy", "baseline"]}
        )
        line = alt.Chart(recent).mark_line(color="#3b82f6").encode(
            x=alt.X("okres:T", title=None),
            y=alt.Y("delay_rate:Q", title="opóźnione loty", axis=alt.Axis(format="%")),
            tooltip=[alt.Tooltip("okres:T", format="%Y-%m"), alt.Tooltip("delay_rate:Q", format=".1%"), "arr_flights"],
        )
        covid = alt.Chart(pd.DataFrame({"a": [pd.Timestamp("2020-03-01")], "b": [pd.Timestamp("2021-12-31")]})).mark_rect(
            opacity=0.12, color="#f59e0b").encode(x="a:T", x2="b:T")
        pts = alt.Chart(point).mark_point(size=160, filled=True).encode(
            x="okres:T", y="delay_rate:Q",
            color=alt.Color("model:N", scale=alt.Scale(domain=["model końcowy", "baseline"], range=["#e11d48", "#9ca3af"]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["model", alt.Tooltip("delay_rate:Q", format=".1%")],
        )
        st.altair_chart((covid + line + pts).properties(height=330), use_container_width=True)
        st.caption("Linia: rzeczywisty odsetek opóźnionych przylotów od 2015 r. Żółte pole: COVID. Kropki: predykcje.")

with right:
    st.subheader("Cechy podane do modelu")
    show = {k: v for k, v in f.items() if k in bundle["features"]}
    st.dataframe(
        pd.DataFrame({"cecha": list(show), "wartość": [f"{v:.4f}" if isinstance(v, float) else str(v) for v in show.values()]}),
        hide_index=True, use_container_width=True, height=330,
    )
    st.caption(f"Czas predykcji (z odczytem historii z partycji): {result['latency_ms']:.0f} ms")

with st.expander("Wyniki modeli (zbiór testowy)"):
    st.dataframe(pd.DataFrame(bundle["metrics"])[["step", "train_rows", "test_rows", "MAE", "R2"]], hide_index=True,
                 use_container_width=True)
