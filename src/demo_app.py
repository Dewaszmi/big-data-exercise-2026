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

ACCENT = "#1f4e79"
HISTORY_COLOR = "#a3b1c2"

st.set_page_config(page_title="Symulator opóźnień lotów", layout="centered")


def pct(value: float) -> str:
    return f"{value * 100:.1f}%".replace(".", ",")


def count(value: float) -> str:
    return f"{value:,.0f}".replace(",", "\u00a0")


def short_airport(code: str, name: str) -> str:
    """'ATL', 'Atlanta, GA: Hartsfield-Jackson...' -> 'ATL, Atlanta'."""
    return f"{code}, {name.split(':')[0].split(',')[0]}"


@st.cache_data
def routes() -> pd.DataFrame:
    return available_routes()


@st.cache_data
def history(carrier: str, airport: str) -> pd.DataFrame:
    df = route_history(carrier, airport)
    df["okres"] = pd.to_datetime(dict(year=df["year"], month=df["month"], day=1))
    return df


bundle = load_bundle()
end_year, end_month = map(int, bundle["data_end"].split("-"))
# Only months after the data ends: the 12 that follow. Further ahead the model repeats the same 12 values.
future = [((end_year * 12 + end_month - 1 + i) // 12, (end_year * 12 + end_month - 1 + i) % 12 + 1) for i in range(1, 13)]
# Forecasts only make sense for routes still flown recently
all_routes = routes()
all_routes = all_routes[all_routes["last_year"] >= end_year - 1]

st.title("Symulator opóźnień lotów")

# One carrier code can carry several historical names (mergers, rebranding): keep one label per code
carriers = (
    all_routes.groupby("carrier", as_index=False)
    .agg(carrier_name=("carrier_name", "first"), flights=("flights", "sum"))
    .sort_values("flights", ascending=False)
)
carrier_names = dict(zip(carriers["carrier"], carriers["carrier_name"]))
c1, c2, c3 = st.columns([2.4, 2, 1.8])
carrier = c1.selectbox(
    "Przewoźnik",
    carriers["carrier"].tolist(),
    index=carriers["carrier"].tolist().index("DL"),
    format_func=lambda c: carrier_names[c],
)
airports = all_routes[all_routes["carrier"] == carrier].sort_values("flights", ascending=False)
airport_names = dict(zip(airports["airport"], airports["airport_name"]))
airport = c2.selectbox(
    "Lotnisko",
    airports["airport"].tolist(),
    format_func=lambda a: short_airport(a, airport_names[a]),
)
year, month = c3.selectbox(
    "Miesiąc", future, index=[m for _, m in future].index(7), format_func=lambda ym: f"{MONTHS[ym[1] - 1]} {ym[0]}"
)

hist = history(carrier, airport)
same_month = hist[hist["month"] == month]
default_flights = int(same_month["arr_flights"].iloc[-1]) if len(same_month) else 100
max_flights = int(max(hist["arr_flights"].max() * 1.5, 200)) if len(hist) else 2000
planned = st.slider("Przyloty w miesiącu", min_value=1, max_value=max_flights, value=min(default_flights, max_flights))

result = predict_delay(carrier, airport, year, month, planned)
f = result["features"]
prev = f["route_delay_rate_prev12m"]

m1, m2, m3 = st.columns(3)
m1.metric("Prognoza opóźnionych", pct(result["delay_rate"]))
m2.metric("Liczba opóźnionych", count(result["expected_delayed_flights"]))
m3.metric("Ostatnie 12 miesięcy", "brak" if prev is None else pct(prev))

# The only message on the main screen: the prediction is unreliable. Routine notes are under "Szczegóły".
if planned < bundle["min_flights"] or f["route_months_prev12m"] == 0:
    st.warning("Za mało lotów lub danych, prognoza jest orientacyjna.")

recent = hist[hist["year"] >= 2015].assign(opis=lambda d: d["delay_rate"].map(pct))
point = pd.DataFrame(
    {"okres": [pd.Timestamp(year=year, month=month, day=1)], "delay_rate": [result["delay_rate"]],
     "opis": [pct(result["delay_rate"])]}
)
x = alt.X("okres:T", title=None, axis=alt.Axis(format="%Y", grid=False, tickCount="year"))
y = alt.Y("delay_rate:Q", title=None, axis=alt.Axis(format=".0%", tickCount=4, domain=False, ticks=False))
tooltip = [alt.Tooltip("okres:T", title="Miesiąc", format="%m.%Y"), alt.Tooltip("opis:N", title="Opóźnione")]
line = alt.Chart(recent).mark_line(color=HISTORY_COLOR, strokeWidth=1.5).encode(x=x, y=y, tooltip=tooltip)
dot = alt.Chart(point).mark_point(size=130, filled=True, opacity=1, color=ACCENT).encode(x=x, y=y, tooltip=tooltip)
label = alt.Chart(point).mark_text(dy=-16, fontSize=14, fontWeight="bold", color=ACCENT).encode(x=x, y=y, text="opis:N")
st.altair_chart((line + dot + label).properties(height=280), width="stretch")

with st.expander("Szczegóły"):
    st.write(
        f"Lot opóźniony to przylot co najmniej 15 minut po czasie. Model bazowy dla tych samych danych: "
        f"{pct(result['baseline_delay_rate'])}."
    )
    for note in result["notes"]:
        st.write(note)
    st.dataframe(pd.DataFrame(bundle["metrics"])[["step", "test_rows", "MAE", "R2"]], hide_index=True, width="stretch")
    show = {k: v for k, v in f.items() if k in bundle["features"]}
    st.dataframe(
        pd.DataFrame({"cecha": list(show), "wartość": [f"{v:.4f}" if isinstance(v, float) else str(v) for v in show.values()]}),
        hide_index=True, width="stretch",
    )
