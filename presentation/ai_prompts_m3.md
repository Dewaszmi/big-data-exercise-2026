# Milestone 3: dokumentacja użycia GenAI

Narzędzie: **Claude Code** (model Claude Opus 5.5, Anthropic) w aplikacji desktopowej, z dostępem do repozytorium i terminala.

## Prompt

Do modelu wklejono w jednej wiadomości:

1. Plan podziału Milestone 3 na 3 zadania (dane i macierz cech; model, diagnoza i symulator; demo, prezentacja i dokumentacja)
   wraz z ustaleniami: cel `delay_rate`, próg 30 lotów, ulepszenia A + B (C opcjonalnie), demo w Streamlit, prezentacja w HTML.
2. Pełną treść zasad zaliczenia i opisu Milestone 1–3 z Moodle.
3. Polecenie:

```
zrób te 3 zadania
potem zrób końcową prezentacje
robimy teraz juz milestone 3
```

## Co wygenerował model

| Element | Plik |
|---|---|
| Ścieżki M3, skrypty `uv run` | `src/config.py`, `pyproject.toml` |
| Macierz cech w DuckDB, próbka, `LEAKAGE_COLUMNS`, tabela szumu, cechy dla symulatora | `src/modeling.py` |
| Iteracje 1 i 2, diagnoza, ablacja, wykresy, eksport wyników | `src/training.py` |
| `predict_delay()` | `src/simulator.py` |
| Aplikacja Streamlit | `src/demo_app.py`, `src/demo.py` |
| Notatnik z wykonanymi komórkami | `notebooks/03_ml_model.ipynb` |
| Prezentacja HTML (z `data/ml_results.txt`, jak w M1/M2) | `presentation/bts_flight_delays_model_ml_prezentacja_koncowa.html` |
| Plan wystąpienia i pytania | `presentation/m3_plan_wystapienia.md` |

## Weryfikacja (wyniki w notatniku i `data/ml_results.txt`)

* Cechy symulatora vs cechy z SQL: 60 losowych wierszy próbki × 7 cech, 0 różnic.
* Powtarzalność próbki: 3 przebiegi na 8 wątkach i 3 na 1 wątku, ten sam hash kluczy.
* `assert_no_leakage` w każdym `fit` / `evaluate`; test, że blokuje `arr_del15`.
* Ręczny test aplikacji w przeglądarce (DL/ATL, przypadki brzegowe: rok 2003, rok 2026, 5 lotów).
* Błędy znalezione w trakcie i poprawione: niejednoznaczna kolumna w złączeniu DuckDB; fallback symulatora brał ruch
  z 2024 r. dla zapytań o 2010 r.; etykiety przewoźników z kilkoma historycznymi nazwami.
* Test w czasie dodany po zauważeniu, że losowy podział zawyża R².
