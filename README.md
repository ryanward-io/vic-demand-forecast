# Victorian electricity demand forecast

**Live:** https://ryanward.dev/vic-demand-forecast/

Can off-the-shelf AI forecast Victoria's electricity demand as well as the grid operator? Every night nine models forecast Victoria's
half-hourly electricity demand (AEMO region VIC1) for the next 48 hours: three simple benchmarks, MSTL + ETS, MSTL + ARIMA with weather,
LightGBM, an LSTM and two zero-shot foundation models (Chronos-2 and Timestral). A tenth, the average of LightGBM and Chronos-2, is still
run and scored but left off the page to keep it simple. Each forecast is logged and scored against what happened and against AEMO's own
forecast. A year-long rolling-origin backtest shows how each would have done, not just what it says today.

**Headline (backtest, Oct 2025 to Sep 2026):** AEMO's forecast is off by 4.0% on the same day and 4.4% on the next. My best single
model, LightGBM, is off by 5.4% and 5.7%; the simple benchmarks by 11 to 14%. Chronos-2 and Timestral, used off the shelf with no
training on this data, tie with LightGBM trained on seven years of it (Timestral came out after the backtest year, so it may have seen
it in training). Without the weather forecast, LightGBM is off by 8.8% and 9.6%.

**Live (18 Nov to 15 Dec 2026):** Timestral was level with AEMO, mostly because AEMO had a harder month than in the same weeks of 2025.

- **Page:** static, `index.html` + `assets/` (GitHub Pages; `_config.yml` keeps the Python code off the site).
- **API:** https://ryanward-io--vic-demand-forecast.us-east.modal.run/forecast (Modal; browsers only let pages on https://ryanward.dev read it, though anyone can call it. Responses are gzipped and cached for 10 minutes).

## How it works

| Piece | File | What it does |
| --- | --- | --- |
| Data | `src/vicdemand/data.py` | AEMO monthly price-and-demand CSVs (5-minute since 2021, averaged to half-hours) and Open-Meteo temperature for Melbourne, cached as parquet |
| Models | `src/vicdemand/models.py`, `lstm.py`, `features.py` | One interface, `forecast(demand, weather, origin, horizon)`: three benchmarks, MSTL + ETS, MSTL + ARIMA with weather, LightGBM, an LSTM, Chronos-2 and Timestral (zero-shot foundation models, each with an 80% range), a LightGBM + Chronos-2 average (not shown on the page), and AEMO's own forecast (`aemo.py`) as the reference |
| Backtest | `src/vicdemand/backtest.py`, `scripts/backtest.py` | Every day in the window: stand at midnight, forecast 96 half-hours, score MAE / RMSE / MAPE split into "today" and "tomorrow", and compare pairs of models with a bootstrap that resamples whole weeks. Learned models retrain monthly on data up to that day; after the origin, models see the archived weather *forecast*, not what happened |
| Daily job | `src/vicdemand/pipeline.py` | Refresh data, retrain learned models weekly, forecast with every model, append to the forecast log, rescore the live track record (models compared on the days they all forecast), write `latest.json` |
| API | `src/vicdemand/api.py` | `GET /forecast` returns `latest.json` |
| Infrastructure | `modal_app.py` | Image, Volume, 01:00 AEST cron, web endpoint and their cost limits |

## Running it

```sh
uv sync
uv run pytest
uv run python scripts/backtest.py --start 2025-10-01 --end 2026-09-28   # the published backtest -> results/backtest.json
uv run python scripts/og_image.py           # rebuild the link-preview image from results/backtest.json (needs Node for Playwright)
uv run python dev.py                        # daily job, then page + API on http://localhost:8002/?api=http://localhost:8002

uv run modal deploy modal_app.py            # deploy (starts the nightly schedule); images install requirements/*.txt, exported from uv.lock
uv run modal run modal_app.py::daily        # run the nightly job now (a rerun never replaces a forecast already logged)
```

The published models weren't all run from the same commit: each was rerun on its own as it changed. `results/backtest.json` records,
for each model, when its forecasts were made and the commit they were made from or first published in. Rerunning every model at HEAD
should come close, but isn't guaranteed to match to the last MW. The backtest also runs one variant the nightly job doesn't, LightGBM
without any weather features, to measure how much the weather adds.

## Data, licences and attribution

| Source | Used for | Terms |
| --- | --- | --- |
| [AEMO aggregated price and demand data](https://aemo.com.au/energy-systems/electricity/national-electricity-market-nem/data-nem/aggregated-data), VIC1 | Actual demand | © AEMO. [Copyright permissions](https://www.aemo.com.au/privacy-and-legal-notices/copyright-permissions): any purpose, with accurate attribution to AEMO as author |
| [NEMWEB](https://nemweb.com.au/Reports/) pre-dispatch (PredispatchIS) and ST PASA reports | AEMO's own forecast, the reference | As above. This project is independent and not endorsed by AEMO |
| [Open-Meteo](https://open-meteo.com/) historical, forecast and previous-runs APIs | Temperature and solar radiation for Melbourne | [CC BY 4.0](https://open-meteo.com/en/license); the free API is for non-commercial use (this site has no ads or subscriptions) and < 10,000 calls a day (I make a handful). ERA5 reanalysis contains modified Copernicus Climate Change Service information |
| [Chronos-2](https://huggingface.co/amazon/chronos-2) (Amazon) | Foundation model | Apache 2.0. Paper: [Chronos-2: From Univariate to Universal Forecasting](https://arxiv.org/abs/2510.15821) |
| [Timestral-209M](https://huggingface.co/mistralai/Timestral-209M) (Mistral AI) | Foundation model | Weights: [Modified MIT](https://huggingface.co/mistralai/Timestral-209M/blob/main/LICENSE), attribution "2026 - Mistral AI"; no rights for companies (or employees of companies) with revenue above US$20M a month. Inference code [`mistralai/timestral`](https://github.com/mistralai/timestral): Apache 2.0. Weights are downloaded at build time, never committed |
| Python libraries (pandas, NumPy, LightGBM, statsforecast, PyTorch, Transformers, holidays, FastAPI, ...) | Everything else | MIT / BSD / Apache 2.0 |

The code is MIT. The repo publishes only derived results (scores in `results/`); the live API republishes a week of AEMO demand and AEMO's
forecast alongside mine, with attribution on the page. Forecasts are for interest only, not for operational or trading use.

Times are NEM time (AEST, UTC+10 all year). Half-hours are labelled by their end, as AEMO does.
