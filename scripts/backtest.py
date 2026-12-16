"""Rolling-origin backtest over a test window; writes results/backtest.json for the page.

Each model's forecasts are saved to data/backtest/<model>.parquet, so slow models can be run on their own and the
summary rebuilt from whatever has been run:

    uv run python scripts/backtest.py                       # all models, last full year before this month
    uv run python scripts/backtest.py --models lightgbm     # rerun one model, keep the others' saved results
    uv run python scripts/backtest.py --models              # just rebuild the summary

The published results use a fixed window; to reproduce them exactly (the default window moves with today's date):

    uv run python scripts/backtest.py --start 2025-10-01 --end 2026-09-28
"""

import argparse
import json
import subprocess
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

from vicdemand import backtest, data, features
from vicdemand.models import ENSEMBLES, LightGBM, all_models, ensemble

# Backtest-only variants that answer one question each; the nightly job doesn't run them and the page doesn't list them.
ABLATIONS = {"lightgbm_noweather": LightGBM(name="lightgbm_noweather", label="LightGBM without weather", drop=tuple(features.WEATHER))}
MODELS = all_models() | ABLATIONS
p = argparse.ArgumentParser()
first_of_month = pd.Timestamp(date.today().replace(day=1))
p.add_argument("--start", default=str((first_of_month - pd.DateOffset(years=1)).date()))
p.add_argument("--end", default=str((first_of_month - pd.Timedelta(days=3)).date()))
p.add_argument("--models", nargs="*", default=list(MODELS))
args = p.parse_args()

cache, runs = Path("data/cache"), Path("data/backtest")
runs.mkdir(parents=True, exist_ok=True)
demand, weather = data.load_demand(cache), data.load_weather(cache)
forecasts = data.load_weather_forecasts(cache)
commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
# When and from which commit each model's saved forecasts were made, since models are often rerun one at a time.
log_path = runs / "runs.json"
model_runs = json.loads(log_path.read_text()) if log_path.exists() else {}
for name in args.models:
    r = backtest.run([MODELS[name]], demand, weather, args.start, args.end, forecasts)
    r.to_parquet(runs / f"{name}.parquet")
    model_runs[name] = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "commit": commit}
    log_path.write_text(json.dumps(model_runs, indent=1))
    print(backtest.score(r).to_string(header=False))

results = pd.concat([pd.read_parquet(runs / f"{m}.parquet") for m in MODELS if (runs / f"{m}.parquet").exists()])
results = results[(results["origin"] >= args.start) & (results["origin"] <= args.end)]
for name, (label, members) in ENSEMBLES.items():
    if set(members) <= set(results["model"]):
        results = pd.concat([results, ensemble(results, name, members)])
table = backtest.score(results)
print(table.to_string())
ranges = backtest.coverage(results) if "low" in results else pd.DataFrame()
print(ranges.to_string())

# The comparisons the page quotes, so its numbers come from here rather than being typed in by hand.
# A second average (LightGBM + Timestral) answers "would swapping Timestral into the average help?"; it isn't published as a model.
alt = ensemble(results, "ensemble_timestral", ["lightgbm", "timestral"]) if {"lightgbm", "timestral"} <= set(results["model"]) else None
pool = pd.concat([results, alt]) if alt is not None else results
pairs = [("ensemble", "lightgbm"), ("ensemble", "chronos2"), ("aemo", "ensemble"), ("chronos2", "lightgbm"),
         ("timestral", "chronos2"), ("lightgbm", "timestral"), ("ensemble_timestral", "ensemble"), ("lightgbm", "lstm"), ("arima", "mstl"), ("lightgbm", "arima"),
         ("aemo", "lightgbm"), ("aemo", "timestral"), ("aemo", "chronos2"), ("lightgbm", "lightgbm_noweather")]
comparisons = [backtest.compare(pool, a, b) for a, b in pairs if {a, b} <= set(pool["model"])]
for c in comparisons:
    print(c)
monthly = (results.assign(err=(results["forecast"] - results["actual"]).abs(), month=results["origin"].dt.strftime("%Y-%m"))
           .groupby(["model", "month"])["err"].mean().round(1).reset_index().rename(columns={"err": "mae"}))

labels = {m.name: m.label for m in MODELS.values()} | {n: label for n, (label, _) in ENSEMBLES.items()}
present = [m for m in labels if m in set(results["model"])]
out = Path("results")
out.mkdir(exist_ok=True)
(out / "backtest.json").write_text(json.dumps({
    "start": args.start, "end": args.end, "weather": "archived forecasts (Open-Meteo previous runs)",
    # When this summary was rebuilt. Each model's own run is under "models": older runs record the date and the commit
    # that published their results ("published_in"); newer ones the commit they ran from.
    "run": {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "commit": commit,
            "command": f"uv run python scripts/backtest.py --start {args.start} --end {args.end}"},
    "models": [{"name": m, "label": labels[m], **({"run": model_runs[m]} if m in model_runs else {})} for m in present],
    "scores": table.reset_index().to_dict("records"),
    "relative": backtest.relative(results),
    "comparisons": comparisons,
    "ranges": ranges.reset_index().to_dict("records"),
    "monthly": monthly.to_dict("records"),
}, indent=1))
