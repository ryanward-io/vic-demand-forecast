"""Rebuild the link-preview image (assets/og-results.png) from results/backtest.json.

Draws each shown model's average miss over the backtest year as a bar, then screenshots it with Playwright:

    uv run python scripts/og_image.py                      # needs Node; uses `npx playwright`
    PLAYWRIGHT=/path/to/playwright uv run python scripts/og_image.py

Rerun it after the backtest changes, and update og:image:alt in index.html to match.
"""

import html
import json
import os
import shlex
import subprocess
import tempfile
from datetime import date
from pathlib import Path

# Same as HIDDEN in assets/app.js: run, but not shown on the page.
HIDDEN = {"ensemble", "lightgbm_noweather"}
# The rows on the image, in this order of preference; the rest of the nine are on the page.
ROWS = {"aemo": "AEMO's own forecast", "lightgbm": "LightGBM (my best single model)", "timestral": "Timestral (Mistral)",
        "chronos2": "Chronos-2 (Amazon)", "lstm": "LSTM", "arima": "Seasonal cycles + weather", "naive_week": "Same day last week"}
BOLD = {"aemo", "timestral"}

bt = json.loads(Path("results/backtest.json").read_text())
mape = {}
for s in bt["scores"]:
    mape.setdefault(s["model"], {})[s["lead"]] = s["mape"]
avg = {m: (v["today"] + v["tomorrow"]) / 2 for m, v in mape.items() if m not in HIDDEN and {"today", "tomorrow"} <= set(v)}
shown = sorted((m for m in ROWS if m in avg), key=avg.get)
shown.remove("aemo")
shown.insert(0, "aemo")  # the reference sits on top, as in the page's tables
widest = max(avg[m] for m in shown)
n_models = len([m["name"] for m in bt["models"] if m["name"] not in HIDDEN and m["name"] != "aemo"])
words = {7: "seven", 8: "eight", 9: "nine", 10: "ten", 11: "eleven"}
span = f"{date.fromisoformat(bt['start']):%b %Y} – {date.fromisoformat(bt['end']):%b %Y}"

rows = "".join(
    f'<div class="row{" hl" if m in BOLD else ""}"><span class="lab">{html.escape(ROWS[m])}</span>'
    f'<span class="track"><span class="bar" style="width:{100 * avg[m] / widest:.1f}%"></span></span>'
    f'<span class="val">{avg[m]:.1f}%</span></div>' for m in shown)
page = f"""<!doctype html><html><head><meta charset="utf-8"><style>
body{{margin:0;width:1200px;height:630px;background:#f7f6f2;font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;color:#1d1f21}}
.wrap{{padding:48px 64px}} h1{{font-size:50px;line-height:1.1;margin:0 0 6px;letter-spacing:-0.5px}}
.sub{{font-size:26px;color:#5d6268;margin:0 0 22px}}
.row{{display:grid;grid-template-columns:450px 1fr 100px;align-items:center;gap:16px;height:46px;font-size:25px}}
.track{{height:26px}} .bar{{display:block;height:100%;background:#b9c3cf;border-radius:4px}}
.hl .bar{{background:#0b5cad}} .hl .lab,.hl .val{{font-weight:700}}
.val{{text-align:right;font-variant-numeric:tabular-nums}}
</style></head><body><div class="wrap"><h1>Victorian electricity demand forecast:<br>{words.get(n_models, n_models)} models vs AEMO</h1>
<p class="sub">Average miss, a year of daily forecasts ({span}). Lower is better.</p>{rows}</div></body></html>"""

with tempfile.TemporaryDirectory() as tmp:
    src = Path(tmp) / "og.html"
    src.write_text(page)
    cmd = shlex.split(os.environ.get("PLAYWRIGHT", "npx playwright"))
    subprocess.run([*cmd, "screenshot", "--viewport-size=1200,630", src.as_uri(), str(Path("assets/og-results.png").resolve())], check=True)
print("Wrote assets/og-results.png:", ", ".join(f"{m} {avg[m]:.1f}%" for m in shown))
