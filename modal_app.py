"""Infrastructure for the Victorian demand forecast on Modal.

This file *is* the infrastructure: Modal reads it and creates the image, storage, schedule and web endpoint it describes.

    uv run modal deploy modal_app.py          # create or update the live app (the schedule starts on deploy)
    uv run modal run modal_app.py::daily      # run the daily job once, now (e.g. right after the first deploy)

The forecasting code lives in src/vicdemand and knows nothing about Modal.

Both images install the exact versions in uv.lock, every package included (not just the ones we name), via two files
exported from it. After changing dependencies, refresh them (a test fails if they're out of date):

    uv export --frozen --only-group web --no-hashes --no-emit-project --no-header -o requirements/web.txt
    uv export --frozen --no-dev --no-emit-project --no-hashes --no-header --no-emit-package torch -o requirements/job.txt
"""

from pathlib import Path

import modal

app = modal.App("vic-demand-forecast")

# Two images (the software installed on the machine). The web endpoint only reads a JSON file, so it gets a small image
# and wakes up fast.
web_image = (
    modal.Image.debian_slim(python_version="3.13")
    .uv_pip_install(requirements=["requirements/web.txt"])
    .add_local_python_source("vicdemand")
)

HF_CACHE = "/models"


def download_weights():
    from huggingface_hub import snapshot_download

    # Into $HF_HOME, where from_pretrained looks.
    # Pinned to the exact revisions the backtest used, so a change on the Hub can't silently swap the models.
    snapshot_download("amazon/chronos-2", revision="29ec3766d36d6f73f0696f85560a422f50e8498c")
    snapshot_download("mistralai/Timestral-209M", revision="9874d252ab0aae16f7f7c999f98f98d6ad7d8365")  # Modified MIT licence, (c) 2026 Mistral AI


# The nightly job runs the models. PyTorch comes from its CPU-only index (no 2 GB of CUDA libraries: we don't use a GPU),
# so it's installed on its own first (same version as uv.lock) and left out of job.txt.
# The foundation models' weights (Chronos-2 ~480 MB, Timestral ~840 MB) are downloaded once while the image is built, not on every run.
job_image = (
    modal.Image.debian_slim(python_version="3.13")
    .apt_install("git")  # Timestral is installed from Mistral's GitHub repo, at the commit pinned in uv.lock
    .uv_pip_install("torch==2.14.1", index_url="https://download.pytorch.org/whl/cpu")
    .uv_pip_install(requirements=["requirements/job.txt"])
    .env({"HF_HOME": HF_CACHE, "HF_HUB_OFFLINE": "1"})  # offline: use the baked-in weights, never re-download at run time
    .run_function(download_weights, env={"HF_HUB_OFFLINE": "0"})
    .add_local_python_source("vicdemand")
)

# A Volume is a shared disk that outlives containers: the data cache, the forecast log and latest.json live here.
# The daily job writes it; the web endpoint only reads it.
volume = modal.Volume.from_name("vic-demand-data", create_if_missing=True)
ROOT = Path("/data")


@app.function(
    image=job_image,
    volumes={ROOT: volume},
    cpu=4,  # the weekly LSTM retrain takes a few minutes on 4 cores; daily runs take about a minute
    memory=4096,
    # 01:00 NEM time: AEMO's current-month file is updated just after midnight with the day that just finished.
    # "Australia/Brisbane" because the NEM runs on AEST all year (no daylight saving).
    schedule=modal.Cron("0 1 * * *", timezone="Australia/Brisbane"),
    timeout=30 * 60,  # the first run downloads ~8 years of data and trains everything; later runs fetch one month
    retries=2,  # AEMO or Open-Meteo hiccups shouldn't cost a day's forecast
)
def daily():
    from vicdemand.pipeline import run_daily

    latest = run_daily(ROOT)
    volume.commit()  # make the new files visible to the web endpoint's containers
    print("Forecast issued from", latest["origin"])


@app.function(
    image=web_image,
    volumes={ROOT: volume},
    min_containers=0,  # scale to zero between visits, so idle time costs nothing
    max_containers=1,  # hard ceiling on parallel machines, which also caps the bill
    cpu=0.125, memory=256,  # it only hands out a cached JSON file; a small machine also limits what a flood of requests costs
    scaledown_window=60,
)
@modal.concurrent(max_inputs=20)
@modal.asgi_app(label="vic-demand-forecast")
def web():
    from vicdemand.api import create_app

    # Containers see the Volume as it was when they started; reload picks up the daily job's latest commit.
    return create_app(ROOT, refresh=volume.reload)
