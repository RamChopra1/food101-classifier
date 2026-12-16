"""Prediction monitoring: record each answer, then summarize recent traffic.

Each prediction is written as one JSON line to standard output. Cloud Run sends
those lines to Cloud Logging, which keeps them, so the history survives restarts
and scaling to zero. No photo, file name or visitor address is recorded.

The dashboard reads the history back from Cloud Logging when the app runs on
Google Cloud (MONITOR_SOURCE=cloud-logging), and from memory otherwise.

What to watch: if the average confidence falls well below the test-set reference,
or the share of unsure answers rises, visitors are sending photos unlike the
training data (data drift), and the model may need new training data.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from collections import deque
from datetime import UTC, datetime, timedelta

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

# The champion on 2,000 random test photos (measured 15 Dec 2026), for comparison.
REFERENCE = {"mean_confidence": 0.693, "uncertain_rate": 0.112, "accuracy": 0.835}
COLUMNS = ["time", "source", "dish", "confidence", "uncertain", "latency_ms"]
CACHE_SECONDS = 60
DAYS = 7

_recent: deque[dict] = deque(maxlen=5000)
_cache: dict = {"at": 0.0, "frame": None}
_lock = threading.Lock()


def record(source: str, result: dict) -> None:
    """Log one prediction. Never raises: monitoring must not break predictions."""
    try:
        top = result["predictions"][0]
        event = {
            "event": "prediction",
            "source": source,
            "dish": top.label,
            "confidence": round(float(top.probability), 4),
            "uncertain": bool(result["uncertain"]),
            "latency_ms": round(float(result["latency_ms"]), 1),
        }
        print(json.dumps(event), file=sys.stdout, flush=True)
        _recent.append({**event, "time": datetime.now(UTC)})
    except Exception as exc:  # pragma: no cover
        print(f"monitoring: could not record a prediction: {exc}", file=sys.stderr)


def _from_cloud_logging(days: int = DAYS, limit: int = 5000) -> list[dict]:
    """Read recorded predictions back through the Cloud Logging API."""
    import google.auth
    from google.auth.transport.requests import AuthorizedSession

    credentials, project = google.auth.default(
        scopes=["https://www.googleapis.com/auth/logging.read"]
    )
    service = os.environ.get("K_SERVICE", "food101")  # set by Cloud Run
    since = (datetime.now(UTC) - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    body = {
        "resourceNames": [f"projects/{project}"],
        "filter": (
            'resource.type="cloud_run_revision" '
            f'AND resource.labels.service_name="{service}" '
            f'AND jsonPayload.event="prediction" AND timestamp>="{since}"'
        ),
        "orderBy": "timestamp desc",
        "pageSize": 1000,
    }
    session = AuthorizedSession(credentials)
    rows: list[dict] = []
    while len(rows) < limit:
        response = session.post(
            "https://logging.googleapis.com/v2/entries:list", json=body, timeout=15
        )
        response.raise_for_status()
        page = response.json()
        rows += [
            {**entry["jsonPayload"], "time": entry["timestamp"]}
            for entry in page.get("entries", [])
        ]
        if not page.get("nextPageToken"):
            break
        body["pageToken"] = page["nextPageToken"]
    return rows


def history() -> pd.DataFrame:
    """Recent predictions, newest first. Cached for a minute."""
    with _lock:
        if _cache["frame"] is not None and time.monotonic() - _cache["at"] < CACHE_SECONDS:
            return _cache["frame"]
        if os.environ.get("MONITOR_SOURCE") == "cloud-logging":
            rows = _from_cloud_logging()
        else:
            rows = list(reversed(_recent))
        frame = pd.DataFrame(rows, columns=COLUMNS)
        frame["time"] = pd.to_datetime(frame["time"], utc=True, format="ISO8601")
        _cache.update(at=time.monotonic(), frame=frame)
        return frame


def summarize(df: pd.DataFrame) -> dict:
    """Headline numbers, next to the test-set reference."""
    if df.empty:
        return {"predictions": 0, "reference": REFERENCE}
    return {
        "predictions": len(df),
        "since": df.time.min().isoformat(),
        "mean_confidence": round(float(df.confidence.mean()), 3),
        "uncertain_rate": round(float(df.uncertain.mean()), 3),
        "latency_ms_median": round(float(df.latency_ms.median()), 1),
        "latency_ms_p95": round(float(df.latency_ms.quantile(0.95)), 1),
        "top_dishes": df.dish.value_counts().head(5).to_dict(),
        "reference": REFERENCE,
    }


def report_markdown(summary: dict) -> str:
    if not summary["predictions"]:
        return "**No predictions yet.** Classify a photo, then refresh this page."
    drift = summary["mean_confidence"] < REFERENCE["mean_confidence"] - 0.10
    lines = [
        f"**{summary['predictions']} predictions** in the last {DAYS} days.",
        "",
        "| | Live traffic | Test-set reference |",
        "|---|---|---|",
        f"| Average confidence | {summary['mean_confidence']:.0%} "
        f"| {REFERENCE['mean_confidence']:.0%} |",
        f"| Unsure answers (under 30%) | {summary['uncertain_rate']:.0%} "
        f"| {REFERENCE['uncertain_rate']:.0%} |",
        f"| Response time, median / 95th percentile | {summary['latency_ms_median']:.0f} / "
        f"{summary['latency_ms_p95']:.0f} ms | |",
        "",
    ]
    if drift:
        lines.append(
            "**Possible drift:** confidence is more than 10 points below the test set, so "
            "visitors' photos may differ from the training photos."
        )
    else:
        lines.append("Confidence is in line with the test set: no sign of drift.")
    return "\n".join(lines)


def plot(df: pd.DataFrame):
    """Four small charts: traffic, confidence, popular dishes, response time."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    if df.empty:
        for ax in axes.flat:
            ax.axis("off")
        plt.close(fig)
        return fig
    (traffic, conf), (dishes, latency) = axes
    per_day = df.set_index("time").resample("D").size()
    traffic.bar(per_day.index.strftime("%b %d"), per_day.values, color="#4C72B0")
    traffic.set(title="Predictions per day (UTC)", ylabel="Predictions")
    traffic.tick_params(axis="x", labelrotation=45)

    conf.hist(df.confidence, bins=20, range=(0, 1), color="#4C72B0")
    conf.axvline(REFERENCE["mean_confidence"], color="black", ls="--", label="test-set average")
    conf.axvline(0.30, color="#C44E52", ls=":", label="unsure below 30%")
    conf.set(title="Confidence of the top answer", xlabel="Confidence", ylabel="Predictions")
    conf.legend(fontsize=8)

    top = df.dish.value_counts().head(10)[::-1]
    dishes.barh([d.replace("_", " ") for d in top.index], top.values, color="#4C72B0")
    dishes.set(title="Most predicted dishes", xlabel="Predictions")

    latency.hist(df.latency_ms.clip(upper=df.latency_ms.quantile(0.99)), bins=20, color="#4C72B0")
    latency.set(title="Model response time", xlabel="Milliseconds", ylabel="Predictions")
    fig.tight_layout()
    plt.close(fig)  # Gradio still draws it; this frees matplotlib's copy
    return fig
