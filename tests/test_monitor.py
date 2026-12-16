"""The monitoring summary, report and charts, from made-up predictions."""

import pandas as pd

from food101 import monitor


def frame(confidences):
    n = len(confidences)
    return pd.DataFrame(
        {
            "time": pd.date_range("2026-12-10", periods=n, freq="6h", tz="UTC"),
            "source": "web",
            "dish": ["pizza", "sushi"] * (n // 2) + ["pizza"] * (n % 2),
            "confidence": confidences,
            "uncertain": [c < 0.30 for c in confidences],
            "latency_ms": [100.0 + i for i in range(n)],
        }
    )


def test_summary_and_no_drift():
    s = monitor.summarize(frame([0.9, 0.7, 0.6, 0.2]))
    assert s["predictions"] == 4
    assert s["uncertain_rate"] == 0.25
    assert s["top_dishes"] == {"pizza": 2, "sushi": 2}
    assert "no sign of drift" in monitor.report_markdown(s)


def test_drift_warning_when_confidence_falls():
    s = monitor.summarize(frame([0.2, 0.3, 0.25, 0.4]))
    assert "Possible drift" in monitor.report_markdown(s)


def test_empty_history():
    empty = pd.DataFrame(columns=monitor.COLUMNS)
    s = monitor.summarize(empty)
    assert s["predictions"] == 0
    assert "No predictions yet" in monitor.report_markdown(s)
    monitor.plot(empty)


def test_plot_has_four_charts():
    assert len(monitor.plot(frame([0.9, 0.5, 0.1])).axes) == 4
