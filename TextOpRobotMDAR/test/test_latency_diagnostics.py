import csv
from collections import deque

import pytest

from robotmdar.planner.planner_dar import (
    _save_latency_diagnostics,
)


def test_latency_diagnostics_export_png_svg_and_statistics(tmp_path):
    samples = deque([
        {
            "actual_ms": 100.0,
            "predicted_ms": float("nan"),
            "preprocess_ms": 20.0,
            "infer_ms": 70.0,
            "postprocess_ms": 10.0,
            "bias_ms": float("nan"),
            "bias_ema_ms": float("nan"),
        },
        {
            "actual_ms": 120.0,
            "predicted_ms": 100.0,
            "preprocess_ms": 30.0,
            "infer_ms": 75.0,
            "postprocess_ms": 15.0,
            "bias_ms": 20.0,
            "bias_ema_ms": 20.0,
        },
        {
            "actual_ms": 80.0,
            "predicted_ms": 110.0,
            "preprocess_ms": 10.0,
            "infer_ms": 65.0,
            "postprocess_ms": 5.0,
            "bias_ms": -30.0,
            "bias_ema_ms": 10.0,
        },
    ])
    png_path = tmp_path / "latency_compensation.png"

    _save_latency_diagnostics(samples, png_path)

    svg_path = tmp_path / "latency_compensation.svg"
    component_path = tmp_path / "latency_compensation_statistics.csv"
    error_path = (
        tmp_path / "latency_compensation_prediction_error_statistics.csv")
    assert png_path.stat().st_size > 0
    assert svg_path.read_text(encoding="utf-8").lstrip().startswith("<?xml")

    with component_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["component"] for row in rows] == [
        "Preprocessing", "Model inference", "Postprocessing", "End-to-end"]
    assert float(rows[-1]["mean_ms"]) == pytest.approx(100.0)
    assert float(rows[-1]["p95_ms"]) == pytest.approx(118.0)

    with error_path.open(newline="", encoding="utf-8") as handle:
        error_rows = list(csv.DictReader(handle))
    assert [row["metric"] for row in error_rows] == [
        "MAE", "RMSE", "P95 absolute error"]
    assert float(error_rows[0]["value_ms"]) == pytest.approx(25.0)
    assert int(error_rows[0]["sample_count"]) == 2
