"""Telemetry parsing, plotting and validation metrics."""

from __future__ import annotations

import json

import matplotlib
import pandas as pd
import pytest

matplotlib.use("Agg")

from thermal_twin.analysis import DataComparator  # noqa: E402
from thermal_twin.analysis.plot_telemetry import _series_sort_key, load_steps, plot_file  # noqa: E402


@pytest.fixture
def telemetry_file(tmp_path):
    events = [
        {"event": "start"},
        {"event": "step", "time": 60, "probes": {"T2": 30.0, "T10": 26.0, "T1": 40.0}},
        "not json",
        {"event": "step", "time": 120, "probes": {"T2": 35.0, "T10": 27.0, "T1": 55.0}},
        {"event": "finish"},
    ]
    path = tmp_path / "run.ndjson"
    path.write_text("\n".join(e if isinstance(e, str) else json.dumps(e) for e in events))
    return path


def test_load_steps_keeps_only_step_events(telemetry_file) -> None:
    data = load_steps(telemetry_file)
    assert data["__time__"] == [60.0, 120.0]
    assert data["T1"] == [40.0, 55.0]


def test_probe_series_sort_naturally() -> None:
    names = ["T10", "surface", "T2", "T1"]
    assert sorted(names, key=_series_sort_key) == ["T1", "T2", "T10", "surface"]


def test_plot_file_writes_image(telemetry_file, tmp_path) -> None:
    out = tmp_path / "plot.png"
    plot_file(telemetry_file, out, time_units="h")
    assert out.stat().st_size > 0


def test_rmse_against_experiment() -> None:
    sim = pd.DataFrame({"time": [0, 1, 2], "T1": [20.0, 30.0, 40.0]})
    exp = pd.DataFrame({"time": [0, 1, 2], "T1": [21.0, 29.0, 43.0]})
    assert DataComparator("unused.xlsx").rmse(sim, exp) == pytest.approx((11 / 3) ** 0.5)
