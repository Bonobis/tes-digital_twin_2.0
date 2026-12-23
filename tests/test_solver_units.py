"""Heater schedule and probe placement logic (no meshing required)."""

from __future__ import annotations

import pytest

from thermal_twin.scenarios import ScenarioRunner
from thermal_twin.scenarios.schema import ScenarioConfig
from thermal_twin.solver.core import HeaterContext

from .conftest import SCENARIO_DIR


def _heater(**overrides) -> HeaterContext:
    params = {"mask": None, "max_temp": 700.0, "ramp_seconds": 300.0, "turn_off_s": 10_800.0, "ambient": 25.0}
    params.update(overrides)
    return HeaterContext(**params)


def test_heater_ramps_linearly_from_ambient() -> None:
    heater = _heater()
    assert heater.temperature(0) == pytest.approx(25.0)
    assert heater.temperature(150) == pytest.approx(362.5)
    assert heater.temperature(300) == pytest.approx(700.0)
    assert heater.temperature(5_000) == pytest.approx(700.0)


def test_heater_returns_to_ambient_after_turn_off() -> None:
    assert _heater().temperature(10_800) == pytest.approx(25.0)


def test_heater_without_ramp_jumps_to_setpoint() -> None:
    assert _heater(ramp_seconds=0.0).temperature(0) == pytest.approx(700.0)


def test_probe_positions_are_converted_to_metres() -> None:
    config = ScenarioConfig.from_file(SCENARIO_DIR / "3x3_block_rockwool.yml")
    runner = ScenarioRunner(config)
    probes = runner._build_probes(runner.load_geometry())
    by_name = {probe.name: probe.position for probe in probes}
    assert by_name["T1"] == pytest.approx((0.10, 0.25, 0.125))


def test_unknown_probe_units_are_rejected() -> None:
    config = ScenarioConfig.from_file(SCENARIO_DIR / "3x3_block_rockwool.yml")
    config.measurements[0].units = "furlong"
    runner = ScenarioRunner(config)
    with pytest.raises(ValueError, match="Unsupported measurement units"):
        runner._build_probes(runner.load_geometry())
