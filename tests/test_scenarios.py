"""Every shipped scenario must parse and point at files that exist."""

from __future__ import annotations

import pytest

from thermal_twin.scenarios.schema import HeaterSchedule, ScenarioConfig

from .conftest import SCENARIO_DIR

SCENARIOS = sorted(SCENARIO_DIR.glob("*.yml"))


def test_scenarios_are_present() -> None:
    assert SCENARIOS, "no scenario files found"


@pytest.mark.parametrize("path", SCENARIOS, ids=lambda p: p.stem)
def test_scenario_parses_and_resolves_paths(path) -> None:
    config = ScenarioConfig.from_file(path)
    assert config.geometry_file.is_file()
    assert config.materials_file.is_file()
    assert config.dt_s > 0
    assert config.total_time_s >= config.dt_s
    assert config.heater.max_temperature_c > 0


def test_heater_ramp_prefers_seconds_over_minutes() -> None:
    heater = HeaterSchedule(name="h", max_temperature_c=600, ramp_minutes=10, ramp_seconds=90)
    assert heater.ramp_s == 90.0


def test_heater_ramp_falls_back_to_minutes() -> None:
    heater = HeaterSchedule(name="h", max_temperature_c=600, ramp_minutes=2.5)
    assert heater.ramp_s == 150.0


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, None),
        ({"turn_off_seconds": 120}, 120.0),
        ({"turn_off_minutes": 3}, 180.0),
        ({"turn_off_hours": 3}, 10800.0),
        ({"turn_off_seconds": 60, "turn_off_hours": 3}, 60.0),
    ],
)
def test_heater_turn_off_unit_conversion(kwargs, expected) -> None:
    heater = HeaterSchedule(name="h", max_temperature_c=600, **kwargs)
    assert heater.turn_off_s == expected
