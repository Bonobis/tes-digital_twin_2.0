"""Build a coarse mesh and run a short solve through the public runner API."""

from __future__ import annotations

import pytest

from thermal_twin.scenarios import ScenarioRunner
from thermal_twin.scenarios.schema import MeshControls, ScenarioConfig

from .conftest import SCENARIO_DIR


@pytest.mark.slow
def test_single_block_heats_up_from_the_heater_outwards(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)  # meshes are written under ./outputs
    config = ScenarioConfig.from_file(SCENARIO_DIR / "baseline_1L.yml")
    config.mesh = MeshControls(global_size_mm=20, rod_refinement_mm=4)
    config.total_time_s = 900  # past the 660 s heater ramp
    config.dt_s = 60

    events: list[dict] = []
    result = ScenarioRunner(config, telemetry=events.append).run()

    assert result["mesh_quality"]["min"] >= config.mesh.min_quality
    assert [e["event"] for e in events if e["event"] != "step"] == ["start", "finish"]

    temps = result["probe_final_temperatures"]
    ambient = config.boundaries[0].value
    heater = temps["Ch4_on_heater"]
    assert heater == pytest.approx(config.heater.max_temperature_c, rel=0.02)
    # Temperature falls off with distance from the heater and stays above ambient.
    assert heater > temps["Ch3_near_heater"] > temps["Ch2_2cm_deep"] >= temps["Ch1_surface"] >= ambient - 0.5
