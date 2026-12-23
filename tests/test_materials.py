"""Material catalogue integrity and interpolation."""

from __future__ import annotations

import json

import pytest

from thermal_twin.materials import MaterialCatalog

from .conftest import GEOMETRY_DIR, MATERIALS_FILE


@pytest.fixture(scope="module")
def catalog() -> MaterialCatalog:
    return MaterialCatalog.from_file(MATERIALS_FILE)


def _raw_catalog() -> dict:
    return json.loads(MATERIALS_FILE.read_text())["catalog"]


@pytest.mark.parametrize("name", sorted(_raw_catalog()))
def test_material_curves_are_complete(name: str) -> None:
    entry = _raw_catalog()[name]
    temps = entry["T"]
    assert temps == sorted(temps), "temperature samples must be increasing"
    assert "rho" in entry and "cp" in entry
    assert "k" in entry or "alpha" in entry, "need conductivity or diffusivity"
    for field in ("rho", "cp", "k", "alpha"):
        if field in entry:
            assert len(entry[field]) == len(temps), f"{field} length differs from T"
            assert all(value > 0 for value in entry[field])


def test_every_geometry_material_exists_in_catalog() -> None:
    known = set(_raw_catalog())
    for path in GEOMETRY_DIR.glob("*.json"):
        for element in json.loads(path.read_text())["elements"]:
            material = (element.get("params") or element).get("material")
            if material is not None:
                assert material in known, f"{path.name}: unknown material '{material}'"


def test_interpolation_between_samples(catalog: MaterialCatalog) -> None:
    entry = _raw_catalog()["geopolymer"]
    t0, t1 = entry["T"][0], entry["T"][1]
    midpoint = catalog.get_property("geopolymer", "rho", (t0 + t1) / 2)
    assert midpoint == pytest.approx((entry["rho"][0] + entry["rho"][1]) / 2)


def test_interpolation_clamps_outside_range(catalog: MaterialCatalog) -> None:
    entry = _raw_catalog()["geopolymer"]
    assert catalog.get_property("geopolymer", "cp", -1000) == pytest.approx(entry["cp"][0])
    assert catalog.get_property("geopolymer", "cp", 10_000) == pytest.approx(entry["cp"][-1])
