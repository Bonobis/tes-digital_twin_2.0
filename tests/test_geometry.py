"""Geometry specs and bounding-box arithmetic."""

from __future__ import annotations

import pytest

from thermal_twin.geometry import BoundingBox, GeometryElement, GeometrySpec

from .conftest import GEOMETRY_DIR

GEOMETRIES = sorted(GEOMETRY_DIR.glob("*.json"))


@pytest.mark.parametrize("path", GEOMETRIES, ids=lambda p: p.stem)
def test_geometry_loads_with_registered_element_types(path) -> None:
    spec = GeometrySpec.from_file(path)
    assert spec.elements
    names = [element.name for element in spec.elements]
    assert len(names) == len(set(names)), "element names must be unique"
    for element in spec.elements:
        assert element.type in GeometryElement.registry


def test_unit_scale() -> None:
    assert GeometrySpec(units="cm").unit_scale == pytest.approx(0.01)
    assert GeometrySpec(units="MM").unit_scale == pytest.approx(0.001)


def test_unknown_unit_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unsupported geometry unit"):
        GeometrySpec(units="inch")


def test_bounding_box_expands_on_all_faces_by_default() -> None:
    box = BoundingBox((0.0, 0.0, 0.0), (10.0, 10.0, 25.0)).expand(1.5)
    assert box.origin == (-1.5, -1.5, -1.5)
    assert box.size == (13.0, 13.0, 28.0)


def test_bounding_box_expands_selected_faces_only() -> None:
    box = BoundingBox((0.0, 0.0, 0.0), (10.0, 10.0, 25.0)).expand(2.0, faces=["+z", "-x"])
    assert box.origin == (-2.0, 0.0, 0.0)
    assert box.size == (12.0, 10.0, 27.0)
