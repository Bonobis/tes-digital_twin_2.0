from __future__ import annotations

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCENARIO_DIR = REPO_ROOT / "configs" / "scenarios"
GEOMETRY_DIR = REPO_ROOT / "configs" / "geometry"
MATERIALS_FILE = REPO_ROOT / "materials.json"


@pytest.fixture
def repo_root() -> Path:
    return REPO_ROOT
