r"""Render a VTU/VTK mesh with stable colors per physical region.

This is meant for quickly generating consistent-looking figures from gmsh/meshio
exports, since default renderers can assign arbitrary colors per block.

Usage:
  python scripts/color_preview.py outputs/meshes/4_blocks_naked.vtu --png docs/figures/mesh_4_blocks_naked.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import meshio
import numpy as np
import pyvista as pv
import yaml

# Color by physical-group name (typically material names for tetra groups)
DEFAULT_COLORS: dict[str, str] = {
    # Materials
    "geopolymer": "#d97706",  # orange
    "geopolymer_uncured": "#facc15",  # bright yellow
    "brick_powder": "#8b5a2b",  # brown
    "nichrome": "#6b7280",  # gray
    "stainless_steel": "#9ca3af",  # light gray
    "silica_blanket": "#34d399",  # green
    "rockwool": "#22c55e",  # green
    "knauf_fkds_50mm": "#22c55e",  # green
    "fibran_geo_b_570_ym": "#22c55e",  # green
    "air_gap": "#38bdf8",  # light blue
    # Element names (fallback if tetra physical groups are element-tagged)
    "geopolymer_core": "#d97706",
    "heater_bedding": "#8b5a2b",
    "heater_rod": "#6b7280",
    "outer_shell": "#34d399",
    "rockwool_shell": "#22c55e",
    "knauf_fkds_50mm_shell": "#22c55e",
    "fibran_geo_b_570_ym_shell": "#22c55e",
}

DEFAULT_OPACITY: dict[str, float] = {
    "knauf_fkds_50mm": 0.05,
    "fibran_geo_b_570_ym": 0.05,
    "rockwool": 0.05,
    "silica_blanket": 0.05,
    "outer_shell": 0.05,
    "knauf_fkds_50mm_shell": 0.05,
    "fibran_geo_b_570_ym_shell": 0.05,
    "rockwool_shell": 0.05,
    "geopolymer": 0.75,
    "geopolymer_core": 0.75,
    "nichrome": 0.95,
    "heater_rod": 0.95,
    "brick_powder": 0.85,
    "heater_bedding": 0.85,
    "air_gap": 0.9,
}

EDGE_MATERIALS = {
    "geopolymer",
    "geopolymer_core",
}

DISPLAY_NAMES: dict[str, str] = {
    "nichrome": "heater rod",
    "heater_rod": "heater rod",
    "brick_powder": "heater bedding",
    "heater_bedding": "heater bedding",
    "geopolymer": "geopolymer block",
    "geopolymer_core": "geopolymer block",
    "knauf_fkds_50mm": "rockwool insulation",
    "fibran_geo_b_570_ym": "stonewool insulation",
    "rockwool": "rockwool insulation",
    "silica_blanket": "silica blanket",
    "air_gap": "air gap",
    "stainless_steel": "stainless steel",
    "outer_shell": "insulation shell",
}

MARKER_COLORS = [
    "#ef4444",  # red
    "#3b82f6",  # blue
    "#22c55e",  # green
    "#f59e0b",  # amber
    "#a855f7",  # purple
    "#06b6d4",  # cyan
]


def build_tag_name_map(mesh: meshio.Mesh) -> dict[int, str]:
    mapping: dict[int, str] = {}
    for name, (idx, _dim) in mesh.field_data.items():
        mapping[int(idx)] = name
    return mapping


def load_tag_name_map(mesh_path: Path, mesh: meshio.Mesh) -> dict[int, str]:
    mapping = build_tag_name_map(mesh)
    if mapping:
        return mapping
    if mesh_path.suffix.lower() in {".vtu", ".vtk"}:
        msh_path = mesh_path.with_suffix(".msh")
        if msh_path.exists():
            try:
                msh = meshio.read(msh_path)
            except Exception:
                return mapping
            mapping = build_tag_name_map(msh)
    return mapping


def meshio_to_pv(mesh: meshio.Mesh) -> pv.UnstructuredGrid:
    if "tetra" not in mesh.cells_dict:
        raise SystemExit("No tetra cells found in mesh")
    cells = mesh.cells_dict["tetra"]
    n_cells, npts = cells.shape
    if npts != 4:
        raise SystemExit("Expected tetra connectivity")
    # Build VTK-style cells array: [4, id0, id1, id2, id3, 4, ...]
    cell_conn = np.hstack([np.full((n_cells, 1), 4, dtype=np.int64), cells.astype(np.int64)]).ravel()
    celltypes = np.full(n_cells, pv.CellType.TETRA, dtype=np.uint8)
    return pv.UnstructuredGrid(cell_conn, celltypes, mesh.points)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mesh", type=Path, help="Path to VTU/VTK/mesh file")
    parser.add_argument("--png", type=Path, help="Optional PNG output")
    parser.add_argument("--opacity", type=float, default=0.35, help="Mesh opacity (0-1)")
    parser.add_argument("--slice-z", type=float, default=None, help="Slice at a fixed z (same units as mesh).")
    parser.add_argument("--markers-scenario", type=Path, help="Scenario YAML to plot measurement markers.")
    parser.add_argument("--block-grid-scenario", type=Path, help="Scenario YAML to overlay block boundary grid.")
    args = parser.parse_args()

    m = meshio.read(args.mesh)
    tag_to_name = load_tag_name_map(args.mesh, m)
    phys = m.cell_data_dict.get("gmsh:physical", {}).get("tetra")
    if phys is None:
        raise SystemExit("gmsh:physical cell data not found")
    phys_arr = np.asarray(phys).reshape(-1)

    grid = meshio_to_pv(m)
    grid.cell_data["region_id"] = phys_arr

    unique_ids = sorted(set(int(x) for x in phys_arr))
    palette = ["#ef4444", "#3b82f6", "#22c55e", "#a855f7", "#f59e0b", "#06b6d4", "#94a3b8"]
    lut: dict[int, str] = {}
    for idx, rid in enumerate(unique_ids):
        name = tag_to_name.get(rid, f"id_{rid}")
        color = DEFAULT_COLORS.get(name)
        if color is None:
            color = palette[idx % len(palette)]
        lut[rid] = color

    off_screen = args.png is not None
    pl = pv.Plotter(off_screen=off_screen, window_size=(1800, 1000))
    for rid in unique_ids:
        mask = grid.threshold(value=(rid - 0.5, rid + 0.5), scalars="region_id", invert=False)
        if args.slice_z is not None:
            mask = mask.slice(normal="z", origin=(0.0, 0.0, float(args.slice_z)))
        name = tag_to_name.get(rid, f"id_{rid}")
        display_name = DISPLAY_NAMES.get(name, name)
        show_edges = name in EDGE_MATERIALS
        pl.add_mesh(
            mask,
            color=lut[rid],
            show_scalar_bar=False,
            opacity=float(DEFAULT_OPACITY.get(name, args.opacity)),
            label=display_name,
            show_edges=show_edges,
            edge_color="#111111",
            line_width=1.2 if show_edges else 1.0,
        )

    if args.markers_scenario and args.markers_scenario.exists():
        scenario = yaml.safe_load(args.markers_scenario.read_text()) or {}
        measurements = scenario.get("measurements") or []
        unit_scale = {"m": 1.0, "cm": 1e-2, "mm": 1e-3}
        points = []
        labels = []
        for meas in measurements:
            pos = meas.get("position")
            if not pos or len(pos) != 3:
                continue
            units = str(meas.get("units") or "m").lower()
            scale = unit_scale.get(units, 1.0)
            points.append([float(pos[0]) * scale, float(pos[1]) * scale, float(pos[2]) * scale])
            labels.append(str(meas.get("name") or "probe"))
        if points:
            points_arr = np.array(points, dtype=float)
            bbox = grid.bounds
            span = max(bbox[1] - bbox[0], bbox[3] - bbox[2], bbox[5] - bbox[4])
            radius = max(0.002, 0.01 * span)
            for idx, point in enumerate(points_arr, start=1):
                label = labels[idx - 1] if idx - 1 < len(labels) else f"probe {idx}"
                sphere = pv.Sphere(radius=radius, center=point)
                color = MARKER_COLORS[(idx - 1) % len(MARKER_COLORS)]
                pl.add_mesh(sphere, color=color, show_edges=False, label=label)

    if args.block_grid_scenario and args.block_grid_scenario.exists():
        scenario = yaml.safe_load(args.block_grid_scenario.read_text()) or {}
        geom_path = scenario.get("geometry_file")
        if geom_path:
            geom_file = Path(geom_path)
            if not geom_file.is_absolute():
                geom_file = args.block_grid_scenario.parent / geom_file
            if geom_file.exists():
                try:
                    geom = yaml.safe_load(geom_file.read_text())
                except Exception:
                    import json

                    geom = json.loads(geom_file.read_text())
                elements = geom.get("elements") or []
                blocks = [
                    e
                    for e in elements
                    if e.get("type") == "block" and (e.get("params") or {}).get("material") == "geopolymer"
                ]
                if blocks:
                    xs = []
                    ys = []
                    zs = []
                    sizes = []
                    for blk in blocks:
                        params = blk.get("params") or {}
                        origin = params.get("origin") or [0, 0, 0]
                        size = params.get("size") or [0, 0, 0]
                        xs.append(origin[0])
                        ys.append(origin[1])
                        zs.append(origin[2])
                        sizes.append(size)
                        xs.append(origin[0] + size[0])
                        ys.append(origin[1] + size[1])
                        zs.append(origin[2] + size[2])
                    min_x, max_x = min(xs), max(xs)
                    min_y, max_y = min(ys), max(ys)
                    max_z = max(zs)
                    scale = 1e-2
                    if args.slice_z is not None:
                        z_plane_m = float(args.slice_z)
                        z_plane_cm = z_plane_m / scale
                    else:
                        z_plane_cm = float(max_z)
                        z_plane_m = z_plane_cm * scale
                    # Determine grid lines from unique origins and extents
                    x_lines = sorted(
                        set([min_x, max_x] + [((b.get("params") or {}).get("origin") or [0, 0, 0])[0] for b in blocks])
                    )
                    y_lines = sorted(
                        set([min_y, max_y] + [((b.get("params") or {}).get("origin") or [0, 0, 0])[1] for b in blocks])
                    )
                    # Add boundary lines at origin+size too
                    for blk in blocks:
                        params = blk.get("params") or {}
                        origin = params.get("origin") or [0, 0, 0]
                        size = params.get("size") or [0, 0, 0]
                        x_lines.append(origin[0] + size[0])
                        y_lines.append(origin[1] + size[1])
                    x_lines = sorted(set(x_lines))
                    y_lines = sorted(set(y_lines))
                    for x in x_lines:
                        line = pv.Line((x * scale, min_y * scale, z_plane_m), (x * scale, max_y * scale, z_plane_m))
                        pl.add_mesh(line, color="#111111", line_width=2.5, label=None)
                    for y in y_lines:
                        line = pv.Line((min_x * scale, y * scale, z_plane_m), (max_x * scale, y * scale, z_plane_m))
                        pl.add_mesh(line, color="#111111", line_width=2.5, label=None)
    pl.add_legend(bcolor="white")
    pl.add_axes()
    pl.show_bounds(grid="front")

    if args.png:
        args.png.parent.mkdir(parents=True, exist_ok=True)
        pl.show(screenshot=str(args.png))
        print(f"Saved {args.png}")
    else:
        pl.show()


if __name__ == "__main__":
    main()
