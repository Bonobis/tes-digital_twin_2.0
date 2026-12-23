# Thermal Twin: TES digital twin

[![CI](https://github.com/Bonobis/tes-digital_twin_2.0/actions/workflows/ci.yml/badge.svg)](https://github.com/Bonobis/tes-digital_twin_2.0/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)

A configurable 3D digital twin that predicts how heat moves through **thermal energy storage (TES)** block
assemblies: geopolymer blocks with embedded heater rods, contact layers and mineral-wool insulation.
You describe a test rig in JSON and YAML; Thermal Twin builds the CAD, meshes it, solves the transient
heat equation and streams virtual thermocouple readings that can be compared directly with lab measurements.

> **Related publication:** Georgiou, L., Kinanis, A., et al. (2026). Modular high-temperature geopolymer thermal
> energy storage: experimental validation and 3D modelling. *International Journal of Sustainable Engineering*,
> 19(1). https://doi.org/10.1080/19397038.2026.2740766

<table>
  <tr>
    <td><img src="docs/figures/3x3_block_rockwool_mesh.png" alt="Tetrahedral mesh of a 3x3 geopolymer block array with heater rods inside a stone-wool enclosure" width="430"></td>
    <td><img src="docs/figures/3x3_block_rockwool_results.png" alt="Simulated temperatures at four probes over 24 hours: rise to about 480 °C during 3 h of heating, then cooling to ambient" width="380"></td>
  </tr>
  <tr>
    <td align="center"><sub>3×3 block array in 10 cm stone wool, ~1.4 M tetrahedra</sub></td>
    <td align="center"><sub>Virtual thermocouples T1–T4 over a 24 h heat / cool cycle</sub></td>
  </tr>
</table>

## Highlights

- **Geometry as data.** Blocks, heater rods, bedding, insulation shells and swept helical pipes are declared in
  JSON and built on the gmsh OpenCASCADE kernel. No geometry is hard-coded in the solver.
- **Robust multi-material meshing.** Boolean fragmentation with priority-based ownership, physical groups for
  materials and boundaries, local refinement at heaters and pipes, and a mesh-quality gate. Meshes of up to
  ~1.5 M cells with thin separator layers and helical pipes.
- **Finite-volume solver (FiPy).** Implicit time stepping, temperature-dependent properties, ramped Dirichlet
  heater schedules with shut-off, and Robin boundaries (convection + linearised radiation) filterable by face.
- **Built for calibration.** Scenario files capture every assumption. Probe telemetry is streamed as NDJSON,
  shown live, and plotted or scored (RMSE) against logger data.
- **Tooling.** Typer CLI with progress reporting, Pydantic-validated configs, pytest suite with an end-to-end
  mesh-and-solve test, ruff, and GitHub Actions CI.

## How it works

```mermaid
flowchart LR
    G[geometry JSON] --> B[gmsh OCC build<br/>+ fragmentation]
    S[scenario YAML] --> B
    B --> M[tetrahedral mesh<br/>+ physical groups]
    M --> F[FiPy implicit<br/>finite-volume solve]
    P[materials.json] --> F
    S --> F
    F --> T[NDJSON probe telemetry]
    T --> V[live plot / PNG / RMSE vs. lab data]
```

In each solid region the solver integrates

$$\rho c_p \frac{\partial T}{\partial t} = \nabla\cdot(k\nabla T)$$

with heater cells held at a ramped setpoint $T_h(t)$ and exposed faces losing heat through

$$-k\,\mathbf{n}\cdot\nabla T = \left(h + 4\sigma\varepsilon T_\infty^3\right)(T - T_\infty).$$

Boundaries come in two types: `convection` applies $h$ alone, and `radiation` adds the linearised term
$4\sigma\varepsilon T_\infty^3$. The included scenarios use `convection`, so their $h$ values are effective
coefficients calibrated against measured cooling and the `emissivity` field is not used. Set `type: radiation` on
a boundary to add the linearised radiation term explicitly.

Imperfect block-to-block contact is represented by thin, explicitly meshed low-conductivity layers.
The full derivation, numerical choices and results are in the
[technical overview (PDF)](docs/technical_overview.pdf).

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"            # add ".[viz]" for the PyVista mesh renderer

# build and inspect a mesh (open the .vtu in ParaView)
thermal-twin mesh build configs/scenarios/baseline_1L.yml --preview outputs/meshes/baseline_1L.vtu

# run a transient simulation with live probe plot and telemetry log
thermal-twin simulate configs/scenarios/baseline_1L.yml \
    --live-plot --telemetry-log outputs/runs/baseline_1L.ndjson --output outputs/runs/baseline_1L.json

# turn the telemetry into a figure
python -m thermal_twin.analysis.plot_telemetry outputs/runs/baseline_1L.ndjson --save baseline_1L.png
```

`thermal-twin show-config <scenario.yml>` prints the fully validated configuration.

## Describing an experiment

A scenario binds a geometry to a heater schedule, boundary losses, probes and run settings:

```yaml
name: 3x3_block_rockwool
geometry_file: ../geometry/3x3_block_rockwool.json
materials_file: ../../materials.json
mesh: { global_size_mm: 10, rod_refinement_mm: 2.0 }
heater: { name: nichrome, max_temperature_c: 700, ramp_seconds: 300, turn_off_seconds: 10800 }
boundaries:
  - { region: outer_shell, type: convection, value: 26.2, h_coeff: 12.0, emissivity: 0.9 }
  - { region: outer_shell, type: convection, value: 26.2, h_coeff: 16.0, emissivity: 0.9, faces: ["+z"] }
measurements:
  - { name: T1, position: [10, 25, 12.5], units: cm }
total_time_s: 86400
dt_s: 120
```

Geometry elements are declared in the same spirit:

```json
{ "type": "cylinder", "name": "heater_rod",
  "params": { "radius": 0.8, "height": 20, "center": [5, 5, 13], "axis": "z",
              "material": "nichrome", "role": "heater" } }
```

### Included scenarios

| Scenario | Assembly |
| --- | --- |
| `baseline_1L`, `baseline_2L` | Single block with heater and bedding; one or two layers of ceramic-fibre blanket |
| `single_block_rockwool`, `double_block_rockwool` | One or two blocks in a 10 cm rock-wool enclosure |
| `4_blocks_naked` | 120 cm column of four blocks, bare to ambient, with contact gaps |
| `3x3_block_rockwool` | 3×3 array (central block unheated) in stone wool, 24 h heat / cool cycle |
| `pilot_scheme` | Pilot-scale 3×3 stack of four-block columns with a central helical steel pipe |

## Results gallery

| | |
| --- | --- |
| ![Single insulated block geometry](docs/figures/single_block.png) | ![Simulated probe response, single block at 700 °C](docs/figures/single_block_1L_700C_results.png) |
| Single insulated block | Probe response, 700 °C heater |
| ![Four-block column geometry](docs/figures/four_blocks.png) | ![Simulated probe response, four-block column at 600 °C](docs/figures/four_blocks_naked_600C_results.png) |
| Four-block column with contact layers | Probe response, 600 °C heater |
| ![3x3 array mid-plane slice with probe locations](docs/figures/3x3_block_rockwool_slice_xy.png) | ![Pilot-scale stack with helical pipe](docs/figures/pilot_scheme.png) |
| 3×3 array mid-plane slice and probe layout | Pilot-scale stack (~1.55 M cells) |

## Validation data

The model was calibrated against thermocouple logs from laboratory heater tests (400–700 °C, single- and
double-insulated blocks, bare multi-block columns). Those datasets belong to the wider research project and are
not published here; they are available on request. The experimental validation is reported in the
[related publication](https://doi.org/10.1080/19397038.2026.2740766). `thermal_twin.analysis.DataComparator` loads logger exports
and computes the RMSE against simulated probes.

## Repository layout

```
src/thermal_twin/
  geometry/    element registry and gmsh OCC builders (block, cylinder, shell, helix_pipe)
  meshing/     fragmentation, physical groups, refinement, quality checks, .msh/.vtu export
  solver/      FiPy finite-volume heat solver, heater schedule, Robin boundaries, probes
  scenarios/   Pydantic config schema and the runner that wires geometry → mesh → solver
  analysis/    telemetry plotting and RMSE comparison
  cli.py       `thermal-twin` command line
configs/       geometry (JSON) and scenario (YAML) definitions
materials.json temperature-dependent material catalogue (sources in docs/material_references.md)
scripts/       PyVista renderer with stable per-material colours for figures
docs/          technical overview (LaTeX + PDF), figures, material references
tests/         unit tests and an end-to-end mesh-and-solve test
```

## Development

```bash
pytest                 # full suite, including the end-to-end solve (~15 s)
pytest -m "not slow"   # unit tests only
ruff check . && ruff format --check .
```

## Author

Alexandros Kinanis: design and implementation of the geometry, meshing, solver and tooling (2025–2026).

Copyright © 2025–2026 RTD TALOS Ltd. All rights reserved; see [LICENSE](LICENSE) for terms of use.
