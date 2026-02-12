"""Quick telemetry reader/plotter for NDJSON outputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List
import re

import matplotlib.pyplot as plt
import numpy as np


def load_steps(path: Path) -> Dict[str, List[float]]:
    """Load probe data and time from an NDJSON telemetry file."""
    times: List[float] = []
    probes: Dict[str, List[float]] = {}
    with path.open() as fh:
        for line in fh:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("event") != "step":
                continue
            t = float(event.get("time", 0.0))
            times.append(t)
            for name, temp in (event.get("probes") or {}).items():
                probes.setdefault(name, []).append(float(temp))
    probes["__time__"] = times
    return probes


def _series_sort_key(name: str) -> tuple[int, int, str]:
    match = re.match(r"^[Tt](\d+)$", name)
    if match:
        return (0, int(match.group(1)), name)
    return (1, 0, name)


def plot_file(
    path: Path,
    save: Path | None = None,
    *,
    xlim: tuple[float, float] | None = None,
    title: bool = True,
    time_units: str = "s",
) -> None:
    data = load_steps(path)
    times = data.pop("__time__", [])
    if not times:
        print(f"No step data found in {path}")
        return
    if time_units == "h":
        times = [t / 3600.0 for t in times]
    plt.figure()
    for name in sorted(data.keys(), key=_series_sort_key):
        series = data[name]
        if len(series) != len(times):
            series = series[-len(times):]
        plt.plot(times, series, label=name)
    xlabel = "time (h)" if time_units == "h" else "time (s)"
    plt.xlabel(xlabel)
    plt.ylabel("temperature (?C)")
    plt.legend()
    if title:
        plt.title(path.name)
    if xlim is not None:
        plt.xlim(xlim)
        start, end = xlim
        # Force ticks to include the exact end point without extending beyond it.
        ticks = np.linspace(start, end, 9)
        if np.all(np.isclose(ticks, np.round(ticks))):
            ticks = np.round(ticks)
        plt.xticks(ticks)
    plt.grid(True)
    plt.tight_layout()
    if save:
        plt.savefig(save)
        print(f"Saved plot to {save}")
    else:
        plt.show()


def main() -> None:  # pragma: no cover
    parser = argparse.ArgumentParser(description="Plot telemetry NDJSON file(s).")
    parser.add_argument("files", nargs="+", type=Path, help="Telemetry NDJSON paths.")
    parser.add_argument("--save", type=Path, help="Optional output image path (per file adds stem).")
    parser.add_argument("--xlim-start", type=float, help="Optional x-axis start.")
    parser.add_argument("--xlim-end", type=float, help="Optional x-axis end.")
    parser.add_argument("--no-title", action="store_true", help="Disable the plot title.")
    parser.add_argument(
        "--time-units",
        choices=("s", "h"),
        default="s",
        help="Time units for the x-axis.",
    )
    args = parser.parse_args()
    xlim = None
    if args.xlim_start is not None or args.xlim_end is not None:
        start = args.xlim_start if args.xlim_start is not None else 0.0
        end = args.xlim_end if args.xlim_end is not None else start
        xlim = (start, end)
    for ndjson_path in args.files:
        out = None
        if args.save:
            out = args.save
            if out.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                out = out.with_name(f"{ndjson_path.stem}{out.suffix}")
        plot_file(ndjson_path, out, xlim=xlim, title=not args.no_title, time_units=args.time_units)


if __name__ == "__main__":  # pragma: no cover
    main()
