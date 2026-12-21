#!/usr/bin/env python3
"""Write the two dynamic ruptures with some complexity of notebook 05 from the simulation outputs.

    python examples/data/dynamic/make_complex_examples.py SOURCE_DIR

This is the provenance of ``examples/data/dynamic/uneven_stress.npz`` and ``two_asperities.npz``.
SOURCE_DIR holds the slip-rate cubes the simulations were reduced to (20 m cells, 2 ms samples;
files uneven.npz and asperities.npz), which are not distributed; the files written here are, and
they keep the settings of each simulation and its input stress drop.

The script changes nothing in the slip rate: it only turns the rows over (the source counts them up
dip from the bottom edge, bayes2mt down dip from the top edge), moves the hypocenter to the same
frame and keeps the physical settings. See README.md for the simulations.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bayes2mt.config import MOMENT_CONSTANT
from bayes2mt.synthetic import SlipRateModel

HERE = Path(__file__).resolve().parent
RUNS = {"uneven_stress": "uneven", "two_asperities": "asperities"}
COMMON = {   # settings kept in both files: name in the source -> (name here, unit)
    "setting_TD": ("residual_strength", "Pa"), "setting_STRENGTH_DROP": ("strength_minus_residual", "Pa"),
    "setting_DC": ("slip_weakening_distance", "m"), "setting_TAPER": ("edge_taper", "m"),
    "setting_DH": ("simulation_cell_size", "m"),
}
KEEP = {
    "uneven": {"setting_DTAU_MEAN": ("stress_drop_mean_before_bounds", "Pa"),
               "setting_DTAU_STD": ("stress_drop_scale", "Pa"),
               "setting_CORRELATION": ("correlation_length", "m"), "setting_HURST": ("hurst_exponent", ""),
               "setting_CUTOFF": ("shortest_wavelength", "m"), "setting_SEED": ("random_seed", "")},
    "asperities": {"setting_DTAU_ASPERITY": ("asperity_stress_drop", "Pa"),
                   "setting_BACKGROUND": ("background_stress_drop", "Pa"),
                   "setting_STADIUM": ("breakable_half_width", "m")},
}


def convert(source, run):
    d = np.load(source)
    rate = d["sliprate"][::-1]                                   # rows down dip from the top edge
    hypocenter = (float(d["epicL"]), float(d["widt"]) - float(d["epicW"]))
    model = SlipRateModel(rate, float(d["dx"]), float(d["dt"]), float(d["mu"]), hypocenter)
    settings = {"vp": float(d["vp"]), "vs": float(d["vs"]), "density": float(d["rho"]),
                "friction": "linear slip weakening", "nucleation_radius": float(d["r_crit"])}
    units = {"vp": "m/s", "vs": "m/s", "density": "kg/m3", "nucleation_radius": "m"}
    for old, (new, unit) in {**COMMON, **KEEP[run]}.items():
        settings[new], units[new] = float(d[old]), unit
    if "random_seed" in settings:
        settings["random_seed"] = int(settings["random_seed"])
    if run == "uneven":
        a, b, angle = (float(v) for v in d["ellipse"])
        settings.update(patch_semi_axes=[a, b], patch_long_axis_rise=angle,
                        stress_drop_bounds=[float(v) for v in d["dtau_bounds"]])
        units.update(patch_semi_axes="m", patch_long_axis_rise="deg from strike, up dip",
                     stress_drop_bounds="Pa")
    else:
        settings["asperities"] = [[float(v) for v in row] for row in d["asperities"]]
        units["asperities"] = "m: x along strike and z up dip from the center of the grid, radius"
    stress = d["stress_drop_input"][::-1].astype(np.float32)     # same rows as the slip rate
    return model, settings, units, stress


DESCRIPTION = {
    "uneven": "rupture of an elongated, tilted elliptical patch with a random stress drop (linear slip "
              "weakening), FD3D_TSN (Premus et al., 2020)",
    "asperities": "rupture of two asperities joined by a low-stress area (linear slip weakening), "
                  "FD3D_TSN (Premus et al., 2020)",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("source", type=Path)
    args = ap.parse_args()
    for name, run in RUNS.items():
        model, settings, units, stress = convert(args.source / f"{run}.npz", run)
        model.save(HERE / f"{name}.npz", vp=settings["vp"], vs=settings["vs"],
                   settings=json.dumps(settings), units=json.dumps(units),
                   stress_drop_input=stress, description=DESCRIPTION[run])
        mw = (np.log10(model.moment()) - MOMENT_CONSTANT) / 1.5
        print(f"{name}: Mw {mw:.2f}, {(HERE / f'{name}.npz').stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
