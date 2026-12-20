#!/usr/bin/env python3
"""Write the four dynamic-rupture examples of notebook 04 from the simulation outputs.

    python examples/data/dynamic/make_dynamic_examples.py SOURCE_DIR

This is the provenance of ``examples/data/dynamic/*.npz``.  SOURCE_DIR holds the slip-rate
cubes the simulations were reduced to (20 m cells, 2 ms samples; files dynamic_bilateral.npz,
dynamic_unilateral.npz, pulse_bilateral.npz, pulse_unilateral.npz), which are not distributed;
the files written here are, and they keep the settings of each simulation.

The script changes nothing in the slip rate: it only turns the rows over (the source counts
them up dip from the bottom edge, bayes2mt down dip from the top edge), moves the hypocenter
to the same frame and keeps the physical settings.  See README.md for the simulations.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bayes2mt.config import MOMENT_CONSTANT
from bayes2mt.synthetic import SlipRateModel

HERE = Path(__file__).resolve().parent
RUNS = {"crack_bilateral": "dynamic_bilateral", "crack_unilateral": "dynamic_unilateral",
        "pulse_bilateral": "pulse_bilateral", "pulse_unilateral": "pulse_unilateral"}
FRICTION = {"crack": "linear slip weakening", "pulse": "rate-and-state, slip law with flash weakening"}
KEEP = {   # settings kept in the example files: name in the source -> (name here, unit)
    "crack": {"setting_TD": ("residual_strength", "Pa"), "setting_DTAU": ("initial_minus_residual_stress", "Pa"),
              "setting_S": ("strength_excess_ratio_S", ""), "setting_DC": ("slip_weakening_distance", "m")},
    "pulse": {"setting_SN": ("normal_stress", "Pa"), "setting_F0": ("f0", ""), "setting_V0": ("V0", "m/s"),
              "setting_FW": ("weakened_friction_fw", ""), "setting_A_IN": ("a", ""),
              "setting_B_MINUS_A": ("b_minus_a", ""), "setting_VW_IN": ("weakening_slip_rate_Vw", "m/s"),
              "setting_L_STATE": ("state_evolution_distance_L", "m"),
              "setting_DTAU": ("initial_minus_weakened_stress", "Pa")},
}


def convert(source, kind):
    d = np.load(source)
    rate = d["sliprate"][::-1]                                   # rows down dip from the top edge
    hypocenter = (float(d["epicL"]), float(d["widt"]) - float(d["epicW"]))
    model = SlipRateModel(rate, float(d["dx"]), float(d["dt"]), float(d["mu"]), hypocenter)
    settings = {"vp": float(d["vp"]), "vs": float(d["vs"]), "density": float(d["rho"]),
                "patch_radius": float(d["R_patch"]), "edge_taper": float(d["taper"]),
                "nucleation_radius": float(d["r_crit"]), "simulation_cell_size": float(d["setting_DH"]),
                "friction": FRICTION[kind]}
    settings.update({new: float(d[old]) for old, (new, _) in KEEP[kind].items()})
    units = {"vp": "m/s", "vs": "m/s", "density": "kg/m3", "patch_radius": "m", "edge_taper": "m",
             "nucleation_radius": "m", "simulation_cell_size": "m"}
    units.update({new: unit for new, unit in KEEP[kind].values()})
    return model, settings, units


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("source", type=Path)
    args = ap.parse_args()
    for name, src in RUNS.items():
        kind, side = name.split("_")
        model, settings, units = convert(args.source / f"{src}.npz", kind)
        model.save(HERE / f"{name}.npz", vp=settings["vp"], vs=settings["vs"],
                   settings=json.dumps(settings), units=json.dumps(units),
                   description=f"{kind}-like {side} rupture of a {settings['patch_radius']:.0f}-m circular patch "
                               f"({settings['friction']}), FD3D_TSN (Premus et al., 2020)")
        mw = (np.log10(model.moment()) - MOMENT_CONSTANT) / 1.5
        print(f"{name}: Mw {mw:.2f}, {(HERE / f'{name}.npz').stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
