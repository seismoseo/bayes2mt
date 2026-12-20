# Four dynamic ruptures

The ruptures of notebook `04_dynamic_ruptures`: spontaneous dynamic ruptures of one circular patch, simulated with
the finite-difference code FD3D_TSN (Premus et al., 2020; see the acknowledgment below). Each file holds the slip rate on the fault and the
settings of its simulation; read it with `bayes2mt.synthetic.SlipRateModel.load`.

| File | Friction | Hypocenter | Mw | Static stress drop |
|---|---|---|---|---|
| `crack_bilateral.npz` | linear slip weakening | patch center | 3.96 | 4.8 MPa |
| `crack_unilateral.npz` | linear slip weakening | 250 m from the center along strike | 3.95 | 4.7 MPa |
| `pulse_bilateral.npz` | rate-and-state, slip law with flash weakening | patch center | 3.90 | 4.3 MPa |
| `pulse_unilateral.npz` | rate-and-state, slip law with flash weakening | 250 m from the center along strike | 3.91 | 4.3 MPa |

Mw from the moment with the constant of `bayes2mt.config`. Static stress drop: the energy-based average (Noda et
al., 2013) of the stress drop computed from the final slip on the 20-m cells (`stressdrop.static_stress_drop`); on
the 4-m cells of the simulations it is about 1.5 % higher.

## The simulations

- **Fault and medium.** A planar fault in a homogeneous full space: Vp 5980 m/s, Vs 3400 m/s, density 2700 kg/m³,
  shear modulus 31.2 GPa. In a full space the rupture does not depend on the orientation of the fault; the notebook
  places it on the fault plane of the Haenam example. Slip is along strike.
- **Patch.** A circle of radius 450 m, with its stress tapered to the surrounding level over the outer 30 m;
  outside it the fault cannot break.
- **Crack-like ruptures.** Linear slip weakening: initial stress 4 MPa above the residual strength (10 MPa),
  strength excess ratio S = 1.4, slip-weakening distance 6 mm. A point keeps slipping until the rupture stops.
- **Pulse-like ruptures.** Rate-and-state friction (slip law) with flash weakening, as in the SCEC benchmarks
  TPV103/104: normal stress 40 MPa, a = 0.016, b − a = 0.004, state evolution distance 5 mm, weakening slip rate
  0.15 m/s, weakened friction 0.25 (10 MPa), initial stress 8 MPa above it. A point slips for a few tens of
  milliseconds and then heals: the rupture is a pulse.
- **Nucleation.** Inside 130 m of the hypocenter the strength is lowered along a front that leaves the hypocenter
  at 0.7 Vs and stops at 130 m; beyond it the rupture runs on its own.
- **Resolution.** 4-m cells in the simulation. The files keep the slip rate on 20-m cells and 2-ms samples
  (averages that keep the slip and the moment), from the origin time, the last instant before any point slips.

`make_dynamic_examples.py` wrote the files from the simulation outputs, which are not distributed; every setting
listed above is also stored in each file (`settings`, with `units`).

## Keys

| Key | Content |
|---|---|
| `sliprate` | (n_dip, n_strike, n_time) slip rate [m/s], float32; rows down dip from the top edge, columns along strike |
| `cell_size`, `dt` | 20 m, 0.002 s |
| `rigidity` | shear modulus [Pa] |
| `hypocenter` | (along strike, down dip) [m] from the top-left corner of the grid |
| `strike`, `dip` | 0, 90 (the simulation's own vertical fault; replace them when loading) |
| `vp`, `vs` | wave speeds [m/s] |
| `settings`, `units` | the settings of the simulation (JSON) |
| `description` | one line |

## Acknowledgment

These ruptures were simulated with FD3D_TSN, the finite-difference dynamic-rupture code of Jan Premus and František
Gallovič ([Premus et al., 2020](https://doi.org/10.1785/0220190374);
[github.com/JanPremus/fd3d_TSN](https://github.com/JanPremus/fd3d_TSN), GNU General Public License). For these runs
a local copy of the code was given a forced nucleation front and, for the two pulse-like ruptures, cell-by-cell
input of the friction parameters; bayes2mt distributes only the resulting slip rates, not the code. We thank Jan
Premus and František Gallovič for making FD3D_TSN openly available.
