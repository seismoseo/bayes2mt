# bayes2mt

Rupture length, width, directivity and stress drop of small earthquakes from **second-degree
moments**, using apparent source time functions (ASTFs) obtained with empirical Green's functions
(EGFs).

<p align="center">
  <img src="docs/images/astfs_by_azimuth.png" width="41%" alt="ASTFs of the example event by azimuth">
  <img src="docs/images/sdm_summary.png" width="57%" alt="Rupture ellipse and apparent durations of the example event">
</p>

*The example event (Mw 3.4, Haenam, South Korea; event 16 of Seo et al., 2026). Left: its P, S and SmS ASTFs by
station azimuth; they are shortest toward the direction the rupture moved. Right: (a) the target relative to its
EGF, in map view; (b) the rupture ellipse on the fault, best fit (black) and posterior samples (gray), with the
centroid motion (arrow); (c, d) observed and predicted apparent durations τc.*

```
waveforms ──EventPicker──▶ ASTFs ──▶ durations τc ──inversion──▶ Lc, Wc, v0, stress drop
```

- `prepare`: waveform folders from ObsPy streams, and a check of folders made by hand
- `interactive.EventPicker`: the ASTFs of an event, station by station, in Jupyter; `pld` does the same in batch
  (projected Landweber deconvolution)
- `bayesian`: hierarchical Bayesian inversion ([BayesBay](https://bayes-bay.readthedocs.io); the data noise is sampled too)
- `deterministic`: semidefinite-program inversion (McGuire, 2004; [CVXPY](https://www.cvxpy.org))
- `moments`, `stressdrop`, `relloc`, `plotting`: rupture parameters, uncertainties and figures

**Documentation:** [bayes2mt.readthedocs.io](https://bayes2mt.readthedocs.io), and a
[PDF tutorial](docs/tutorial/bayes2mt_tutorial.pdf) that walks through the example event slide by slide.

## Installation

```bash
git clone https://github.com/seismoseo/bayes2mt.git
cd bayes2mt
conda env create -f environment.yml          # environment "bayes2mt"
conda activate bayes2mt
python -m ipykernel install --user --name bayes2mt
```

In an existing environment, run `pip install -e ".[all]" jupyterlab` instead (from a release zip:
`pip install "bayes2mt-<version>.zip[all]" jupyterlab`); without `[all]` the inversions are not available.
BayesBay needs a C++ compiler. The example notebooks use the Jupyter kernel named `bayes2mt` (the `ipykernel`
line above); with another kernel name, choose the kernel by hand.

Figures use Helvetica when it is installed or when `BAYES2MT_FONT_DIR` points at a folder of Helvetica font
files (regular and bold); otherwise Arial or DejaVu Sans, so only the font changes. bayes2mt (compiled
velocity models) and ArviZ keep small files in `~/.cache`; if your home folder is read-only, set
`XDG_CACHE_HOME` to a writable folder.

The picker needs widgets (ipywidgets 8, for JupyterLab 4, Notebook 7 and VS Code). For the classic Jupyter
Notebook 6, run `pip install "ipywidgets>=7.8,<8"` instead; with a mismatch the picker shows only `VBox(...)` or an
error that `@jupyter-widgets/controls` is not registered.

## Quick start

Run from the repository folder, on the bundled example event (no widgets needed):

```python
import json
from bayes2mt import pld, geometry, bayesian, moments, stressdrop
from bayes2mt.config import moment_from_mw

DATA = "examples/data/event016"      # Main/, EGF/, picks.csv, event.json
with open(f"{DATA}/event.json") as f:
    ev = json.load(f)

# 1. ASTFs by deconvolution, then the duration table (tau_c per station and phase)
picks = pld.read_picks(f"{DATA}/picks.csv")
astfs = pld.retrieve_from_picks(picks, DATA)
table = pld.duration_table(astfs, picks, DATA,
                           ev["latitude"], ev["longitude"], ev["depth_km"])

# 2. Hierarchical Bayesian inversion (20 chains x 10^6 iterations)
G = geometry.slowness_matrix(table, ev["strike"], ev["dip"],
                             ev["vp_km_s"], ev["vs_km_s"])
ensemble, per_chain = bayesian.run(bayesian.build(G, table["tauc"]))

# 3. Rupture parameters: representative (medoid) model and 95 % HDI
m2 = moments.cholesky_to_m2(ensemble.x)
best = moments.physical(m2[moments.medoid_index(m2)])
low, high = moments.hdi(moments.physical(m2)["Lc"])
sd = stressdrop.stress_drop(moment_from_mw(ev["mw"]), best["Lc"], best["Wc"],
                            ev["rake"], best["angle"])
print(f"Lc {best['Lc']:.0f} m (95 % HDI {low:.0f}-{high:.0f} m), "
      f"stress drop {sd:.1f} MPa")
```

It prints `Lc 205 m (95 % HDI 186-229 m), stress drop 51.6 MPa`. Step 2 takes about 3 minutes with 8
processes (`n_jobs=8`; by default one process per chain). Every chain has its own fixed seed, so the numbers
are the same on every run, whatever `n_jobs`.

## Your own event

**1. Waveform folder.** From records with the instrument response removed (velocity or acceleration), in ObsPy:

```python
from obspy import read, read_inventory
from bayes2mt import prepare

target, egf = read("target/*.mseed"), read("egf/*.mseed")   # 3 components per station
report = prepare.write_pair_folder(
    "my_event", target, egf,
    target_origin="2020-05-03T13:07:14.86", egf_origin="2020-04-28T03:52:02.21",
    hypocenter=(34.6628, 126.4013, 20.58),      # target: latitude, longitude, depth (km)
    stations=read_inventory("stations.xml"), mw=3.4)
prepare.check_folder("my_event")   # one row per record; "problem" should be empty
```

This writes the vertical and transverse records of both events in the layout below, and `event.json`. Arrival
times are predicted with TauP (`model=`, a `.nd` velocity file; default: southern Korean Peninsula) unless you pass
your picks (`arrivals=`, a table of P, S and SmS times); picks are better, because the deconvolution window is cut
around them. A folder made another way can be checked with
`prepare.check_folder`.

**2. ASTFs.** In a Jupyter notebook:

```python
from bayes2mt.interactive import EventPicker
EventPicker("my_event", "my_event_astf")
```

<p align="center"><img src="docs/images/picker.png" width="96%" alt="The EventPicker on the example event"></p>

For each phase and station, set the support of the ASTF (where it starts and how long it is), check the fit, and
accept or reject the station. Starting values are scaled to the magnitude in `event.json`. Each accepted ASTF
is saved at once with its settings, and reopening the picker on the same output folder resumes the session. With
several EGFs, put one waveform folder per EGF in the event folder (and `event.json` beside them): the picker
offers a menu of EGFs. **Save table** writes `my_event_astf/tauc_table.csv`, the input of the inversion.

<p align="center"><img src="docs/images/choosing_the_support.png" width="80%" alt="How the support duration is chosen"></p>

*Choosing the support at one station of the example (S wave, GOCB). (a) Target and EGF records; the gray band is
the window that is deconvolved. (b) Misfit against support duration; the circles mark the three supports in (c)
and (d). (c) A support that is too short (0.09 s) cuts off the end of the rupture, and the deconvolution piles the
missing moment into its last samples; the chosen support (0.15 s, at the start of the flat part of the curve) and a
longer one (0.30 s) give nearly the same ASTF, the longer with small late wiggles from noise. (d) The target and
its reconstruction from the EGF and the ASTF: variance reduction 87 % with the short support, 97 % with the chosen
one.*

**3. Inversion.** As in steps 2 and 3 of the Quick start, with `table = io.read_tauc_table("my_event_astf/tauc_table.csv")`
and the fault plane of your event; notebook 3 shows how to choose between the two nodal planes and check
convergence.

## Example notebooks (`examples/`)

| Notebook | What it does |
|---|---|
| `01_pld_picker` | Check the example folder and pick the ASTFs of all phases with `EventPicker`; the same steps as plain method calls. |
| `02_astf_retrieval` | Re-create all ASTFs from `picks.csv`, build the duration table, locate the EGF relative to the target, and plot the ASTFs by azimuth. |
| `03_sdm_inversion` | Choose the fault plane, run the Bayesian inversion, check convergence, and draw the summary and corner plots. |
| `04_dynamic_ruptures` | Four dynamic ruptures simulated with FD3D_TSN (Premus et al., 2020), with known second moments: exact ASTFs along the rays of the example, the inversion, and its results against the truth. |
| `05_complex_ruptures` | Two dynamic ruptures with some complexity, also simulated with FD3D_TSN: uneven stress on a long, tilted patch, and two asperities. The same steps as example 04. |

The example event is the 2020-05-03 Mw 3.4 Haenam earthquake (South Korea), with 101 station–phase pairs (P, S and SmS).
Its duration table (88 durations with VR ≥ 70 %) is that of event 16 in the archive of Seo et al. (2026), and
example 03 gives the paper's values for that event within sampling variation; the medoid stress drop, which
depends on the poorly resolved width, varies most.

## File formats

- **Waveform folder**: `Main/` (target) and `EGF/` subfolders of SAC files named
  `<origin>.<net>.<sta>.<channel><component>.sac`, with the SAC reference time at each event's own origin.
  - Components: `Z` for P, `T` for S and SmS.
  - Arrival times of the target, in seconds after its origin, in the target headers: `a` of the `Z` file (P),
    `t0` of the `T` file (S) and `a` of the `T` file (SmS). The same times cut the EGF records, so target and
    EGF are aligned on their origin times.
- **`event.json`** (in the waveform folder, or in the event folder above several of them): `latitude`,
  `longitude`, `depth_km` and `mw` of the target. Optional: `velocity_model` (a TauP `.nd` file for take-off
  angles; default: southern Korean Peninsula) and `acceleration_channels` (e.g. `["HG"]`; by default channels
  whose instrument code, the second letter, is `N` or `G`; the picker says which it uses).
- **Picks** (`picks.csv`), one row per station and phase, written by the picker:
  `phase, network, station, channel, units, start, duration, shift, freqmin, freqmax, iter_max, interpolate,
  window_start, window_end, filter_mode`.
  - `units` is `velocity` or `acceleration` (integrated to velocity).
  - `start` and `duration` give the ASTF support on the lag axis, where 0 means the target and EGF records are
    aligned on their origin times; `shift` moves the EGF window.
  - `window_start`, `window_end`: the window that is deconvolved, in seconds from the arrival (default −0.5 s to
    0.5 s for P, to 1.0 s for S and SmS). The support must fit on the lag axis it gives, about ± half its length.
  - `freqmin`, `freqmax`, `filter_mode`: `highpass` at `freqmin`, `bandpass` from `freqmin` to `freqmax`, or
    `auto` (high-pass when `freqmax` is at or above the Nyquist frequency, band-pass otherwise). The filter is
    applied to the whole record before cutting, identically to target and EGF.
  - A table written by bayes2mt 0.1 is converted once with `pld.upgrade_picks(path, waveform_dir)` (see
    `CHANGELOG.md`).
- **Duration table** (`tauc_table.csv`), the input of the inversion:
  `code, latitude, longitude, azimuth, vr, tauc, phase, Used, t1, toa`.
  - Only ASTFs with VR ≥ 70 % are kept.
  - `t1` is the onset of the ASTF (the travel-time difference between target and EGF), `toa` the take-off angle.
- **Priors and proposal widths** (`bayesian.Priors`): the defaults allow τc from 10 ms to 0.8 s. With them,
  all 41 earthquakes of Seo et al. (2026), Mw 2.4–4.2, converge in the default run (R-hat < 1.01). For larger
  events, widen the bounds; for any event, check that the posterior of τc does not pile up at a bound. The
  settings of each event of the paper are in its archive (`manuscript/sdm_paper/data/event_settings.csv`).

For larger events, `pld.suggest_settings(mw, dt, phase)` gives the starting values the picker uses (support,
scan of supports, cut window, filter); `PLDPicker` takes them one phase at a time, e.g.
`PLDPicker(folder, "S", mw=5.1, display_window=(-3, 12))`.

## Units and conventions

| Quantity | Unit or convention |
|---|---|
| `Lc`, `Wc` | m |
| `tauc` | s |
| `v0` | m/s |
| Stress drop | MPa |
| Seismic moment | M0 = 10^(1.5 Mw + 9.05) N·m |
| `rake` (rupture direction), `angle` (major axis) | Degrees in the fault plane, measured from strike, with up-dip at 90° |

The stress drop is for an elliptical crack with semi-axes Lc and Wc. For an ideal crack this is 1.40 times the
crack's own value; `semi_axis_factor=np.sqrt(5)/2` returns that value instead.

Tests: `pytest -q`.

## Citation

If you use bayes2mt, please cite

> Seo, M.-S., Han, S., Kim, W.-Y., & Kim, Y. (2026). Rupture properties, source scaling, and directivity of
> small intraplate earthquakes: insights from a dense seismic network and Moho-reflected phases in the southern
> Korean Peninsula. *Journal of Geophysical Research: Solid Earth*, 131(12), e2026JB034736.
> https://doi.org/10.1029/2026JB034736

together with the methods and software below that your work relies on. The data and scripts of the paper, with
bayes2mt 0.1.3, are archived at [doi:10.5281/zenodo.24281983](https://doi.org/10.5281/zenodo.24281983).

### Methods

| What bayes2mt does | Module | References |
|---|---|---|
| Second-degree moments from apparent durations | `geometry`, `moments` | [Backus (1977)](https://doi.org/10.1111/j.1365-246X.1977.tb04187.x); [Silver (1983)](https://doi.org/10.1785/BSSA07306A1499); [McGuire (2004)](https://doi.org/10.1785/0120030091) |
| ASTFs by EGF deconvolution (projected Landweber) | `pld` | [Mori & Frankel (1990)](https://pubs.usgs.gov/publication/70016082); [Bertero et al. (1997)](https://doi.org/10.1088/0266-5611/13/2/017); [Lanza et al. (1999)](https://doi.org/10.1046/j.1365-246x.1999.00809.x) |
| Deterministic inversion (semidefinite program) | `deterministic` | [McGuire (2004)](https://doi.org/10.1785/0120030091); [McGuire (2017)](https://doi.org/10.1785/0220160170) |
| Bayesian inversion: Cholesky parameterization | `bayesian` | [Atterholt & Ross (2022)](https://doi.org/10.1029/2021JB023780); [Guo et al. (2025)](https://doi.org/10.1785/0220240078) |
| Bayesian inversion: sampled data noise (hierarchical) | `bayesian` | [Malinverno & Briggs (2004)](https://doi.org/10.1190/1.1778243) |
| Representative model (medoid) | `moments` | [Mills et al. (2025)](https://doi.org/10.1029/2024JH000472) |
| Stress drop of an elliptical crack | `stressdrop` | [Eshelby (1957)](https://doi.org/10.1098/rspa.1957.0133); [McGuire & Kaneko (2018)](https://doi.org/10.1093/gji/ggy201) |
| Static stress drop of a slip distribution, and its average | `stressdrop` | [Andrews (1980)](https://doi.org/10.1029/JB085iB07p03867); [Ripperger & Mai (2004)](https://doi.org/10.1029/2004GL020594); [Noda et al. (2013)](https://doi.org/10.1093/gji/ggt074) |
| Dynamic ruptures of examples 04 and 05 | `synthetic`, `examples/data/dynamic` | [Premus et al. (2020)](https://doi.org/10.1785/0220190374); [Harris et al. (2018)](https://doi.org/10.1785/0220170222) |
| Default velocity model for take-off angles | `geometry` | Kim & Kim (1983), as a 1-D gradient model |

### Software

| Package | Used for | References |
|---|---|---|
| [BayesBay](https://bayes-bay.readthedocs.io) | Markov chain Monte Carlo sampling | [Magrini et al. (2025)](https://doi.org/10.1785/0220240275) |
| [CVXPY](https://www.cvxpy.org) with [SCS](https://www.cvxgrp.org/scs/) | Semidefinite program | [Diamond & Boyd (2016)](https://jmlr.org/papers/v17/15-408.html); [Agrawal et al. (2018)](https://doi.org/10.1080/23307706.2017.1397554); [O'Donoghue et al. (2016)](https://doi.org/10.1007/s10957-016-0892-3) |
| [ObsPy](https://docs.obspy.org) (with TauP) | Waveforms, take-off angles, beach balls | [Beyreuther et al. (2010)](https://doi.org/10.1785/gssrl.81.3.530); [Crotwell et al. (1999)](https://doi.org/10.1785/gssrl.70.2.154) |
| [ArviZ](https://python.arviz.org) | Convergence diagnostics, density estimates | [Kumar et al. (2019)](https://doi.org/10.21105/joss.01143); [Martin et al. (2026)](https://doi.org/10.21105/joss.09889) |
| [NumPy](https://numpy.org), [SciPy](https://scipy.org) | Numerical computing | [Harris et al. (2020)](https://doi.org/10.1038/s41586-020-2649-2); [Virtanen et al. (2020)](https://doi.org/10.1038/s41592-019-0686-2) |
| [Numba](https://numba.pydata.org) | Fast medoid search | [Lam et al. (2015)](https://doi.org/10.1145/2833157.2833162) |
| [pandas](https://pandas.pydata.org) | Tables | [McKinney (2010)](https://doi.org/10.25080/Majora-92bf1922-00a) |
| [Matplotlib](https://matplotlib.org) | Figures | [Hunter (2007)](https://doi.org/10.1109/MCSE.2007.55) |
| [ipywidgets](https://ipywidgets.readthedocs.io) | Interactive picker | — |
| [FD3D_TSN](https://github.com/JanPremus/fd3d_TSN) | Simulated the dynamic ruptures of examples 04 and 05 (not needed to run bayes2mt) | [Premus et al. (2020)](https://doi.org/10.1785/0220190374) |

<details>
<summary>Full references</summary>

- Agrawal, A., Verschueren, R., Diamond, S., & Boyd, S. (2018). A rewriting system for convex optimization problems. *Journal of Control and Decision*, 5(1), 42–60. https://doi.org/10.1080/23307706.2017.1397554
- Andrews, D. J. (1980). A stochastic fault model: 1. Static case. *Journal of Geophysical Research: Solid Earth*, 85(B7), 3867–3877. https://doi.org/10.1029/JB085iB07p03867
- Atterholt, J., & Ross, Z. E. (2022). Bayesian framework for inversion of second-order stress glut moments: Application to the 2019 Ridgecrest sequence mainshock. *Journal of Geophysical Research: Solid Earth*, 127(4). https://doi.org/10.1029/2021JB023780
- Backus, G. E. (1977). Interpreting the seismic glut moments of total degree two or less. *Geophysical Journal International*, 51(1), 1–25. https://doi.org/10.1111/j.1365-246X.1977.tb04187.x
- Bertero, M., Bindi, D., Boccacci, P., Cattaneo, M., Eva, C., & Lanza, V. (1997). Application of the projected Landweber method to the estimation of the source time function in seismology. *Inverse Problems*, 13(2), 465–486. https://doi.org/10.1088/0266-5611/13/2/017
- Beyreuther, M., Barsch, R., Krischer, L., Megies, T., Behr, Y., & Wassermann, J. (2010). ObsPy: A Python toolbox for seismology. *Seismological Research Letters*, 81(3), 530–533. https://doi.org/10.1785/gssrl.81.3.530
- Crotwell, H. P., Owens, T. J., & Ritsema, J. (1999). The TauP Toolkit: Flexible seismic travel-time and ray-path utilities. *Seismological Research Letters*, 70(2), 154–160. https://doi.org/10.1785/gssrl.70.2.154
- Diamond, S., & Boyd, S. (2016). CVXPY: A Python-embedded modeling language for convex optimization. *Journal of Machine Learning Research*, 17(83), 1–5. https://jmlr.org/papers/v17/15-408.html
- Eshelby, J. D. (1957). The determination of the elastic field of an ellipsoidal inclusion, and related problems. *Proceedings of the Royal Society of London. Series A*, 241(1226), 376–396. https://doi.org/10.1098/rspa.1957.0133
- Guo, H., Atterholt, J. W., McGuire, J. J., & Thurber, C. (2025). Evidence for low effective stress within the crust of the subducted Gorda plate from the 2022 December Mw 6.4 Ferndale earthquake sequence. *Seismological Research Letters*, 96(3), 1504–1520. https://doi.org/10.1785/0220240078
- Harris, C. R., Millman, K. J., van der Walt, S. J., et al. (2020). Array programming with NumPy. *Nature*, 585(7825), 357–362. https://doi.org/10.1038/s41586-020-2649-2
- Harris, R. A., Barall, M., Aagaard, B., Ma, S., Roten, D., Olsen, K., et al. (2018). A suite of exercises for verifying dynamic earthquake rupture codes. *Seismological Research Letters*, 89(3), 1146–1162. https://doi.org/10.1785/0220170222
- Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. *Computing in Science & Engineering*, 9(3), 90–95. https://doi.org/10.1109/MCSE.2007.55
- Kim, S. J., & Kim, S. G. (1983). A study on the crustal structure of South Korea by using seismic waves. *Economic and Environmental Geology*, 16(1), 51–61.
- Kumar, R., Carroll, C., Hartikainen, A., & Martin, O. (2019). ArviZ a unified library for exploratory analysis of Bayesian models in Python. *Journal of Open Source Software*, 4(33), 1143. https://doi.org/10.21105/joss.01143
- Lam, S. K., Pitrou, A., & Seibert, S. (2015). Numba: A LLVM-based Python JIT compiler. *Proceedings of the Second Workshop on the LLVM Compiler Infrastructure in HPC*, 1–6. https://doi.org/10.1145/2833157.2833162
- Lanza, V., Spallarossa, D., Cattaneo, M., Bindi, D., & Augliera, P. (1999). Source parameters of small events using constrained deconvolution with empirical Green's functions. *Geophysical Journal International*, 137(3), 651–662. https://doi.org/10.1046/j.1365-246x.1999.00809.x
- Magrini, F., He, J., & Sambridge, M. (2025). BayesBay: a versatile Bayesian inversion framework written in Python. *Seismological Research Letters*, 96(3), 2052–2064. https://doi.org/10.1785/0220240275
- Malinverno, A., & Briggs, V. A. (2004). Expanded uncertainty quantification in inverse problems: Hierarchical Bayes and empirical Bayes. *Geophysics*, 69(4), 1005–1016. https://doi.org/10.1190/1.1778243
- Martin, O. A., Abril-Pla, O., Deklerk, J., Axen, S. D., Carroll, C., Hartikainen, A., & Vehtari, A. (2026). ArviZ: a modular and flexible library for exploratory analysis of Bayesian models. *Journal of Open Source Software*, 11(119), 9889. https://doi.org/10.21105/joss.09889
- McGuire, J. J. (2004). Estimating finite source properties of small earthquake ruptures. *Bulletin of the Seismological Society of America*, 94(2), 377–393. https://doi.org/10.1785/0120030091
- McGuire, J. J. (2017). A MATLAB toolbox for estimating the second moments of earthquake ruptures. *Seismological Research Letters*, 88(2A), 371–378. https://doi.org/10.1785/0220160170
- McGuire, J. J., & Kaneko, Y. (2018). Directly estimating earthquake rupture area using second moments to reduce the uncertainty in stress drop. *Geophysical Journal International*, 214(3), 2224–2235. https://doi.org/10.1093/gji/ggy201
- McKinney, W. (2010). Data structures for statistical computing in Python. *Proceedings of the 9th Python in Science Conference*, 56–61. https://doi.org/10.25080/Majora-92bf1922-00a
- Meng, H., McGuire, J. J., & Ben-Zion, Y. (2020). Semiautomated estimates of directivity and related source properties of small to moderate Southern California earthquakes using second seismic moments. *Journal of Geophysical Research: Solid Earth*, 125(4). https://doi.org/10.1029/2019JB018566
- Mills, C. L., Rudolph, M. L., & Lekić, V. (2025). Exploring and summarizing ensemble solutions to geophysical inverse problems. *Journal of Geophysical Research: Machine Learning and Computation*, 2(4). https://doi.org/10.1029/2024JH000472
- Mori, J., & Frankel, A. (1990). Source parameters for small events associated with the 1986 North Palm Springs, California, earthquake determined using empirical Green functions. *Bulletin of the Seismological Society of America*, 80(2), 278–295. https://pubs.usgs.gov/publication/70016082
- Noda, H., Lapusta, N., & Kanamori, H. (2013). Comparison of average stress drop measures for ruptures with heterogeneous stress change and implications for earthquake physics. *Geophysical Journal International*, 193(3), 1691–1712. https://doi.org/10.1093/gji/ggt074
- O'Donoghue, B., Chu, E., Parikh, N., & Boyd, S. (2016). Conic optimization via operator splitting and homogeneous self-dual embedding. *Journal of Optimization Theory and Applications*, 169(3), 1042–1068. https://doi.org/10.1007/s10957-016-0892-3
- Premus, J., Gallovič, F., Hanyk, L., & Gabriel, A.-A. (2020). FD3D_TSN: A fast and simple code for dynamic rupture simulations with GPU acceleration. *Seismological Research Letters*, 91(5), 2881–2889. https://doi.org/10.1785/0220190374
- Ripperger, J., & Mai, P. M. (2004). Fast computation of static stress changes on 2D faults from final slip distributions. *Geophysical Research Letters*, 31(18), L18610. https://doi.org/10.1029/2004GL020594
- Silver, P. (1983). Retrieval of source-extent parameters and the interpretation of corner frequency. *Bulletin of the Seismological Society of America*, 73(6A), 1499–1511. https://doi.org/10.1785/BSSA07306A1499
- Virtanen, P., Gommers, R., Oliphant, T. E., et al. (2020). SciPy 1.0: Fundamental algorithms for scientific computing in Python. *Nature Methods*, 17(3), 261–272. https://doi.org/10.1038/s41592-019-0686-2

</details>

## Acknowledgments

The deterministic inversion follows the MATLAB toolbox of [McGuire (2017)](https://doi.org/10.1785/0220160170) and the scripts of
[Meng et al. (2020)](https://doi.org/10.1029/2019JB018566).
We thank Jeff McGuire and Haoran Meng for making them publicly available.

The dynamic ruptures of examples 04 and 05 were simulated with FD3D_TSN, the finite-difference dynamic-rupture code
of Jan Premus and František Gallovič ([Premus et al., 2020](https://doi.org/10.1785/0220190374);
[github.com/JanPremus/fd3d_TSN](https://github.com/JanPremus/fd3d_TSN), GNU General Public License). For these runs
a local copy of the code was given a forced nucleation front and, for the two pulse-like ruptures of example 04,
cell-by-cell input of the friction parameters; bayes2mt distributes only the resulting slip rates, not the code.
We thank Jan Premus and František Gallovič for making FD3D_TSN openly available.

## License

MIT (see `LICENSE`).
