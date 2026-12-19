# Troubleshooting

## The folder

**`prepare.check_folder` reports a problem.** Each message says what is wrong with one target record:

| Problem | What to do |
|---|---|
| file name is not `<origin>.<net>.<sta>.<channel><component>.sac` | Rename the file; the picker finds records by name. |
| no EGF record | Add the EGF record of this station, channel and component, or leave the station out. |
| sampling rates differ | Resample one record so that both have the same rate. |
| reference time is not its origin time | Set the SAC reference time to the event's origin, with `o = 0`. |
| no P (S, SmS) arrival time | Write the arrival in the target header (`a` of `Z` for P, `t0` of `T` for S, `a` of `T` for SmS). |
| record does not cover 1 s before to 2 s after the arrival | Cut longer records; the picker needs room for the window and the filter. |

`prepare.write_pair_folder` writes folders that pass these checks; its report says, station by station, what it
could not write and why.

**`EventPicker` says it found no target/EGF pairs.** The folder needs `Main/` and `EGF/`, or subfolders that have
them (one per EGF). Run `prepare.check_folder` on it.

## The picker

**The widget does not appear, or shows `VBox(...)` as text.** The notebook is not running in the environment where
bayes2mt and ipywidgets are installed, or JupyterLab there lacks the widget extension. Select the `bayes2mt` kernel
(see [Installation](install.md)) and restart JupyterLab after installing. In VS Code, the Jupyter extension shows
widgets once ipywidgets is installed in the kernel's environment.

**"the support … does not fit on the lag axis of the cut window".** The support is longer than the cut window
allows: the lag axis covers about plus or minus half the window. Lengthen the window under *More settings*
(*Cut from*, *Cut to*), or shorten the support.

**"the … record does not cover the cut window".** The record is too short for the window. Shorten the window, or
write longer records into the folder.

**The misfit curve has no flat part.** The ASTF does not settle: the EGF may be too large or too far from the target,
the noise too high, or the record clipped. Try the filter under *More settings*; if nothing helps, reject the
station. Not every station gives a usable ASTF.

**Starting values far from what the event needs.** They are scaled from the magnitude in `event.json`; check it.
Every value can be changed, and the change is saved with the station.

## Picks tables

**"… was written by bayes2mt 0.1 (no 'units' column)".** Convert it once with `pld.upgrade_picks`; see
[Upgrading from 0.1](upgrading.md).

## The inversion

**R-hat above 1.01, or small effective sample sizes.** Run more iterations (`bayesian.run(..., n_iterations=)`), and
check that no posterior piles up at a prior bound; for events above about Mw 4, widen `bayesian.Priors()` (see
[Running the inversion](inversion.md#larger-events)).

**`compare_nodal_planes` prefers neither plane.** The two planes fit within 10 points of variance reduction. Use
other information (aftershocks, a mapped fault), or report the results on both planes.

**The width or the stress drop has a wide interval.** That is usually the data, not a fault: the width is the
least resolved parameter even with good coverage (in the example, 9–108 m), and the stress drop depends on it.
Stations at many azimuths help, and so does SmS, which leaves the source downward and so adds rays that the direct
phases do not give.

**The inversion uses every core.** By default each of the 20 chains runs in its own process. Set `n_jobs` to the
number of cores you may use; the result does not change.

## Figures and caches

**A different font.** The figures use Helvetica, then Arial, then DejaVu Sans, whichever is installed first. To use
fonts from a folder, set `BAYES2MT_FONT_DIR` to it.

**Take-off angles are slow at the start of every session.** TauP models are built once (a few seconds) and kept in
`~/.cache/bayes2mt` (or `$XDG_CACHE_HOME/bayes2mt`). If that folder cannot be written, they are built in the
system's temporary folder, which may be cleared. Point `XDG_CACHE_HOME` to a folder you can write to.
