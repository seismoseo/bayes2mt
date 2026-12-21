# Changelog

## Unreleased

### Added

- **Example 04: dynamic ruptures.** Four spontaneous dynamic ruptures of one circular patch (crack-like and
  pulse-like, bilateral and unilateral, Mw 3.9), simulated with FD3D_TSN (Premus et al., 2020), in
  `examples/data/dynamic/`. The notebook computes their true second moments, exact ASTFs along the 88 rays of the
  Haenam example, and inverts the durations: the deterministic solution recovers the true moments and the fault
  plane, and the Bayesian posteriors hold the truth. Documentation page *Examples → Dynamic ruptures*.
- **Example 05: ruptures with some complexity.** Two more FD3D_TSN ruptures (Mw 3.8–3.9) in
  `examples/data/dynamic/`: uneven (random) stress on a long patch tilted 30° on the fault, and two asperities
  joined by a low-stress area. The same steps as example 04: the posteriors hold all true values, recover the tilt
  and the direction of growth, and resolve the width less well (about ±20 %); the SDMs describe the two-asperity
  rupture as one ellipse. Documentation page *Examples → Complex ruptures*.
- **`synthetic.SlipRateModel`**: any slip-rate history on a grid of cells (for example a dynamic-rupture simulation),
  with its moment, moment rate, rupture time, second-degree moments (`second_moments`) and ASTFs (`astfs`);
  `synthetic.astfs` and `synthetic.tauc_table` accept it.
- **`stressdrop.static_stress_drop`** (static stress drop of every cell from a slip distribution, full space,
  wavenumber domain) and **`stressdrop.energy_based_stress_drop`** (slip-weighted average, Noda et al., 2013).
- **`bayesian.Noise(std=...)`**: a fixed data-noise standard deviation instead of a sampled one.

## 0.2.1 (2026-12-20)

### Fixed

- **`pld.upgrade_picks` at half-sample ties.** A support edge exactly halfway between two samples (common when
  picks were set on a 0.01-s grid for records at 200 or 250 samples/s) could take the neighboring sample after the
  conversion, because rounding decides such a tie. Those edges are now moved onto the sample 0.1 used; every other
  pick converts as before. The 29 picks of a Parkfield table reproduce their 0.1 ASTFs bit for bit; 0.2.0 changed
  one VR (92.98 to 93.01 %). `move_astf_files=False` converts a table again without moving the saved ASTF files a second time.
- **Windows of records sampled at different fractions of a second.** When target and EGF records start at
  different fractions of a sample, cutting both to the same times could give one sample more in one of them, and
  `pld.prepare_windows` refused the pair. The EGF window now takes the target's number of samples from its sample
  nearest the window start. Windows that were cut before are unchanged (13,762 of 13,762 cuts of seven global
  events bit for bit).

## 0.2.0 (2026-12-19)

### Please read: picks tables of 0.1 need a one-time conversion

- **ASTF lag axis.** The lag axis of every ASTF was labeled one sample early: a target that is its EGF delayed by
  k samples gave a spike at k − 1 samples. Lag 0 now means that target and EGF are aligned on their origin times,
  so ASTF onsets (`t1`) are the true differential travel times. The deconvolution itself was right: ASTF shapes,
  VR, τc and the inversion results do not change; onsets, ASTF time axes and the support `start` move one sample
  later.
- **Record units.** Whether a record is integrated to velocity is now given by a `units` column in `picks.csv`
  (`velocity` or `acceleration`), no longer by the channel name `HG`.
- `pld.read_picks` refuses a table of 0.1 and says what to do: `pld.upgrade_picks(path, waveform_dir)` converts it
  once. It adds the units (acceleration for `HG` channels), moves `start` one sample later, so every pick gives
  the same ASTF as before, shifts the time axes of the saved ASTF files beside it, and keeps the original table as
  `<name>_bayes2mt-0.1.csv`. The example's picks and duration table are converted (onsets 0.01 s later).

### New

- `prepare.write_pair_folder`: a waveform folder from ObsPy streams (vertical and transverse records, rotated
  when needed; reference times at the origins; arrival times from your picks or from TauP; `event.json`).
  `prepare.check_folder` lists, in plain words, what is missing in a folder made by hand.
- `interactive.EventPicker`: all phases of an event, with one or more EGFs, in one widget; starting values scaled
  to the magnitude; one `tauc_table.csv` for the inversion; sessions resume.
- `pld.suggest_settings(mw, dt, phase)`: starting values scaled to the magnitude and sampling; for Mw 3.4 at
  100 samples/s they are the former defaults. `PLDPicker(..., mw=...)` uses them.
- Picker: slider steps of one sample; filter, cut window and plot ranges under *More settings*; a short *How to
  choose* guide; plain figure titles; `model=` for the take-off angles of the saved table; `slider_ranges` and
  `astf_window` for long ASTFs.
- `pld.Pick` takes `window_start`, `window_end` (the window that is deconvolved, in seconds from the arrival) and
  `filter_mode` (`highpass`, `bandpass` or `auto`); they are saved in `picks.csv`.
- Documentation site (MkDocs, for Read the Docs: `mkdocs.yml`, `docs/`) with a user guide, the example, the API
  reference and troubleshooting; a PDF tutorial (`docs/tutorial/`). README, documentation and tutorial figures come
  from the executed example notebooks (`docs/make_figures.py`).
- References: Guo et al. (2025) beside Atterholt & Ross (2022) for the Bayesian inversion.
- Error messages about the cut window name the station, the phase and the numbers, in the picker's terms.

### Fixed

- Supports of several seconds (large events) are kept inside the lag axis of the window, and τc pads an ASTF that
  reaches an end of its axis.
- `relloc` (rule `"minimum"`): the fine search box is re-centered until its best point is inside it; before, a best
  point on the box edge could stop the search one box early. In the example the target moves from 104.9° to 106.2°
  from vertical down (onset misfit 5.023 to 5.021 ms); azimuth (102°) and distance (67 m) are unchanged.
- Summary figure: the directivity arrow ends at v0·τc; before, a fixed head was drawn beyond it.
- The azimuth plot's time ticks follow the time span (long ASTFs).
- Picker in JupyterLab: after a station change the browser sends the slider values back with rounding noise (-0.010000000000000009 for -0.01). Each echo ran a second redraw, which cleared the "Accepted …" or "Rejected …" message and fixed the misfit zoom. Such echoes are now ignored, and slider minimums lie a whole number of samples below the value, so the browser cannot round a pick to a neighboring sample.
- Compiled TauP models are cached under the file name and a hash of its content (two velocity files with the same name could load each other's model), in the system's temporary folder when `~/.cache` cannot be written, and are renamed into place only when complete, so parallel workers never read a half-written file.
- Example 03 runs at most 8 chains at a time (the result does not depend on it).

## 0.1.3

Version archived with the data and scripts of Seo et al. (2026), [doi:10.5281/zenodo.24281983](https://doi.org/10.5281/zenodo.24281983).
