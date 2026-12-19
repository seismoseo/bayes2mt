# Picking the ASTFs

For each station and phase, an ASTF is the target record deconvolved by the EGF record. bayes2mt uses the
**projected Landweber deconvolution (PLD)**: an iterative deconvolution that keeps the ASTF positive and lets it be
non-zero only inside a time window you choose, the **support**. Choosing the support well is the one decision that
needs your eye, so it is done station by station in a widget.

## Opening the picker

In a Jupyter notebook:

```python
from bayes2mt.interactive import EventPicker
EventPicker("my_event", "my_event_astf")
```

The first argument is a [waveform folder](waveforms.md), or a folder of them (one per EGF); the second is where the
results go. Starting values are scaled to the magnitude in `event.json`. To start instead from settings saved
earlier, for example the published ones of the example, pass `picks="examples/data/event016/picks.csv"`.

![The EventPicker on the example event](images/picker.png)

### Controls

| Control | What it does |
|---|---|
| **Phase** (P, S, SmS) | Switches the phase; each phase keeps its own stations and settings. |
| **EGF** | Switches the EGF, when the event folder has several. |
| **Station**, **Previous**, **Next** | Stations in order of azimuth, each with its channel, azimuth and status. |
| **Support start** | Where the ASTF may begin, in seconds on the lag axis. |
| **Duration** | How long the support is. |
| **EGF shift** | Moves the EGF window in time; normally 0. |
| **Misfit zoom** | The misfit range of the zoomed curve (top right). |
| **Accept** | Saves this ASTF and its settings, and moves to the next station still pending. |
| **Reject** | Leaves the station out (and removes an earlier accepted ASTF of it), and moves on. |
| **Save table** | Writes `tauc_table.csv`: the durations of all accepted stations of all phases. |
| **How to choose** | A short version of the next section. |
| **More settings** | The filter, the window that is deconvolved (*Cut from*, *Cut to*), the iterations, resampling, the longest duration scanned, and the plot ranges. |

Sliders move by one sample; click a slider and use the arrow keys, or type a value into the number beside it. The
figure follows the slider while you drag it.

### The figure

- **Top:** the misfit of the fit to the record (1 − VR/100, VR the variance reduction) against the duration of the
  support, for the current support start; full on the left, zoomed on the right. The circle is the current duration.
- **Bottom left:** the ASTF on the lag axis, with the support (red band), its centroid (black dot) and its
  characteristic duration τc (red bar). Lag 0 is where the target and EGF records line up on their origin times.
- **Bottom middle:** the target (black) and EGF (blue) records around the arrival, filtered as in the deconvolution;
  the shaded band is the window that is deconvolved (the cut window).
- **Bottom right:** that window of the target record, and the EGF record convolved with the ASTF.

The badge above the figure gives the VR and τc and says whether the ASTF passes the quality check (VR ≥ 70 %); only
ASTFs that pass go into the duration table.

## How to choose

![How the support duration is chosen](images/choosing_the_support.png)

*Choosing the support at one station of the example (S wave, GOCB). (a) Target and EGF records; the gray band is the
window that is deconvolved. (b) Misfit against support duration; the circles mark the three supports in (c) and
(d). (c) A support that is too short (0.09 s) cuts off the end of the rupture, and the deconvolution piles the
missing moment into its last samples; the chosen support (0.15 s, at the start of the flat part of the curve) and a
longer one (0.30 s) give nearly the same ASTF, the longer with small late wiggles from noise. (d) The target and its
reconstruction: variance reduction 87 % with the short support, 97 % with the chosen one.*

For each station:

1. **Duration.** Move it until the misfit curve stops falling, and take the start of the flat part. A shorter
   support truncates the ASTF; a longer one lets noise in.
2. **Support start.** Just before the ASTF rises. For events less than a few hundred meters apart the ASTF starts
   near lag 0; its onset is the difference of the two events' travel times, which is what locates the target relative
   to the EGF.
3. **EGF shift.** Leave it at 0 unless the EGF record is visibly misaligned, for example after an error in its origin
   time.
4. **Check the shape and the fit,** not only the VR: a smooth ASTF and a reconstruction that follows the record. A
   station whose ASTF does not settle (no flat part, ringing, a second pulse that comes and goes with the duration)
   is better rejected.

Accepted ASTFs are written at once; you can stop at any time. Reopening the picker on the same output folder resumes
the session, with every accepted station and its settings.

## What is written

```
my_event_astf/
├── picks.csv                 the settings of every accepted station and phase
├── tauc_table.csv            written by Save table: the input of the inversion
├── P/                        <STA>_pld_stf.pkl, station_list.pkl, azimuth_list.pkl
└── S/
    ├── direct/               <STA>_pld_stf.pkl, station_list.pkl, azimuth_list.pkl
    └── moho/                 <STA>_moho_pld_stf.pkl, moho_station_list.pkl, ...
```

With several EGFs, each gets its own subfolder of `my_event_astf/`, named after its waveform folder. Each `.pkl`
holds `[t, astf, vr]`. `picks.csv` is enough to re-create every ASTF without the widget:

```python
import json
from bayes2mt import pld
with open("my_event/event.json") as f:
    ev = json.load(f)
picks = pld.read_picks("my_event_astf/picks.csv")
astfs = pld.retrieve_from_picks(picks, "my_event")
table = pld.duration_table(astfs, picks, "my_event",
                           ev["latitude"], ev["longitude"], ev["depth_km"])
```

## Starting values and larger events

The starting values come from `pld.suggest_settings(mw, dt, phase)`. It scales the values of the example event
(Mw 3.4) by the expected change of rupture duration, \(10^{(M_w - 3.4)/2}\), and rounds them to whole samples.
At 100 samples per second:

| Mw | Support start | Duration | Durations scanned | Window deconvolved, P (S) | High-pass |
|---|---|---|---|---|---|
| 2.5 | −0.02 s | 0.04 s | 0.02–0.20 s | −0.5 to 0.5 s (1.0 s) | 1 Hz |
| 3.4 | −0.02 s | 0.10 s | 0.02–0.40 s | −0.5 to 0.5 s (1.0 s) | 1 Hz |
| 4.5 | −0.07 s | 0.35 s | 0.07–1.42 s | −0.94 to 2.04 s | 0.3 Hz |
| 5.5 | −0.22 s | 1.12 s | 0.22–4.49 s | −1.67 to 7.75 s | 0.2 Hz |

The window that is deconvolved must be long enough for the support: the ASTF's lag axis covers about plus or minus
half the window. For large events at nearby stations, check that a long P window does not reach the S arrival. Every
value can be changed under *More settings*, and the changes are saved with the station.

## Records in acceleration

A record in acceleration is integrated to velocity before the deconvolution. Channels whose instrument code (the
second letter) is `N` or `G` are taken as acceleration, unless `event.json` lists `acceleration_channels`, e.g.
`["HG"]` or `[]`; the line above the picker says which channels it treats as acceleration. The choice is saved with
every pick (`units`).

## One phase at a time, and scripting

`PLDPicker(folder, phase, ...)` is the single-phase picker inside `EventPicker`; it takes the same starting values
with `mw=`, and options such as `display_window=(-3, 12)` or `duration_range=(0.04, 2.0)`.

Every control calls a plain method, so a session can also be scripted or tested without a browser:

```python
picker = EventPicker("my_event", "my_event_astf")
picker.show(phase="S")
picker.picker.select("GOCB")
picker.picker.set_params(start=-0.01, duration=0.15)
picker.picker.accept()
fig = picker.picker.plot()          # the figure of the current station
path, table = picker.save_table()
```
