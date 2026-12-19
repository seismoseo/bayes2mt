# Files and conventions

## Waveform folder

```
my_event/
├── event.json
├── Main/    20200503130714.KG.BGD.HHZ.sac  20200503130714.KG.BGD.HHT.sac  ...  (target)
└── EGF/     20200428035201.KG.BGD.HHZ.sac  20200428035201.KG.BGD.HHT.sac  ...  (EGF)
```

- File names: `<origin>.<net>.<sta>.<channel><component>.sac`, with `<origin>` as `YYYYmmddHHMMSS`.
- Components: `Z` for P, `T` for S and SmS.
- The SAC reference time of each file is the origin time of its own event (`o = 0`).
- Arrival times of the target, in seconds after its origin, in the target headers: `a` of the `Z` file (P), `t0` of
  the `T` file (S) and `a` of the `T` file (SmS). The same times cut the EGF records, so the two are aligned on their
  origin times.
- Target and EGF records of a station must have the same sampling rate.

[Preparing the waveforms](waveforms.md) shows how to write such a folder from ObsPy streams and how to check one.

## event.json

| Key | Required | Meaning |
|---|---|---|
| `latitude`, `longitude`, `depth_km` | yes | Hypocenter of the target. |
| `mw` | yes | Magnitude of the target: scales the picker's starting values and gives the moment for the stress drop. |
| `velocity_model` | no | A TauP `.nd` file for the take-off angles, relative to the json file. Default: southern Korean Peninsula. |
| `acceleration_channels` | no | Channels recorded in acceleration, e.g. `["HG"]`. Default: instrument code (second letter) `N` or `G`. |

Other keys are kept but not read; the example also stores the focal mechanism and the source velocities there.
With several EGFs, `event.json` may sit in the event folder above the waveform folders.

## Picks (`picks.csv`)

One row per station and phase, written by the picker:

```
phase,network,station,channel,units,start,duration,shift,freqmin,freqmax,iter_max,interpolate,window_start,window_end,filter_mode
S,KG,BGD,HH,velocity,-0.01,0.09,0.0,1.0,100.0,100,False,,,auto
```

| Column | Meaning |
|---|---|
| `units` | `velocity`, or `acceleration` (integrated to velocity first). |
| `start`, `duration` | The support of the ASTF on the lag axis (s). |
| `shift` | Time shift of the EGF window (s); normally 0. |
| `freqmin`, `freqmax`, `filter_mode` | `highpass` at `freqmin`; `bandpass` from `freqmin` to `freqmax`; or `auto`: high-pass when `freqmax` is at or above the Nyquist frequency, band-pass otherwise. Applied to the whole record before cutting, identically to target and EGF. |
| `iter_max` | Iterations of the deconvolution. |
| `interpolate` | Resample both records to 500 samples/s first. |
| `window_start`, `window_end` | The window that is deconvolved, in seconds from the arrival. Empty: −0.5 to 0.5 s for P, −0.5 to 1.0 s for S and SmS. |

The last three columns may be missing (the example's table has none of them): defaults are then used.

## Duration table (`tauc_table.csv`)

The input of the inversion, one row per ASTF that passes the quality check (VR ≥ 70 %):

| Column | Meaning |
|---|---|
| `code`, `latitude`, `longitude` | Station. |
| `azimuth` | From the target to the station (°). |
| `vr` | Variance reduction of the reconstruction (%). |
| `tauc` | Characteristic (apparent) duration of the ASTF (s). |
| `phase` | `P`, `S` or `SmS`. |
| `Used` | 1 if VR ≥ 70 %. |
| `t1` | Onset of the ASTF on the lag axis (s): the travel-time difference between target and EGF. |
| `toa` | Take-off angle, from vertical down (°). |

## ASTF files

Written by the picker beside `picks.csv`: `P/<STA>_pld_stf.pkl`, `S/direct/<STA>_pld_stf.pkl` and
`S/moho/<STA>_moho_pld_stf.pkl`, each a pickled list `[t, astf, vr]`; plus the station and azimuth lists of each
phase. `io.load_astf` and `io.load_event_astfs` read them.

## Units and conventions

| Quantity | Unit or convention |
|---|---|
| Lag axis of an ASTF | s; 0 = target and EGF aligned on their origin times |
| `Lc`, `Wc` | m (semi-axes of the ellipse) |
| `tauc` | s |
| `v0` | m/s |
| `rake` (direction of the centroid motion), `angle` (long axis) | Degrees in the fault plane, counter-clockwise from strike, with up-dip at 90° |
| Moments in the inversion | km and s; x along strike, y down dip |
| Stress drop | MPa |
| Seismic moment | \(M_0 = 10^{1.5 M_w + 9.05}\) N·m |
| Take-off angle | Degrees from vertical down |
| Relative location (`relloc`) | Azimuth from north, angle from vertical down, distance in m |

The stress drop is that of an elliptical crack with semi-axes Lc and Wc. For an ideal crack this is 1.40 times the
crack's own value; `semi_axis_factor=np.sqrt(5)/2` in `stressdrop.stress_drop` returns that value instead.
