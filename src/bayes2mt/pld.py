"""Apparent source time functions (ASTFs) by projected Landweber deconvolution
(PLD; Bertero et al., 1997; Lanza et al., 1999) of a target waveform by an
empirical Green's function (EGF), and their characteristic duration.

Waveforms are aligned on origin time, not on phase picks (Seo et al., 2026):
both SAC files have their origin as reference time, and the target event's
pick is used to cut BOTH windows, so the ASTF onset carries the differential
travel time between target and EGF.

Arrival times read from the target's SAC headers, and the default cut windows:

- P: header ``a`` of the vertical (Z) record, window -0.5 to +0.5 s;
- S: header ``t0`` of the transverse (T) record, window -0.5 to +1.0 s;
- SmS: header ``a`` of the transverse (T) record, window -0.5 to +1.0 s.

The deconvolution iterates

    h   = F + tau conj(U0) (U1 - F U0)            (Landweber step, in frequency)
    F   = P_C[ P_+[h] ]                           (positivity, then compact support)

with tau = 1 / max|U0|^2, U0 = EGF spectrum, U1 = phase-shifted target spectrum.
The support [start, start + duration] of each station is chosen from the
duration-misfit trade-off curve (``tradeoff_curve``).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.fft import fft, ifft

from .io import ASTF

PHASE_SETUP = {          # component, SAC pick header, seconds after the pick
    "P": ("Z", "a", 0.5),
    "S": ("T", "t0", 1.0),
    "SmS": ("T", "a", 1.0),
}
WINDOW_BEFORE = 0.5      # seconds before the pick, all phases


# ------------------------------------------------------------- deconvolution
def _phase_shift_filter(nft, dt, tshift):
    freq = np.fft.fftfreq(nft, d=dt)
    return np.exp(-2j * np.pi * freq * tshift)


def _pl_deconv_many(y, x, dt, start, ends, pad_n, iter_max):
    """PLD for several supports [start, end) at once (one row per end).

    Returns (F, t_F, vr) with F of shape (len(ends), len(x) + pad_n), before
    the pad is removed.  The rows are independent; transforming them together
    gives the same numbers as one support at a time, only faster.
    """
    y, x = np.asarray(y, float), np.asarray(x, float)
    n0 = len(x)
    x = np.append(x, np.zeros(pad_n))
    y = np.append(y, np.zeros(pad_n))
    n = len(x)
    # The target is delayed by `lead` samples so that negative lags fit in the
    # circular window; lag 0 (target and EGF aligned on their origin times) is
    # therefore sample `lead` of F.
    lead = (n - 2) / 2
    U1 = _phase_shift_filter(n, dt, lead * dt) * fft(y)
    U0 = fft(x)
    t_F = (np.arange(n) - lead) * dt
    i1 = np.argmin(np.abs(t_F - start))
    i2 = np.array([np.argmin(np.abs(t_F - end)) for end in ends])
    idx = np.arange(n)
    outside = (idx[None, :] < i1) | (idx[None, :] >= i2[:, None])
    tau_conj_U0 = (1 / (np.max(np.abs(U0)) ** 2)) * np.conjugate(U0)
    F = np.zeros((len(i2), n))
    for _ in range(iter_max):
        FF = fft(F, axis=-1)
        h = ifft(FF + tau_conj_U0 * (U1 - FF * U0), axis=-1).real
        h[h < 0] = 0
        h[outside] = 0
        F = h
    ss = np.sum(y[:n0] ** 2)
    vr = np.array([(1 - np.sum((y[:n0] - np.convolve(x, f, "same")[:n0]) ** 2) / ss) * 100 for f in F])
    return F, t_F, vr


def pl_deconv(y, x, dt, start, end, pad_n, iter_max=100):
    """Projected Landweber deconvolution of target ``y`` by EGF ``x``.

    Parameters
    ----------
    y, x
        Target and EGF windows (same length, same sampling).
    dt
        Sampling interval [s].
    start, end
        Support of the ASTF [s] on the deconvolution time axis.
    pad_n
        Number of zeros appended to both windows (Seo et al., 2026, used ``pad_n = len(x)``).
    iter_max
        Number of Landweber iterations.

    Returns
    -------
    astf, t, vr
        The ASTF and its time axis after removing the pad, and the variance
        reduction [%] of the waveform reconstruction ``x * astf`` over the
        unpadded window, evaluated once, after the last iteration.
    """
    F, t_F, vr = _pl_deconv_many(y, x, dt, start, [end], pad_n, iter_max)
    F, vr = F[0], float(vr[0])
    if pad_n == 0:
        return F, t_F, vr
    # remove the pad; for odd pad_n this trims one more sample at the end
    # than at the start
    return F[pad_n // 2:-pad_n // 2], t_F[pad_n // 2:-pad_n // 2], vr


def tradeoff_curve(y, x, dt, start, durations, iter_max=100):
    """Misfit (1 - VR/100) of PLD as a function of the support length.

    A typical scan is ``durations = arange(0.02, 0.41, dt)``; the duration is
    picked at the knee of this curve.  All durations are deconvolved
    together; each value equals a separate ``pl_deconv`` run.
    """
    durations = np.asarray(durations, float)
    vr = _pl_deconv_many(y, x, dt, start, start + durations, len(x), iter_max)[2]
    return durations, 1 - vr / 100


def lag_axis_limits(n, dt):
    """First and last lag [s] of the ASTF time axis that ``pl_deconv`` returns
    for windows of ``n`` samples padded with ``n`` zeros (``pad_n = len(x)``):
    the support of an ASTF must lie between them."""
    t_F = (np.arange(2 * n) - (n - 1)) * dt           # as in _pl_deconv_many: lag 0 at sample n - 1
    t = t_F[n // 2:-n // 2] if n > 1 else t_F         # the same trim as pl_deconv (one more at the end for odd n)
    return float(t[0]), float(t[-1])


def default_durations(start, dt):
    """Default scan: ends from start+0.02 to start+0.40 s."""
    ends = np.arange(start + 0.02, start + 0.41, dt)
    return ends - start


def suggest_settings(mw, dt, phase="P"):
    """Starting values for the picker, scaled to the event size and sampling.

    The values of the example event (Mw 3.4, 100 samples/s: support from
    -0.02 s, 0.10 s long, scanned up to 0.40 s) are scaled by the expected
    change of rupture duration, ``s = 10**((mw - 3.4) / 2)`` (constant stress
    drop), and rounded to whole samples:

    - support: start ``-0.02 s * max(1, s)``, duration ``0.10 s * s``;
    - support scan: from ``0.02 s * s`` to ``max(0.40 s * s, 0.20 s)``, in at most
      150 steps;
    - sliders: start ``(-0.2, 0.1) s * max(1, s)``, EGF shift
      ``+-0.1 s * max(1, s)``, duration over the scan;
    - high-pass at ``1 / s`` Hz, between 0.2 and 1 Hz (no low-pass);
    - cut window: from ``-0.5 s * sqrt(max(1, s))``, long enough for the
      longest scanned support (the lag axis covers about half of it), and at
      least 1.0 s (P) or 1.5 s (S, SmS) times ``sqrt(max(1, s))``.

    Every value can be changed in the picker.  Returns a dict with the
    ``PLDPicker`` arguments ``defaults``, ``slider_ranges``,
    ``duration_range``, ``duration_step`` and ``display_window``.
    """
    if phase not in PHASE_SETUP:
        raise ValueError(f"phase must be one of {list(PHASE_SETUP)}")
    dt = float(dt)
    s = 10 ** ((float(mw) - 3.4) / 2)
    big = max(1.0, s)

    def samples(value, minimum=1):
        return round(max(minimum, round(value / dt)) * dt, 6)

    start = -samples(0.02 * big)
    duration = samples(0.10 * s, 3)
    scan_lo, scan_hi = samples(0.02 * s, 2), samples(max(0.40 * s, 0.20), 4)
    step = round(max(1, int(np.ceil(scan_hi / 150 / dt - 1e-9))) * dt, 6)     # at most 150 steps
    before = float(round(0.5 * np.sqrt(big), 2))
    length = max((1.0 if phase == "P" else 1.5) * np.sqrt(big), 2 * (scan_hi + abs(start)))
    window = (-before, float(round(-before + length, 2)))
    return dict(
        defaults=dict(start=start, duration=duration, shift=0.0, freqmin=float(np.clip(round(1 / s, 1), 0.2, 1.0)),
                      freqmax=round(0.5 / dt, 6), filter_mode="highpass", iter_max=100, interpolate=False,
                      window_start=window[0], window_end=window[1]),
        slider_ranges=dict(start=(-samples(0.2 * big), samples(0.1 * big)), duration=(scan_lo, scan_hi),
                           shift=(-samples(0.1 * big), samples(0.1 * big))),
        duration_range=(scan_lo, scan_hi), duration_step=step,
        display_window=(float(round(-2 * before, 2)), float(round(window[1] + 0.5 * length, 2))))


# -------------------------------------------------------------- tau_c
def characteristic_duration(t, f):
    """tau_c = 2 sqrt(second central moment) of an ASTF [s].

    The moments run from the sample before the first non-zero sample to the one
    after the last; an ASTF that reaches either end of its time axis (a long
    support) is padded with one zero sample there, which leaves tau_c unchanged."""
    f = np.r_[0.0, np.asarray(f, float), 0.0]
    dt = float(t[1] - t[0])
    nz = np.flatnonzero(f)
    if len(nz) == 0:
        return np.nan
    i0, i1 = nz[0] - 1, nz[-1] + 1
    seg = f[i0:i1 + 1]
    idx = np.arange(i0, i1 + 1)
    m = np.sum(seg)
    c = np.sum(seg * idx) / m
    return 2 * np.sqrt((np.sum(seg * (idx - c) ** 2) / m) * dt * dt)


def onset_time(t, f):
    """Onset of an ASTF as recorded in the duration tables (column ``t1``): the
    time of the sample just before the first non-zero sample [s].  With
    origin-time alignment it is the differential travel time used by
    ``relloc``."""
    nz = np.flatnonzero(np.asarray(f))
    return float(t[max(nz[0] - 1, 0)]) if len(nz) else np.nan


def centroid_time(t, f):
    """Moment-weighted centroid time of an ASTF [s]."""
    f = np.asarray(f, float)
    return float(np.sum(f * t) / np.sum(f))


def normalize_area(t, f):
    """Scale an ASTF to unit area (trapezoid rule), for plotting."""
    area = np.trapezoid(f, t) if hasattr(np, "trapezoid") else np.trapz(f, t)
    return np.zeros_like(f) if area == 0 else f / area


# ---------------------------------------------------- waveform preparation
@dataclass
class Pick:
    """Processing choices for one station and phase (one row of a picks table).

    Attributes
    ----------
    station, phase, network
        Station code, "P", "S" or "SmS", and network code.
    channel
        Instrument code, as in the SAC file names (e.g. "HH").
    units
        "velocity" or "acceleration" (integrated to velocity before processing).
    start, duration
        ASTF support [s] on the lag axis (0 = target and EGF aligned on their
        origin times).
    shift
        Extra time shift applied to the EGF window [s].
    freqmin, freqmax, filter_mode
        The filter: "highpass" at ``freqmin``, "bandpass" from ``freqmin`` to
        ``freqmax``, or "auto" (high-pass when ``freqmax`` is at or above the
        Nyquist frequency).
    iter_max
        Number of Landweber iterations.
    interpolate
        Resample both traces to 500 Hz (Lanczos, a=20).
    window_start, window_end
        The cut window [s from the arrival]; ``None`` keeps the phase default.
    """
    station: str
    phase: str
    channel: str
    network: str = ""
    units: str = "velocity"
    start: float = 0.0
    duration: float = 0.1
    shift: float = 0.0
    freqmin: float = 1.0
    freqmax: float = 100.0
    iter_max: int = 100
    interpolate: bool = False
    extra: dict = field(default_factory=dict)
    window_start: float | None = None  # seconds from target arrival; None keeps phase default
    window_end: float | None = None
    filter_mode: str = "auto"         # highpass, bandpass, or auto (high-pass when freqmax >= Nyquist)


@dataclass
class Windows:
    """Target and EGF windows ready for deconvolution."""
    y: np.ndarray
    x: np.ndarray
    dt: float
    pick: Pick
    traces: tuple = ()        # unfiltered (target, egf) traces, for plotting
    t: np.ndarray | None = None  # window sample times relative to its arrival center


def window_bounds(pick):
    """Extraction limits [s from the target pick]; old Picks keep phase defaults."""
    start = -WINDOW_BEFORE if pick.window_start is None else float(pick.window_start)
    end = PHASE_SETUP[pick.phase][2] if pick.window_end is None else float(pick.window_end)
    if not np.isfinite([start, end]).all() or start >= end:
        raise ValueError("window_start and window_end must be finite, with start < end")
    return start, end


def filter_trace(trace, pick):
    """Apply one pair's declared filter, shared by extraction and context plots."""
    tr = trace.copy().detrend("demean").taper(0.05)
    mode = pick.filter_mode
    if mode not in ("auto", "bandpass", "highpass"):
        raise ValueError("filter_mode must be 'auto', 'bandpass', or 'highpass'")
    nyquist = .5 * tr.stats.sampling_rate
    if not 0 < pick.freqmin < nyquist:
        raise ValueError("freqmin must be positive and below Nyquist")
    highpass = mode == "highpass" or (mode == "auto" and pick.freqmax >= nyquist)
    if highpass:
        return tr.filter("highpass", freq=pick.freqmin, corners=4, zerophase=True)
    if not pick.freqmin < pick.freqmax < nyquist:
        raise ValueError("bandpass requires freqmin < freqmax < Nyquist")
    return tr.filter("bandpass", freqmin=pick.freqmin, freqmax=pick.freqmax,
                     corners=4, zerophase=True)


UNITS = ("velocity", "acceleration")


def _read_trace(path, units, interpolate):
    from obspy import read
    if units not in UNITS:
        raise ValueError(f"units must be one of {UNITS}, not {units!r}")
    tr = read(str(path))[0]
    if units == "acceleration":
        tr = tr.detrend("demean").taper(0.05).integrate().detrend("demean").taper(0.05)
    if interpolate:
        tr = tr.interpolate(sampling_rate=500, method="lanczos", a=20)
    return tr


def prepare_windows(main_sac, egf_sac, pick):
    """Cut origin-time-aligned target and EGF windows for one pick."""
    _, header, _ = PHASE_SETUP[pick.phase]
    start, end = window_bounds(pick)
    tr_main = _read_trace(main_sac, pick.units, pick.interpolate)
    tr_egf = _read_trace(egf_sac, pick.units, pick.interpolate)
    t_pick = float(tr_main.stats.sac[header])
    out = []
    refs = []
    for who, tr, shift in (("target", tr_main, 0.0), ("EGF", tr_egf, pick.shift)):
        t_ref = tr.stats.starttime - tr.stats.sac.b + t_pick + shift
        if tr.stats.starttime > t_ref + start + tr.stats.delta or tr.stats.endtime < t_ref + end - tr.stats.delta:
            raise ValueError(f"{pick.station} {pick.phase}: the {who} record does not cover the cut window "
                             f"({start:g} to {end:g} s from the arrival); shorten the window "
                             "(window_start, window_end)")
        w = filter_trace(tr, pick)
        if not out:
            w = w.slice(t_ref + start, t_ref + end)
        else:
            # The EGF window takes as many samples as the target window, from its sample nearest the start.
            # Slicing both to the same end time gives one sample more in one of them when the two records
            # are sampled at different fractions of a second.
            w = w.slice(t_ref + start, t_ref + end + w.stats.delta)
            w.data = w.data[:len(out[0])]
        w = w.detrend("demean").taper(0.05)
        out.append(w)
        refs.append(t_ref)
    if out[0].stats.sampling_rate != out[1].stats.sampling_rate or len(out[0]) != len(out[1]):
        raise ValueError("Target and EGF windows must have the same sample rate and length")
    times = out[0].times() + float(out[0].stats.starttime - refs[0])
    return Windows(out[0].data, out[1].data, 1 / out[0].stats.sampling_rate,
                   pick, (tr_main, tr_egf), times)


def retrieve_astf(windows, pick=None):
    """Run PLD with the pick's support and return an ASTF (time axis shifted
    back by the EGF shift).  ``pick`` overrides
    the support (start, duration, iter_max) of the pick the windows were cut
    with, so cached windows can be reused while the support changes."""
    p = pick or windows.pick
    f, t, vr = pl_deconv(windows.y, windows.x, windows.dt, p.start, p.start + p.duration,
                         len(windows.x), p.iter_max)
    if (p.window_start is not None or p.window_end is not None) and (
            p.start < t[0] - 1.01*windows.dt or p.start+p.duration > t[-1] + 1.01*windows.dt):
        raise ValueError(f"{p.station} {p.phase}: the support ({p.start:g} to {p.start + p.duration:g} s) "
                         f"does not fit on the lag axis of the cut window ({t[0]:.2f} to {t[-1]:.2f} s); "
                         "lengthen the window (window_start, window_end) or shorten the support")
    return ASTF(t - p.shift, f, float(vr), p.station, p.phase)


# ------------------------------------------------------------ picks tables
PICK_COLUMNS = ["phase", "network", "station", "channel", "units", "start", "duration", "shift",
                "freqmin", "freqmax", "iter_max", "interpolate", "window_start", "window_end",
                "filter_mode"]


def read_picks(path):
    """Read a picks table (CSV, one row per station and phase) into Picks."""
    import pandas as pd
    tab = pd.read_csv(path, keep_default_na=False)     # empty network stays ""
    if "units" not in tab.columns:
        raise ValueError(f"{path} was written by bayes2mt 0.1 (no 'units' column). Convert it once with "
                         "pld.upgrade_picks(path, waveform_dir); see its help for what changes.")
    return [_pick_from_row(r) for _, r in tab.iterrows()]


def _pick_from_row(r):
    """One row of a picks table (a pandas row or a dict) as a Pick."""
    def optional_float(value):
        return None if value is None or value == "" else float(value)
    return Pick(station=str(r["station"]), phase=str(r["phase"]), channel=str(r["channel"]),
                network=str(r.get("network", "")), units=str(r["units"]), start=float(r["start"]),
                duration=float(r["duration"]), shift=float(r["shift"]),
                freqmin=float(r["freqmin"]), freqmax=float(r["freqmax"]),
                iter_max=int(r["iter_max"]), interpolate=bool(r["interpolate"]),
                window_start=optional_float(r.get("window_start")),
                window_end=optional_float(r.get("window_end")),
                filter_mode=str(r.get("filter_mode") or "auto"))


def write_picks(picks, path):
    """Write Picks to a CSV table (the reproducibility record of an analysis)."""
    import pandas as pd
    pd.DataFrame([{k: getattr(p, k) for k in PICK_COLUMNS} for p in picks]).to_csv(path, index=False)


def _upgraded_support(n0, dt, start, duration):
    """(start, duration) of a bayes2mt 0.1 pick on this version's lag axis.

    For windows of ``n0`` samples, the result selects the same ASTF samples as
    0.1 did, with neither edge halfway between two samples.  Usually that is
    ``start + dt`` with the same duration; an edge at such a tie is moved onto
    the sample 0.1 used, written with the fewest decimals that keep it there.
    """
    n = 2 * n0                                        # windows padded with as many zeros (pad_n = len(x))
    old = (np.arange(n) - n / 2) * dt                 # the lag axis of 0.1
    new = (np.arange(n) - (n - 2) / 2) * dt           # the lag axis of _pl_deconv_many
    i1 = int(np.argmin(np.abs(old - start)))          # the samples of 0.1's support [i1, i2)
    i2 = int(np.argmin(np.abs(old - (start + duration))))

    def clear(t, i):
        """Is sample i nearest to t on the new axis, by more than rounding?"""
        d = np.abs(new - t)
        return int(np.argmin(d)) == i and np.partition(d, 1)[1] - d[i] > 1e-9

    s, e = start + dt, start + duration + dt
    if clear(round(s, 6), i1) and clear(round(s, 6) + duration, i2):
        return round(s, 6), duration                  # the plain conversion
    s = s if clear(s, i1) else new[i1]
    e = e if clear(e, i2) else new[i2]
    for digits in (6, 9, 12):
        s_out, u_out = round(float(s), digits), round(float(e - s), digits)
        if clear(s_out, i1) and clear(s_out + u_out, i2):
            return s_out, u_out
    return float(new[i1]), float(new[i2] - new[i1])


def upgrade_picks(path, waveform_dir, acceleration_channels=("HG",), move_astf_files=True):
    """Convert, once and in place, a picks table written by bayes2mt 0.1.

    bayes2mt 0.1 labeled the ASTF lag axis one sample early, and it integrated
    a record when its channel was named "HG".  This function

    - adds one sample interval to every support ``start``, so each pick gives
      exactly the same ASTF as before, now on the correct lag axis.  Where a
      support edge lies exactly halfway between two samples, it is moved onto
      the sample that 0.1 used (``duration`` changes by half a sample), because
      at such a tie rounding alone decides which sample is taken;
    - writes the ``units`` column: "acceleration" for the channels in
      ``acceleration_channels``, "velocity" for all others;
    - moves the lag axis of the ASTF pickles the picker wrote next to the table
      (``P/``, ``S/direct/``, ``S/moho/``) by one sample as well, unless
      ``move_astf_files`` is False.

    The original table is kept as ``<name>_bayes2mt-0.1.csv``.  Duration tables
    written from the old picks should be written again (their onsets ``t1``
    were one sample early).  Returns the upgraded Picks.

    A table converted by bayes2mt 0.2.0 may hold edges halfway between two
    samples.  To convert it again, copy ``<name>_bayes2mt-0.1.csv`` back to
    ``<name>.csv`` and call this function with ``move_astf_files=False`` (the
    ASTF files moved the first time).  Picks changed since the first
    conversion are replaced by the converted 0.1 picks.
    """
    import pickle
    import warnings
    from pathlib import Path

    import pandas as pd
    from obspy import read

    from .io import ASTF_LAYOUT, sac_pair_paths
    path = Path(path)
    tab = pd.read_csv(path, keep_default_na=False)
    if "units" in tab.columns:
        raise ValueError(f"{path} already has a 'units' column: it needs no upgrade")
    picks = []
    for _, r in tab.iterrows():
        q = dict(r)
        q["units"] = "acceleration" if str(q["channel"]) in acceleration_channels else "velocity"
        p = _pick_from_row(q)
        main, egf = sac_pair_paths(waveform_dir, p.station, p.channel, PHASE_SETUP[p.phase][0], p.network or None)
        try:
            w = prepare_windows(main, egf, p)          # the support's samples depend on the window length
            q["start"], q["duration"] = _upgraded_support(len(w.x), w.dt, p.start, p.duration)
        except ValueError as err:                      # this pick cannot be retrieved anyway; convert it plainly
            dt = 1 / 500 if p.interpolate else 1 / read(str(main), headonly=True)[0].stats.sampling_rate
            q["start"] = round(p.start + dt, 6)
            warnings.warn(f"{p.station} {p.phase}: start moved by one sample without checking for an edge "
                          f"halfway between samples, because the windows could not be cut: {err}")
        picks.append(q)
    path.rename(path.with_name(f"{path.stem}_bayes2mt-0.1{path.suffix}"))
    columns = [c for c in PICK_COLUMNS if c in tab.columns or c == "units"]
    pd.DataFrame(picks, columns=columns).to_csv(path, index=False)
    if move_astf_files:
        for subdirs, name, _, _ in ASTF_LAYOUT.values():
            for f in (path.parent / subdirs[0]).glob(name.format(code="*")):
                with open(f, "rb") as h:
                    t, astf, vr = pickle.load(h)
                if len(t) > 1:
                    with open(f, "wb") as h:
                        pickle.dump([np.asarray(t) + (t[1] - t[0]), astf, vr], h)
    return read_picks(path)


def retrieve_from_picks(picks, waveform_dir):
    """Re-run PLD for every pick; waveform_dir holds Main/ and EGF/ SAC files.

    Returns a list of ASTFs in the order of ``picks``.
    """
    from .io import sac_pair_paths
    out = []
    for p in picks:
        main, egf = sac_pair_paths(waveform_dir, p.station, p.channel, PHASE_SETUP[p.phase][0],
                                   p.network or None)
        out.append(retrieve_astf(prepare_windows(main, egf, p)))
    return out


def duration_table(astfs, picks, waveform_dir, evla, evlo, evdp, qc=True, model=None):
    """Duration table of ASTFs retrieved with ``picks`` (columns of
    ``io.TABLE_COLUMNS``), ready for the inversion: station coordinates from
    the target SAC header, azimuth from the hypocenter, take-off angles from
    ``geometry.takeoff_angles`` with TauP ``model`` (default
    ``geometry.taup_model()``).  ``qc`` keeps ASTFs with VR >= VR_THRESHOLD."""
    import pandas as pd
    from obspy import read
    from obspy.geodetics import gps2dist_azimuth

    from .config import VR_THRESHOLD
    from .geometry import takeoff_angles
    from .io import TABLE_COLUMNS, sac_pair_paths
    rows = []
    for a, p in zip(astfs, picks):
        if qc and a.vr < VR_THRESHOLD:
            continue
        main, _ = sac_pair_paths(waveform_dir, p.station, p.channel, PHASE_SETUP[p.phase][0], p.network or None)
        h = read(str(main), headonly=True)[0].stats.sac
        lat, lon = (float(np.format_float_positional(np.float32(v))) for v in (h.stla, h.stlo))
        rows.append(dict(code=p.station, latitude=lat, longitude=lon,
                         azimuth=gps2dist_azimuth(evla, evlo, lat, lon)[1], vr=a.vr,
                         tauc=characteristic_duration(a.t, a.f), phase=p.phase,
                         Used=int(a.vr >= VR_THRESHOLD), t1=onset_time(a.t, a.f)))
    tab = pd.DataFrame(rows, columns=TABLE_COLUMNS[:-1])
    tab["toa"] = (takeoff_angles(evla, evlo, evdp, tab["latitude"], tab["longitude"], tab["phase"], model)
                 if len(tab) else [])
    order = tab["phase"].map({"P": 0, "S": 1, "SmS": 2})
    return tab.assign(_o=order).sort_values(["_o", "azimuth"]).drop(columns="_o").reset_index(drop=True)
