"""Interactive picker for projected Landweber deconvolution (PLD) in Jupyter.

For each station, set the ASTF support (``start, duration``) and the EGF
``shift``, inspect the duration-misfit trade-off curve (full and zoomed), the
ASTF, the target and EGF windows and the waveform reconstruction, then accept
or reject.  ``PLDPicker`` does this for one phase and records every
choice in a picks table so the result can be re-run exactly
(``pld.retrieve_from_picks``); ``EventPicker`` puts all phases of one
event, with one or more EGFs, in one widget, with starting values scaled to
the magnitude and one table for the inversion:

    from bayes2mt.interactive import EventPicker
    EventPicker("my_event", "my_event_astf")      # in a notebook cell

Every widget callback is a plain method (``select``, ``set_params``,
``accept``, ``reject``, ``table``), so a session can be scripted and tested
without a browser.  Figures are drawn with matplotlib and shown as a PNG in
an ``ipywidgets.Image``: no ipympl and no particular matplotlib backend are
needed, so the widget works in the classic Notebook, JupyterLab, the VS Code
notebook UI and in headless execution (nbclient), where large outputs written
into an ``ipywidgets.Output`` stall until the cell timeout.  The live figure
is built once per station and then updated in place (fixed layout, fast PNG
encoding), so the sliders redraw it while they are dragged (about 0.1 s per
step; a new start or EGF shift adds one trade-off curve, about 0.1 s).
"""
from __future__ import annotations

import pickle
import warnings
from collections import OrderedDict
from dataclasses import dataclass, replace
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import AutoMinorLocator, MaxNLocator, MultipleLocator
from PIL import Image

from . import pld
from .config import VR_THRESHOLD
from .io import ASTF_LAYOUT, TABLE_COLUMNS, load_astf, sac_pair_paths

PARAMS = ("start", "duration", "shift", "freqmin", "freqmax", "iter_max", "interpolate",
          "window_start", "window_end", "filter_mode")
# Starting values for a station without a saved pick.
DEFAULT_PICK = dict(start=-0.02, duration=0.10, shift=0.0, freqmin=1.0, freqmax=100.0,
                    iter_max=100, interpolate=False)
DISPLAY_AFTER = 1.0      # target/EGF display window ends 1 s after the pick (all phases)
ZOOM_MAX = 1.5           # upper end of the misfit-zoom slider (misfit > 1 means VR < 0)
# Slider ranges [s] (step 0.01 s = one sample at 100 Hz); widened automatically for a saved pick outside them.
SLIDERS = dict(start=(-0.20, 0.10), duration=(0.02, 0.40), shift=(-0.10, 0.10))
PHASE_COLOR = {"P": "g", "S": "b", "SmS": "purple"}
HELP_HTML = f"""<div style="line-height:1.45">
<b>For each station</b> (they are listed by azimuth):
<ol style="margin:4px 0">
<li><b>Duration</b>: move it until the misfit curve (top) stops falling, and take the start of the flat
part. A shorter support cuts off the end of the rupture; a longer one fits noise.</li>
<li><b>Support start</b>: just before the ASTF rises. Lag 0 is where the target and EGF records line up on
their origin times, so for nearly co-located events the ASTF starts near 0.</li>
<li><b>EGF shift</b>: leave it at 0 unless the EGF record is visibly misaligned (e.g. an origin-time error).</li>
<li>Check the ASTF shape and the reconstruction (bottom right), not only the VR (variance reduction; ASTFs
with VR &ge; {VR_THRESHOLD:.0f} % are used in the inversion).</li>
<li><b>Accept</b> saves the ASTF and its settings at once and moves on; <b>Reject</b> leaves the station
out. Reopening the picker on the same output folder resumes the session.</li>
</ol>
The filter, cut window and plot ranges are under <i>More settings</i>.</div>"""
FIGURE_DPI = 80          # 16 x 9 in figure -> 1280 x 720 px in the widget
_CACHE_SIZE = 32


@dataclass
class StationEntry:
    """One station with a target ("Main") and EGF SAC file for the phase."""
    station: str
    network: str
    channel: str
    azimuth: float       # SAC header ``az`` [deg]
    latitude: float
    longitude: float
    main: Path
    egf: Path


def _sac_float(value):
    """SAC headers are float32; the shortest decimal that round-trips to the
    same float32 recovers the station-table value (e.g. 34.74789)."""
    return float(np.format_float_positional(np.float32(value)))


def find_stations(waveform_dir, phase, stations=None):
    """Stations with both target and EGF records of the phase's component,
    sorted by SAC-header azimuth.  Returns {station: [StationEntry, ...]}
    (more than one entry when a station has several channels)."""
    from obspy import read
    comp = pld.PHASE_SETUP[phase][0]
    found = {}
    for main in sorted((Path(waveform_dir) / "Main").glob(f"*{comp}.sac")):
        parts = main.name.split(".")      # <origin>.<net>.<sta>.<channel><comp>.sac
        if len(parts) != 5:
            continue
        net, sta, chan = parts[1], parts[2], parts[3][:-1]
        if stations is not None and sta not in stations:
            continue
        try:
            main_path, egf_path = sac_pair_paths(waveform_dir, sta, chan, comp, net)
        except FileNotFoundError:
            continue
        h = read(str(main_path), headonly=True)[0].stats.sac
        found.setdefault(sta, []).append(StationEntry(
            sta, net, chan, float(h.az), _sac_float(h.stla), _sac_float(h.stlo), main_path, egf_path))
    return dict(sorted(found.items(), key=lambda kv: kv[1][0].azimuth))


def _cached(cache, key, make):
    if key in cache:
        cache.move_to_end(key)
        return cache[key]
    value = cache[key] = make()
    if len(cache) > _CACHE_SIZE:
        cache.popitem(last=False)
    return value


def _window_key(p):
    return (p.station, p.network, p.channel, p.shift, p.freqmin, p.freqmax, p.interpolate,
            p.window_start, p.window_end, p.filter_mode)


def _same_value(new, old):
    """True if a widget value equals the previous one up to float rounding.
    A browser slider sends back the value it was given in its own arithmetic
    (-0.010000000000000009 for -0.01); that is not a change."""
    if new is None or old is None or isinstance(new, str) or isinstance(old, str):
        return new == old
    try:
        a, b = np.asarray(new, dtype=float), np.asarray(old, dtype=float)
    except (TypeError, ValueError):
        return new == old
    return a.shape == b.shape and bool(np.all(np.abs(a - b) <= 1e-6))      # set_params rounds to 1e-6


class PLDPicker:
    """Station-by-station PLD with live diagnostics.

    For all phases of an event and several EGFs in one widget, use
    ``EventPicker``.

    Parameters
    ----------
    waveform_dir
        Folder with ``Main/`` and ``EGF/`` SAC files of one event (see ``bayes2mt.prepare``).
    phase
        "P", "S" or "SmS".
    mw
        Target magnitude: starting values, slider ranges, support scan and plot window from
        ``pld.suggest_settings`` (arguments given explicitly take precedence); without it the
        values of the Mw 3.4 example are used.
    picks
        Starting values, a picks CSV (any phases) or a list of ``pld.Pick``; stations without
        a pick start from ``defaults``.
    output_dir
        Where accepted ASTFs are written (``P/``, ``S/direct/``, ``S/moho/``, see
        ``io.ASTF_LAYOUT``) and ``picks.csv`` is kept up to date; ``None`` keeps results in memory
        only. Stations already accepted there (pick + pickle) are restored.
    stations
        Optional subset of station codes.
    evla, evlo, evdp
        Hypocenter (deg, deg, km), needed for the duration table (azimuth from the hypocenter,
        take-off angles).
    defaults
        Overrides of ``DEFAULT_PICK`` (any ``pld.Pick`` setting, e.g. ``window_end`` or
        ``freqmin``).
    display_window
        (from, to) [s from the arrival] of the record panel.
    duration_range, duration_step
        Support durations [s] of the trade-off curve (default 0.02 to 0.40 s in steps of one
        sample).
    slider_ranges
        Overrides of ``SLIDERS`` (``start``, ``duration``, ``shift``: (min, max) [s]); start
        and duration are further kept inside the window's lag axis (``pld.lag_axis_limits``).
    astf_window
        (from, to) [s] of the ASTF panel; ``None`` follows the support (the panel ends just after
        it).
    acceleration_channels
        Channel codes whose records are acceleration (integrated to velocity), e.g. ``("HG",)``;
        picks of other channels start as velocity. Saved picks keep their units.
    model
        Velocity model for the take-off angles of the duration table ("Save table"): a TauP model
        or the path of a ``.nd`` file; default ``geometry.taup_model()`` (southern Korea).
    """

    def __init__(self, waveform_dir, phase, picks=None, output_dir=None, stations=None,
                 evla=None, evlo=None, evdp=None, defaults=None, display_window=None,
                 duration_range=None, duration_step=None, slider_ranges=None, astf_window=None,
                 acceleration_channels=(), model=None, mw=None):
        if phase not in pld.PHASE_SETUP:
            raise ValueError(f"phase must be one of {list(pld.PHASE_SETUP)}")
        candidates = find_stations(waveform_dir, phase, stations)
        if not candidates:
            raise FileNotFoundError(f"no {phase} target/EGF SAC pairs in {waveform_dir} "
                                    "(prepare.check_folder lists what is missing)")
        if mw is not None:
            from obspy import read
            first = next(iter(candidates.values()))[0]
            suggested = pld.suggest_settings(mw, read(str(first.main), headonly=True)[0].stats.delta, phase)
            defaults = {**suggested["defaults"], **(defaults or {})}
            slider_ranges = {**suggested["slider_ranges"], **(slider_ranges or {})}
            display_window = display_window or suggested["display_window"]
            duration_range = duration_range or suggested["duration_range"]
            duration_step = duration_step or suggested["duration_step"]
        self.mw = mw
        self.waveform_dir, self.phase = Path(waveform_dir), phase
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.hypocenter = (evla, evlo, evdp)
        if isinstance(model, (str, Path)):
            from .geometry import taup_model
            model = taup_model(str(model))
        self.model = model
        self.display_window = tuple(display_window or (-pld.WINDOW_BEFORE, DISPLAY_AFTER))
        self.duration_range = None if duration_range is None else tuple(duration_range)
        self.duration_step = duration_step
        self.sliders = {**SLIDERS, **{k: tuple(v) for k, v in (slider_ranges or {}).items()}}
        if set(self.sliders) != set(SLIDERS) or any(not lo < hi for lo, hi in self.sliders.values()):
            raise ValueError(f"slider_ranges: (min, max) with min < max for {sorted(SLIDERS)}")
        self.astf_window = None
        if astf_window is not None:
            self.set_astf_window(*astf_window, refresh=False)
        self._notice = ""
        if len(self.display_window) != 2 or self.display_window[0] >= self.display_window[1]:
            raise ValueError("display_window must be (start, end) with start < end")
        if self.duration_range is not None and not 0 < self.duration_range[0] < self.duration_range[1]:
            raise ValueError("duration_range must be a positive (minimum, maximum)")
        if duration_step is not None and duration_step <= 0:
            raise ValueError("duration_step must be positive")
        given = {q.station: q for q in self._read_picks(picks)}
        start = {**DEFAULT_PICK, **(defaults or {})}
        self.entries, self.picks = {}, {}
        for sta, options in candidates.items():
            q = given.get(sta)
            e = next((o for o in options if q is not None and o.channel == q.channel), options[0])
            self.entries[sta] = e
            units = "acceleration" if e.channel in acceleration_channels else "velocity"
            base = (q if q is not None and q.channel == e.channel else
                    pld.Pick(sta, phase, e.channel, units=units, **start))
            self.picks[sta] = replace(base, network=e.network, channel=e.channel)
        self.order = list(self.entries)
        self.status = dict.fromkeys(self.order, "pending")
        self.accepted = {}                      # station -> (Pick, ASTF)
        self.zoom = {}                          # station -> (lo, hi) misfit range of the zoomed curve
        self.current = self.order[0]
        self._windows, self._curves, self._astfs = OrderedDict(), OrderedDict(), OrderedDict()
        self._ui, self._syncing = None, False
        self._view, self._view_station = None, None     # live figure (artists updated in place)
        self.on_save = None         # replaces "Save table" (EventPicker: one table for all phases)
        self.on_update = None       # called after a station is accepted or rejected (EventPicker overview)
        self._restore()

    # ------------------------------------------------------------ helpers
    def _read_picks(self, picks):
        if picks is None:
            return []
        items = pld.read_picks(picks) if isinstance(picks, (str, Path)) else list(picks)
        return [q for q in items if q.phase == self.phase]

    def _folder(self):
        subdirs, name, stations_file, azimuths_file = ASTF_LAYOUT[self.phase]
        return self.output_dir / subdirs[0], name, stations_file, azimuths_file

    def _restore(self):
        """Mark stations accepted in an earlier session of the same output_dir."""
        if self.output_dir is None or not (self.output_dir / "picks.csv").exists():
            return
        base, name, _, _ = self._folder()
        for q in self._read_picks(self.output_dir / "picks.csv"):
            path = base / name.format(code=q.station)
            if q.station in self.entries and q.channel == self.entries[q.station].channel and path.exists():
                q = replace(q, network=self.entries[q.station].network)
                self.picks[q.station] = q
                self.accepted[q.station] = (q, load_astf(path, q.station, self.phase))
                self.status[q.station] = "accepted"

    def station_azimuth(self, station):
        """Source-to-station azimuth [deg]: from the hypocenter when given (as
        in the duration tables), else the SAC header value."""
        evla, evlo, _ = self.hypocenter
        e = self.entries[station]
        if evla is None or evlo is None:
            return e.azimuth
        from obspy.geodetics import gps2dist_azimuth
        return gps2dist_azimuth(evla, evlo, e.latitude, e.longitude)[1]

    # -------------------------------------------------------- computation
    def windows(self, station=None):
        """Target and EGF windows of the current settings (cached)."""
        p = self.picks[station or self.current]
        e = self.entries[p.station]

        def make():
            with warnings.catch_warnings():
                # freqmax = 100 Hz at 100 samples/s is at Nyquist: ObsPy then
                # applies a high-pass at freqmin.
                warnings.filterwarnings("ignore", message="Selected high corner frequency")
                return pld.prepare_windows(e.main, e.egf, p)
        return _cached(self._windows, _window_key(p), make)

    def curve(self, station=None):
        """Duration-misfit trade-off curve over ``pld.default_durations``
        (recomputed only when the window, start or iteration count changes)."""
        p = self.picks[station or self.current]
        w = self.windows(p.station)
        return _cached(self._curves, _window_key(p) + (p.start, p.iter_max, self.duration_range,
                                                       self.duration_step),
                       lambda: pld.tradeoff_curve(w.y, w.x, w.dt, p.start,
                                                  self._durations(p, w), p.iter_max))

    def _durations(self, p, windows):
        if self.duration_range is None:
            return pld.default_durations(p.start, windows.dt)
        low, high = self.duration_range
        # PLD returns a centered ASTF as long as the cut window; never scan
        # supports that extend beyond that time axis.
        high = min(max(high, p.duration), pld.lag_axis_limits(len(windows.x), windows.dt)[1] - p.start)
        step = max(self.duration_step or windows.dt, windows.dt)
        if high < low:
            raise ValueError(f"{p.station} {p.phase}: the cut window is too short to scan supports of {low:g} s "
                             "or more from this start; lengthen it (Cut from, Cut to under More settings)")
        return np.arange(low, high + step*.1, step)

    def compute(self, station=None):
        """ASTF of the current settings (cached), exactly as ``pld.retrieve_astf``."""
        p = self.picks[station or self.current]
        # cached windows carry the pick they were cut with; only the window
        # settings in _window_key must match, start/duration come from p
        w = self.windows(p.station)
        return _cached(self._astfs, _window_key(p) + (p.start, p.iter_max, p.duration),
                       lambda: pld.retrieve_astf(w, pick=p))

    def support_limits(self, station=None):
        """First and last lag [s] of the ASTF axis of the station's current
        window: the support (start, start + duration) must lie between them."""
        w = self.windows(station)
        return pld.lag_axis_limits(len(w.x), w.dt)

    def _fit_support(self, p):
        """The pick with its support moved inside the lag axis, and a note when
        it had to be (a support beyond the axis cannot be represented)."""
        lo, hi = self.support_limits(p.station)
        dt = self.windows(p.station).dt
        start = float(np.clip(p.start, lo, hi - dt))
        duration = float(min(max(p.duration, dt), hi - start))
        if np.isclose(start, p.start) and np.isclose(duration, p.duration):
            return p, ""
        note = (f"Support limited to this window's lag axis ({lo:.2f} to {hi:.2f} s): start {start:.2f} s, "
                f"duration {duration:.2f} s. Lengthen Cut end (and Cut start) for a longer support.")
        return replace(p, start=round(start, 6), duration=round(duration, 6)), note

    # ------------------------------------------------------ public actions
    @property
    def pick(self):
        """Current settings of the selected station."""
        return self.picks[self.current]

    def select(self, station):
        """Show a station (its saved or starting values)."""
        if station not in self.entries:
            raise KeyError(f"{station} has no {self.phase} target/EGF pair")
        self.current = station
        try:                                    # a saved support beyond this window's lag axis
            self.picks[station], self._notice = self._fit_support(self.picks[station])
        except Exception:                       # unreadable window: the plot shows the error
            pass
        self._refresh()

    def next(self):
        """Select the next station in azimuth order (wraps around)."""
        self.select(self.order[(self.order.index(self.current) + 1) % len(self.order)])

    def previous(self):
        """Select the previous station in azimuth order (wraps around)."""
        self.select(self.order[(self.order.index(self.current) - 1) % len(self.order)])

    def set_params(self, **kw):
        """Change the current station's settings (``start``, ``duration``,
        ``shift`` [s], ``freqmin``, ``freqmax`` [Hz], ``iter_max``,
        ``interpolate``) or the zoomed misfit range (``zoom=(lo, hi)``)."""
        if "zoom" in kw:
            zoom = kw.pop("zoom")
            self.zoom[self.current] = None if zoom is None else tuple(float(v) for v in zoom)
        unknown = set(kw) - set(PARAMS)
        if unknown:
            raise TypeError(f"unknown parameter(s) {sorted(unknown)}; allowed: {PARAMS}")
        cast = {k: (None if v is None and k in ("window_start", "window_end") else
                    str(v) if k == "filter_mode" else
                    round(float(v), 6) if k in ("start", "duration", "shift", "window_start", "window_end") else
                    int(v) if k == "iter_max" else bool(v) if k == "interpolate" else float(v))
                for k, v in kw.items()}
        changed = replace(self.pick, **cast)
        pld.window_bounds(changed)
        self.picks[self.current] = changed
        self.picks[self.current], self._notice = self._fit_support(changed)
        self._refresh()

    def set_astf_window(self, start=None, end=None, refresh=True):
        """Time range [s] of the ASTF panel; ``None`` (both) follows the support."""
        if start is None and end is None:
            self.astf_window = None
        else:
            if not np.isfinite([start, end]).all() or start >= end:
                raise ValueError("ASTF from must be less than ASTF to")
            self.astf_window = (float(start), float(end))
        if refresh:
            self._refresh()

    def set_display_window(self, start, end):
        """Change plotting context without changing deconvolution samples."""
        if not np.isfinite([start, end]).all() or start >= end:
            raise ValueError("Plot start must be less than plot end")
        self.display_window = (float(start), float(end))
        self._refresh()

    def set_scan_max(self, value):
        low = .02 if self.duration_range is None else self.duration_range[0]
        if value <= low:
            raise ValueError("Scan maximum must exceed its minimum")
        self.duration_range = (low, float(value))
        self._refresh()

    def accept(self, station=None):
        """Store the ASTF of the current settings; with ``output_dir`` write
        ``<STA>_pld_stf.pkl`` = [t, astf, vr], the station/azimuth lists and
        ``picks.csv``.  Returns the ASTF."""
        sta = station or self.current
        astf = self._store(sta)
        self._refresh(redraw=sta == self.current)
        return astf

    def reject(self, station=None):
        """Mark a station as not usable for this session; removes an earlier
        accepted ASTF (pickle, list entry and picks row)."""
        sta = station or self.current
        self._discard(sta)
        self._refresh(redraw=sta == self.current)

    def _store(self, sta):
        astf = self.compute(sta)
        self.accepted[sta] = (self.picks[sta], astf)
        self.status[sta] = "accepted"
        if self.output_dir is not None:
            base, name, _, _ = self._folder()
            base.mkdir(parents=True, exist_ok=True)
            with open(base / name.format(code=sta), "wb") as f:
                pickle.dump([astf.t, astf.f, astf.vr], f)
            self._write_records(sta, self.picks[sta])
        if self.on_update is not None:
            self.on_update()
        return astf

    def _discard(self, sta):
        self.status[sta] = "rejected"
        self.accepted.pop(sta, None)
        if self.output_dir is not None:
            base, name, _, _ = self._folder()
            (base / name.format(code=sta)).unlink(missing_ok=True)
            self._write_records(sta, None)
        if self.on_update is not None:
            self.on_update()

    def _write_records(self, station, pick):
        """Replace one station's row in picks.csv and the station/azimuth lists
        (rows of other stations and phases are kept)."""
        path = self.output_dir / "picks.csv"
        rows = [q for q in (pld.read_picks(path) if path.exists() else [])
                if not (q.phase == self.phase and q.station == station)]
        pld.write_picks(rows + ([pick] if pick is not None else []), path)
        base, _, stations_file, azimuths_file = self._folder()
        codes, azimuths = [], []
        if (base / stations_file).exists() and (base / azimuths_file).exists():
            with open(base / stations_file, "rb") as f:
                codes = [str(c) for c in pickle.load(f)]
            with open(base / azimuths_file, "rb") as f:
                azimuths = [float(a) for a in pickle.load(f)]
        keep = [(c, a) for c, a in zip(codes, azimuths) if c != station]
        if pick is not None:
            keep.append((station, self.station_azimuth(station)))
        base.mkdir(parents=True, exist_ok=True)
        with open(base / stations_file, "wb") as f:
            pickle.dump(np.array([c for c, _ in keep]), f)
        with open(base / azimuths_file, "wb") as f:
            pickle.dump(np.array([a for _, a in keep], float), f)

    def table(self):
        """Progress table: status, accepted settings, VR [%] and tau_c [s]."""
        rows = []
        for sta in self.order:
            p, a = self.accepted.get(sta, (self.picks[sta], None))
            rows.append(dict(station=sta, network=self.entries[sta].network, channel=p.channel,
                             azimuth=round(self.entries[sta].azimuth, 1), status=self.status[sta],
                             start=p.start, duration=p.duration, shift=p.shift,
                             vr=np.nan if a is None else a.vr,
                             tauc=np.nan if a is None else pld.characteristic_duration(a.t, a.f)))
        return pd.DataFrame(rows)

    def duration_table(self, path=None, qc=True, model=None):
        """Duration table of the accepted stations, ready for the inversion
        (columns of ``io.TABLE_COLUMNS``, sorted by azimuth).

        ``qc=True`` keeps ASTFs with VR >= VR_THRESHOLD only (all rows
        ``Used = 1``); ``model`` is the TauP model for the take-off angles
        (default: the picker's ``model``).  Written to ``path`` if given.
        """
        from .geometry import takeoff_angles
        evla, evlo, evdp = self.hypocenter
        if None in self.hypocenter:
            raise ValueError("pass evla, evlo, evdp to PLDPicker to export the duration table")
        rows = []
        for sta in self.order:
            if sta not in self.accepted:
                continue
            _, a = self.accepted[sta]
            if qc and a.vr < VR_THRESHOLD:
                continue
            e = self.entries[sta]
            rows.append(dict(code=sta, latitude=e.latitude, longitude=e.longitude,
                             azimuth=self.station_azimuth(sta), vr=a.vr,
                             tauc=pld.characteristic_duration(a.t, a.f), phase=self.phase,
                             Used=int(a.vr >= VR_THRESHOLD), t1=pld.onset_time(a.t, a.f)))
        tab = pd.DataFrame(rows, columns=TABLE_COLUMNS[:-1])
        tab["toa"] = (takeoff_angles(evla, evlo, evdp, tab["latitude"], tab["longitude"], self.phase,
                                     model if model is not None else self.model) if len(tab) else [])
        if path is not None:
            tab.to_csv(path, index=False)
        return tab

    # -------------------------------------------------------------- figure
    def _display_traces(self, w):
        """Long plotting context with exactly the extraction filter; no final taper."""
        p = w.pick
        tr_main, tr_egf = w.traces
        t_pick = float(tr_main.stats.sac[pld.PHASE_SETUP[p.phase][1]])
        out = []
        for tr, shift in ((tr_main, 0.0), (tr_egf, p.shift)):
            t_ref = tr.stats.starttime - tr.stats.sac.b + t_pick + shift
            out.append(pld.filter_trace(tr, p).slice(t_ref + self.display_window[0],
                                                     t_ref + self.display_window[1]))
        return out

    def auto_zoom(self, station=None):
        """Default misfit range of the zoomed curve: 0.2 wide, around the
        misfit at the chosen duration."""
        a = self.compute(station)
        lo = round(min(max(0.0, round((1 - a.vr / 100) * 20) / 20 - 0.1), ZOOM_MAX - 0.2), 2)
        return lo, round(lo + 0.2, 2)

    def plot(self, station=None):
        """Diagnostic figure of one station; returns the matplotlib figure.

        (a, b) trade-off curve, full and zoomed, chosen duration circled;
        (c) ASTF on the deconvolution time axis with the support start (red
        band), tau_c (red bar) centered on the centroid (black dot);
        (d) normalized target and EGF windows; (e) target and reconstruction.
        """
        fig = plt.figure(figsize=(16, 9), layout="constrained")
        view = self._build_view(fig)
        self._update_view(view, station or self.current)
        return fig

    def _build_view(self, fig):
        """Axes and artists of the diagnostic figure, without data."""
        from .plotting import use_style
        use_style()
        ax = fig.subplot_mosaic([["full"] * 3 + ["zoom"] * 3,
                                 ["astf"] * 2 + ["pair"] * 2 + ["recon"] * 2])
        h = {"fig": fig, "ax": ax}
        for key, title in (("full", "Misfit against support duration"),
                           ("zoom", "The same, zoomed (Misfit zoom slider)")):
            axk = ax[key]
            h[f"{key}_line"], = axk.plot([], [], color="k", lw=2)
            h[f"{key}_dots"] = axk.scatter([], [], color="r", s=25, zorder=3)
            h[f"{key}_chosen"] = axk.scatter([], [], s=180, facecolors="none", edgecolors="b", lw=2.5,
                                             zorder=4)
            h[f"{key}_vline"] = axk.axvline(0.0, color="b", lw=1.5, alpha=0.4)
            axk.xaxis.set_major_locator(MaxNLocator(7))
            axk.xaxis.set_minor_locator(AutoMinorLocator(4))
            axk.set_xlabel("Support duration (s)", fontsize=14)
            axk.set_ylabel("Misfit (1 − VR/100)", fontsize=14)
            axk.set_title(title, fontsize=16)

        axa = ax["astf"]
        h["astf_line"], = axa.plot([], [], lw=2)
        h["astf_dots"] = axa.scatter([], [], color="k", s=12)
        h["astf_fill"] = None
        h["start_line"] = axa.axvline(0.0, color="r", lw=5, alpha=0.25)
        h["support"] = None
        h["tau_bar"], = axa.plot([], [], color="r", lw=4)
        h["centroid"] = axa.scatter([], [], s=80, color="k", zorder=10)
        axa.set_xlim(-0.15, 0.3)
        axa.set_xlabel("Lag (s); 0 = origin times aligned", fontsize=14)
        axa.set_title("ASTF (red: support)", fontsize=16)

        axp = ax["pair"]
        h["target"], = axp.plot([], [], color="k", lw=1.5, label="Target")
        h["egf"], = axp.plot([], [], color="b", lw=1.5, label="EGF")
        axp.axvline(x=0, color="r", lw=2, alpha=0.5)
        h["extraction_span"] = None
        leg = axp.legend(prop={"size": 11}, loc="upper left", ncol=2)
        leg.get_frame().set_edgecolor("none")
        axp.xaxis.set_major_locator(MaxNLocator(6))
        axp.set_yticks([])
        axp.set_xlim(*self.display_window)
        axp.set_xlabel(f"Time from the {self.phase} arrival (s)", fontsize=14)
        axp.set_title("Target and EGF records (shaded: cut window)", fontsize=16)
        axp.grid()

        axr = ax["recon"]
        h["data"], = axr.plot([], [], color="k", lw=1.5, label="Target")
        h["recon"], = axr.plot([], [], lw=1.5)
        axr.set_yticks([])
        axr.set_xlabel(f"Time from the {self.phase} arrival (s)", fontsize=14)
        axr.xaxis.set_major_locator(MaxNLocator(6))

        for axk in ax.values():
            axk.tick_params(axis="both", labelsize=12)
        # one title, updated by set_text: calling suptitle again would move it back to its
        # default height after the layout has been fixed
        h["title"] = fig.suptitle(" ", fontsize=17)
        return h

    def _update_view(self, h, station):
        """Put the current settings of ``station`` into the artists of a view."""
        ax = h["ax"]
        sta = station
        p, e = self.picks[sta], self.entries[sta]
        w, (dur, misfit), a = self.windows(sta), self.curve(sta), self.compute(sta)
        zoom = self.zoom.get(sta) or self.auto_zoom(sta)
        color = PHASE_COLOR.get(p.phase, "b")

        for key in ("full", "zoom"):
            axk = ax[key]
            h[f"{key}_line"].set_data(dur, misfit)
            h[f"{key}_dots"].set_offsets(np.column_stack([dur, misfit]))
            h[f"{key}_chosen"].set_offsets([[p.duration, 1 - a.vr / 100]])
            h[f"{key}_chosen"].set_label(f"Chosen duration {p.duration:.2f} s")
            h[f"{key}_vline"].set_xdata([p.duration, p.duration])
            axk.set_xlim(0, 1.03*max(float(dur[-1]), p.duration))
            axk.legend(handles=[h[f"{key}_chosen"]], prop={"size": 12}, loc="upper right")
        ax["full"].relim()
        ax["full"].autoscale_view(scalex=False)
        ax["zoom"].set_ylim(*zoom)

        axa = ax["astf"]
        t_dec = a.t + p.shift
        h["astf_line"].set_data(t_dec, a.f)
        h["astf_line"].set_color(color)
        h["astf_line"].set_label(f"VR {a.vr:.1f} %")
        h["astf_dots"].set_offsets(np.column_stack([t_dec, a.f]))
        for name, make in (("astf_fill", lambda: axa.fill_between(t_dec, 0, a.f, color=color, alpha=0.2)),
                           ("support", lambda: axa.axvspan(p.start, p.start + p.duration, color="r",
                                                           alpha=0.06))):
            if h[name] is not None:
                h[name].remove()
            h[name] = make()
        h["start_line"].set_xdata([p.start, p.start])
        handles = [h["astf_line"]]
        if np.any(a.f > 0):
            tau = pld.characteristic_duration(a.t, a.f)
            tc, level = pld.centroid_time(a.t, a.f) + p.shift, 0.05 * a.f.max()
            h["tau_bar"].set_data([tc - tau / 2, tc + tau / 2], [level, level])
            h["tau_bar"].set_label(rf"$\tau_c$ {tau:.3f} s")
            h["centroid"].set_offsets([[tc, level]])
            h["centroid"].set_label("Centroid")
            handles += [h["tau_bar"], h["centroid"]]
        else:
            h["tau_bar"].set_data([], [])
            h["centroid"].set_offsets(np.empty((0, 2)))
        axa.legend(handles=handles, prop={"size": 11}, loc="upper right")
        axa.relim()
        axa.autoscale_view(scalex=False)
        axa.set_xlim(*self._astf_xlim(p))

        main, egf = self._display_traces(w)
        target = main.data / max(np.max(np.abs(main.data)), np.finfo(float).tiny) + 1.5
        reference = egf.data / max(np.max(np.abs(egf.data)), np.finfo(float).tiny)
        t_pick = float(w.traces[0].stats.sac[pld.PHASE_SETUP[p.phase][1]])
        def relative_times(cut, raw, shift):
            ref = raw.stats.starttime - raw.stats.sac.b + t_pick + shift
            return cut.times() + float(cut.stats.starttime-ref)
        h["target"].set_data(relative_times(main, w.traces[0], 0), target)
        h["egf"].set_data(relative_times(egf, w.traces[1], p.shift), reference)
        ax["pair"].set_xlim(*self.display_window)
        if h["extraction_span"] is not None:
            h["extraction_span"].remove()
        h["extraction_span"] = ax["pair"].axvspan(*pld.window_bounds(p), color=color, alpha=.10)
        ax["pair"].set_ylim(min(reference.min(), target.min()) - 0.2, target.max() + 0.8)   # room for the legend

        axr = ax["recon"]
        tw = w.t if w.t is not None else np.arange(len(w.y))*w.dt + pld.window_bounds(p)[0]
        recon = np.convolve(w.x, a.f, "same")
        h["data"].set_data(tw, w.y)
        h["recon"].set_data(tw, recon)
        h["recon"].set_color(color)
        h["recon"].set_label(f"EGF convolved with ASTF (VR {a.vr:.1f} %)")
        leg = axr.legend(handles=[h["data"], h["recon"]], prop={"size": 11}, loc="upper left", ncol=2)
        leg.get_frame().set_edgecolor("none")
        lo, hi = min(w.y.min(), recon.min()), max(w.y.max(), recon.max())
        axr.set_ylim(lo - 0.05 * (hi - lo), hi + 0.35 * (hi - lo))       # room for the legend
        axr.set_xlim(float(tw[0]), float(tw[-1]))
        axr.set_title("Target and its reconstruction (cut window)", fontsize=16)

        verdict = "passes" if a.vr >= VR_THRESHOLD else "fails"
        h["title"].set_text(f"{e.network}.{sta} {e.channel}{pld.PHASE_SETUP[p.phase][0]}, {p.phase}, "
                            f"azimuth {self.station_azimuth(sta):.0f}°: VR {a.vr:.1f} % ({verdict} the "
                            f"{VR_THRESHOLD:.0f} % check), {self.status[sta]}")

    def _astf_xlim(self, p):
        """ASTF panel range: astf_window if set, else the support with a margin."""
        if self.astf_window is not None:
            return self.astf_window
        padding = max(.03, .08*p.duration)
        return min(p.start, 0)-padding, max(p.start+p.duration, 0)+padding

    def _render(self):
        """PNG of the live figure for the current station.  The figure is
        built (and laid out) once per station; afterwards each change only
        updates the artists and redraws with the layout fixed."""
        if self._view is None or self._view_station != self.current:
            fig = Figure(figsize=(16, 9), dpi=FIGURE_DPI, layout="constrained")
            FigureCanvasAgg(fig)
            self._view, self._view_station = self._build_view(fig), self.current
            self._update_view(self._view, self.current)
            fig.canvas.draw()                     # constrained layout, once per station
            fig.set_layout_engine("none")
        else:
            self._update_view(self._view, self.current)
            self._view["fig"].canvas.draw()
        rgba = np.asarray(self._view["fig"].canvas.buffer_rgba())
        buf = BytesIO()
        Image.fromarray(rgba[..., :3]).save(buf, format="PNG", compress_level=1)
        return buf.getvalue()

    # ------------------------------------------------------------- widgets
    def _station_options(self):
        return [(f"{s} {self.entries[s].channel}  ·  {self.station_azimuth(s):.0f}°  ·  {self.status[s]}", s)
                for s in self.order]

    @property
    def ui(self):
        """The widget (built on first use)."""
        if self._ui is None:
            self._build_ui()
            try:                                # the first station's saved support, on its lag axis
                self.picks[self.current], self._notice = self._fit_support(self.pick)
            except Exception:                   # unreadable window: the plot shows the error
                pass
            self._refresh()
        return self._ui

    def _ipython_display_(self):
        from IPython.display import display
        display(self.ui)

    def _build_ui(self):
        import ipywidgets as W
        num = dict(continuous_update=False, layout=W.Layout(width="250px"),
                   style={"description_width": "135px"})
        # sliders redraw while dragged (the front end sends the latest value whenever the
        # kernel is free, so a slow step never queues up); the readout can also be typed
        # into, and the arrow keys move by one step (one sample)
        slider = dict(continuous_update=True, readout_format=".2f", layout=W.Layout(width="440px"),
                      style={"description_width": "110px"})
        w = self._w = {
            "station": W.Dropdown(options=self._station_options(), value=self.current,
                                  description="Station", layout=W.Layout(width="360px"),
                                  style={"description_width": "55px"}),
            "prev": W.Button(description="◀ Previous", layout=W.Layout(width="110px")),
            "next": W.Button(description="Next ▶", layout=W.Layout(width="110px")),
            "start": W.FloatSlider(min=self.sliders["start"][0], max=self.sliders["start"][1], step=0.01,
                                   description="Support start (s)", **slider),
            "duration": W.FloatSlider(min=self.sliders["duration"][0], max=self.sliders["duration"][1],
                                      step=0.01, description="Duration (s)", **slider),
            "shift": W.FloatSlider(min=self.sliders["shift"][0], max=self.sliders["shift"][1], step=0.01,
                                   description="EGF shift (s)", **slider),
            "zoom": W.FloatRangeSlider(min=0.0, max=ZOOM_MAX, step=0.01, description="Misfit zoom",
                                       continuous_update=True, readout_format=".2f", **{
                                           k: v for k, v in slider.items()
                                           if k not in ("continuous_update", "readout_format")}),
            "filter_mode": W.Dropdown(options=[("High-pass", "highpass"), ("Band-pass", "bandpass"),
                                                ("High-pass if high ≥ Nyquist", "auto")],
                                      description="Filter", layout=W.Layout(width="340px"),
                                      style={"description_width": "135px"}),
            "freqmin": W.FloatText(description="Low corner (Hz)", step=0.1, **num),
            "freqmax": W.FloatText(description="High corner (Hz)", step=1.0, **num),
            "window_start": W.FloatText(description="Cut from (s)", step=.1, **num),
            "window_end": W.FloatText(description="Cut to (s)", step=.1, **num),
            "iter_max": W.IntText(description="Iterations", step=10, **num),
            "interpolate": W.Checkbox(description="Resample to 500 samples/s", indent=False,
                                      layout=W.Layout(width="260px")),
            "scan_max": W.FloatText(description="Longest scan (s)", step=.1, **num),
            "display_start": W.FloatText(description="Records from (s)", step=.5, **num),
            "display_end": W.FloatText(description="Records to (s)", step=.5, **num),
            "astf_start": W.FloatText(description="ASTF from (s)", step=.1, **num),
            "astf_end": W.FloatText(description="ASTF to (s)", step=.1, **num),
            "accept": W.Button(description="Accept", button_style="success",
                               tooltip="save this ASTF and its settings, then go to the next station"),
            "reject": W.Button(description="Reject", button_style="danger",
                               tooltip="leave this station out, then go to the next station"),
            "save": W.Button(description="Save table",
                             tooltip="write the duration table of the accepted stations"),
            "badge": W.HTML(), "message": W.HTML(), "progress": W.HTML(),
            "figure": W.Image(format="png", layout=W.Layout(width="100%", max_width="1280px")),
        }
        for name in PARAMS:
            w[name].observe(lambda ch, n=name: self._on_value(ch, lambda: self.set_params(**{n: ch["new"]})),
                            names="value")
        w["zoom"].observe(lambda ch: self._on_value(ch, lambda: self.set_params(zoom=ch["new"])),
                          names="value")
        w["station"].observe(lambda ch: self._on_change(lambda: self.select(ch["new"])), names="value")
        w["prev"].on_click(lambda _: self._on_change(self.previous))
        w["next"].on_click(lambda _: self._on_change(self.next))
        w["accept"].on_click(lambda _: self._on_change(self._accept_and_advance))
        w["reject"].on_click(lambda _: self._on_change(self._reject_and_advance))
        w["save"].on_click(lambda _: self._on_change(self._save_table))
        for name in ("display_start", "display_end"):
            w[name].observe(lambda ch: self._on_value(ch, lambda: self.set_display_window(
                w["display_start"].value, w["display_end"].value)), names="value")
        w["scan_max"].observe(lambda ch: self._on_value(ch, lambda: self.set_scan_max(ch["new"])), names="value")
        for name in ("astf_start", "astf_end"):
            w[name].observe(lambda ch: self._on_value(ch, lambda: self.set_astf_window(
                w["astf_start"].value, w["astf_end"].value)), names="value")
        settings = W.VBox([
            W.HTML("<b>Filter</b> (applied to the whole record before cutting)"),
            W.HBox([w["filter_mode"], w["freqmin"], w["freqmax"]]),
            W.HTML("<b>Deconvolution</b> (cut window in seconds from the arrival; the support must fit "
                   "in the lag axis it gives, about ±half its length)"),
            W.HBox([w["window_start"], w["window_end"], w["iter_max"], w["interpolate"]]),
            W.HTML("<b>Display only</b> (does not change the ASTF)"),
            W.HBox([w["scan_max"], w["display_start"], w["display_end"]]),
            W.HBox([w["astf_start"], w["astf_end"]]),
        ])
        # plain toggles instead of an Accordion: no icon font needed, same look in every front end
        panels = {"help": W.HTML(HELP_HTML), "settings": settings}
        for key, label in (("help", "How to choose"), ("settings", "More settings")):
            w[f"show_{key}"] = W.ToggleButton(description=label, value=False, layout=W.Layout(width="150px"))
            panels[key].layout = W.Layout(display="none", border="1px solid #ccc", padding="4px 10px")
            w[f"show_{key}"].observe(lambda ch, b=panels[key]: setattr(b.layout, "display",
                                                                       "" if ch["new"] else "none"),
                                     names="value")
        table_box = W.Box([w["progress"]], layout=W.Layout(max_height="260px", overflow="auto",
                                                           border="1px solid #ccc"))
        self._ui = W.VBox([
            W.HBox([w["prev"], w["station"], w["next"]]),
            W.HBox([w["start"], w["duration"]]),
            W.HBox([w["shift"], w["zoom"]]),
            W.HBox([w["accept"], w["reject"], w["save"], w["show_help"], w["show_settings"]]),
            W.HBox([w["badge"]]), panels["help"], panels["settings"], w["message"], w["figure"], table_box,
        ])

    def _on_change(self, action):
        """Run a widget action unless the widgets are being synchronized;
        show errors in the widget instead of the browser console."""
        if self._syncing:
            return
        try:
            action()
        except Exception as err:
            self._w["message"].value = f"<span style='color:#b00'>{type(err).__name__}: {err}</span>"

    def _on_value(self, change, action):
        """``_on_change`` for a widget value: a value the browser sends back
        unchanged (up to rounding) is not a change and must not redraw, which
        would also clear the message of the last action."""
        if not _same_value(change["new"], change["old"]):
            self._on_change(action)

    def _advance(self):
        """Select the next pending station after the current one (or redraw)."""
        pending = [s for s in self.order[self.order.index(self.current) + 1:] + self.order
                   if self.status[s] == "pending"]
        if pending:
            self.select(pending[0])
        else:
            self._refresh()

    def _accept_and_advance(self):
        sta = self.current
        astf = self._store(sta)
        where = ""
        if self.output_dir is not None:
            base, name, _, _ = self._folder()
            where = f" &rarr; {(base / name.format(code=sta)).relative_to(self.output_dir)}"
        self._advance()
        self._w["message"].value = f"Accepted {sta} (VR {astf.vr:.1f} %){where}"

    def _save_table(self):
        if self.on_save is not None:
            self._w["message"].value = self.on_save()
            return
        if self.output_dir is None:
            raise RuntimeError("no output_dir: give PLDPicker(..., output_dir=...) to save files")
        path = self.output_dir / f"tauc_table_{self.phase}.csv"
        tab = self.duration_table(path=path)
        self._w["message"].value = (f"Saved the duration table of {len(tab)} accepted station(s) "
                                    f"&rarr; {path.relative_to(self.output_dir.parent)}")

    def _reject_and_advance(self):
        sta = self.current
        self._discard(sta)
        self._advance()
        self._w["message"].value = f"Rejected {sta}"

    def _refresh(self, redraw=True):
        """Synchronize the widgets with the current station; redraw the
        figure unless only another station's status changed."""
        if self._ui is None:
            return
        w, p = self._w, self.pick
        self._syncing = True
        try:
            w["station"].options = self._station_options()
            w["station"].value = self.current
            bounds, dt = self._slider_bounds(p), self._sample_interval(p)
            digits = max(2, int(np.ceil(-np.log10(dt) - 1e-9)))
            for name in PARAMS:
                value = getattr(p, name)
                if value is None and name in ("window_start", "window_end"):
                    value = pld.window_bounds(p)[0 if name == "window_start" else 1]
                if name in bounds:             # the slider's range for this station and window
                    lo, hi = bounds[name]
                    w[name].max = max(hi, w[name].min + dt)
                    w[name].min = min(lo, w[name].max - dt)
                    w[name].max = hi
                    w[name].step = dt          # one sample
                    w[name].readout_format = f".{digits}f"
                w[name].value = value
            w["display_start"].value, w["display_end"].value = self.display_window
            w["scan_max"].value = .4 if self.duration_range is None else self.duration_range[1]
            w["astf_start"].value, w["astf_end"].value = (round(v, 4) for v in self._astf_xlim(p))
            w["freqmax"].disabled = p.filter_mode == "highpass"
        finally:
            self._syncing = False
        w["progress"].value = self._progress_html()
        if redraw:
            self._redraw()

    def _slider_bounds(self, p):
        """(min, max) of the start, duration and shift sliders for pick ``p``:
        the instance ranges, kept inside the window's lag axis, and widened to a
        saved value outside them. Each minimum lies a whole number of samples
        below the value, so the slider (min + k * step) holds the value exactly
        and the browser does not round it to a neighboring position."""
        b = {k: list(v) for k, v in self.sliders.items()}
        if self.duration_range is not None:
            b["duration"][1] = max(b["duration"][1], self.duration_range[1])
        dt = self._sample_interval(p)
        try:
            lo, hi = self.support_limits(p.station)
        except Exception:                       # window not readable: the plot shows the error
            lo = hi = None
        if lo is not None:
            b["start"] = [max(b["start"][0], lo), min(b["start"][1], hi - dt)]
            b["duration"][1] = min(b["duration"][1], hi - p.start)
        for k in ("start", "duration", "shift"):
            v = getattr(p, k)
            low = min(b[k][0], v)
            low = v - dt * np.floor((v - low) / dt + 1e-6)          # on the value's sample grid
            b[k] = [round(low, 6), round(max(b[k][1], v), 6)]
            if b[k][1] - b[k][0] < dt:
                b[k][1] = b[k][0] + dt
        return {k: tuple(v) for k, v in b.items()}

    def _sample_interval(self, p):
        """Sample interval [s] of the station's deconvolution windows (0.01 s if unreadable)."""
        try:
            return float(self.windows(p.station).dt)
        except Exception:
            return 0.01

    def _redraw(self):
        w = self._w
        w["message"].value = ""
        try:
            png = self._render()
        except Exception as err:
            self._view = None                     # rebuild on the next change
            w["badge"].value = ""
            w["message"].value = f"<span style='color:#b00'>{type(err).__name__}: {err}</span>"
            return
        w["figure"].value = png
        if self._notice:
            w["message"].value = f"<span style='color:#9a6700'>{self._notice}</span>"
            self._notice = ""
        self._syncing = True
        try:
            w["zoom"].value = self.zoom.get(self.current) or self.auto_zoom()
        finally:
            self._syncing = False
        w["badge"].value = self._badge()

    def _badge(self):
        a = self.compute()
        ok = a.vr >= VR_THRESHOLD
        color = "#1a7f37" if ok else "#b00020"
        text = (f"VR {a.vr:.1f} % &nbsp;{'passes' if ok else 'fails'} QC (VR &ge; {VR_THRESHOLD:.0f} %)"
                f" &nbsp;|&nbsp; &tau;<sub>c</sub> {pld.characteristic_duration(a.t, a.f):.4f} s")
        saved = self.accepted.get(self.current)
        note = ""
        if saved is not None and saved[0] != self.pick:
            note = " &nbsp;<i>(accepted with other settings; press Accept to replace)</i>"
        return (f"<span style='padding:3px 8px;border-radius:4px;color:white;background:{color}'>"
                f"{text}</span> &nbsp;status: <b>{self.status[self.current]}</b>{note}")

    def _progress_html(self):
        tab = self.table()
        counts = tab["status"].value_counts()
        head = " / ".join(f"{counts.get(k, 0)} {k}" for k in ("accepted", "rejected", "pending"))
        tab = tab.rename(columns=dict(azimuth="azimuth (°)", start="start (s)", duration="duration (s)",
                                      shift="EGF shift (s)", vr="VR (%)", tauc="τc (s)"))
        return (f"<b>Stations of this phase:</b> {head}"
                + tab.to_html(index=False, float_format=lambda v: f"{v:.4g}", na_rep=""))

    def __repr__(self):
        counts = pd.Series(self.status).value_counts()
        return (f"PLDPicker(phase={self.phase!r}, stations={len(self.order)}, "
                f"accepted={counts.get('accepted', 0)}, rejected={counts.get('rejected', 0)}, "
                f"current={self.current!r})")


# ---------------------------------------------------------------- one event
def read_event_info(folder):
    """``event.json`` of a waveform folder, or of its parent folder (one event
    with several EGF folders); {} when there is none."""
    import json
    for path in (Path(folder) / "event.json", Path(folder).parent / "event.json"):
        if path.exists():
            info = json.loads(path.read_text())
            if info.get("velocity_model"):
                info["velocity_model"] = str((path.parent / info["velocity_model"]).resolve())
            return info
    return {}


def _waveform_folders(folder):
    """{name: folder} of the waveform folders (with ``Main/`` and ``EGF/``) in ``folder``."""
    folder = Path(folder)
    if (folder / "Main").is_dir():
        return {folder.name: folder}
    found = {f.name: f for f in sorted(folder.iterdir()) if (f / "Main").is_dir() and (f / "EGF").is_dir()}
    if not found:
        raise FileNotFoundError(f"{folder} has no Main/ and EGF/ folders, and no subfolders with them "
                                "(see bayes2mt.prepare for the layout)")
    return found


class EventPicker:
    """All phases of one event, with one or more EGFs, in one widget.

    Parameters
    ----------
    folder
        A waveform folder (``Main/``, ``EGF/``), or a folder of them, one per EGF. ``event.json``
        in the waveform folder or in ``folder`` gives ``latitude``, ``longitude``, ``depth_km`` and
        ``mw`` of the target; optional ``velocity_model`` (``.nd`` file, relative to the json file)
        and ``acceleration_channels``.
    output_dir
        Where results are written: ``picks.csv``, the ASTFs and ``tauc_table.csv`` (the input of
        the inversion); one subfolder per EGF folder when there are several. An existing session
        there is resumed.
    picks
        Starting values: a picks CSV (one EGF folder) or {EGF folder name: CSV}; stations without
        one start from ``pld.suggest_settings`` for the target magnitude.
    phases
        Phases to pick.
    **options
        Further ``PLDPicker`` arguments (e.g. ``stations``, ``defaults``, ``display_window``).

    Notes
    -----
    Records of channels whose instrument code (second letter) is ``N`` or ``G``
    are treated as acceleration unless ``event.json`` lists
    ``acceleration_channels``; the widget states which.
    """

    def __init__(self, folder, output_dir, picks=None, phases=("P", "S", "SmS"), **options):
        self.folders = _waveform_folders(folder)
        self.output_dir = Path(output_dir)
        self.phases = tuple(phases)
        if not set(self.phases) <= set(pld.PHASE_SETUP):
            raise ValueError(f"phases must be among {list(pld.PHASE_SETUP)}")
        many = len(self.folders) > 1
        if picks is not None and not isinstance(picks, dict):
            if many:
                raise ValueError("several EGF folders: give picks as {folder name: picks CSV}")
            picks = {next(iter(self.folders)): picks}
        self.pickers, self.problems, self.info = {}, {}, {}
        for name, path in self.folders.items():
            info = self.info[name] = read_event_info(path)
            channels = {f.name.split(".")[3][:-1] for f in (path / "Main").glob("*.sac")
                        if len(f.name.split(".")) == 5}
            acc = info.get("acceleration_channels")
            info["acceleration_channels"] = sorted(acc if acc is not None else
                                                   (c for c in channels if c[1:2] in ("N", "G")))
            for phase in self.phases:
                try:
                    self.pickers[name, phase] = PLDPicker(
                        path, phase, picks=(picks or {}).get(name),
                        output_dir=self.output_dir / name if many else self.output_dir,
                        evla=info.get("latitude"), evlo=info.get("longitude"), evdp=info.get("depth_km"),
                        mw=info.get("mw"), acceleration_channels=info["acceleration_channels"],
                        model=info.get("velocity_model"), **options)
                except FileNotFoundError as err:
                    self.problems[name, phase] = str(err)
        if not self.pickers:
            raise FileNotFoundError("no target/EGF pairs: " + "; ".join(self.problems.values()))
        self.pair, self.phase = next(iter(self.pickers))
        self._ui = None

    @property
    def picker(self):
        """The ``PLDPicker`` shown (current EGF folder and phase)."""
        return self.pickers[self.pair, self.phase]

    def show(self, pair=None, phase=None):
        """Switch to another EGF folder and/or phase."""
        pair, phase = pair or self.pair, phase or self.phase
        if (pair, phase) not in self.pickers:
            raise KeyError(self.problems.get((pair, phase), f"no picker for {pair}, {phase}"))
        self.pair, self.phase = pair, phase
        if self._ui is not None:
            self._sync()

    def table(self):
        """Overview: stations accepted, rejected and pending per EGF folder and phase."""
        rows = []
        for (name, phase), p in self.pickers.items():
            t = p.table()
            counts = t["status"].value_counts()
            accepted = t[t.status == "accepted"]
            rows.append(dict(egf=name, phase=phase, stations=len(t), accepted=counts.get("accepted", 0),
                             passing=int((accepted.vr >= VR_THRESHOLD).sum()),
                             rejected=counts.get("rejected", 0), pending=counts.get("pending", 0),
                             median_vr=accepted.vr.median()))
        return pd.DataFrame(rows)

    def duration_table(self, pair=None, path=None, qc=True):
        """Duration table of all phases of one EGF folder (accepted stations,
        VR >= VR_THRESHOLD with ``qc``), as the inversion reads it; written to
        ``path`` if given."""
        pair = pair or self.pair
        parts = [p.duration_table(qc=qc) for (name, _), p in self.pickers.items() if name == pair]
        tab = pd.concat([t for t in parts if len(t)] or [parts[0]], ignore_index=True)
        order = tab["phase"].map({"P": 0, "S": 1, "SmS": 2})
        tab = tab.assign(_o=order).sort_values(["_o", "azimuth"]).drop(columns="_o").reset_index(drop=True)
        if path is not None:
            tab.to_csv(path, index=False)
        return tab

    def save_table(self, pair=None):
        """Write ``tauc_table.csv`` (all phases) next to the picks; returns the
        path and the table."""
        pair = pair or self.pair
        folder = self.pickers[pair, next(ph for n, ph in self.pickers if n == pair)].output_dir
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "tauc_table.csv"
        tab = self.duration_table(pair, path=path)
        return path, tab

    # ------------------------------------------------------------- widgets
    @property
    def ui(self):
        if self._ui is None:
            import ipywidgets as W
            pairs = sorted({n for n, _ in self.pickers})
            self._egf = W.Dropdown(options=pairs, value=self.pair, description="EGF",
                                   layout=W.Layout(width="360px", display="" if len(pairs) > 1 else "none"),
                                   style={"description_width": "55px"})
            self._phase = W.ToggleButtons(options=list(self.phases), value=self.phase,
                                          tooltips=[f"{ph} phase" for ph in self.phases],
                                          style={"button_width": "70px"})
            self._about, self._overview = W.HTML(), W.HTML()
            self._box = W.Box()
            self._syncing = False
            self._egf.observe(lambda ch: self._switch(pair=ch["new"]), names="value")
            self._phase.observe(lambda ch: self._switch(phase=ch["new"]), names="value")
            for p in self.pickers.values():
                p.on_save = self._on_save
                p.on_update = self._update_overview
            phase_label = W.HTML("<b>Phase</b>&nbsp;", layout=W.Layout(width="auto"))
            self._ui = W.VBox([W.HBox([self._egf, phase_label, self._phase, self._about]), self._box,
                               self._overview])
            self._sync()
        return self._ui

    def _ipython_display_(self):
        from IPython.display import display
        display(self.ui)

    def _switch(self, pair=None, phase=None):
        if self._syncing:
            return
        pair, phase = pair or self.pair, phase or self.phase
        if (pair, phase) not in self.pickers:            # e.g. no SmS records: back to the current one
            self._sync()
            problem = self.problems.get((pair, phase), f"{phase} is not available")
            self._about.value += f" &nbsp;<span style='color:#b00'>{problem}</span>"
            return
        self.show(pair, phase)

    def _sync(self):
        self._syncing = True
        try:
            self._egf.value, self._phase.value = self.pair, self.phase
        finally:
            self._syncing = False
        self._box.children = [self.picker.ui]
        info, p = self.info[self.pair], self.picker
        mw = f"Mw {info['mw']:g}" if "mw" in info else "no Mw in event.json (example starting values)"
        acc = ", ".join(info["acceleration_channels"]) or "none"
        where = p.output_dir if p.output_dir is not None else "memory only"
        self._about.value = (f"&nbsp; {mw} &nbsp;·&nbsp; acceleration channels: {acc} &nbsp;·&nbsp; "
                             f"saving to <code>{where}</code>")
        self._update_overview()

    def _update_overview(self):
        if self._ui is None:
            return
        tab = self.table()
        if len(self.folders) == 1:
            tab = tab.drop(columns="egf")
        tab = tab.rename(columns=dict(egf="EGF folder", passing=f"VR ≥ {VR_THRESHOLD:.0f} %",
                                      median_vr="median VR (%)"))
        self._overview.value = ("<b>All phases</b> (accepted stations with VR &ge; "
                                f"{VR_THRESHOLD:.0f} % go into tauc_table.csv when you press Save table)"
                                + tab.to_html(index=False, float_format=lambda v: f"{v:.1f}", na_rep=""))

    def _on_save(self):
        path, tab = self.save_table()
        counts = tab.phase.value_counts().reindex(list(self.phases)).fillna(0).astype(int)
        return (f"Saved {len(tab)} rows ({', '.join(f'{k} {v}' for k, v in counts.items())}) "
                f"&rarr; {path}")

    def __repr__(self):
        return (f"EventPicker(folders={list(self.folders)}, phases={self.phases}, "
                f"current=({self.pair!r}, {self.phase!r}))")
