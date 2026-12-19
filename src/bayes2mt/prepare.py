"""Waveform folders: build one from ObsPy streams, or check one made by hand.

A waveform folder holds the records of one target event and one EGF event:

    <folder>/
        Main/<origin>.<net>.<sta>.<channel><component>.sac   target
        EGF/<origin>.<net>.<sta>.<channel><component>.sac    EGF
        event.json                                          hypocenter, magnitude

- Component ``Z`` (vertical) is used for P, ``T`` (transverse) for S and SmS.
- The SAC reference time of each file is the origin time of its own event.
- The target's arrival times [s after its origin] are in the target's headers:
  ``a`` of the Z file (P), ``t0`` of the T file (S) and ``a`` of the T file (SmS,
  optional).  The same times cut the EGF records (origin-time alignment).

``write_pair_folder`` writes such a folder from ObsPy streams and
``check_folder`` lists what is missing in an existing one.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

UNSET = -12345.0          # SAC's value of an empty header
PICK_HEADERS = {"Z": {"P": "a"}, "T": {"S": "t0", "SmS": "a"}}


def _set(value):
    return value is not None and np.isfinite(value) and value != UNSET


def _stamp(origin):
    return origin.strftime("%Y%m%d%H%M%S")


# --------------------------------------------------------------------- check
def check_folder(folder):
    """Check a waveform folder; returns one row per target record.

    Columns: network, station, channel, component, sampling_rate, P, S, SmS
    (header times [s after the origin]), problem (empty when the record can
    be used).  Problems are written in plain words, e.g. a missing EGF record,
    different sampling rates, a missing arrival time, a reference time that
    is not the origin, or records too short around the arrival.
    """
    from obspy import read
    folder = Path(folder)
    for sub in ("Main", "EGF"):
        if not (folder / sub).is_dir():
            raise FileNotFoundError(f"{folder} has no {sub}/ folder (see bayes2mt.prepare for the layout)")
    rows = []
    for main in sorted((folder / "Main").glob("*.sac")):
        parts = main.name.split(".")
        row = dict(file=main.name, network="", station="", channel="", component="", sampling_rate=np.nan,
                   P=np.nan, S=np.nan, SmS=np.nan, problem="")
        rows.append(row)
        if len(parts) != 5 or parts[3][-1:] not in ("Z", "T", "R", "N", "E", "1", "2"):
            row["problem"] = "file name is not <origin>.<net>.<sta>.<channel><component>.sac"
            continue
        net, sta, comp = parts[1], parts[2], parts[3][-1]
        row.update(network=net, station=sta, channel=parts[3][:-1], component=comp)
        if comp not in PICK_HEADERS:
            continue                                   # R, N, E: not used, not a problem
        egfs = sorted((folder / "EGF").glob(f"*.{net}.{sta}.{parts[3]}.sac"))
        if len(egfs) != 1:
            row["problem"] = "no EGF record" if not egfs else f"{len(egfs)} EGF records"
            continue
        a = read(str(main), headonly=True)[0]
        b = read(str(egfs[0]), headonly=True)[0]
        row["sampling_rate"] = a.stats.sampling_rate
        problems = []
        if a.stats.sampling_rate != b.stats.sampling_rate:
            problems.append(f"sampling rates differ ({a.stats.sampling_rate:g} and {b.stats.sampling_rate:g} Hz)")
        for tr, who in ((a, "target"), (b, "EGF")):
            o = tr.stats.sac.get("o", UNSET)
            if _set(o) and abs(o) > 0.005:
                problems.append(f"{who} reference time is not its origin time (o = {o:g} s)")
        times = {ph: a.stats.sac.get(h, UNSET) for ph, h in PICK_HEADERS[comp].items()}
        for ph, value in times.items():
            row[ph] = value if _set(value) else np.nan
        main_phase = "P" if comp == "Z" else "S"
        if not _set(times[main_phase]):
            problems.append(f"no {main_phase} arrival time (header {PICK_HEADERS[comp][main_phase]})")
        else:
            t = times[main_phase]
            for tr, who in ((a, "target"), (b, "EGF")):
                start = tr.stats.sac.b
                end = start + (tr.stats.npts - 1) * tr.stats.delta
                if start > t - 1.0 or end < t + 2.0:
                    problems.append(f"{who} record does not cover 1 s before to 2 s after {main_phase}")
        row["problem"] = "; ".join(problems)
    return pd.DataFrame(rows, columns=["file", "network", "station", "channel", "component", "sampling_rate",
                                       "P", "S", "SmS", "problem"])


# --------------------------------------------------------------------- write
def _coordinates(stations):
    """{(network, station): (latitude, longitude)} from an Inventory or a table."""
    if hasattr(stations, "networks"):
        return {(n.code, s.code): (s.latitude, s.longitude) for n in stations for s in n}
    tab = pd.DataFrame(stations)
    return {(str(r.network), str(r.station)): (float(r.latitude), float(r.longitude)) for r in tab.itertuples()}


def predicted_arrivals(hypocenter, coordinates, model=None):
    """First P, first S and SmS times [s after the origin] from TauP, one row per station.

    SmS is kept only when it arrives at least 0.3 s after S.

    Parameters
    ----------
    hypocenter
        (latitude, longitude, depth_km) of the event.
    coordinates
        {(network, station): (latitude, longitude)}.
    model
        TauP model or ``.nd`` file (default ``geometry.taup_model()``, southern
        Korea).
    """
    from .config import TAUP_PHASES
    from .geometry import taup_model
    model = taup_model(str(model) if model is not None else None) if not hasattr(model, "get_travel_times_geo") else model
    lat, lon, depth = hypocenter
    rows = []
    for (net, sta), (la, lo) in coordinates.items():
        t = {}
        for ph in ("P", "S", "SmS"):
            arr = model.get_travel_times_geo(depth, lat, lon, la, lo, phase_list=TAUP_PHASES[ph])
            t[ph] = arr[0].time if arr else np.nan
        if not t["SmS"] >= t["S"] + 0.3:
            t["SmS"] = np.nan
        rows.append(dict(network=net, station=sta, **t))
    return pd.DataFrame(rows, columns=["network", "station", "P", "S", "SmS"])


def _time(table, phase, key):
    """A time [s] from an arrivals table indexed by (network, station); NaN when missing."""
    if phase not in table.columns or key not in table.index:
        return np.nan
    value = pd.to_numeric(pd.Series([table.at[key, phase]]), errors="coerce").iloc[0]
    return float(value) if pd.notna(value) else np.nan


def _horizontal_t(st, baz, inventory):
    """The transverse trace of a station's stream, or None."""
    comps = {tr.stats.channel[-1] for tr in st}
    st = st.copy()
    if "T" in comps:
        return st.select(component="T")[0]
    if {"1", "2"} <= comps and inventory is not None:
        st.rotate("->ZNE", inventory=inventory)
        comps = {tr.stats.channel[-1] for tr in st}
    if {"N", "E"} <= comps:
        h = st.select(component="[NE]")
        h.trim(max(tr.stats.starttime for tr in h), min(tr.stats.endtime for tr in h), nearest_sample=True)
        if len({tr.stats.npts for tr in h}) != 1:
            return None
        h.rotate("NE->RT", back_azimuth=baz)
        return h.select(component="T")[0]
    return None


def write_pair_folder(folder, target, egf, target_origin, egf_origin, hypocenter, stations, arrivals=None,
                      model=None, window=(-30.0, 90.0), mw=None):
    """Write a waveform folder (see the module help) from ObsPy streams.

    A station is written when both events have its records on the same channel
    and at the same sampling rate.

    Parameters
    ----------
    folder
        The folder to write.
    target, egf
        Streams of the two events with the instrument response removed
        (velocity or acceleration), three components per station: Z with N/E,
        with 1/2 (``stations`` must then be an Inventory with orientations) or
        with R/T.
    target_origin, egf_origin
        Origin times (``UTCDateTime`` or ISO strings), rounded to the
        millisecond as SAC stores them.
    hypocenter
        (latitude, longitude, depth_km) of the target.
    stations
        ObsPy Inventory, or a table with columns network, station, latitude,
        longitude.
    arrivals
        Table with columns network, station, P, S and optionally SmS [s after
        the target origin], e.g. analyst picks; missing stations or values are
        predicted with TauP (``model``).
    model
        TauP model or ``.nd`` file for predicted arrivals and take-off angles
        (default: southern Korea).
    window
        Seconds around each origin kept in the files.
    mw
        Target magnitude, written to ``event.json``.

    Returns
    -------
    pandas.DataFrame
        One row per station: the times written, where they came from, and why
        a station or component was left out.
    """
    from obspy import UTCDateTime
    from obspy.geodetics import gps2dist_azimuth
    from obspy.io.sac import SACTrace
    folder = Path(folder)
    # SAC keeps its reference time to the millisecond (and ObsPy truncates), so
    # origins are rounded first; header times are then exact relative to them.
    to, eo = (UTCDateTime(ns=round(UTCDateTime(t).ns, -6)) for t in (target_origin, egf_origin))
    coords = _coordinates(stations)
    inventory = stations if hasattr(stations, "networks") else None
    given = pd.DataFrame(arrivals if arrivals is not None else [], columns=["network", "station", "P", "S", "SmS"])
    given = given.set_index(["network", "station"])
    keys = sorted({(tr.stats.network, tr.stats.station, tr.stats.channel[:2]) for tr in target}
                  & {(tr.stats.network, tr.stats.station, tr.stats.channel[:2]) for tr in egf})
    predicted = predicted_arrivals(hypocenter, {k[:2]: coords[k[:2]] for k in keys if k[:2] in coords},
                                   model).set_index(["network", "station"])
    for sub in ("Main", "EGF"):
        (folder / sub).mkdir(parents=True, exist_ok=True)
    rows = []
    for net, sta, fam in keys:
        row = dict(network=net, station=sta, channel=fam, Z=False, T=False, P=np.nan, S=np.nan, SmS=np.nan,
                   times="", note="")
        rows.append(row)
        if (net, sta) not in coords:
            row["note"] = "no coordinates"
            continue
        la, lo = coords[(net, sta)]
        dist, az, baz = gps2dist_azimuth(hypocenter[0], hypocenter[1], la, lo)
        times, source = {}, set()
        for ph in ("P", "S", "SmS"):
            value, origin_of_value = _time(given, ph, (net, sta)), "given"
            if not np.isfinite(value):
                value, origin_of_value = _time(predicted, ph, (net, sta)), "predicted"
            times[ph] = value
            if ph != "SmS" and np.isfinite(value):
                source.add(origin_of_value)
        row.update(P=times["P"], S=times["S"], SmS=times["SmS"], times=" + ".join(sorted(source)))
        notes = []
        traces = {}
        for st, origin, who in ((target, to, "target"), (egf, eo, "EGF")):
            s = st.select(network=net, station=sta, channel=f"{fam}?").copy()
            s.trim(origin + window[0], origin + window[1], nearest_sample=True)
            if any(isinstance(tr.data, np.ma.MaskedArray) for tr in s) or len({tr.stats.sampling_rate for tr in s}) > 1:
                notes.append(f"{who} records have gaps or mixed sampling rates")
                s = s[:0]
            traces[who] = (s, origin)
        rates = {who: {tr.stats.sampling_rate for tr in s} for who, (s, _) in traces.items()}
        if rates["target"] and rates["EGF"] and rates["target"] != rates["EGF"]:
            notes.append(f"sampling rates differ ({min(rates['target']):g} and {min(rates['EGF']):g} Hz)")
            row["note"] = "; ".join(notes)
            continue
        for comp in ("Z", "T"):
            pair = []
            for who in ("target", "EGF"):
                s, origin = traces[who]
                tr = (s.select(component="Z")[0] if comp == "Z" and s.select(component="Z") else
                      _horizontal_t(s, baz, inventory) if comp == "T" and len(s) else None)
                pair.append((tr, origin))
            if any(tr is None for tr, _ in pair):
                notes.append(f"no {'vertical' if comp == 'Z' else 'transverse'} record for both events")
                continue
            for (tr, origin), sub, is_target in ((pair[0], "Main", True), (pair[1], "EGF", False)):
                tr.stats.channel = fam + comp
                sac = SACTrace.from_obspy_trace(tr, keep_sac_header=False)
                sac.reftime = origin
                sac.o = 0.0
                sac.evla, sac.evlo, sac.evdp = hypocenter
                sac.stla, sac.stlo = la, lo
                sac.dist, sac.az, sac.baz = dist / 1000, az, baz
                sac.kcmpnm = fam + comp
                if is_target:
                    for ph, header in PICK_HEADERS[comp].items():
                        if np.isfinite(times[ph]):
                            setattr(sac, header, times[ph])
                sac.write(str(folder / sub / f"{_stamp(origin)}.{net}.{sta}.{fam}{comp}.sac"))
            row[comp] = True
        row["note"] = "; ".join(notes)
    info_path = folder / "event.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    info.update(origin_time=str(to)[:-1], latitude=hypocenter[0], longitude=hypocenter[1], depth_km=hypocenter[2],
                egf_origin_time=str(eo)[:-1])
    if mw is not None:
        info["mw"] = float(mw)
    info_path.write_text(json.dumps(info, indent=1))
    return pd.DataFrame(rows)
