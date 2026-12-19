"""Building a waveform folder from ObsPy streams, and checking one."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from obspy import Stream, read
from obspy.geodetics import gps2dist_azimuth

from bayes2mt import pld, prepare

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

DATA = Path(__file__).resolve().parents[1] / "examples" / "data" / "event016"
STATIONS = ["GOCB", "IBA"]          # velocity (HH) and acceleration (HG) records


def example_streams(stations=STATIONS):
    """Streams, arrival times, station coordinates and origins of the published example."""
    tgt, egf, times, coords = Stream(), Stream(), [], []
    for sta in stations:
        for f in sorted((DATA / "Main").glob(f"*.{sta}.*.sac")):
            tgt += read(str(f))
        for f in sorted((DATA / "EGF").glob(f"*.{sta}.*.sac")):
            egf += read(str(f))
    for tr in tgt + egf:
        tr.stats.channel = tr.stats.channel[:3]
    for tr in tgt:
        h, key = tr.stats.sac, dict(network=tr.stats.network, station=tr.stats.station)
        if tr.stats.channel.endswith("Z"):
            times.append(dict(key, P=float(h.a)))
        else:
            times.append(dict(key, S=float(h.t0), SmS=float(h.get("a", np.nan))))
        coords.append(dict(key, latitude=float(h.stla), longitude=float(h.stlo)))
    times = pd.DataFrame(times).groupby(["network", "station"], as_index=False).first()
    coords = pd.DataFrame(coords).drop_duplicates(["network", "station"])
    origins = [st[0].stats.starttime - st[0].stats.sac.b for st in (tgt, egf)]
    ev = json.loads((DATA / "event.json").read_text())
    return tgt, egf, times, coords, origins, (ev["latitude"], ev["longitude"], ev["depth_km"])


def test_rebuilt_folder_gives_the_published_astfs(tmp_path):
    tgt, egf, times, coords, (o_t, o_e), hypo = example_streams()
    report = prepare.write_pair_folder(tmp_path, tgt, egf, o_t, o_e, hypo, coords, arrivals=times,
                                       window=(-20, 60), mw=3.39)
    assert report[["Z", "T"]].all().all() and set(report.times) == {"given"}
    assert (prepare.check_folder(tmp_path).problem == "").all()
    assert json.loads((tmp_path / "event.json").read_text())["mw"] == 3.39
    picks = [p for p in pld.read_picks(DATA / "picks.csv") if p.station in STATIONS]
    for p, a, b in zip(picks, pld.retrieve_from_picks(picks, DATA), pld.retrieve_from_picks(picks, tmp_path)):
        np.testing.assert_allclose(b.t, a.t)
        np.testing.assert_allclose(b.f, a.f, atol=1e-4 * a.f.max())


def test_north_east_records_are_rotated_to_transverse(tmp_path):
    tgt, egf, times, coords, (o_t, o_e), hypo = example_streams(["GOCB"])
    h = tgt.select(component="T")[0].stats.sac
    baz = gps2dist_azimuth(hypo[0], hypo[1], h.stla, h.stlo)[2]      # as the folder builder computes it
    for st in (tgt, egf):
        t = st.select(component="T")[0]
        r = st.select(component="Z")[0].copy()          # any record will do as the radial one
        r.stats.channel = t.stats.channel[:2] + "R"
        r.trim(t.stats.starttime, t.stats.endtime)
        ne = Stream([r, t.copy()]).rotate("RT->NE", back_azimuth=baz)
        st.remove(t)
        st += ne
    prepare.write_pair_folder(tmp_path, tgt, egf, o_t, o_e, hypo, coords, arrivals=times, window=(-20, 60))
    for sub, st in (("Main", tgt), ("EGF", egf)):
        written = read(str(next((tmp_path / sub).glob("*.GOCB.HHT.sac"))))[0]
        original = read(str(next((DATA / sub).glob("*.GOCB.HHT.sac"))))[0].slice(written.stats.starttime,
                                                                                    written.stats.endtime)
        np.testing.assert_allclose(written.data, original.data, atol=1e-4 * np.abs(original.data).max())


def test_arrivals_are_predicted_when_not_given(tmp_path):
    tgt, egf, times, coords, (o_t, o_e), hypo = example_streams()
    report = prepare.write_pair_folder(tmp_path, tgt, egf, o_t, o_e, hypo, coords, window=(-20, 60))
    assert set(report.times) == {"predicted"}
    merged = report.merge(times, on=["network", "station"], suffixes=("", "_pick"))
    assert np.abs(merged.P - merged.P_pick).max() < 0.5
    assert np.abs(merged.S - merged.S_pick).max() < 1.0


def test_check_folder_names_the_problems(tmp_path):
    tgt, egf, times, coords, (o_t, o_e), hypo = example_streams()
    prepare.write_pair_folder(tmp_path, tgt, egf, o_t, o_e, hypo, coords, arrivals=times, window=(-20, 60))
    next((tmp_path / "EGF").glob("*.IBA.HGZ.sac")).unlink()
    t_file = next((tmp_path / "Main").glob("*.GOCB.HHT.sac"))
    tr = read(str(t_file))[0]
    del tr.stats.sac["t0"]
    tr.write(str(t_file), format="SAC")
    z_file = next((tmp_path / "EGF").glob("*.GOCB.HHZ.sac"))
    tr = read(str(z_file))[0]
    tr.resample(50.0)
    tr.write(str(z_file), format="SAC")
    report = prepare.check_folder(tmp_path).set_index(["station", "component"]).problem
    assert report["IBA", "Z"] == "no EGF record"
    assert "no S arrival time" in report["GOCB", "T"]
    assert "sampling rates differ" in report["GOCB", "Z"]
    assert report["IBA", "T"] == ""
    with pytest.raises(FileNotFoundError, match="no Main/ folder"):
        prepare.check_folder(tmp_path / "Main")
