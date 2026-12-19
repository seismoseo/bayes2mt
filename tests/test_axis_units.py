"""The ASTF lag axis (0 = target and EGF aligned on their origin times), explicit record units, and the
one-time upgrade of picks tables written by bayes2mt 0.1."""
import pickle

import numpy as np
import pandas as pd
import pytest
from obspy import Trace, UTCDateTime, read
from obspy.io.sac import SACTrace

from bayes2mt import pld

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

ORIGIN_MAIN = UTCDateTime(2026, 6, 24, 15, 10, 40, 760000)
ORIGIN_EGF = UTCDateTime(2026, 1, 13, 22, 51, 55, 930000)


@pytest.mark.parametrize("dt", [0.01, 0.004])
@pytest.mark.parametrize("n", [150, 151, 400])
@pytest.mark.parametrize("delay", [0, 3, 7, -4])
def test_astf_peaks_at_the_true_delay(dt, n, delay):
    """A target that is the EGF delayed by `delay` samples gives an ASTF spike at lag delay * dt."""
    x = np.random.default_rng(1).standard_normal(n)
    y = np.roll(x, delay)
    if delay > 0:
        y[:delay] = 0
    if delay < 0:
        y[delay:] = 0
    f, t, _ = pld.pl_deconv(y, x, dt, -20 * dt, 30 * dt, len(x), 300)
    assert t[np.argmax(f)] == pytest.approx(delay * dt, abs=1e-9)
    assert pld.lag_axis_limits(n, dt) == pytest.approx((t[0], t[-1]))


def pair_folder(tmp_path, delay_s=0.05, sr=100.0, channel="HH", egf_offset=0.0):
    """One station whose target record is its EGF record delayed by delay_s (both relative to origin time);
    the EGF record starts egf_offset s later (its samples fall at other fractions of a second)."""
    t = np.arange(-20., 40. + 1 / sr, 1 / sr)
    egf = np.exp(-((t - 3.0) / .05) ** 2) * np.cos(2 * np.pi * 8 * (t - 3.0))
    main = np.exp(-((t - 3.0 - delay_s) / .05) ** 2) * np.cos(2 * np.pi * 8 * (t - 3.0 - delay_s))
    for sub, origin, data in (("Main", ORIGIN_MAIN, main), ("EGF", ORIGIN_EGF, egf)):
        (tmp_path / sub).mkdir(parents=True, exist_ok=True)
        start = origin - 20 + (egf_offset if sub == "EGF" else 0.0)
        tr = Trace(data.astype(np.float32), header=dict(sampling_rate=sr, starttime=start, network="XX",
                                                         station="TEST", channel=f"{channel}Z"))
        sac = SACTrace.from_obspy_trace(tr)
        sac.reftime = origin
        sac.a, sac.t0, sac.az, sac.stla, sac.stlo = 3.0, 5.0, 45.0, 39.5, -123.0
        sac.write(str(tmp_path / sub / f"{origin.strftime('%Y%m%d%H%M%S')}.XX.TEST.{channel}Z.sac"))
    return tmp_path


def test_astf_onset_carries_the_differential_time(tmp_path):
    """With origin-time alignment, a target arriving 0.05 s later than the EGF gives an ASTF centered at +0.05 s."""
    d = pair_folder(tmp_path, delay_s=0.05)
    p = pld.Pick("TEST", "P", "HH", start=-0.1, duration=0.3, freqmin=1.0, freqmax=40.0, filter_mode="bandpass",
                 iter_max=300)
    a = pld.retrieve_from_picks([p], d)[0]
    assert a.t[np.argmax(a.f)] == pytest.approx(0.05, abs=1e-9)


def test_units_decide_integration_not_the_channel_name(tmp_path):
    d = pair_folder(tmp_path, channel="HG")
    w_vel = pld.prepare_windows(*sorted(d.glob("*/*.sac"))[::-1], pld.Pick("TEST", "P", "HG"))
    w_acc = pld.prepare_windows(*sorted(d.glob("*/*.sac"))[::-1], pld.Pick("TEST", "P", "HG", units="acceleration"))
    assert not np.allclose(w_vel.y, w_acc.y)                   # only "acceleration" integrates
    with pytest.raises(ValueError, match="units"):
        pld.prepare_windows(*sorted(d.glob("*/*.sac"))[::-1], pld.Pick("TEST", "P", "HG", units="m/s"))


def test_picks_table_round_trip_keeps_units(tmp_path):
    picks = [pld.Pick("TEST", "P", "HG", units="acceleration", start=-0.02), pld.Pick("TEST", "S", "HH")]
    pld.write_picks(picks, tmp_path / "picks.csv")
    assert pld.read_picks(tmp_path / "picks.csv") == picks


def test_upgrade_of_a_version_0_1_table(tmp_path):
    """An old table (no units column, starts on the old axis) is refused, then upgraded once: every pick gives
    the same ASTF values as before, one sample later on the lag axis; pickles next to it move too."""
    d = pair_folder(tmp_path, delay_s=0.05)
    new = pld.Pick("TEST", "P", "HH", start=-0.1, duration=0.3, freqmin=1.0, freqmax=40.0, filter_mode="bandpass",
                   iter_max=300)
    old_row = {k: getattr(new, k) for k in pld.PICK_COLUMNS if k != "units"}
    old_row["start"] = -0.11                                    # the same support on the 0.1 axis
    pd.DataFrame([old_row]).to_csv(d / "picks.csv", index=False)
    (d / "P").mkdir()
    t_old = np.arange(-5, 6) * 0.01 - 0.01
    with open(d / "P" / "TEST_pld_stf.pkl", "wb") as f:
        pickle.dump([t_old, np.ones(11), 90.0], f)
    with pytest.raises(ValueError, match="upgrade_picks"):
        pld.read_picks(d / "picks.csv")
    upgraded = pld.upgrade_picks(d / "picks.csv", d)
    assert upgraded[0].start == pytest.approx(-0.10) and upgraded[0].units == "velocity"
    assert (d / "picks_bayes2mt-0.1.csv").exists()
    a_new = pld.retrieve_from_picks(upgraded, d)[0]
    a_ref = pld.retrieve_from_picks([new], d)[0]
    np.testing.assert_array_equal(a_new.f, a_ref.f)
    with open(d / "P" / "TEST_pld_stf.pkl", "rb") as f:
        t, _, _ = pickle.load(f)
    np.testing.assert_allclose(t, t_old + 0.01, atol=1e-12)
    with pytest.raises(ValueError, match="no upgrade"):
        pld.upgrade_picks(d / "picks.csv", d)


def test_picker_starts_new_picks_with_the_channel_units(tmp_path):
    from bayes2mt.interactive import PLDPicker
    d = pair_folder(tmp_path, channel="HG")
    assert PLDPicker(d, "P").pick.units == "velocity"
    assert PLDPicker(d, "P", acceleration_channels=("HG",)).pick.units == "acceleration"


def test_upgrade_keeps_the_samples_of_0_1_at_half_sample_ties(tmp_path):
    """Picks set on a 0.01-s grid for records at 250 samples/s: many support edges lie halfway between two
    samples, where rounding decides the sample.  Every converted pick gives the ASTF of 0.1's samples."""
    d = pair_folder(tmp_path, sr=250.0)
    rows = [dict(phase="P", network="XX", station="TEST", channel="HH", start=s, duration=u, shift=0.0,
                 freqmin=1.0, freqmax=40.0, iter_max=50, interpolate=False)
            for s in (-0.08, -0.07, -0.06, -0.05, -0.04, -0.03) for u in (0.04, 0.07, 0.1, 0.11, 0.12)]
    pd.DataFrame(rows).to_csv(d / "picks.csv", index=False)
    (d / "P").mkdir()
    with open(d / "P" / "TEST_pld_stf.pkl", "wb") as f:
        pickle.dump([np.arange(3) * 0.004, np.ones(3), 90.0], f)
    upgraded = pld.upgrade_picks(d / "picks.csv", d, move_astf_files=False)
    w = pld.prepare_windows(*sorted(d.glob("*/*.sac"))[::-1], upgraded[0])
    n, dt = 2 * len(w.x), w.dt
    old_axis = (np.arange(n) - n / 2) * dt                     # bayes2mt 0.1
    new_axis = old_axis + dt
    plain_differs = 0
    for r, p in zip(rows, upgraded):
        i1 = np.argmin(np.abs(old_axis - r["start"]))
        i2 = np.argmin(np.abs(old_axis - (r["start"] + r["duration"])))
        ref, _, _ = pld.pl_deconv(w.y, w.x, dt, new_axis[i1], new_axis[i2], len(w.x), 50)
        got = pld.retrieve_astf(w, p)
        np.testing.assert_array_equal(got.f, ref)
        plain, _, _ = pld.pl_deconv(w.y, w.x, dt, round(r["start"] + dt, 6), round(r["start"] + dt, 6)
                                    + r["duration"], len(w.x), 50)
        plain_differs += not np.array_equal(plain, ref)
    assert plain_differs > 0                                    # the grid holds ties that the plain conversion misses
    with open(d / "P" / "TEST_pld_stf.pkl", "rb") as f:
        t, _, _ = pickle.load(f)
    np.testing.assert_array_equal(t, np.arange(3) * 0.004)    # move_astf_files=False leaves them


def test_windows_of_records_sampled_at_different_fractions_of_a_second(tmp_path):
    """Identical records, the EGF sampled 0.6 sample later: slicing both to the same times gives 121 and 122
    samples.  The EGF window takes the target's count from its sample nearest the start, so the ASTF is a
    spike one sample early (the nearest sample to the 0.006-s offset)."""
    d = pair_folder(tmp_path, delay_s=0.0, egf_offset=0.006)
    main, egf = sorted(d.glob("*/*.sac"))[::-1]
    p = pld.Pick("TEST", "P", "HH", start=-0.05, duration=0.15, freqmin=1.0, freqmax=40.0,
                 filter_mode="bandpass", iter_max=300, window_start=-0.5, window_end=0.703)
    lengths = []
    for path in (main, egf):
        tr = read(str(path))[0]
        t_ref = tr.stats.starttime - tr.stats.sac.b + tr.stats.sac.a
        lengths.append(len(tr.slice(t_ref - 0.5, t_ref + 0.703)))
    assert lengths == [121, 122]
    w = pld.prepare_windows(main, egf, p)
    assert len(w.x) == len(w.y) == 121
    a = pld.retrieve_astf(w)
    assert a.t[np.argmax(a.f)] == pytest.approx(-0.01, abs=1e-9)
