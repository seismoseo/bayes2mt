"""Long ASTF supports (events larger than M3, e.g. the 2026 Redwood Valley Mw 5.6 with 5-9 s windows):
tau_c at the ends of the lag axis, supports kept on the lag axis by the picker, slider ranges and the ASTF panel."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest
from obspy import Trace, UTCDateTime
from obspy.io.sac import SACTrace

from bayes2mt import pld

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


def waveform_dir(tmp_path):
    """Main/ and EGF/ pairs of one station: a target that is the EGF convolved with a 2-s boxcar."""
    sr = 100.
    t = np.arange(-20., 40. + 1 / sr, 1 / sr)
    egf = np.exp(-((t - 3.0) / .15) ** 2) * np.cos(2 * np.pi * 3 * (t - 3.0))
    main = np.convolve(egf, np.ones(200) / 200, "same")
    for sub, origin, data in (("Main", UTCDateTime(2026, 6, 24, 15, 10, 40, 760000), main),
                              ("EGF", UTCDateTime(2026, 1, 13, 22, 51, 55, 930000), egf)):
        (tmp_path / sub).mkdir(parents=True, exist_ok=True)
        tr = Trace(data.astype(np.float32), header=dict(sampling_rate=sr, starttime=origin - 20, network="XX",
                                                         station="TEST", channel="HHZ"))
        sac = SACTrace.from_obspy_trace(tr)
        sac.reftime = origin
        sac.a, sac.t0, sac.az, sac.stla, sac.stlo = 2.0, 3.5, 45.0, 39.5, -123.0
        sac.write(str(tmp_path / sub / f"{origin.strftime('%Y%m%d%H%M%S')}.XX.TEST.HHZ.sac"))
    return tmp_path


def pick(**kw):
    base = dict(start=-0.4, duration=2.5, freqmin=0.3, freqmax=6.0, window_start=-1.0, window_end=3.0,
                filter_mode="bandpass")
    return pld.Pick("TEST", "P", "HH", **{**base, **kw})


def test_tau_c_when_the_astf_reaches_both_ends_of_its_axis():
    t = np.arange(10) * 0.01
    f = np.r_[1., 2, 3, 0, 0, 0, 0, 0, 4, 5]
    ref_t, ref_f = np.arange(-1, 11) * 0.01, np.r_[0., f, 0.]
    assert pld.characteristic_duration(t, f) == pytest.approx(pld.characteristic_duration(ref_t, ref_f))
    inner = np.r_[0., 1, 2, 0, 0]
    assert pld.characteristic_duration(np.arange(5) * .01, inner) == pytest.approx(
        pld.characteristic_duration(np.arange(7) * .01, np.r_[0., inner, 0.]))


@pytest.mark.parametrize("n", [2, 3, 101, 400, 401, 900])
def test_lag_axis_limits_are_those_of_pl_deconv(n):
    rng = np.random.default_rng(n)
    _, t, _ = pld.pl_deconv(rng.normal(size=n), rng.normal(size=n), 0.01, 0.0, 0.01, n, iter_max=1)
    assert pld.lag_axis_limits(n, 0.01) == pytest.approx((t[0], t[-1]))


def test_retrieve_astf_still_refuses_a_support_beyond_the_axis(tmp_path):
    d = waveform_dir(tmp_path)
    w = pld.prepare_windows(next((d / "Main").glob("*.sac")), next((d / "EGF").glob("*.sac")), pick())
    with pytest.raises(ValueError, match="lag axis"):
        pld.retrieve_astf(w, pick=pick(duration=5.0))


def test_picker_keeps_a_long_support_on_the_lag_axis(tmp_path):
    pytest.importorskip("ipywidgets")
    from bayes2mt.interactive import PLDPicker
    p = PLDPicker(waveform_dir(tmp_path), "P", picks=[pick()])
    lo, hi = p.support_limits()
    assert (lo, hi) == pytest.approx((-2.0, 2.0))           # 4-s window, 401 samples
    p.set_params(duration=5.0)                               # the slider's old maximum
    assert p.pick.start == pytest.approx(-0.4) and p.pick.start + p.pick.duration == pytest.approx(hi)
    assert "lag axis" in p._notice
    a = p.compute()                                          # no ValueError
    assert np.isfinite(pld.characteristic_duration(a.t, a.f))
    p.set_params(start=5.0)
    assert p.pick.start == pytest.approx(hi - 0.01) and p.pick.duration == pytest.approx(0.01)
    p.set_params(window_end=10.0, start=-0.4, duration=5.0)  # an 11-s cut makes room (axis to 5.49 s)
    assert p.support_limits()[1] > 4.6 and p.pick.duration == pytest.approx(5.0)


def test_saved_support_beyond_the_axis_is_trimmed_when_selected(tmp_path):
    pytest.importorskip("ipywidgets")
    from bayes2mt.interactive import PLDPicker
    p = PLDPicker(waveform_dir(tmp_path), "P", picks=[pick(duration=6.0)])
    p.select("TEST")
    assert p.pick.start + p.pick.duration == pytest.approx(p.support_limits()[1])


def test_sliders_follow_the_window_and_the_instance_ranges(tmp_path):
    pytest.importorskip("ipywidgets")
    from bayes2mt.interactive import PLDPicker
    p = PLDPicker(waveform_dir(tmp_path), "P", picks=[pick()], slider_ranges=dict(start=(-1.0, 1.0),
                                                                                   duration=(0.05, 5.0)))
    ui = p.ui                                               # opening trims the first station's support
    w = p._w
    lo, hi = p.support_limits()
    assert p.pick.start + p.pick.duration == pytest.approx(hi)
    assert w["start"].min == pytest.approx(-1.0) and w["start"].max == pytest.approx(1.0)
    assert w["duration"].max == pytest.approx(hi - p.pick.start)
    p.set_params(duration=5.0)
    assert "lag axis" in w["message"].value                  # shown in the widget, not raised
    p.set_params(window_end=10.0)
    assert w["duration"].max == pytest.approx(5.0)          # the instance maximum, now inside the axis
    with pytest.raises(ValueError):
        PLDPicker(tmp_path, "P", picks=[pick()], slider_ranges=dict(start=(1.0, -1.0)))
    assert ui is p.ui


def test_astf_panel_range(tmp_path):
    pytest.importorskip("ipywidgets")
    from bayes2mt.interactive import PLDPicker
    p = PLDPicker(waveform_dir(tmp_path), "P", picks=[pick(duration=2.3)], astf_window=(-1.0, 5.0))
    ax = next(a for a in p.plot().axes if a.get_title().startswith("ASTF"))
    assert ax.get_xlim() == pytest.approx((-1.0, 5.0))
    p.set_astf_window(None, None)                            # back to following the support
    ax = next(a for a in p.plot().axes if a.get_title().startswith("ASTF"))
    assert ax.get_xlim()[1] == pytest.approx(-0.4 + 2.3 + 0.08 * 2.3)
    with pytest.raises(ValueError):
        p.set_astf_window(2.0, 1.0)
