"""Starting values for the picker, scaled to the event size and sampling."""
import numpy as np
import pytest

from bayes2mt import pld


def test_example_event_gets_the_example_values():
    s = pld.suggest_settings(3.4, 0.01, "P")
    d = s["defaults"]
    assert (d["start"], d["duration"], d["freqmin"]) == (-0.02, 0.10, 1.0)
    assert (d["window_start"], d["window_end"]) == (-0.5, 0.5)
    assert s["duration_range"] == (0.02, 0.40)
    assert pld.suggest_settings(3.4, 0.01, "S")["defaults"]["window_end"] == 1.0


@pytest.mark.parametrize("dt", [0.01, 0.004, 0.025])
@pytest.mark.parametrize("mw", [2.0, 3.0, 4.0, 5.0, 6.0])
def test_values_are_whole_samples_and_fit_the_lag_axis(mw, dt):
    s = pld.suggest_settings(mw, dt, "P")
    d = s["defaults"]
    for value in (d["start"], d["duration"], s["duration_step"], *s["duration_range"], *s["slider_ranges"]["start"]):
        assert value / dt == pytest.approx(round(value / dt), abs=1e-6)
    lo, hi = s["duration_range"]
    assert s["slider_ranges"]["duration"] == (lo, hi) and lo < d["duration"] < hi
    assert (hi - lo) / s["duration_step"] <= 160
    n = round((d["window_end"] - d["window_start"]) / dt) + 1
    first, last = pld.lag_axis_limits(n, dt)
    assert first <= d["start"] and d["start"] + hi <= last
    assert d["freqmin"] < 0.5 / dt


def test_larger_events_get_longer_supports_and_lower_corners():
    small, large = (pld.suggest_settings(mw, 0.01)["defaults"] for mw in (3.0, 5.0))
    assert large["duration"] > small["duration"] and large["freqmin"] < small["freqmin"]
    assert large["window_end"] - large["window_start"] > small["window_end"] - small["window_start"]
    with pytest.raises(ValueError, match="phase"):
        pld.suggest_settings(3.0, 0.01, "Pn")
