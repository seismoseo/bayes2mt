"""The picker's duration table uses the picker's velocity model; the azimuth plot's tick step follows the time
span (long ASTFs of large events)."""
from pathlib import Path

import pytest

from bayes2mt import geometry
from bayes2mt.plotting import azimuth

DEMO = Path(__file__).resolve().parents[1] / "examples" / "data" / "event016"


@pytest.mark.parametrize("span, step", [(0.4, 0.05), (0.8, 0.1), (2.0, 0.2), (5.0, 0.5), (12.0, 2.0), (40.0, 5.0)])
def test_azimuth_plot_tick_step(span, step):
    assert azimuth._time_step((-0.1, -0.1 + span)) == pytest.approx(step)


def test_picker_duration_table_uses_the_picker_model(monkeypatch):
    pytest.importorskip("ipywidgets")
    from bayes2mt import interactive
    sentinel = object()
    seen = []
    monkeypatch.setattr(geometry, "takeoff_angles", lambda *a: seen.append(a[-1]) or [0.0] * len(a[3]))
    picker = interactive.PLDPicker(DEMO, "S", picks=DEMO / "picks.csv", stations=["AJD"], evla=34.66,
                                   evlo=126.40, evdp=20.6, model=sentinel)
    picker.accept("AJD")
    picker.duration_table()
    assert seen == [sentinel]
