"""relloc.locate, rule "minimum": the minimum returned lies inside its fine box (18 December 2026)."""
from pathlib import Path

import numpy as np
import pytest

from bayes2mt import io, relloc

DEMO = Path(__file__).resolve().parents[1] / "examples" / "data" / "event016"
VP, VS = 3600 * 1.73, 3600.0


def _misfit(tab, phi, delta, t0, L):
    v = np.where(tab["phase"] == "P", VP, VS)
    pred = relloc.predict_onsets(phi, delta, t0, L, tab["azimuth"], tab["toa"], v)
    return float(np.sqrt(np.mean((np.asarray(pred) - tab["t1"].to_numpy()) ** 2)))


def test_minimum_lies_inside_its_box_on_demo_table():
    tab = io.read_tauc_table(DEMO / "tauc_table.csv")
    r = relloc.locate(tab)
    # one box around the coarse optimum (dip 100 deg) ended on its upper edge, dip 104.9 deg
    assert r.dip > 104.95
    assert r.misfit < _misfit(tab, 102.0, 104.9, -0.019, 67.0)
    assert r.misfit == pytest.approx(_misfit(tab, r.azimuth, r.dip, r.t0, r.L), abs=1e-12)
    # no point of a box twice as wide (same t0 and L steps, 0.5 deg in azimuth and dip) has a lower misfit
    wide = [np.arange(c - 2 * h, c + 2 * h, s) for c, h, s in
            zip((r.azimuth, r.dip, r.t0, r.L), relloc._HALF, (0.5, 0.5, 0.001, 1.0))]
    invv = np.where(tab["phase"].to_numpy() == "P", 1 / VP, 1 / VS)
    m = relloc._grid_misfit(*wide, tab["azimuth"].to_numpy(float), tab["toa"].to_numpy(float), invv, tab["t1"].to_numpy(float))
    assert m.min() >= r.misfit - 1e-12


@pytest.mark.parametrize("truth", [(109.2, 83.5, -0.043, 75.0), (57.8, 155.8, -0.024, 65.0)])
def test_recentered_search_reaches_a_minimum_outside_the_first_box(truth):
    tab = io.read_tauc_table(DEMO / "tauc_table.csv")
    v = np.where(tab["phase"] == "P", VP, VS)
    tab["t1"] = relloc.predict_onsets(*truth, tab["azimuth"], tab["toa"], v)    # noise-free onsets, truth on the fine lattice
    # the truth lies outside the first fine box (around the coarse optimum): one box could not reach it
    grids =[np.arange(0, 360, 5), np.arange(0, 185, 5), np.arange(-0.15, 0.16, 0.01), np.arange(10, 1010, 10)]
    m = relloc._grid_misfit(*grids, tab["azimuth"].to_numpy(float), tab["toa"].to_numpy(float), 1 / v, tab["t1"].to_numpy(float))
    c = [float(g[k]) for g, k in zip(grids, np.unravel_index(np.argmin(m), m.shape))]
    assert any(abs(t - cc) >= h - 1e-9 for t, cc, h in zip(truth, c, relloc._HALF)), (truth, c)
    r = relloc.locate(tab)
    assert (r.azimuth, r.dip, r.t0, r.L) == pytest.approx(truth, abs=1e-6)
    assert r.misfit < 1e-8


def test_normalise_keeps_the_predicted_onsets():
    tab = io.read_tauc_table(DEMO / "tauc_table.csv")
    for p in [(100.0, -20.0, -0.01, 50.0), (100.0, 200.0, -0.01, 50.0), (100.0, 60.0, -0.01, -50.0), (-30.0, 60.0, 0.0, 40.0)]:
        q = relloc._normalise(*p)
        assert q[3] > 0 and 0 <= q[1] <= 180 and 0 <= q[0] < 360
        assert _misfit(tab, *q) == pytest.approx(_misfit(tab, *p), abs=1e-12)
