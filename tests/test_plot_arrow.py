"""Directivity arrows of the summary figure, panel (b): the drawn arrow is
|v0| tau_c = dir_ratio x Lc long (head included) and its width scales with Lc."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from bayes2mt.plotting.inversion import ARROW_WIDTH, _directivity_arrow  # noqa: E402


def _extent(lc, dir_ratio, rake):
    fig, ax = plt.subplots()
    _directivity_arrow(ax, lc, dir_ratio, rake)
    xy = ax.patches[0].get_xy()
    plt.close(fig)
    u = np.array([np.cos(np.deg2rad(rake)), np.sin(np.deg2rad(rake))])
    along, across = xy @ u, xy @ np.array([-u[1], u[0]])
    return along.min(), along.max(), across.max() - across.min()


@pytest.mark.parametrize("lc, dir_ratio, rake", [(60.0, 0.37, 158.0), (600.0, 0.8, 30.0), (25.0, 0.05, 270.0)])
def test_arrow_length_and_width(lc, dir_ratio, rake):
    lo, hi, wide = _extent(lc, dir_ratio, rake)
    assert hi - lo == pytest.approx(dir_ratio * lc, rel=1e-6)       # tip to tail = |v0| tau_c
    assert lo == pytest.approx(-hi, rel=1e-6)                        # centered on the centroid
    assert wide == pytest.approx(3 * ARROW_WIDTH * lc, rel=1e-6)     # head width proportional to Lc


def test_no_arrow_without_directivity():
    fig, ax = plt.subplots()
    _directivity_arrow(ax, 50.0, 0.0, 10.0)
    assert not ax.patches
    plt.close(fig)
