"""Static stress drop of the elliptical crack described by the second moments.

The second-degree moments give the characteristic length Lc and width Wc
(twice the standard deviations of the slip along its principal axes) and the
angle theta^Lc of the major axis.  The stress drop is that of a uniform
stress-drop elliptical shear crack (Eshelby, 1957) with semi-axes a = Lc and
b = Wc, major axis at theta^Lc, slip along the focal-mechanism rake and
seismic moment M0, for a Poisson's ratio of 0.25 (Madariaga, 1977):

    Delta sigma = M0 / (pi a b^2) [cos^2(psi) g_par + sin^2(psi) g_perp]
    g_par  = [3E + (b/a)^2 (K - E) / k^2] / 4     slip along the major axis
    g_perp = [3E + (E - (b/a)^2 K) / k^2] / 4     slip along the minor axis

with k^2 = 1 - (b/a)^2, K and E the complete elliptic integrals and
psi = rake - theta^Lc (both angles in the fault plane, from the strike
direction, positive up-dip).  For a = b this is Eshelby's 7 M0 / (16 a^3).
Over the crack the stress drop is uniform, so its area average, moment-based
and energy-based averages (Noda et al., 2013) coincide.  The expression
agrees with a numerical Ripperger & Mai (2004) solution to within 0.2 %.

Semi-axes a = Lc, b = Wc follow McGuire (2017) and McGuire & Kaneko (2018).
For the crack itself Lc = (2 / sqrt 5) a, so this convention gives
(sqrt 5 / 2)^3 = 1.40 times the crack's own stress drop; pass
``semi_axis_factor=np.sqrt(5) / 2`` for the latter.
"""
from __future__ import annotations

import numpy as np
from scipy.special import ellipe, ellipk


def stress_drop(M0, Lc, Wc, rake, angle, semi_axis_factor=1.0):
    """Stress drop [MPa] for seismic moment ``M0`` [N m], ``Lc`` and ``Wc``
    [m], slip ``rake`` and major-axis ``angle`` [deg from strike].  Arrays
    broadcast (one value per posterior sample, for example)."""
    M0, Lc, Wc = (np.asarray(v, float) for v in (M0, Lc, Wc))
    a = semi_axis_factor * np.maximum(Lc, Wc)
    b = semi_axis_factor * np.minimum(Lc, Wc)
    r2 = (b / a) ** 2
    k2 = 1.0 - r2
    K, E = ellipk(k2), ellipe(k2)
    elongated = k2 > 1e-8
    k2_safe = np.where(elongated, k2, 1.0)
    g_par = np.where(elongated, (3 * E + r2 * (K - E) / k2_safe) / 4, 7 * np.pi / 16)
    g_perp = np.where(elongated, (3 * E + (E - r2 * K) / k2_safe) / 4, 7 * np.pi / 16)
    psi = np.radians(np.asarray(rake, float) - np.asarray(angle, float))
    return M0 / (np.pi * a * b ** 2) * (np.cos(psi) ** 2 * g_par + np.sin(psi) ** 2 * g_perp) / 1e6


def circular_stress_drop(M0, radius):
    """Eshelby (1957) circular crack, 7 M0 / (16 r^3) [MPa]; ``radius`` in m."""
    return 7.0 * np.asarray(M0, float) / (16.0 * np.asarray(radius, float) ** 3) / 1e6


def static_stress_drop(slip, cell_size, rigidity, poisson=0.25, rake=0.0, padding=4):
    """Static stress drop [MPa] on every cell of a planar fault in a
    homogeneous full space, from the slip [m] of each cell.

    ``slip`` is (n_dip, n_strike), rows down dip and columns along strike,
    cells ``cell_size`` [m] wide; the slip points along ``rake`` [deg, from
    strike, up-dip positive] everywhere.  The stress drop is the change of the
    shear traction along the slip, from the wavenumber-domain kernel
    (mu / 2|k|) (k_par^2 / (1 - nu) + k_perp^2) of Andrews (1980) and Ripperger
    & Mai (2004); the grid is padded with zeros to ``padding`` times its size so
    that the periodic transform does not wrap.  On Eshelby's circular crack
    with 20 cells per radius it returns the uniform stress drop to within
    0.2 % inside 0.8 radius; the energy-based average is 1.5 % low there (the
    edge cells), and 0.2 % low on 110 cells per radius.
    """
    slip = np.asarray(slip, float)
    n_dip, n_strike = slip.shape
    shape = (padding * n_dip, padding * n_strike)
    k_strike = 2 * np.pi * np.fft.fftfreq(shape[1], cell_size)[None, :]
    k_down = 2 * np.pi * np.fft.fftfreq(shape[0], cell_size)[:, None]
    r = np.deg2rad(rake)                       # slip direction: (cos r, -sin r) along strike, down dip
    k_par = k_strike * np.cos(r) - k_down * np.sin(r)
    k_perp = k_strike * np.sin(r) + k_down * np.cos(r)
    k = np.hypot(k_strike, k_down)
    with np.errstate(divide="ignore", invalid="ignore"):
        kernel = np.where(k > 0, rigidity / (2 * k) * (k_par ** 2 / (1 - poisson) + k_perp ** 2), 0.0)
    drop = np.fft.ifft2(kernel * np.fft.fft2(slip, s=shape)).real[:n_dip, :n_strike]
    return drop / 1e6


def energy_based_stress_drop(slip, drop):
    """Slip-weighted average of a stress-drop field, the energy-based average
    stress drop of Noda et al. (2013): sum(drop x slip) / sum(slip)."""
    slip, drop = np.asarray(slip, float), np.asarray(drop, float)
    return float((drop * slip).sum() / slip.sum())
