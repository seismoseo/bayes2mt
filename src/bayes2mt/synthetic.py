"""Synthetic ASTFs and apparent durations of known ruptures.

Two kinds of rupture:

- ``Rupture``, a kinematic elliptical rupture.  Slip D = D_max sqrt(1 -
  (x_s/a)^2 - (x_d/b)^2) on an ellipse with semi-axes a (along strike) and b
  (along dip), on a square grid of cells.  Rupture spreads from the hypocenter
  at constant speed; every cell slips with a triangular slip-rate function.
- ``SlipRateModel``, any slip-rate history on a grid of cells, for example
  the output of a dynamic-rupture simulation.  Its second-degree moments are
  computed directly from the slip rate (``SlipRateModel.second_moments``).

The ASTF at a station is the sum of the cell contributions, each delayed by
its rupture time minus the ray delay r . s (r: position of the cell relative to
the hypocenter, s: slowness of the ray leaving the source).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import SEED
from .pld import characteristic_duration, normalize_area


def _fault_vectors(strike, dip):
    """Unit vectors along strike and down dip, in (east, north, up)."""
    st, dp = np.deg2rad(strike), np.deg2rad(dip)
    along_strike = np.array([np.sin(st), np.cos(st), 0.0])
    down_dip = np.array([np.cos(dp) * np.cos(st), -np.cos(dp) * np.sin(st), -np.sin(dp)])
    return along_strike, down_dip


def _ray_slowness(azimuth, toa, velocity):
    """Slowness vectors (east, north, up) [s/km] of rays leaving the source;
    ``toa`` from vertical down [deg], ``velocity`` [km/s]."""
    az, ta = np.deg2rad(np.atleast_1d(azimuth)), np.deg2rad(np.atleast_1d(toa))
    v = np.broadcast_to(velocity, az.shape)
    return np.stack([np.sin(ta) * np.sin(az), np.sin(ta) * np.cos(az), -np.cos(ta)], axis=1) / v[:, None]


@dataclass
class SlipRateModel:
    """Slip rate on a planar fault: for example, a dynamic-rupture simulation.

    Attributes
    ----------
    sliprate
        (n_dip, n_strike, n_time) slip rate [m/s].  Rows run down dip from the
        top edge, columns along strike; sample k is the slip rate at k dt after
        the origin time (or its average over that sample).
    cell_size
        Side of the square cells [m].
    dt
        Sample interval [s].
    rigidity
        Shear modulus [Pa].
    hypocenter
        (along strike, down dip) [m], from the top-left corner of the grid.
    strike, dip
        Orientation of the fault [deg].  In a homogeneous full space the
        rupture does not depend on it; it only sets the rays' slowness on the
        fault.
    sampling_rate
        Samples per second of the ASTFs; by default those of the slip rate.
    """
    sliprate: np.ndarray
    cell_size: float
    dt: float
    rigidity: float
    hypocenter: tuple
    strike: float = 0.0
    dip: float = 90.0
    sampling_rate: float | None = None

    @classmethod
    def load(cls, path, **kwargs):
        """Read a model written by ``save`` (or any ``.npz`` file with the same
        keys); ``kwargs`` replace stored attributes, for example ``strike`` and
        ``dip``."""
        with np.load(path) as d:
            stored = dict(sliprate=d["sliprate"], cell_size=float(d["cell_size"]), dt=float(d["dt"]),
                          rigidity=float(d["rigidity"]), hypocenter=tuple(float(v) for v in d["hypocenter"]))
            for key in ("strike", "dip"):
                if key in d.files:
                    stored[key] = float(d[key])
        stored.update(kwargs)
        return cls(**stored)

    def save(self, path, **extra):
        """Write the model to a compressed ``.npz`` file, with ``extra`` arrays
        (for example a description of the simulation)."""
        np.savez_compressed(path, sliprate=np.asarray(self.sliprate, np.float32), cell_size=self.cell_size,
                            dt=self.dt, rigidity=self.rigidity, hypocenter=np.asarray(self.hypocenter, float),
                            strike=self.strike, dip=self.dip, **extra)

    def times(self):
        """Sample times [s] after the origin time."""
        return np.arange(self.sliprate.shape[2]) * self.dt

    def cell_centers(self):
        """(along strike, down dip) [m] of the cell centers, relative to the
        hypocenter; two (n_dip, n_strike) arrays."""
        n_dip, n_strike = self.sliprate.shape[:2]
        x = (np.arange(n_strike) + 0.5) * self.cell_size - self.hypocenter[0]
        y = (np.arange(n_dip) + 0.5) * self.cell_size - self.hypocenter[1]
        return np.meshgrid(x, y)

    def slip(self):
        """Final slip [m], (n_dip, n_strike)."""
        return np.asarray(self.sliprate, float).sum(axis=2) * self.dt

    def moment(self):
        """Seismic moment [N m]."""
        return self.rigidity * self.slip().sum() * self.cell_size ** 2

    def moment_rate(self):
        """(t, moment rate [N m/s]) of the whole rupture."""
        return self.times(), self.rigidity * np.asarray(self.sliprate, float).sum(axis=(0, 1)) * self.cell_size ** 2

    def rupture_time(self, threshold=0.1):
        """Time [s] at which the slip rate of each cell first reaches
        ``threshold`` [m/s]; NaN where it never does."""
        reached = np.asarray(self.sliprate) >= threshold
        first = np.argmax(reached, axis=2) * self.dt
        return np.where(reached.any(axis=2), first, np.nan)

    def second_moments(self):
        """Second-degree moments ``[mu02, mu11_x, mu11_y, mu20_xx, mu20_xy,
        mu20_yy]`` (x along strike, y down dip; s and km), the order of
        ``moments``: the space-time covariances of the moment-rate density,
        computed from the slip rate."""
        rate = np.asarray(self.sliprate, float)
        t = self.times()
        x, y = (c / 1000.0 for c in self.cell_centers())
        w = rate.sum(axis=2)                              # slip of each cell, / dt
        total = w.sum()
        wt = (rate * t).sum(axis=2)                       # time-weighted slip of each cell, / dt
        t0 = wt.sum() / total
        x0, y0 = (w * x).sum() / total, (w * y).sum() / total
        dx, dy = x - x0, y - y0
        mu02 = (rate.sum(axis=(0, 1)) * (t - t0) ** 2).sum() / total
        mu11 = [((wt - w * t0) * d).sum() / total for d in (dx, dy)]
        return np.array([mu02, *mu11, (w * dx * dx).sum() / total, (w * dx * dy).sum() / total,
                         (w * dy * dy).sum() / total])

    def astfs(self, azimuth, toa, velocity):
        """Unit-area ASTFs for rays with ``azimuth`` and take-off angle ``toa``
        [deg] and wave speed ``velocity`` [km/s] at the source.  Returns (t, f),
        f with one row per ray; t = 0 is the origin time as it arrives along each
        ray (the hypocenter's radiation).

        Each sample of each cell is moved by the cell's ray delay and shared
        between the two nearest ASTF samples (linear weights), which keeps the
        area and the centroid time exact and adds at most (sample interval)^2 / 4
        to the variance of each sample's position.
        """
        rate = np.asarray(self.sliprate, float)
        along_strike, down_dip = _fault_vectors(self.strike, self.dip)
        x, y = self.cell_centers()
        slipped = rate.sum(axis=2) > 0
        pos = (x[slipped, None] * along_strike + y[slipped, None] * down_dip) / 1000.0   # km
        delays = -(pos @ _ray_slowness(azimuth, toa, velocity).T)                          # (cells, rays) s
        values = rate[slipped]                                                             # (cells, n_time)
        step = 1.0 / (self.sampling_rate or 1.0 / self.dt)
        t_src = self.times()
        first = np.floor((t_src[0] + delays.min()) / step) - 1
        last = np.ceil((t_src[-1] + delays.max()) / step) + 2
        t = np.arange(first, last) * step
        f = np.empty((delays.shape[1], len(t)))
        for k in range(delays.shape[1]):
            u = (t_src[None, :] + delays[:, k:k + 1] - t[0]) / step
            i = np.floor(u).astype(int)
            frac = u - i
            f[k] = (np.bincount(i.ravel(), (values * (1 - frac)).ravel(), len(t))
                    + np.bincount(i.ravel() + 1, (values * frac).ravel(), len(t)))
            f[k] = normalize_area(t, f[k])
        return t, f


@dataclass
class Rupture:
    """Kinematic rupture on a fault plane (strike, dip in degrees).

    Attributes
    ----------
    semi_strike, semi_dip
        Semi-axes of the slipping ellipse [km].
    hypocenter
        (along strike, up dip) from the ellipse center [km].
    rupture_speed
        Rupture speed [km/s].
    rise_time
        Base of the triangular slip-rate function [s].
    """
    strike: float
    dip: float
    semi_strike: float
    semi_dip: float
    hypocenter: tuple = (0.0, 0.0)
    rupture_speed: float = 2.88
    rise_time: float = 0.04
    peak_slip: float = 0.5
    n_cells: int = 51
    sampling_rate: float = 100.0
    duration: float = 0.5

    def grid(self):
        """Cell coordinates [km], identical along strike and along dip."""
        half = 2.0 * max(self.semi_strike, self.semi_dip)
        return np.linspace(-half, half, self.n_cells)

    def slip(self):
        """Final slip [m], array [dip, strike]."""
        x = self.grid()
        r2 = (x[:, None] / self.semi_dip) ** 2 + (x[None, :] / self.semi_strike) ** 2
        return np.where(r2 <= 1.0, self.peak_slip * np.sqrt(np.clip(1.0 - r2, 0.0, None)), 0.0)


def astfs(rupture, azimuth, toa, velocity):
    """Unit-area ASTFs of a ``Rupture`` or a ``SlipRateModel`` for rays with
    ``azimuth`` and take-off angle ``toa`` [deg] and wave speed ``velocity``
    [km/s].  Returns (t, f), f with one row per ray."""
    if isinstance(rupture, SlipRateModel):
        return rupture.astfs(azimuth, toa, velocity)
    r = rupture
    x = r.grid()
    xs, xd = np.meshgrid(x - r.hypocenter[0], x - r.hypocenter[1])
    t_rup = np.sqrt(xs ** 2 + xd ** 2) / r.rupture_speed
    st, dp = np.deg2rad(r.strike), np.deg2rad(r.dip)
    east = xs * np.sin(st) - xd * np.cos(dp) * np.cos(st)
    north = xs * np.cos(st) + xd * np.cos(dp) * np.sin(st)
    up = xd * np.sin(dp)
    az, ta = np.deg2rad(np.atleast_1d(azimuth)), np.deg2rad(np.atleast_1d(toa))
    v = np.broadcast_to(velocity, az.shape)
    s = np.stack([np.sin(ta) * np.sin(az), np.sin(ta) * np.cos(az), -np.cos(ta)], axis=1) / v[:, None]
    onsets = t_rup.ravel()[None, :] - (east.ravel()[None, :] * s[:, :1]
                                       + north.ravel()[None, :] * s[:, 1:2] + up.ravel()[None, :] * s[:, 2:])
    t = np.arange(round(r.duration * r.sampling_rate) + 1) / r.sampling_rate
    w = r.slip().ravel()
    out = np.empty((len(onsets), len(t)))
    for k, onset in enumerate(onsets):
        start = onset[:, None]
        peak = start + r.rise_time / 2
        end = start + r.rise_time
        tt = t[None, :]
        tri = np.where((tt >= start) & (tt <= peak), (tt - start) / (peak - start),
                       np.where((tt > peak) & (tt <= end), (end - tt) / (end - peak), 0.0))
        out[k] = normalize_area(t, w @ tri)
    return t, out


def tauc_table(rupture, table, vp, vs):
    """Copy of a station table (columns ``azimuth``, ``toa``, ``phase``) with
    the noise-free duration ``tauc`` of every row [s], for a ``Rupture`` or a
    ``SlipRateModel``."""
    out = table.copy()
    velocity = np.where(out["phase"].to_numpy() == "P", vp, vs)
    t, f = astfs(rupture, out["azimuth"].to_numpy(), out["toa"].to_numpy(), velocity)
    out["tauc"] = [characteristic_duration(t, row) for row in f]
    return out


def add_noise(table, fraction=0.1, seed=SEED):
    """Copy with Gaussian noise of standard deviation ``fraction`` x tau_c."""
    out = table.copy()
    rng = np.random.default_rng(seed)
    out["tauc"] = out["tauc"] + rng.normal(0.0, fraction * out["tauc"].to_numpy())
    return out
