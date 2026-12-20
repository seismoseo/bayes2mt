"""Synthetic ASTFs of a slip-rate model, its second moments, the static stress drop
of a slip distribution, and the inversion with a fixed noise level."""
import numpy as np
import pandas as pd
import pytest

from bayes2mt import geometry, moments, pld, stressdrop, synthetic


def kinematic_model(strike=108.0, dip=58.0, radius=300.0, cell=10.0, dt=0.001, speed=2500.0, rise=0.02,
                    hypocenter=(-150.0, 60.0)):
    """Elliptical slip on a circle, a front at constant speed from the hypocenter (relative to the
    center), a triangular slip rate of base ``rise`` in every cell."""
    n = int(2.4 * radius / cell)
    x = (np.arange(n) + 0.5) * cell - n * cell / 2
    X, Y = np.meshgrid(x, x)
    slip = 0.2 * np.sqrt(np.clip(1 - (X ** 2 + Y ** 2) / radius ** 2, 0, None))
    t_rup = np.hypot(X - hypocenter[0], Y - hypocenter[1]) / speed
    t = np.arange(int((t_rup[slip > 0].max() + rise) / dt) + 3) * dt
    tri = np.clip(1 - np.abs(t[None, None, :] - t_rup[..., None] - rise / 2) / (rise / 2), 0, None)
    norm = tri.sum(axis=2, keepdims=True) * dt
    rate = slip[..., None] * np.divide(tri, norm, out=np.zeros_like(tri), where=norm > 0)
    hypo = (hypocenter[0] + n * cell / 2, hypocenter[1] + n * cell / 2)
    return synthetic.SlipRateModel(rate, cell, dt, 3.0e10, hypo, strike, dip)


def ray_table():
    az, toa = np.meshgrid(np.arange(0, 360, 30.0), [40.0, 80.0, 110.0, 150.0])
    return pd.DataFrame(dict(azimuth=np.tile(az.ravel(), 2), toa=np.tile(toa.ravel(), 2),
                             phase=np.repeat(["P", "S"], az.size)))


def test_astf_durations_follow_the_second_moments():
    """tau_c measured on the ASTFs equals 2 sqrt(G m2) of the model's own moments: the projection (east,
    north, up) and the slowness matrix (rotations) agree on every convention."""
    model = kinematic_model()
    tab = synthetic.tauc_table(model, ray_table(), 6.0, 3.4)
    G = geometry.slowness_matrix(tab, model.strike, model.dip, 6.0, 3.4)
    m2 = model.second_moments()
    assert np.abs(tab.tauc - moments.predict_tauc(G, m2)).max() < 5e-5
    p = moments.physical(m2)
    assert p["Lc"] == pytest.approx(2 / np.sqrt(5) * 300, rel=0.02)     # elliptical slip on a circle
    assert 0 < p["rake"] < 90 or p["rake"] > 350                         # front runs toward +strike, up dip
    t, f = model.astfs(tab.azimuth, tab.toa, np.where(tab.phase == "P", 6.0, 3.4))
    area = np.trapezoid(f, t, axis=1) if hasattr(np, "trapezoid") else np.trapz(f, t, axis=1)
    assert np.allclose(area, 1.0)
    # a coarser ASTF sampling adds at most (sample interval)^2 / 4 to the variance
    coarse = synthetic.SlipRateModel(model.sliprate, model.cell_size, model.dt, model.rigidity, model.hypocenter,
                                     model.strike, model.dip, sampling_rate=100.0)
    tc = synthetic.tauc_table(coarse, tab, 6.0, 3.4).tauc
    assert np.all(np.abs(tc ** 2 / 4 - tab.tauc ** 2 / 4) <= 0.01 ** 2 / 4 + 1e-12)


def test_model_quantities_and_round_trip(tmp_path):
    model = kinematic_model()
    t, rate = model.moment_rate()
    assert np.sum(rate) * model.dt == pytest.approx(model.moment())
    assert model.moment() == pytest.approx(model.rigidity * model.slip().sum() * model.cell_size ** 2)
    rt = model.rupture_time(threshold=1.0)
    i, j = np.unravel_index(np.nanargmin(rt), rt.shape)
    x, y = model.cell_centers()
    assert np.hypot(x[i, j], y[i, j]) < 2 * model.cell_size                # the front starts at the hypocenter
    model.save(tmp_path / "m.npz", note=np.array("test"))
    back = synthetic.SlipRateModel.load(tmp_path / "m.npz", dip=70.0)
    assert back.dip == 70.0 and back.strike == model.strike and back.hypocenter == model.hypocenter
    assert np.allclose(back.second_moments(), model.second_moments(), rtol=1e-5)


def test_static_stress_drop_of_cracks():
    mu, nu = 3.0e10, 0.25
    # Eshelby's circular crack: uniform stress drop 4 MPa
    a, dx = 450.0, 4.0
    x = (np.arange(int(3 * a / dx)) - int(3 * a / dx) / 2 + 0.5) * dx
    X, Y = np.meshgrid(x, x)
    r = np.hypot(X, Y)
    slip = np.where(r < a, 24 / (7 * np.pi) * 4e6 / mu * np.sqrt(np.clip(a * a - r * r, 0, None)), 0.0)
    drop = stressdrop.static_stress_drop(slip, dx, mu, nu)
    assert drop[r < 0.8 * a].mean() == pytest.approx(4.0, rel=2e-3)
    assert stressdrop.energy_based_stress_drop(slip, drop) == pytest.approx(4.0, rel=3e-3)
    # an elliptical crack (2:1), slip along either axis: the closed form of stress_drop
    a, b, dx = 450.0, 225.0, 5.0
    x = (np.arange(int(3 * a / dx)) - int(3 * a / dx) / 2 + 0.5) * dx
    y = (np.arange(int(3 * b / dx)) - int(3 * b / dx) / 2 + 0.5) * dx
    X, Y = np.meshgrid(x, y)
    r2 = (X / a) ** 2 + (Y / b) ** 2
    slip = 0.1 * np.sqrt(np.clip(1 - r2, 0, None))
    M0 = mu * slip.sum() * dx * dx
    for rake in (0.0, 90.0):
        drop = stressdrop.static_stress_drop(slip, dx, mu, nu, rake=rake)
        assert drop[r2 < 0.64].mean() == pytest.approx(float(stressdrop.stress_drop(M0, a, b, rake, 0.0)), rel=3e-3)


def test_fixed_noise_is_not_sampled():
    pytest.importorskip("bayesbay")
    from bayes2mt import bayesian
    model = kinematic_model(radius=200.0, cell=20.0, dt=0.002)
    tab = synthetic.tauc_table(model, ray_table(), 6.0, 3.4)
    G = geometry.slowness_matrix(tab, model.strike, model.dip, 6.0, 3.4)
    inv = bayesian.build(G, tab.tauc, noise=bayesian.Noise(std=0.006), n_chains=2)
    assert not inv.log_likelihood.targets[0].is_hierarchical
    ens, per_chain = bayesian.run(inv, n_iterations=300, burnin_iterations=0, save_every=10, n_jobs=1)
    assert ens.std is None and per_chain.shape == (2, 30, 6)
    with pytest.raises(ValueError):
        bayesian.build(G, tab.tauc, noise=bayesian.Noise(std=0.0), n_chains=2)


def test_characteristic_duration_is_the_one_of_the_package():
    """The durations of tauc_table are pld.characteristic_duration of the ASTFs."""
    model = kinematic_model(radius=200.0, cell=20.0, dt=0.002)
    tab = ray_table().head(3)
    t, f = model.astfs(tab.azimuth, tab.toa, 6.0)
    assert np.allclose(synthetic.tauc_table(model, tab, 6.0, 6.0).tauc, [pld.characteristic_duration(t, g) for g in f])
