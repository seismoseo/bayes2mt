# Running the inversion

The inversion turns the apparent durations τc of the duration table into the second-degree moments of the rupture,
and those into its length, width, duration and centroid motion. Notebook 3 of the example goes through every step
below on a real event; this page says what each step does and which settings matter.

## What is inverted

Each station and phase gives one apparent duration. Seen from a ray that leaves the source with slowness **s** on
the fault plane, the second-degree moments predict (McGuire, 2004)

\[
\tau_c(\mathbf{s}) = 2\sqrt{\mu^{(0,2)} - 2\,\mathbf{s}\cdot\boldsymbol{\mu}^{(1,1)} + \mathbf{s}^{\mathsf T}\boldsymbol{\mu}^{(2,0)}\mathbf{s}},
\]

which is linear in the six moments: \(\tau_c^2/4 = G\,m_2\). `geometry.slowness_matrix` builds G from the table's
azimuths and take-off angles, the fault plane and the P and S speeds at the source.

```python
import json
from bayes2mt import bayesian, deterministic, geometry, io, moments, stressdrop
from bayes2mt.config import moment_from_mw

with open("my_event/event.json") as f:
    ev = json.load(f)
table = io.read_tauc_table("my_event_astf/tauc_table.csv")
vp, vs = 6.228, 3.6         # P and S speeds at the source depth (km/s)
```

## Step 1. The fault plane

The durations depend on which nodal plane ruptured. Invert on both planes with the semidefinite program (fast,
deterministic) and compare the fits:

```python
planes = {1: (12, 81, 148), 2: (108, 58, 11)}   # strike, dip, rake
sdp1, sdp2, preferred = deterministic.compare_nodal_planes(
    table, planes[1][:2], planes[2][:2], vp, vs)
strike, dip, rake = planes[preferred]
sdp = sdp1 if preferred == 1 else sdp2
```

`preferred` is 1 or 2 when one plane fits better by more than 10 points of variance reduction, and `None` when the
data cannot tell; then use other information (aftershocks, a mapped fault) or report both. In the example, plane 2
fits with 86.8 % against 53.7 %.

## Step 2. The Bayesian inversion

```python
G = geometry.slowness_matrix(table, strike, dip, vp, vs)
ensemble, per_chain = bayesian.run(bayesian.build(G, table["tauc"]), n_jobs=8)
```

| Setting | Default | Notes |
|---|---|---|
| Chains | 20 (`bayesian.build(..., n_chains=)`) | Each chain has its own seed, so the result does not depend on `n_jobs`. |
| Iterations | 1,000,000 per chain, burn-in 50,000, every 100th kept | 190,000 samples. |
| Priors | `bayesian.Priors()` | τc from 10 ms to 0.8 s; see below for larger events. |
| Data noise | `bayesian.Noise()`: uniform, 0 to 0.05 s | Sampled with the model (hierarchical): the data decide how closely to fit. `bayesian.Noise(std=0.006)` fixes it instead, for exact synthetic durations; chains that start far from the data then need a longer burn-in (the [dynamic-rupture example](examples/dynamic_ruptures.md) uses 10⁶ iterations). |
| Seed | 620 | `seed=None` for an unseeded run. |
| `n_jobs` | one process per chain | On a shared machine, set it to the cores you may use. |

The example takes about 3 minutes with 8 processes.

**Check convergence** before reading the results:

```python
import pandas as pd
diag = pd.DataFrame(bayesian.diagnostics(per_chain))   # R-hat, effective sample sizes
```

R-hat below 1.01 and effective sample sizes in the thousands mean that the chains agree. In the example: R-hat at
most 1.0013, smallest ESS 11,285.

### Larger events

The default priors allow τc up to 0.8 s, enough for the Mw 2.4–4.2 events of Seo et al. (2026). For a larger event,
widen the first bound (half the duration, \(\sqrt{\mu^{(0,2)}}\), in log10 seconds) and the spatial bounds:

```python
import numpy as np
priors = bayesian.Priors()
priors.bounds[0] = (np.log10(0.005), np.log10(4.0))    # tau_c up to 8 s
inversion = bayesian.build(G, table["tauc"], priors=priors)
```

For any event, check that the posterior of τc does not pile up at a bound.

## Step 3. Reading the results

```python
m2 = moments.cholesky_to_m2(ensemble.x)
post = moments.physical(m2)                    # dict of arrays, one value per sample
medoid = moments.physical(m2[moments.medoid_index(m2)])
pred = moments.predict_tauc(G, m2)
vr = moments.variance_reduction(table["tauc"].to_numpy(), pred)
map_model = moments.physical(m2[vr.argmax()])  # the sample that fits best
low, high = moments.hdi(post["Lc"])            # 95 % highest-density interval
M0 = moment_from_mw(ev["mw"])
for d in (post, medoid, map_model):
    d["stress_drop"] = stressdrop.stress_drop(M0, d["Lc"], d["Wc"], rake, d["angle"])
```

| Key | Meaning | Unit |
|---|---|---|
| `tauc` | characteristic duration | s |
| `Lc`, `Wc` | characteristic length and width (semi-axes of the ellipse) | m |
| `v0` | speed of the centroid | m/s |
| `rake` | direction of the centroid motion | ° from strike, up-dip at 90° |
| `angle` | direction of the long axis (an axis, 0–180°) | ° from strike, up-dip at 90° |
| `dir_ratio` | directivity ratio: 0 bilateral, 1 unilateral | — |

The **medoid** is the sample closest, on average, to all others; it is the representative model, and unlike the
mean of each parameter it is a model the data allow. Use `moments.circular_hdi` for the two angles. The stress drop
is that of a uniform-stress-drop elliptical crack with semi-axes Lc and Wc, slipping in the direction of the
focal-mechanism rake (the `rake` argument of `stress_drop`, not the direction of the centroid motion).

What to expect: duration, length and the direction of the centroid motion are well resolved; the width is the
least resolved, and the stress drop inherits its uncertainty. In the example, Lc is 205 m (95 % HDI 186–229 m) but
Wc is 65 m (9–108 m), and the stress drop spans 11.8–962 MPa.

## Figures

```python
from bayes2mt import relloc
from bayes2mt.plotting import (auto_panels, plot_corner, plot_sdm_summary,
                               relative_offset)

# the target relative to the EGF, from the onsets t1 (speeds in m/s)
loc = relloc.locate(table, vp=vp * 1000, vs=vs * 1000)
offset = relative_offset(loc.azimuth, loc.dip, loc.L)
fig, axes = plot_sdm_summary(offset, (strike, dip, rake), sdp.params, post,
                             table.azimuth, table.phase, table.tauc, sdp.pred)
fig, axes = plot_corner(post, map_model, medoid, panels=auto_panels(post))
```

![Summary figure of the example](images/sdm_summary.png)

*The summary figure of the example. (a) Target relative to its EGF; (b) the best-fit solution over 500 posterior
samples, seen on the fault; (c, d) observed and predicted durations against azimuth.*

`io.save_ensemble(path, ensemble)` and `io.load_ensemble(path)` keep a run for later.

## The deterministic solution and the bootstrap

`deterministic.invert(table, strike, dip, vp, vs)` alone gives the best-fitting moments in a fraction of a second,
and `deterministic.bootstrap(table, strike, dip, vp, vs, n=1000)` resamples the stations to give its spread. They
are a quick check, and the starting point of step 1; the Bayesian posterior is the one to report.
