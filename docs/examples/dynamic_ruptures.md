# Example: dynamic ruptures

The Haenam earthquake of the [first example](haenam2020.md) is real, so its rupture is unknown. The notebook
`04_dynamic_ruptures` uses four **simulated** earthquakes whose rupture is known in full. It shows what the
second-degree moments (SDMs) of a rupture are, and how well bayes2mt recovers them along the rays of the Haenam
example.

The four are spontaneous dynamic ruptures of one circular patch, 450 m in radius, simulated with **FD3D_TSN**
(Premus et al., 2020); `examples/data/dynamic/README.md` lists every setting.

!!! note "Acknowledgment"
    The dynamic ruptures of this example were simulated with FD3D_TSN, the finite-difference dynamic-rupture code of
    Jan Premus and František Gallovič ([Premus et al., 2020](https://doi.org/10.1785/0220190374);
    [github.com/JanPremus/fd3d_TSN](https://github.com/JanPremus/fd3d_TSN), GNU General Public License). For these
    runs a local copy of the code was given a forced nucleation front and, for the two pulse-like ruptures,
    cell-by-cell input of the friction parameters; bayes2mt distributes only the resulting slip rates, not the code.
    We thank Jan Premus and František Gallovič for making FD3D_TSN openly available.

| Rupture | Friction | Hypocenter | Mw | Static stress drop |
|---|---|---|---|---|
| Crack, bilateral | slip weakening: a point slips until the rupture stops | patch center | 3.96 | 4.8 MPa |
| Crack, unilateral | slip weakening | 250 m from the center along strike | 3.95 | 4.7 MPa |
| Pulse, bilateral | rate-and-state with flash weakening: a point slips briefly, then heals | patch center | 3.90 | 4.3 MPa |
| Pulse, unilateral | rate-and-state with flash weakening | 250 m from the center along strike | 3.91 | 4.3 MPa |

The ASTFs are **exact**: the moment rate of the fault seen along each ray, with no EGF, no deconvolution and no
added noise. The notebook runs in about 30 minutes on 8 cores. The numbers below are what it prints.

## 1. The ruptures

![The four ruptures](../images/dynamic_ruptures.png){ width="80%" }

*Final slip (color) and the rupture front every 0.05 s (lines; star: hypocenter), seen on the fault. Black ellipse
and blue arrow: the true SDMs (section 2), an ellipse with semi-axes L<sub>c</sub> and W<sub>c</sub> around the
centroid, and the centroid's motion during the rupture, |v<sub>0</sub>| τ<sub>c</sub>.*

![Moment rate and slip rate](../images/dynamic_slip_rates.png)

*(a) Moment rate. (b) Slip rate 200 m from the hypocenter: a point of the crack slips until the rupture is over,
a point of the pulse for a few tens of milliseconds (median over the fault: 0.09 s and 0.04 s).*

## 2. The true second-degree moments

The SDMs are the variances and covariances of the moment release in space and time (McGuire, 2004).
`SlipRateModel.second_moments` computes them from the slip rate, and `moments.physical` turns them into the
parameters reported for real earthquakes:

| Rupture | τ<sub>c</sub> (s) | L<sub>c</sub> (m) | W<sub>c</sub> (m) | \|v<sub>0</sub>\| (m/s) | Direction | D |
|---|---|---|---|---|---|---|
| Crack, bilateral | 0.0889 | 396 | 393 | 8 | — | 0.00 |
| Crack, unilateral | 0.1179 | 400 | 392 | 1854 | along strike | 0.55 |
| Pulse, bilateral | 0.0883 | 453 | 427 | 1 | — | 0.00 |
| Pulse, unilateral | 0.1220 | 438 | 429 | 2763 | along strike | 0.77 |

- A crack has elliptical slip, so L<sub>c</sub> = W<sub>c</sub> = (2/√5) R = 402 m for R = 450 m; both cracks are
  close to it. The pulses leave flatter slip, and the same patch gives a larger L<sub>c</sub> and W<sub>c</sub>.
- The unilateral pulse is more unilateral than the unilateral crack (D = 0.77 against 0.55): a point of the pulse
  heals once the front has passed, so less moment is released behind the front.

## 3. Exact ASTFs and their durations

Every rupture is placed on the fault plane of the Haenam example (108°/58°) and seen along the 88 rays of its
duration table (P 34, S 39, SmS 15). `synthetic.tauc_table` computes the ASTFs and measures their durations with
`pld.characteristic_duration`, the function used for real ASTFs. The durations agree with
τ<sub>c</sub> = 2√(G m<sub>2</sub>) of the true SDMs to within 0.017 ms: a station's duration depends on the
rupture only through its SDMs.

![Durations against azimuth](../images/dynamic_durations.png)

*Durations against azimuth (green: P, blue: S, purple: SmS). In the bilateral ruptures the durations are longest
for rays that leave along the fault plane and shortest for rays that leave across it; the unilateral ruptures add
the directivity, short toward the strike (108°), where the rupture went, and long away from it.*

## 4. Deterministic solution and the fault plane

The semidefinite program fits the durations with a variance reduction of 100 % on the fault plane and 28–37 % on
the other nodal plane, so the fault plane is found in all four cases. Its SDMs are the true ones to within 0.02 %.

## 5. Bayesian inversion

Exact durations have no measurement error, so the hierarchical noise level of the first example would shrink
toward zero and the posterior to a point. Here the noise level is fixed at 6 ms (`bayesian.Noise(std=0.006)`),
close to the level of the Haenam durations; the posterior then shows what these stations resolve when durations
are measured that well. Priors are those of the first example. The burn-in is longer: some starting models, drawn
from the priors, have very short durations, and with the noise fixed a chain that starts there needs far more than
50,000 iterations to reach the data. Each of the 20 chains therefore runs 2 × 10⁶ iterations and discards the
first 10⁶ (200,000 samples, about 6 minutes per rupture with 8 processes). Largest R-hat 1.003, smallest effective
sample size 8,967.

Medoid and 95 % HDI; the true values are those of section 2.

| Rupture | τ<sub>c</sub> (s) | L<sub>c</sub> (m) | W<sub>c</sub> (m) | \|v<sub>0</sub>\| (m/s) | D |
|---|---|---|---|---|---|
| Crack, bilateral | 0.0889 (0.0861–0.0916) | 397 (385–422) | 391 (367–403) | 28 (0–231)\* | 0.01 (0–0.05)\* |
| Crack, unilateral | 0.1181 (0.1156–0.1205) | 397 (387–425) | 394 (362–406) | 1849 (1739–1975) | 0.55 (0.51–0.57) |
| Pulse, bilateral | 0.0882 (0.0854–0.0912) | 452 (434–477) | 429 (407–441) | 11 (0–249)\* | 0.00 (0–0.05)\* |
| Pulse, unilateral | 0.1220 (0.1198–0.1244) | 438 (423–463) | 428 (405–439) | 2748 (2635–2883) | 0.76 (0.72–0.79) |

\*The true speed of a bilateral rupture, about 0, is at the edge of what a speed can be, where no highest-density
interval reaches; the interval given runs from 0 to the 95th percentile.

The direction of the centroid motion of the unilateral ruptures is 360.0° (355.6–4.3°) for the crack and 359.8°
(357.1–2.9°) for the pulse, against 0° (along strike). All 22 true values lie inside the 95 % intervals. The
length and the width are both resolved to within about 8 %: these ruptures are about 400 m wide, while the 65-m
width of the Haenam earthquake is not resolved.

![Posteriors](../images/dynamic_posteriors.png)

*The true SDMs (black ellipse and blue arrow, centered) over 500 posterior samples (gray ellipses, light-blue
arrows), seen on the fault.*

## 6. Stress drop

bayes2mt reports the stress drop of a uniform elliptical crack with semi-axes a = L<sub>c</sub> and
b = W<sub>c</sub> (McGuire & Kaneko, 2018). The true value is the energy-based average (Noda et al., 2013) of the
static stress drop computed from the final slip (`stressdrop.static_stress_drop`).

| Rupture | True (MPa) | a = L<sub>c</sub>, true SDMs | a = L<sub>c</sub>, posterior: medoid (95 % HDI) | a = (√5/2) L<sub>c</sub>, true SDMs |
|---|---|---|---|---|
| Crack, bilateral | 4.80 | 6.96 | 6.98 (6.2–7.8) | 4.98 |
| Crack, unilateral | 4.68 | 6.69 | 6.70 (5.9–7.7) | 4.78 |
| Pulse, bilateral | 4.32 | 4.18 | 4.15 (3.8–4.6) | 2.99 |
| Pulse, unilateral | 4.26 | 4.37 | 4.39 (3.9–4.9) | 3.13 |

- For the cracks, a = L<sub>c</sub> gives about 1.4 times the true stress drop: L<sub>c</sub> is 0.89 of the
  crack's radius, and the stress drop scales with 1/a³. The crack convention, a = (√5/2) L<sub>c</sub>
  (`semi_axis_factor`), comes within 4 %. The posterior intervals do not contain the true value because the
  convention is off, not the SDMs.
- For the pulses, whose slip is flatter, a = L<sub>c</sub> comes within about 3 % and the crack convention gives about
  0.7 times the true value.
- The SDMs fix the size of the slipped area, not the shape of the slip. The factor between the two conventions
  depends on that shape, which the durations do not tell.

## What this example shows

- The SDMs of a dynamic rupture are its moment release summarized by an ellipse, a duration and a centroid motion;
  the durations of all stations depend on the rupture only through them.
- From exact durations the deterministic solution recovers the true SDMs and the fault plane.
- With a 6-ms measurement error, the Haenam stations resolve the duration, the length, the width and the centroid
  motion of these ruptures, and the 95 % intervals contain the true values.
- Crack-like and pulse-like ruptures give different SDMs. The flatter slip of the pulses gives a larger
  L<sub>c</sub>, and in the unilateral pulse the centroid moves faster (higher D), because slip stops soon behind
  the rupture front instead of going on near the hypocenter.
- The stress drop depends on how L<sub>c</sub> is turned into a crack size; for crack-like slip the default
  convention (a = L<sub>c</sub>) gives about 1.4 times the true value.
