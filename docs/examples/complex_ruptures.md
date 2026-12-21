# Example: ruptures with some complexity

The four ruptures of the [dynamic-rupture example](dynamic_ruptures.md) broke one circular patch with a uniform
stress. The notebook `05_complex_ruptures` uses two simulated ruptures that are less tidy and asks the same
questions: what are their second-degree moments (SDMs), and how well does bayes2mt recover them along the rays of
the Haenam example?

| Rupture | What is complex | What it tests |
|---|---|---|
| Uneven stress | a long patch tilted 30° up dip from the strike, with a random stress drop; the rupture runs up the patch | the direction of the long axis, a length twice the width, a centroid moving obliquely |
| Two asperities | two high-stress patches joined by a low-stress area; the rupture breaks one, then the other | what the SDMs of a rupture made of two parts describe, and the stress drop of one ellipse around both |

Both are crack-like (linear slip weakening), simulated with **FD3D_TSN** (Premus et al., 2020) with the medium,
nucleation and resolution of the crack-like ruptures of the previous example; `examples/data/dynamic/README.md`
lists every setting.

!!! note "Acknowledgment"
    The dynamic ruptures of this example were simulated with FD3D_TSN, the finite-difference dynamic-rupture code of
    Jan Premus and František Gallovič ([Premus et al., 2020](https://doi.org/10.1785/0220190374);
    [github.com/JanPremus/fd3d_TSN](https://github.com/JanPremus/fd3d_TSN), GNU General Public License). For these
    runs a local copy of the code was given a forced nucleation front; bayes2mt distributes only the resulting slip
    rates, not the code. We thank Jan Premus and František Gallovič for making FD3D_TSN openly available.

| Rupture | Area that can break | Stress drop put in | Hypocenter | Mw | Static stress drop |
|---|---|---|---|---|---|
| Uneven stress | ellipse, semi-axes 600 m and 300 m | random, 0–6 MPa | on the long axis, 350 m from the center | 3.83 | 4.1 MPa |
| Two asperities | two circles (radius 200 m and 250 m, 700 m apart) and the area between | 5 MPa in the asperities, 2 MPa between | center of the smaller asperity | 3.90 | 4.5 MPa |

The ASTFs are **exact**: no EGF, no deconvolution and no added noise. The notebook ran in 22 minutes on 4 cores,
almost all of it in the two Bayesian inversions. The numbers below are what it prints.

## 1. The two ruptures

![The two ruptures](../images/complex_ruptures.png){ width="90%" }

*Left: stress drop put into the simulation. Right: final slip (color) and the rupture front every 0.05 s (lines;
star: hypocenter). Black ellipse and blue arrow: the true SDMs (section 2). Seen on the fault, up dip at the top.
Around the hypocenter a forced front starts the rupture; there the stress drop of the uneven-stress rupture is held
at its mean, 4 MPa.*

![Moment rates](../images/complex_moment_rates.png){ width="60%" }

*Moment rate of the two ruptures. Both have two peaks.*

The notebook explains the peaks by the stress drop of the cells the front reaches in each 0.05 s:

- **Two asperities.** The first peak (0.11 s) is the small asperity. The front then crosses the 2-MPa area between
  the asperities (0.10–0.20 s) and the moment rate falls; the large asperity gives the second, larger peak (0.33 s).
- **Uneven stress.** The front meets about 4 MPa near the hypocenter, 3.0–3.3 MPa between 0.15 and 0.25 s, where
  the moment rate dips, and about 4 MPa again before the second peak (0.34 s).

## 2. The true second-degree moments

Directions are measured on the fault, counterclockwise from the strike, with up dip at 90°.

| Rupture | τ<sub>c</sub> (s) | L<sub>c</sub> (m) | W<sub>c</sub> (m) | Long axis | \|v<sub>0</sub>\| (m/s) | Centroid motion | D |
|---|---|---|---|---|---|---|---|
| Uneven stress | 0.1993 | 557 | 258 | 28.4° | 2271 | 32.5° | 0.81 |
| Two asperities | 0.2087 | 630 | 254 | 0.0° | 2470 | 0.0° | 0.82 |

- Both ruptures are long and narrow: L<sub>c</sub> is 2.2 and 2.5 times W<sub>c</sub>.
- The long axis of the uneven-stress rupture lies 28° up dip from the strike, close to the 30° of its patch, and
  its centroid moves at 33°, up the patch. Both are strongly unilateral (D = 0.81 and 0.82).
- The SDMs describe the two-asperity rupture as one ellipse: L<sub>c</sub> = 630 m measures the spread of the
  moment over both asperities and the area between them, and nothing in the SDMs shows that the rupture had two
  parts.

## 3. Exact ASTFs and their durations

Along the 88 rays of the Haenam example the durations agree with τ<sub>c</sub> = 2√(G m<sub>2</sub>) of the true
SDMs to within 0.017 ms, however complex the rupture.

![ASTFs of the two-asperity rupture](../images/complex_astfs.png){ width="80%" }

*ASTFs of the two-asperity rupture by azimuth. Most show the two asperities as two pulses. Toward the strike (108°),
where the rupture went, the pulses arrive close together and the ASTF is short; away from it they are far apart.
The duration measures how spread out an ASTF is, not how many pulses it has.*

![Durations against azimuth](../images/complex_durations.png)

*Durations against azimuth (green: P, blue: S, purple: SmS). For the two asperities the shortest lie near the strike
(98–121°). For the uneven-stress rupture they lie at 65–93°: its centroid also moves up dip, and on this fault
(dip 58° toward 198°) up dip points toward azimuth 18°.*

## 4. Deterministic solution and the fault plane

The semidefinite program fits the durations with a variance reduction of 100 % on the fault plane and 18–24 % on
the other nodal plane, so the fault plane is found for both ruptures. Its SDMs are the true ones to within 0.01 %.

## 5. Bayesian inversion

The settings are those of the previous example: noise level fixed at 6 ms (`bayesian.Noise(std=0.006)`), the priors
of the Haenam example, 20 chains of 2 × 10⁶ iterations with the first 10⁶ discarded (200,000 samples, 11 minutes per
rupture with 8 processes on 4 cores). Largest R-hat 1.002, smallest effective sample size 12,169.

Medoid and 95 % HDI; the true values are those of section 2.

| Rupture | τ<sub>c</sub> (s) | L<sub>c</sub> (m) | W<sub>c</sub> (m) | Long axis | \|v<sub>0</sub>\| (m/s) | Centroid motion | D |
|---|---|---|---|---|---|---|---|
| Uneven stress | 0.1993 (0.1972–0.2016) | 556 (535–577) | 256 (197–300) | 28.0° (24.1–32.8°) | 2271 (2193–2336) | 32.5° (30.8–34.1°) | 0.81 (0.80–0.83) |
| Two asperities | 0.2089 (0.2066–0.2110) | 630 (611–648) | 243 (180–305) | 0.2° (177.1–2.9°) | 2464 (2399–2531) | 360.0° (358.4–1.6°) | 0.82 (0.80–0.83) |

- All 14 true values lie inside the 95 % intervals.
- τ<sub>c</sub>, L<sub>c</sub>, the centroid speed and its direction, and D are resolved to within about 4 %, and
  the tilt of the uneven-stress rupture to about 4°.
- The width is resolved less well, to about ±20 %. It enters the durations through W<sub>c</sub>², a fifth to a
  sixth of L<sub>c</sub>² for these narrow ruptures.

![Posteriors](../images/complex_posteriors.png){ width="80%" }

*The true SDMs (black ellipse and blue arrow, centered) over 500 posterior samples (gray ellipses, light-blue
arrows), seen on the fault.*

## 6. Stress drop

| Rupture | True (MPa) | a = L<sub>c</sub>, true SDMs | a = L<sub>c</sub>, posterior: medoid (95 % HDI) | a = (√5/2) L<sub>c</sub>, true SDMs |
|---|---|---|---|---|
| Uneven stress | 4.12 | 5.26 | 5.36 (3.8–8.2) | 3.76 |
| Two asperities | 4.47 | 5.73 | 6.18 (4.0–10.0) | 4.10 |

- With a = L<sub>c</sub> the stress drop is 1.28 times the true value for both ruptures; with the crack
  convention, a = (√5/2) L<sub>c</sub>, it is 0.91–0.92 times. Both lie between the cracks (about 1.4) and the
  pulses (about 1.0) of the previous example: the factor depends on the shape of the slip, which the durations do
  not tell.
- The posterior intervals are wide because the stress drop of the ellipse depends most on its width, the least
  resolved SDM.

## What this example shows

- However complex the rupture, the duration seen along each ray depends on it only through its SDMs; from exact
  durations the deterministic solution recovers them and the fault plane.
- The SDMs describe a rupture as one ellipse with a moving centroid. They recover the tilt of an elongated rupture
  and the direction in which it grew, but not that it had two parts; the ASTFs themselves show the two pulses.
- With a 6-ms error, the Haenam stations resolve the duration, the length, the direction of the long axis and the
  centroid motion to within a few percent, and the width of these narrow ruptures to about ±20 %.
- The stress drop from the SDMs depends on how L<sub>c</sub> is turned into a crack size, and on the width, the
  least resolved SDM.
