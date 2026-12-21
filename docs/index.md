# bayes2mt

**Rupture length, width, directivity and stress drop of small earthquakes from second-degree moments.**

!!! info inline end "Version"
    **v0.2.1** &middot; [Changelog](https://github.com/seismoseo/bayes2mt/blob/main/CHANGELOG.md) &middot; [GitHub](https://github.com/seismoseo/bayes2mt)

Give bayes2mt the records of an earthquake and of a smaller one nearby, its empirical Green's function (EGF). It then:

1. removes the path and site effects from each record of the larger event by deconvolution with the EGF record at
   the same station, which leaves the **apparent source time function (ASTF)** seen at that station;
2. measures the duration of every ASTF (τc, from its second moment in time);
3. inverts the durations, which are shorter toward the direction the rupture moved, for the **second-degree
   moments** of the rupture: its characteristic length and width, how fast and in which direction its centroid
   moved, and from these its stress drop, each with a posterior distribution.

Step 1 is where your judgement goes in: for each station and phase you look at the deconvolution and accept or reject
it, in a widget made for that. Steps 2 and 3 then run on their own.

![ASTFs of the example event by azimuth](images/astfs_by_azimuth.png){ width="44%" }
![Rupture ellipse and apparent durations of the example event](images/sdm_summary.png){ width="54%" }

*The example event, the 2020 Mw 3.4 Haenam earthquake (South Korea; event 16 of Seo et al., 2026). Left: its P, S
and SmS ASTFs by station azimuth. Right: (a) the target relative to its EGF, in map view; (b) the rupture ellipse on
the fault, best fit (black) and posterior samples (gray), with the centroid motion (arrow); (c, d) observed and
predicted durations τc.*

## What you get

- **ASTFs you have looked at.** The picker shows, for every station, the deconvolution, its fit to the record and how
  the fit changes with the length of the ASTF, and keeps every choice so that each ASTF can be re-created exactly.
- **Rupture parameters with their uncertainty.** A hierarchical Bayesian inversion samples the moments and the
  noise of the durations together; you get the 95 % highest-density interval of every parameter, and a
  representative model (the medoid of the posterior).
- **The fault plane chosen by the data.** Both nodal planes are inverted and compared before the Bayesian run.
- **The location of the target relative to its EGF**, from the onsets of the ASTFs.
- **Figures** of the ASTFs by azimuth, the rupture ellipse and the fit to the durations, and a corner plot of the
  posterior.

## The examples

<div class="grid cards" markdown>

- :material-waveform: **[Haenam 2020, Mw 3.4](examples/haenam2020.md)** — the published example

    ---

    41 stations 7–99 km away, 101 station–phase pairs (P, S and SmS), 88 ASTFs kept. A rupture 205 m long whose
    centroid moved mostly down-dip; the paper's values, within sampling variation.

- :material-vector-circle: **[Dynamic ruptures](examples/dynamic_ruptures.md)** — simulated, with known moments

    ---

    Four Mw 3.9 dynamic ruptures simulated with FD3D_TSN, crack-like and pulse-like, bilateral and unilateral, seen
    along the rays of the Haenam example. What second-degree moments are, and the inversion against the truth.

- :material-vector-polyline: **[Complex ruptures](examples/complex_ruptures.md)** — uneven stress, two asperities

    ---

    Two Mw 3.8–3.9 dynamic ruptures with some complexity, also simulated with FD3D_TSN: a long patch tilted on the
    fault with a random stress, and two asperities. What the second-degree moments recover, and what they cannot.

</div>

## Get started

<div class="grid cards" markdown>

- :material-rocket-launch: **[Quickstart](quickstart.md)** — install, then run the example

- :material-folder-open: **[Preparing the waveforms](waveforms.md)** — your own event, from ObsPy streams

- :material-gesture-tap: **[Picking the ASTFs](picking.md)** — the picker, and how to choose

- :material-chart-bell-curve: **[From durations to rupture](inversion.md)** — fault plane, inversion, checks

</div>

A [PDF tutorial](tutorial/bayes2mt_tutorial.pdf) covers the same ground as slides.

## Citation

If you use bayes2mt, please cite Seo, M.-S., Han, S., Kim, W.-Y., & Kim, Y. (2026), *Journal of Geophysical
Research: Solid Earth*, 131(12), e2026JB034736, [doi:10.1029/2026JB034736](https://doi.org/10.1029/2026JB034736),
and the methods your work relies on ([Citation and references](references.md)).
