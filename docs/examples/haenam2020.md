# Example: Haenam 2020, Mw 3.4

The example in `examples/` is the earthquake of 3 May 2020 (Mw 3.4, ML 3.1, depth 20.6 km) near Haenam, South
Korea: event 16 of Seo et al. (2026). Its EGF is an ML 2.1 earthquake of 28 April 2020, 67 m away. The records
come from 41 stations of the KMA (KS) and KIGAM (KG) networks, 7–99 km away.

| Notebook | What it does | Run time |
|---|---|---|
| `01_pld_picker` | Checks the folder and opens the picker on all three phases; the same steps as method calls. | seconds |
| `02_astf_retrieval` | Re-creates all ASTFs from `picks.csv`, builds the duration table, locates the target relative to the EGF. | ~15 s |
| `03_sdm_inversion` | Chooses the fault plane, runs the Bayesian inversion, checks it, and draws the figures. | ~3 min on 8 cores |

The numbers below are what the notebooks print.

## 1. Picking

`prepare.check_folder` finds 82 target records (41 stations, `Z` and `T`) and no problem. The published picks are
in `picks.csv`: 101 station–phase pairs (P 41, S 41, SmS 19). The notebook opens the picker with them as starting
values, so you can step through the published choices, or change them in a session of your own.

At GOCB (S wave), a support of 0.09 s gives a variance reduction of 86.6 %; the chosen 0.15 s, at the start of the
flat part of the misfit curve, gives 97.1 %.

![Choosing the support at GOCB](../images/choosing_the_support.png){ width="80%" }

## 2. ASTFs and the duration table

All 101 ASTFs are re-created from the picks in about 14 s. 88 pass the quality check (VR ≥ 70 %): P 34, S 39 and
SmS 15. The median durations are 0.056 s (P), 0.073 s (S) and 0.048 s (SmS).

The onsets of the ASTFs give the position of the target relative to the EGF: 67 m toward azimuth 102°, 106° from
vertical down, with an RMS onset misfit of 5.0 ms.

![ASTFs by azimuth](../images/astfs_by_azimuth.png){ width="70%" }

*P, S and SmS ASTFs by station azimuth, aligned on the origin times; the onsets follow the relative location.*

## 3. Inversion

**Fault plane.** The semidefinite program fits the durations with a variance reduction of 86.8 % on the plane
108°/58° and 53.7 % on 12°/81°: the first is the fault.

**Posterior.** 20 chains of 10⁶ iterations, 190,000 samples, in 3.1 minutes with 8 processes. Largest R-hat
1.0013, smallest effective sample size 11,285.

| Parameter | Medoid | 95 % HDI |
|---|---|---|
| Duration τc | 0.0454 s | 0.0426–0.0479 s |
| Length Lc | 205 m | 186–229 m |
| Width Wc | 65 m | 9–108 m |
| Centroid speed v0 | 2950 m/s | 2457–3481 m/s |
| Direction of the centroid motion | 250° from strike | 246–255° |
| Directivity ratio D | 0.65 | 0.55–0.75 |
| Stress drop | 51.6 MPa | 11.8–962 MPa |

The centroid moved mostly down-dip (270° would be straight down-dip), at close to the S-wave speed. Length and
direction are well resolved; the width is not, and the stress drop, which depends on it, spans two orders of
magnitude (the strongest correlation in the posterior is between the two, r = −0.95). The medoid fits the durations
with a variance reduction of 86.9 %; the residuals are 5–6 ms for every phase, close to the sampled noise level
(5.9 ms).

![Summary figure](../images/sdm_summary.png)

*(a) The target (beach ball; thick red arc = fault plane) relative to its EGF (red circle). (b) The best-fit
solution (black ellipse, blue arrow) over 500 posterior samples, seen on the fault: horizontal along strike,
vertical down dip. (c) Observed and predicted durations of S and SmS against azimuth; (d) the same for P.*

These are the values of Seo et al. (2026) for this event within sampling variation; the medoid stress drop, which
depends on the poorly resolved width, varies most between runs.
