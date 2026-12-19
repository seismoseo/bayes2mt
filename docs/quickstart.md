# Quickstart

Install the package, then run the example event from its ASTFs to its rupture parameters.

## 1. Install

```bash
git clone https://github.com/seismoseo/bayes2mt.git
cd bayes2mt
conda env create -f environment.yml          # creates the environment "bayes2mt"
conda activate bayes2mt
python -m ipykernel install --user --name bayes2mt
```

This takes a few minutes. Other ways to install, and what to do when the widgets do not appear, are in
[Installation](install.md).

## 2. Run the example notebooks

```bash
jupyter lab examples/
```

Open the notebooks in order; each one runs from top to bottom (*Run → Run All Cells*).

| Notebook | What it does | Time |
|---|---|---|
| `01_pld_picker` | Checks the example's waveform folder and opens the picker on all phases, starting from the settings of the paper. | seconds |
| `02_astf_retrieval` | Re-creates the 101 ASTFs from `picks.csv`, builds the duration table, locates the target relative to its EGF and plots the ASTFs by azimuth. | ~15 s |
| `03_sdm_inversion` | Chooses the fault plane, runs the Bayesian inversion (20 chains × 10⁶ iterations), checks convergence, and draws the summary and corner plots. | ~2 min on 20 cores, ~3 min on 8 |

In notebook 1, try the picker: move the **Duration** slider, press **Accept** or **Reject**, switch to the **S** phase.
Your choices are kept in `examples/picker_output/`, and running the notebook again resumes them.

## 3. The same without notebooks

From the repository folder:

```python
import json
from bayes2mt import pld, geometry, bayesian, moments, stressdrop
from bayes2mt.config import moment_from_mw

DATA = "examples/data/event016"      # Main/, EGF/, picks.csv, event.json
with open(f"{DATA}/event.json") as f:
    ev = json.load(f)

# 1. ASTFs by deconvolution, then the duration table (tau_c per station and phase)
picks = pld.read_picks(f"{DATA}/picks.csv")
astfs = pld.retrieve_from_picks(picks, DATA)
table = pld.duration_table(astfs, picks, DATA,
                           ev["latitude"], ev["longitude"], ev["depth_km"])

# 2. Hierarchical Bayesian inversion (20 chains x 10^6 iterations)
G = geometry.slowness_matrix(table, ev["strike"], ev["dip"],
                             ev["vp_km_s"], ev["vs_km_s"])
ensemble, per_chain = bayesian.run(bayesian.build(G, table["tauc"]))

# 3. Rupture parameters: representative (medoid) model and 95 % HDI
m2 = moments.cholesky_to_m2(ensemble.x)
best = moments.physical(m2[moments.medoid_index(m2)])
low, high = moments.hdi(moments.physical(m2)["Lc"])
sd = stressdrop.stress_drop(moment_from_mw(ev["mw"]), best["Lc"], best["Wc"],
                            ev["rake"], best["angle"])
print(f"Lc {best['Lc']:.0f} m (95 % HDI {low:.0f}-{high:.0f} m), "
      f"stress drop {sd:.1f} MPa")
```

It prints `Lc 205 m (95 % HDI 186-229 m), stress drop 51.6 MPa`. The run is repeatable: every chain has its own
fixed seed. `bayesian.run` starts one process per chain; on a shared machine pass `n_jobs=8` (or fewer), which
changes the run time but not the result. With 8 processes step 2 takes about 3 minutes.

## 4. Your own event

1. [Prepare the waveforms](waveforms.md): one folder with the records of the target and of its EGF.
2. [Pick the ASTFs](picking.md) with `EventPicker`, and save the duration table.
3. [Invert the durations](inversion.md).
