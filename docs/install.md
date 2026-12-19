# Installation

## With conda (recommended)

```bash
git clone https://github.com/seismoseo/bayes2mt.git
cd bayes2mt
conda env create -f environment.yml          # creates the environment "bayes2mt"
conda activate bayes2mt
python -m ipykernel install --user --name bayes2mt
```

`environment.yml` installs Python 3.11, the scientific stack, ObsPy, CVXPY, ArviZ, JupyterLab and ipywidgets from
conda-forge, a C++ compiler (BayesBay builds a small extension), BayesBay 0.3.4 from PyPI, and bayes2mt itself in
editable mode. The last line registers the Jupyter kernel `bayes2mt` that the example notebooks ask for; with
another kernel, choose it by hand in Jupyter.

## With pip

In an environment of your own (Python 3.10, 3.11 or 3.12) with a C++ compiler:

```bash
pip install -e ".[all]" jupyterlab
```

The extras are `deterministic` (CVXPY, SCS), `bayesian` (BayesBay, ArviZ) and `interactive` (ipywidgets); `all`
installs the three. Without them the core (deconvolution, durations, geometry, figures) still works, but not the
inversions or the picker.

## Check the installation

```bash
pytest -q
```

All tests should pass in about a minute. They use the example event in `examples/data/`, so run them from the
repository folder.

## Widgets

The picker is an ipywidgets widget. JupyterLab 4, Notebook 7 and the VS Code notebook editor need **ipywidgets 8**,
which `environment.yml` installs. The classic Jupyter Notebook 6 needs ipywidgets 7 instead:

```bash
pip install "ipywidgets>=7.8,<8"
```

With a mismatch, the picker shows only a line of text such as `VBox(...)`, or an error that
`@jupyter-widgets/controls` is not registered. Restart the kernel after changing the version.

## Fonts

Figures use Helvetica when it is installed, or when the environment variable `BAYES2MT_FONT_DIR` points at a
folder with Helvetica font files (regular and bold). Otherwise Arial, then DejaVu Sans, is used; only the font
changes.

## Files outside the repository

bayes2mt keeps compiled velocity models in `~/.cache/bayes2mt` (in the system's temporary folder when that cannot
be written), and ArviZ keeps a small file in `~/.cache`. If your home folder is read-only, set `XDG_CACHE_HOME` to
a writable folder.
