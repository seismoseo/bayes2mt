"""The figures of the README, the documentation and the PDF tutorial, from the published
example (event 16 of Seo et al., 2026).

    python docs/make_figures.py             # choosing_the_support.png, plus the
                                            # figures of the executed example notebooks
    python docs/make_figures.py --picker    # also picker.png: the EventPicker as it
                                            # appears in Jupyter (needs playwright with
                                            # Chromium, and internet access for the
                                            # widget scripts)

Run from the repository root after executing ``examples/02``, ``examples/03`` and ``examples/04``.
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from bayes2mt import io, pld  # noqa: E402
from bayes2mt.plotting import use_style  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "examples" / "data" / "event016"
OUT = ROOT / "docs" / "images"
TUTORIAL = ROOT / "docs" / "tutorial" / "figures"
STATION, PHASE = "GOCB", "S"
# too short, chosen (the published pick), too long; equal lightness (CIELAB L* 55),
# distinguishable with the common color-vision deficiencies
CHOICES = ((0.09, "Too short", "#9d810c", "--"), (None, "Chosen", "#4f81e5", "-"),
           (0.30, "Too long", "#d1579f", ":"))


def _letters(fig, axes):
    """(a), (b), ... on each title's baseline, left edge on the y-axis label."""
    fig.canvas.draw()
    for ax, letter in zip(axes, "abcdefgh"):
        box = ax.get_window_extent()
        edges = ([ax.yaxis.label.get_window_extent().x0] if ax.yaxis.label.get_text() else
                 [t.get_window_extent().x0 for t in ax.get_yticklabels() if t.get_text()])
        left = min(edges, default=box.x0)
        ax.text((left - box.x0) / box.width, ax.title.get_position()[1], f"({letter})",
                transform=ax.title.get_transform(), ha="left", va="baseline", fontsize=ax.title.get_fontsize())


def support_figure(path):
    """How the support duration is chosen, at one station of the example."""
    use_style()
    pick = next(p for p in pld.read_picks(DATA / "picks.csv") if p.station == STATION and p.phase == PHASE)
    comp, header, _ = pld.PHASE_SETUP[PHASE]
    main, egf = io.sac_pair_paths(DATA, STATION, pick.channel, comp, pick.network)
    w = pld.prepare_windows(main, egf, pick)
    durations = pld.default_durations(pick.start, w.dt)
    curve_d, misfit = pld.tradeoff_curve(w.y, w.x, w.dt, pick.start, durations, pick.iter_max)
    choices = [(d or pick.duration, label, color, ls) for d, label, color, ls in CHOICES]
    astfs = {d: pld.retrieve_astf(w, replace(pick, duration=d)) for d, *_ in choices}

    fig, axs = plt.subplots(2, 2, figsize=(10, 7.4), layout="constrained")
    (ax_rec, ax_mis), (ax_astf, ax_fit) = axs
    # (a) records around the S arrival, with the extraction filter; the cut window shaded
    t_pick = float(w.traces[0].stats.sac[header])
    for tr, offset, color, label in ((w.traces[0], 1.2, "k", "Target"), (w.traces[1], 0.0, "0.45", "EGF")):
        ref = tr.stats.starttime - tr.stats.sac.b + t_pick
        cut = pld.filter_trace(tr, pick).slice(ref - 1.0, ref + 1.75)
        t = cut.times() + float(cut.stats.starttime - ref)
        ax_rec.plot(t, cut.data / np.abs(cut.data).max() * 0.55 + offset, color=color, lw=1, label=label)
    ax_rec.axvspan(*pld.window_bounds(pick), color="0.88", zorder=0, label="Cut window")
    ax_rec.set(xlim=(-1.0, 1.75), ylim=(-0.75, 2.2), yticks=[], xlabel="Time from the S arrival (s)",
               title=f"Records at {STATION} (transverse)")
    ax_rec.legend(loc="upper left", ncol=3, fontsize=9)
    # (b) misfit against support duration
    ax_mis.plot(curve_d, misfit, color="k", lw=1.2, marker="o", ms=3)
    for d, label, color, _ in choices:
        ax_mis.plot(d, 1 - astfs[d].vr / 100, "o", ms=11, mfc="none", mew=2.2, color=color)
    ax_mis.set(xlim=(0, 0.41), ylim=(0, None), xlabel="Support duration (s)", ylabel="Misfit (1 − VR/100)",
               title="Misfit against support duration")
    # (c) ASTFs of the three supports
    for d, label, color, ls in choices:
        a = astfs[d]
        ax_astf.plot(a.t, a.f, color=color, ls=ls, lw=2, label=f"{label} ({d:.2f} s)")
    ax_astf.axvline(0, color="0.6", lw=0.8, zorder=0)
    ax_astf.set(xlim=(-0.05, 0.33), xlabel="Lag (s); 0 = origin times aligned", ylabel="ASTF amplitude",
                title="ASTF for each support")
    # (d) target window and the reconstructions of the short and chosen supports
    t = w.t if w.t is not None else np.arange(len(w.y)) * w.dt + pld.window_bounds(pick)[0]
    ax_fit.plot(t, w.y, color="k", lw=1.6, label="Target")
    for d, label, color, ls in choices[:2]:
        ax_fit.plot(t, np.convolve(w.x, astfs[d].f, "same"), color=color, ls=ls, lw=1.6)
        print(f"{label} support {d:.2f} s: VR {astfs[d].vr:.1f} %")
    ax_fit.set(xlim=(t[0], t[-1]), yticks=[], xlabel="Time from the S arrival (s)",
               title="Target and reconstructions")
    ax_fit.legend(loc="upper left", fontsize=9)            # the supports: the figure legend above
    handles, labels = ax_astf.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=3, fontsize=11)
    for ax in axs.flat:
        ax.tick_params(labelsize=10)
    _letters(fig, axs.flat)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def notebook_figures():
    """Figures of the executed example notebooks, as the notebooks show them: the
    ASTFs by azimuth and the retrieval at one station (example 02), the inversion
    summary and the corner plot (example 03), and the ruptures, their slip rates,
    durations and posteriors (examples 04 and 05)."""
    wanted = [("02_astf_retrieval", "plot_astfs_by_azimuth(", OUT / "astfs_by_azimuth.png"),
              ("02_astf_retrieval", "plot_astf_retrieval(", TUTORIAL / "astf_retrieval.png"),
              ("03_sdm_inversion", "plot_sdm_summary(", OUT / "sdm_summary.png"),
              ("03_sdm_inversion", "plot_corner(", TUTORIAL / "corner.png"),
              ("04_dynamic_ruptures", "draw_rupture(ax, m, NAMES[key])", OUT / "dynamic_ruptures.png"),
              ("04_dynamic_ruptures", "Slip rate 200 m from the hypocenter", OUT / "dynamic_slip_rates.png"),
              ("04_dynamic_ruptures", "plot_durations(ax, tab.azimuth", OUT / "dynamic_durations.png"),
              ("04_dynamic_ruptures", "plot_ellipses(ax, truth[key]", OUT / "dynamic_posteriors.png"),
              ("05_complex_ruptures", "draw_sdm(row[1], m)", OUT / "complex_ruptures.png"),
              ("05_complex_ruptures", "rate / 1e15, color=STYLE[key]", OUT / "complex_moment_rates.png"),
              ("05_complex_ruptures", "plot_astfs_by_azimuth(panels", OUT / "complex_astfs.png"),
              ("05_complex_ruptures", "plot_durations(ax, tab.azimuth", OUT / "complex_durations.png"),
              ("05_complex_ruptures", "plot_ellipses(ax, truth[key]", OUT / "complex_posteriors.png")]
    for name, call, target in wanted:
        nb = json.loads((ROOT / "examples" / f"{name}.ipynb").read_text())
        cell = next(c for c in nb["cells"] if c["cell_type"] == "code" and call in "".join(c["source"]))
        png = next(o["data"]["image/png"] for o in cell.get("outputs", []) if "image/png" in o.get("data", {}))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(base64.b64decode(png))
        if target.parent == TUTORIAL:     # slides need no more than 2000 px; 256 colors
            from PIL import Image         # (octree keeps the thin pure-red MAP lines red)
            with Image.open(target) as im:
                if max(im.size) > 2000:
                    im = im.convert("RGB")
                    im.thumbnail((2000, 2000), Image.LANCZOS)
                    im.quantize(256, method=Image.Quantize.FASTOCTREE).save(target, optimize=True)


def picker_screenshot(path):
    """The EventPicker on the example, accepted P and S stations, station GOCB shown."""
    import nbformat
    from nbconvert import HTMLExporter
    from nbconvert.preprocessors import ExecutePreprocessor
    from playwright.sync_api import sync_playwright
    with tempfile.TemporaryDirectory() as tmp:
        nb = nbformat.v4.new_notebook()
        nb.cells = [nbformat.v4.new_code_cell(f"""import warnings; warnings.filterwarnings("ignore")
from bayes2mt.interactive import EventPicker
ev = EventPicker({str(DATA)!r}, "event016_astf", picks={str(DATA / 'picks.csv')!r})
for phase in ("P", "S"):
    ev.show(phase=phase)
    for sta in ev.picker.order[:-6]:
        ev.picker.accept(sta)
ev.show(phase={PHASE!r})
ev.picker.select({STATION!r})"""), nbformat.v4.new_code_cell("ev")]
        ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(nb, {"metadata": {"path": tmp}})
        html, _ = HTMLExporter().from_notebook_node(nb)
        page_path = Path(tmp) / "picker.html"
        page_path.write_text(html)
        with sync_playwright() as p:
            browser = p.chromium.launch(**_proxy())
            page = browser.new_page(viewport={"width": 1400, "height": 1200})
            page.goto(page_path.as_uri())
            page.wait_for_selector(".widget-image", timeout=60000)
            page.wait_for_timeout(1500)
            out = page.locator(".jp-OutputArea-output").filter(has=page.locator(".widget-image")).first
            box, image = out.bounding_box(), page.locator(".widget-image").first.bounding_box()
            page.screenshot(path=str(path), clip=dict(x=box["x"], y=box["y"], width=box["width"],
                                                      height=image["y"] + image["height"] - box["y"] + 4))
            browser.close()


def _proxy():
    """Chromium does not read proxy settings from the environment."""
    import os
    from urllib.parse import urlsplit
    url = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
    if not url:
        return {}
    u = urlsplit(url)
    return dict(proxy=dict(server=f"{u.scheme}://{u.hostname}:{u.port}", username=u.username or "",
                           password=u.password or ""))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--picker", action="store_true", help="also make picker.png")
    args = parser.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    support_figure(OUT / "choosing_the_support.png")
    notebook_figures()
    if args.picker:
        picker_screenshot(OUT / "picker.png")
    print("written:", ", ".join(sorted(p.name for p in OUT.glob("*.png"))))


if __name__ == "__main__":
    sys.exit(main())
