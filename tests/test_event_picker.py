"""EventPicker: all phases of one event, with one or more EGF folders, in one widget."""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bayes2mt import pld

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")
pytest.importorskip("ipywidgets")
from bayes2mt.interactive import EventPicker  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "examples" / "data" / "event016"
STATIONS = ["GOCB", "IBA", "HUK2"]


def copy_pair(dest, stations=STATIONS, with_json=True):
    for sub in ("Main", "EGF"):
        (dest / sub).mkdir(parents=True)
        for sta in stations:
            for f in (DATA / sub).glob(f"*.{sta}.*.sac"):
                shutil.copy(f, dest / sub / f.name)
    if with_json:
        shutil.copy(DATA / "event.json", dest / "event.json")
    return dest


def test_one_folder_all_phases_saved_and_resumed(tmp_path):
    folder, out = copy_pair(tmp_path / "event"), tmp_path / "out"
    ev = EventPicker(folder, out, picks=DATA / "picks.csv")
    assert set(ev.pickers) == {("event", ph) for ph in ("P", "S", "SmS")}
    assert ev.info["event"]["acceleration_channels"] == ["HG"]
    assert ev.picker.mw == 3.39 and ev.picker.duration_step == 0.01
    assert ev.picker.picks["IBA"].units == "acceleration"
    for phase in ("P", "S"):
        ev.show(phase=phase)
        for sta in ev.picker.order:
            ev.picker.select(sta)
            ev.picker.accept()
    ev.show(phase="SmS")
    ev.picker.reject("IBA")
    overview = ev.table().set_index("phase")
    assert overview.loc["P", "accepted"] == 3 and overview.loc["SmS", "rejected"] == 1
    path, tab = ev.save_table()
    assert path == out / "tauc_table.csv" and list(tab.phase.unique()) == ["P", "S"]
    # the same ASTFs as re-created from the published picks
    picks = [p for p in pld.read_picks(DATA / "picks.csv") if p.station in STATIONS and p.phase != "SmS"]
    ref = pld.duration_table(pld.retrieve_from_picks(picks, DATA), picks, DATA, *(
        json.loads((DATA / "event.json").read_text())[k] for k in ("latitude", "longitude", "depth_km")))
    pd.testing.assert_frame_equal(tab[["code", "phase", "tauc", "t1"]], ref[["code", "phase", "tauc", "t1"]])
    again = EventPicker(folder, out)                       # resumes the session
    assert again.table().set_index("phase").loc["S", "accepted"] == 3


def test_several_egf_folders_and_the_widget(tmp_path):
    root = tmp_path / "event"
    copy_pair(root / "egf_a", with_json=False)
    copy_pair(root / "egf_b", stations=["GOCB"], with_json=False)
    info = json.loads((DATA / "event.json").read_text())
    (root / "event.json").write_text(json.dumps(dict(info, acceleration_channels=[])))
    out = tmp_path / "out"
    ev = EventPicker(root, out, phases=("P", "S"))
    assert sorted(ev.folders) == ["egf_a", "egf_b"]
    assert ev.pickers["egf_a", "P"].picks["IBA"].units == "velocity"   # event.json says no accelerometers
    ui = ev.ui
    assert ui is not None and ev._box.children == (ev.picker.ui,)
    ev._phase.value = "S"                                  # the phase toggle switches the picker
    assert ev.phase == "S" and ev._box.children == (ev.pickers["egf_a", "S"].ui,)
    ev._egf.value = "egf_b"
    assert ev.pair == "egf_b" and ev.picker.order == ["GOCB"]
    ev.picker._w["accept"].click()
    assert (out / "egf_b" / "picks.csv").exists() and not (out / "egf_a").exists()
    assert "egf_b" in ev._overview.value
    ev.picker._w["save"].click()
    assert (out / "egf_b" / "tauc_table.csv").exists() and "Saved 1 rows" in ev.picker._w["message"].value


def test_missing_folders_are_explained(tmp_path):
    with pytest.raises(FileNotFoundError, match="no Main/ and EGF/"):
        EventPicker(tmp_path, tmp_path / "out")
    folder = copy_pair(tmp_path / "event", stations=["IBA"])
    for f in (folder / "Main").glob("*HGT.sac"):
        f.unlink()
    ev = EventPicker(folder, tmp_path / "out")
    assert set(ev.pickers) == {("event", "P")} and "no S target/EGF" in ev.problems["event", "S"]
    ev.ui
    ev._phase.value = "S"
    assert ev.phase == "P" and "no S target/EGF" in ev._about.value


def test_sliders_move_one_sample(tmp_path):
    from bayes2mt.interactive import PLDPicker
    p = PLDPicker(copy_pair(tmp_path / "event", stations=["GOCB"]), "S", mw=3.4)
    p.ui
    assert p._w["duration"].step == 0.01 and p._w["start"].readout_format == ".2f"
    p.set_params(interpolate=True)                         # resampled to 500 samples/s
    assert p._w["duration"].step == pytest.approx(0.002) and p._w["shift"].readout_format == ".3f"
