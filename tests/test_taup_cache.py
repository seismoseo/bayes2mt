"""The cache of compiled TauP models: keyed by file content, and usable when
the home folder is read-only."""
import os
import tempfile

import pytest

from bayes2mt import geometry

ND = """0.0 {vp} 3.5 2.7
20.0 {vp} 3.5 2.7
20.0 6.5 3.7 2.8
32.0 6.5 3.7 2.8
mantle
32.0 8.0 4.5 3.3
200.0 8.1 4.5 3.3
"""


def first_p(model):
    return model.get_travel_times(10, 1.0, ["p", "P"])[0].time


def write_model(folder, vp):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "model.nd"
    path.write_text(ND.format(vp=vp))
    return str(path)


def test_two_models_with_the_same_file_name_do_not_mix(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    slow, fast = write_model(tmp_path / "a", 5.5), write_model(tmp_path / "b", 6.0)
    t_slow, t_fast = first_p(geometry.taup_model(slow)), first_p(geometry.taup_model(fast))
    assert t_slow - t_fast > 0.1               # 0.16 s at 111 km; the same model would give 0
    assert len(list((tmp_path / "cache" / "bayes2mt").glob("model-*.npz"))) == 2


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0,
                    reason="file permissions are not enforced here")
def test_read_only_cache_folder_falls_back_to_a_temporary_folder(tmp_path, monkeypatch):
    home_cache = tmp_path / "cache"
    home_cache.mkdir()
    home_cache.chmod(0o500)                     # read-only, as on some clusters
    monkeypatch.setenv("XDG_CACHE_HOME", str(home_cache))
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path / "tmp"))
    try:
        model = geometry.taup_model(write_model(tmp_path / "c", 5.8))
        assert first_p(model) > 0
        assert list((tmp_path / "tmp" / "bayes2mt").glob("model-*.npz"))
    finally:
        home_cache.chmod(0o700)
