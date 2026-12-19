"""Regression tests for longer extraction windows and explicit filter choices."""
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
from obspy import Trace, UTCDateTime
from obspy.io.sac import SACTrace
import pytest

from bayes2mt import pld
from bayes2mt.interactive import PLDPicker


def pair(tmp_path):
    sr = 100.
    t = np.arange(-10., 20.+1/sr, 1/sr)
    # A late P wavelet at 2.4 s after the target pick must survive the long cut.
    data = np.exp(-((t-3.4)/.18)**2)*np.cos(2*np.pi*5*(t-3.4))
    paths=[]
    for name, origin in [("main",UTCDateTime(2026,2,2,15,1,13,640000)),
                         ("egf",UTCDateTime(2025,11,20,15,27,55,380000))]:
        trace=Trace(data.astype(np.float32),header=dict(sampling_rate=sr,starttime=origin-10,
                    network="XX",station="TEST",channel="HHZ"))
        sac=SACTrace.from_obspy_trace(trace)
        sac.reftime=origin; sac.a=1.; sac.t0=2.
        p=tmp_path/f"{name}.sac"; sac.write(str(p)); paths.append(p)
    return paths


def test_long_cut_keeps_late_energy_and_event_origin_alignment(tmp_path):
    main,egf=pair(tmp_path)
    p=pld.Pick("TEST","P","HH",freqmin=1.,freqmax=20.)
    short=pld.prepare_windows(main,egf,p)
    long=pld.prepare_windows(main,egf,replace(p,window_start=-1.,window_end=3.))
    assert len(short.y)==101 and len(long.y)==401
    np.testing.assert_allclose(long.t[[0,-1]],[-1.,3.],atol=1e-6)
    assert np.max(np.abs(long.y))>100*np.max(np.abs(short.y))
    np.testing.assert_array_equal(long.y,long.x)
    with pytest.raises(ValueError,match="start < end"):
        pld.prepare_windows(main,egf,replace(p,window_start=3.,window_end=1.))


def test_csv_retains_window_and_filter_with_legacy_defaults(tmp_path):
    old=pld.Pick("TEST","P","HH")
    new=replace(old,window_start=-1.,window_end=3.,filter_mode="highpass",freqmin=1.)
    f=tmp_path/"picks.csv"
    pld.write_picks([old,new],f)
    assert pld.read_picks(f)==[old,new]
    # Existing CSVs without the new fields retain their extraction and auto-filter behavior.
    import pandas as pd
    tab=pd.read_csv(f,keep_default_na=False).iloc[[0]]
    tab.drop(columns=["window_start","window_end","filter_mode"]).to_csv(f,index=False)
    assert pld.read_picks(f)==[old]


def test_highpass_retains_high_frequencies_that_bandpass_removes():
    t=np.arange(10000)/100.
    tr=Trace(np.sin(2*np.pi*5*t)+np.sin(2*np.pi*30*t),header=dict(sampling_rate=100.))
    p=pld.Pick("TEST","P","HH",freqmin=1.,freqmax=20.)
    bp=pld.filter_trace(tr,replace(p,filter_mode="bandpass")).data[1000:-1000]
    hp=pld.filter_trace(tr,replace(p,filter_mode="highpass")).data[1000:-1000]
    freq=np.fft.rfftfreq(len(hp),.01); j=np.argmin(abs(freq-30))
    assert abs(np.fft.rfft(hp)[j])>10*abs(np.fft.rfft(bp)[j])
    with pytest.raises(ValueError,match="Nyquist"):
        pld.filter_trace(tr,replace(p,filter_mode="bandpass",freqmax=100.))


def test_picker_windows_context_and_support_limits_round_trip(tmp_path):
    demo=Path(__file__).resolve().parents[1]/"examples/data/event016"
    picker=PLDPicker(demo,"S",stations=["AJD"],output_dir=tmp_path,
        defaults=dict(window_start=-1.,window_end=3.,freqmin=1.,freqmax=20.,
                      filter_mode="bandpass",duration=.3),
        display_window=(-2.,6.),duration_range=(.04,1.5),duration_step=.04)
    assert picker.ui is not None
    assert picker._w['message'].value==''
    assert len(picker.windows().y)==401
    assert picker._view['ax']['full'].get_xlim()[1]>1.4
    np.testing.assert_allclose(picker._view['ax']['pair'].get_xlim(),[-2,6])
    # SAC pick headers need not fall exactly on the sample grid.
    np.testing.assert_allclose(picker._view['ax']['recon'].get_xlim(),[-1,3],atol=picker.windows().dt/2)
    windows=picker.windows(); original=picker.compute().f.copy()
    picker._w['display_end'].value=7.
    assert picker.windows() is windows
    np.testing.assert_array_equal(picker.compute().f,original)
    picker._w['window_end'].value=4.
    assert len(picker.windows().y)==501
    picker.set_params(duration=1.1)
    assert picker._view['ax']['astf'].get_xlim()[1]>1.1
    picker.accept()
    restored=pld.read_picks(tmp_path/'picks.csv')[0]
    assert (restored.window_start,restored.window_end,restored.filter_mode)==(-1.,4.,'bandpass')
    ref=pld.retrieve_from_picks([restored],demo)[0]
    np.testing.assert_array_equal(ref.f,picker.compute().f)
