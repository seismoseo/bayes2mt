# API reference

Most work needs only a few functions: `prepare.write_pair_folder` and `prepare.check_folder` for the waveforms,
`interactive.EventPicker` for the ASTFs, and the calls on [Running the inversion](inversion.md). Everything else is
listed here, module by module, from the docstrings.

| Module | Contents |
|---|---|
| [`prepare`](#bayes2mt.prepare) | Waveform folders: build one from ObsPy streams, or check one |
| [`interactive`](#bayes2mt.interactive) | The picker: `EventPicker`, `PLDPicker` |
| [`pld`](#bayes2mt.pld) | Projected Landweber deconvolution, picks tables, τc |
| [`geometry`](#bayes2mt.geometry) | Take-off angles, slowness matrix, azimuthal coverage |
| [`relloc`](#bayes2mt.relloc) | Location of the target relative to the EGF from the ASTF onsets |
| [`deterministic`](#bayes2mt.deterministic) | Semidefinite-program inversion |
| [`bayesian`](#bayes2mt.bayesian) | Hierarchical Bayesian inversion |
| [`moments`](#bayes2mt.moments) | Parameterization, physical parameters, medoid, HDI |
| [`stressdrop`](#bayes2mt.stressdrop) | Stress drop of an elliptical crack; static stress drop of a slip distribution |
| [`synthetic`](#bayes2mt.synthetic) | Synthetic ASTFs, durations and second moments of known ruptures (kinematic, or any slip-rate model) |
| [`plotting`](#bayes2mt.plotting) | Figures |
| [`io`](#bayes2mt.io), [`config`](#bayes2mt.config) | File formats and constants |

::: bayes2mt.prepare

::: bayes2mt.interactive
    options:
      members: [EventPicker, PLDPicker, read_event_info, find_stations]

::: bayes2mt.pld

::: bayes2mt.geometry

::: bayes2mt.relloc

::: bayes2mt.deterministic

::: bayes2mt.bayesian

::: bayes2mt.moments

::: bayes2mt.stressdrop

::: bayes2mt.synthetic

::: bayes2mt.plotting
    options:
      members: [use_style, panel_label, plot_astf_retrieval, retrieval_waveforms, plot_astfs_by_azimuth, time_limits, plot_sdm_summary, relative_offset, plot_relative_location, plot_ellipses, plot_durations, plot_symbol_key, nodal_plane_curve, plot_corner, plot_marginal, auto_panels, pearson_matrix, Panel]

::: bayes2mt.io

::: bayes2mt.config
