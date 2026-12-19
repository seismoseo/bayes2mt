# Upgrading from 0.1

bayes2mt 0.2 changes two things in the picks table. A table written by 0.1 is converted once; after that it gives
exactly the same ASTFs as before.

## What changed

- **Lag axis.** In 0.1 the lag axis of every ASTF was labeled one sample early: a target that is its EGF delayed
  by k samples gave a spike at k − 1 samples. Lag 0 now means that the target and EGF records are aligned on their
  origin times, so the onsets `t1` are the true differences of travel time. The deconvolution itself was right:
  ASTF shapes, VR, τc and the inversion results do not change. Onsets, ASTF time axes and the support `start` move
  one sample later.
- **Record units.** Whether a record is integrated to velocity is now given by the `units` column of `picks.csv`
  (`velocity` or `acceleration`), not by the channel name `HG`.

## Converting a picks table

`pld.read_picks` refuses a table of 0.1 and says what to do:

```python
from bayes2mt import pld
pld.upgrade_picks("my_event_astf/picks.csv", "my_event")          # once
```

This

- adds one sample interval to every support `start`, so each pick gives the same ASTF as before. A support edge
  that lies exactly halfway between two samples (for example a start of −0.05 s on records at 250 samples/s) is
  moved onto the sample 0.1 used, since at such a tie rounding alone decides the sample; `duration` then changes by
  half a sample;
- writes the `units` column: `acceleration` for `HG` channels (`acceleration_channels=` to change this),
  `velocity` for all others;
- shifts the time axes of the ASTF files the picker saved beside the table by one sample;
- keeps the original table as `picks_bayes2mt-0.1.csv`.

A table converted by bayes2mt 0.2.0 may still hold edges halfway between samples, and a few of them can take the
neighboring sample (a VR differing in the second decimal). To convert it again, copy `picks_bayes2mt-0.1.csv` back
to `picks.csv` and run `pld.upgrade_picks("my_event_astf/picks.csv", "my_event", move_astf_files=False)`: the ASTF
files moved the first time. Picks changed since the first conversion are replaced by the converted 0.1 picks.

Then write the duration table again, since its onsets `t1` were one sample early:

```python
import json
with open("my_event/event.json") as f:
    ev = json.load(f)
picks = pld.read_picks("my_event_astf/picks.csv")
astfs = pld.retrieve_from_picks(picks, "my_event")
table = pld.duration_table(astfs, picks, "my_event",
                           ev["latitude"], ev["longitude"], ev["depth_km"])
table.to_csv("my_event_astf/tauc_table.csv", index=False)
```

The durations τc, and with them the inversion, are unchanged; only `t1` and the relative location from `relloc`
move.

## Other changes that can move a result

- `relloc.locate` (rule `"minimum"`, the default) now re-centers its fine search box until the best point lies inside
  it. In the example the target moves from 104.9° to 106.2° from vertical down (onset misfit 5.023 to 5.021 ms);
  azimuth (102°) and distance (67 m) are unchanged. `refinement="last"` keeps the rule of Seo et al. (2026).
- Supports several seconds long (large events) are now kept inside the lag axis.

The full list is in the [changelog](https://github.com/seismoseo/bayes2mt/blob/main/CHANGELOG.md).
