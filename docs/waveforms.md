# Preparing the waveforms

bayes2mt reads the records of one event pair from a **waveform folder**: the target event in `Main/`, the EGF event in
`EGF/`, one SAC file per station and component.

```
my_event/
├── Main/
│   ├── 20200503130714.KS.GOCB.HHZ.sac      vertical: P
│   ├── 20200503130714.KS.GOCB.HHT.sac      transverse: S and SmS
│   └── ...
├── EGF/
│   ├── 20200428035202.KS.GOCB.HHZ.sac
│   ├── 20200428035202.KS.GOCB.HHT.sac
│   └── ...
└── event.json
```

- File names are `<origin>.<network>.<station>.<channel><component>.sac`. The origin part is not read; network,
  station and channel pair a target record with its EGF record.
- Component `Z` is used for P, `T` (transverse) for S and SmS.
- The SAC reference time of every file is the origin time of **its own** event. The target and EGF records are then
  cut at the same times after their origins, so they are aligned on their origin times.
- The target's arrival times, in seconds after its origin, are in the headers of the target files: `a` of the `Z`
  file (P), `t0` of the `T` file (S), and `a` of the `T` file (SmS, optional). The EGF files need no picks.
- `event.json` gives the target's `latitude`, `longitude`, `depth_km` and `mw` (see
  [Files and conventions](formats.md#eventjson)).

You can write such a folder yourself, or let bayes2mt write it from ObsPy streams.

## From ObsPy streams

Start from the records of both events with the instrument response removed (velocity or acceleration), three
components per station:

```python
from obspy import read, read_inventory
from bayes2mt import prepare

target, egf = read("target/*.mseed"), read("egf/*.mseed")   # 3 components per station
report = prepare.write_pair_folder(
    "my_event", target, egf,
    target_origin="2020-05-03T13:07:14.86", egf_origin="2020-04-28T03:52:02.21",
    hypocenter=(34.6628, 126.4013, 20.58),      # target: latitude, longitude, depth (km)
    stations=read_inventory("stations.xml"), mw=3.4)
report
```

`write_pair_folder` does, for every station recorded by both events on the same channel family (`HH`, `HG`, ...):

1. keeps 30 s before to 90 s after each origin (`window=`);
2. takes the vertical record, and the transverse one: rotated from N/E with the back azimuth from the hypocenter, or
   first from 1/2 to N/E with the orientations in `stations` (which must then be an ObsPy Inventory);
3. writes both events' files with the reference time at their origins, which are rounded to the millisecond as SAC
   stores them, the station and event coordinates, distance, azimuth and back azimuth;
4. writes the target's arrival times into its headers;
5. writes `event.json` (origin times, hypocenter and `mw`), keeping any other keys already in it.

`stations` can also be a table with the columns `network, station, latitude, longitude`, when no rotation from 1/2 is
needed.

The returned table has one row per station: which components were written (`Z`, `T`), the arrival times, whether
they were given or predicted (`times`), and in `note` why a station or component was left out (no coordinates, gaps
or mixed sampling rates, different sampling rates in the two events, no vertical or transverse record for both
events).

### Arrival times

Without `arrivals=`, the P, S and SmS times are predicted with TauP in a 1-D velocity model (`model=`, a `.nd` file;
default: the southern Korean Peninsula). SmS is kept only when it arrives at least 0.3 s after S. Your own picks are
better, because the window that is deconvolved is cut around these times: pass a table with the columns `network,
station, P, S` and optionally `SmS`, in seconds after the target's origin. Stations or phases missing from it are
predicted.

## Checking a folder

```python
prepare.check_folder("my_event")
```

returns one row per target record, with its sampling rate, its arrival times, and a `problem` column that is empty
when the record can be used. The problems it names are:

| `problem` | What to do |
|---|---|
| `no EGF record` | The EGF has no file for this network, station and channel. |
| `sampling rates differ (100 and 40 Hz)` | Resample one of the two records. |
| `target reference time is not its origin time (o = 1.2 s)` | Set the reference time at the origin, or use `write_pair_folder`. |
| `no S arrival time (header t0)` | Pick the arrival, or leave the station out. |
| `EGF record does not cover 1 s before to 2 s after S` | The record is too short around the arrival. |
| `file name is not <origin>.<net>.<sta>.<channel><component>.sac` | Rename the file. |

Records of other components (`R`, `N`, `E`) are listed but not used.

## Several EGFs

Put one waveform folder per EGF inside the event folder, and `event.json` beside them:

```
my_event/
├── event.json
├── egf_20200428/        Main/, EGF/
└── egf_20200601/        Main/, EGF/
```

The picker then offers a menu of the EGFs, and writes the results of each into its own subfolder.
