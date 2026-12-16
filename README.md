# GNOME Science Run 6 preprocessor

`gnome-preprocessor-sr6.py`, version 2.2, is the official preprocessor for GNOME Science Run 6 raw minute HDF5 files. It takes raw 1-minute sensor recordings from March 11 through August 19, 2025, converts raw voltages to physical magnetic fields in picotesla using each station's hourly calibration pulses, removes calibration pulses and background noise, and writes drop-in compatible HDF5 files alongside network activity plots and sensitivity diagnostics.

The script is self-contained and requires only standard Python packages: `numpy`, `scipy`, `pandas`, `h5py`, `matplotlib`, and `tqdm`. It does not require `gdas`, `comag_reading`, or `gwpy`.

## Where the preprocessed data lives

The verified full Science Run 6 preprocessed dataset covers all 11 stations from 2025-03-11 to 2025-08-19 UTC and lives permanently on S3 at:

```text
s3://gnome-magnetometer-signal-data-bucket/SR6-Preprocessed/Pre-Processed_RawData-SR6-20250311-to-20250819/
```

- **Verified count and size**: 1,059,963 objects totaling 262,661,474,427 bytes, about 262.7 GB. This includes 1,059,923 processed minute HDF5 files plus the `analysis/` folder. The only two raw files without output are 0-byte empty `canberra01` files that are also 0 bytes in S3.
- **EC2 working copy**: `/mnt/data/gnome/Pre-Processed_RawData-SR6-20250311-to-20250819` on the GNOME EC2 server. Because `/mnt/data` is ephemeral instance storage that clears if the instance stops, always treat the S3 path above as the lasting copy.
- **Plots included in the release zip**: the `plots/` folder contains two subfolders for direct comparison. `plots/wiki/` holds the original full-run GNOME wiki activity map and network sensitivity plots from Greg Lukasiewicz's archive plus the raw 1-second concurrency pie. `plots/preprocessor-outputs/` holds all five v2.2 plots generated from the final dataset.

## How the pipeline works

Each raw GNOME file holds roughly 60 seconds of magnetic field samples, usually at 512 Hz, a 1 Hz boolean `SanityChannel` reported by the station, and a `MagFieldEq` string that converts raw volts to picotesla with a single flat scale factor. The preprocessor runs three stages to turn those raw files into calibrated, analysis-ready data.

### 1. Time alignment and resampling

- **GPS to UTC**: GNOME raw file timestamps follow GPS time and are shifted by `-18 s` to UTC.
- **Uniform 512 Hz grid**: files recorded at other rates, such as 256 Hz or 1024 Hz on `berkeley02` and `beersheba01`, are resampled per minute to 512 Hz with `resample_poly(..., padtype="line")`.
- **Duplicate seconds**: if consecutive minute files overlap by one or more seconds, the duplicate seconds keep their original `SecondReportedSane` flag but are set to `NaN` with `analysis_sanity = False` so they are never filtered or counted twice.

### 2. Hourly calibration pulse fitting

Every station is expected to inject a known magnetic calibration pulse at the top of each UTC hour, nominally a 10-second, 100 pT square pulse from June 9 onward. A single flat multiplier from `MagFieldEq` only fixes low-frequency gain; above roughly 60 Hz, magnetometer sensors roll off and under-report high-frequency signals by up to 70% near 250 Hz. Fitting the actual hourly pulse corrects both the overall gain and the sensor's frequency roll-off.

- **Magnetometers (`sos3s`)**: fits a 3-pole physical sensor model with resonant frequency `f0`, quality factor `Q`, and real pole `fp` through the sampled-step measurement operator on the falling edge of each 100 pT pulse up to 250 Hz. Frequencies within `+-3 Hz` of mains harmonics and known station noise lines are excluded from the fit, and a refit guard rejects spurious high-frequency resonances. On Hayward blind next-hour tests, `sos3s` stays within 1% to 3% across the entire frequency band up to 200 Hz and holds up to 250 Hz. Deconvolution runs in memory on raw volts with amplitude-only correction, 20 s reflect padding, and a 10x maximum boost cap near Nyquist.
- **K-3He comagnetometers (`padniuk`)**: comagnetometers cancel steady magnetic fields, so a square pulse appears as damped ringing rather than a flat step. For `krakow01` and `mainz02`, the preprocessor runs Dileep's port of Padniuk et al., Physical Review Research 6, 013339, 2024, fitting the oscillatory pulse over `0 < f <= 20 Hz` with a `+-3600 s` FFT buffer. Both proton-coupling and neutron-coupling transfer functions are computed and saved in metadata. Root `MagneticFields` stores **proton coupling** by default so comagnetometers match the physics seen by the rest of the magnetometer network; pass `--comag-coupling neutron` to output neutron coupling instead. An in-memory iterative QC loop checks for pulse ringing leakage and gap-bridge artifacts and blanks any affected seconds until leakage stays below `0.1 x noise`, growing masks in `+-5 s` steps for up to 15 rounds.
- **ANU pre-calibrated comagnetometer (`canberra01`)**: Canberra is already calibrated by ANU in picotesla across four field channels, so no pulse fit is needed. See the station notes below for its channel layout and daily magnetic-noise subtraction.

### 3. Pulse masking, unpulsed-hour blanking, and filtering

Filtering continuously across a calibration pulse creates large decay tails in the first clean seconds after the pulse ends. To prevent that, masking happens **before** filtering, and streaming filters reset at every gap or masked second.

- **Pulse-window excision**: around every UTC hour boundary, the pulse window is masked to `NaN` in `analysis_sanity` before filtering: `[-5, +16) s` for magnetometers and uncalibrated stations, `[-5, +20) s` for K-3He comagnetometers, and `[-5, +62) s` for `canberra01`.
- **Blanking unpulsed hours**: on calibrated stations, any UTC hour with no calibration pulse at all is blanked completely to `NaN` with `SanityChannel = False`. See the next section for why this matters and how it affects the activity map.
- **Filters**: contiguous analysis-sane stretches pass through a 1st-order Butterworth high-pass filter at `1/60 Hz` cascaded twice, followed by cascaded mains notches at 50 Hz or 60 Hz with `Q = 60` plus persistent station-specific line notches listed below. `canberra01` also applies a 4th-order 120 Hz anti-image low-pass filter because its native rate is 256 Hz stored inside 512 Hz files.

| Station | Mains notch | Extra persistent line notches |
| --- | --- | --- |
| `hayward01` | 60 Hz | 101 Hz |
| `berkeley02` | 60 Hz | 101 Hz |
| `lewisburg01` | 60 Hz | 120 Hz, 180 Hz |
| `krakow01` | 50 Hz | 64 Hz, 224 Hz |
| `mainz02` | 50 Hz | 39.25 Hz, 45.75 Hz, 85 Hz, 130.75 Hz, 150 Hz |
| `beersheba01` | 50 Hz | 40 Hz |
| `moxa01`, `oberlin01`, `beijing01`, `vassouras01`, `canberra01` | 50 Hz or 60 Hz by region | none |

### 4. Output files and network diagnostics

Each minute file is written once in **Mode B** format, where root `/MagneticFields` and `/SanityChannel` hold the processed data and untouched originals live under `/Raw/*`. Existing GNOME analysis scripts work out of the box by pointing them at the preprocessed folder. After all stations finish, the script runs Greg Lukasiewicz's verbatim 30-minute piece network sensitivity chain on the 1-second station summaries, skipping 30 seconds after every filter restart, and writes the five summary plots.

## Reading the activity map: why some stations look mostly red

If you open `activity_map_sr6_processed.png` alongside the raw wiki map `activity_map_sr6.png`, two stations jump out immediately: `moxa01` is red across almost all of March through June, and `mainz02` is red across April, May, and part of July. `hayward01` and `krakow01` also show several multi-day red blocks that were green in the raw map.

**This is expected, not a bug in the preprocessor.** Here is what the two maps show:

- `activity_map_sr6.png` plots **reported sanity**, meaning the station's own raw `SanityChannel` claimed it was running.
- `activity_map_sr6_processed.png` plots **analysis sanity**, meaning data that passed both reported sanity and calibration pulse checks.

### Why hours with no pulse are blanked to NaN

Following collaboration guidance from the Worldwide GNOME meeting, an hour with no calibration pulse at all cannot be trusted. A missing pulse usually means the sensor or calibration hardware was not working properly, even when the station's raw sanity flag still says `True`. A clear example happened on `hayward01` from July 22 onward: the raw signal suddenly dropped by roughly 500x and pulses vanished, yet the station kept marking every second sane.

To keep only trustworthy, pulse-monitored data in the processed stream, v2.2 sets `blank_no_pulse_hours = True` by default. On the six calibrated stations, every hour falls into one of three categories:

1. **Calibrated (`calibrated_sos3s` or `calibrated_padniuk`)**: a clean pulse was found and fitted. The calibrated signal is written with `SanityChannel = True` and `SecondCalibrationOk = True`.
2. **Pulse present, fallback to `MagFieldEq` (`fallback_magfieldeq`)**: a real pulse was detected so we know the sensor was live, but the pulse could not support a full frequency-response fit. This happens for pre-June-9 20 pT magnetometer pulses, unknown injected pulse sizes, failed shape QC, or poor Padniuk fits with `rel_resid > 0.2`. The hour falls back to `MagFieldEq`, filters normally, stays analysis-sane, and sets `SecondCalibrationOk = False`. Neighboring hours are never borrowed across missing-pulse gaps.
3. **No pulse at all (`no_pulse`)**: no calibration pulse appeared at the hour boundary, or boundary data were missing. The entire UTC hour is blanked to `NaN` in root `MagneticFields` with `SanityChannel = False`, `SecondAnalysisSane = False`, and `SecondCalibrationOk = False`. The original raw recording is still preserved intact under `/Raw/*`.

### Station-by-station breakdown of blanked red blocks

| Station | Reported sane | Analysis sane kept | Kept % | Why red blocks appear in `activity_map_sr6_processed.png` |
| --- | --- | --- | --- | --- |
| `moxa01` | 2,951.7 h | 654.2 h | 22.2% | Zero calibration pulses from March 11 through late June, 2,394 unpulsed hours. Pulsing only began in July. |
| `mainz02` | 1,337.7 h | 434.2 h | 32.5% | No detectable pulse response across April and May and very few pulses in July, 1,086 unpulsed hours plus 1,031 missing-data hours. |
| `hayward01` | 2,619.7 h | 1,783.7 h | 68.1% | Unpulsed stretches in late March, May, late June, and after July 22 when output dropped 500x while reported sanity stayed true, 1,114 unpulsed hours. |
| `krakow01` | 2,118.0 h | 1,786.1 h | 84.3% | Unpulsed stretches in late April, mid-July, and August, 528 unpulsed hours. |
| `lewisburg01` | 2,237.5 h | 2,211.7 h | 98.8% | Fires one pulse every 2 hours by design, switching phase from even UTC hours before June 9 to odd UTC hours after June 9. Each pulse covers its 2-hour window, leaving only 23 genuinely unpulsed hours. |
| `oberlin01` | 485.2 h | 473.8 h | 97.7% | Ran in July only; 53 unpulsed hours. |

Thin white vertical gaps inside green blocks are already present in the raw reported-sanity map. They come from real station dropouts and short sub-30-minute segments that the wiki-style activity plotter omits.

### Impact on network coverage and sensitivity

Throwing away unpulsed hours lowers overall network uptime compared to the raw wiki figures, in exchange for cleaner data when stations are active:

| Metric, 2025-03-11 to 2025-08-19 UTC | Original wiki reference, 10 stations | Preprocessed v2.2, 10 wiki stations | Preprocessed v2.2, all 11 stations |
| --- | --- | --- | --- |
| Time with fewer than 3 active stations | 17.2% | 53.2% | 48.1% |
| Mean active stations | 3.80 | 2.80 | 2.89 |
| Seconds with 3 or more stations sane | 90.0% reported | 55.0% analysis | 55.0% analysis |
| Network median sensitivity | 0.542 pT | 0.289 pT | 0.310 pT |
| Time-weighted median sensitivity | 2.591 pT | 0.296 pT | 0.368 pT |

## All 11 SR6 stations

| Station | Sensor type | UTC span in SR6 | Minute files | Mode | Pulse cadence and excision | Hour statuses in v2.2 |
| --- | --- | --- | --- | --- | --- | --- |
| `hayward01` | Magnetometer | 2025-03-11 to 07-29 | 174,641 | `sos3s` | 1 h, `[-5, +16) s` | 801 cal, 994 fallback, 1,567 no_pulse |
| `lewisburg01` | Magnetometer | 2025-03-11 to 06-16 | 135,536 | `sos3s` | 2 h, `[-5, +16) s` | 90 cal, 2,147 fallback, 113 no_pulse |
| `moxa01` | Magnetometer | 2025-03-11 to 08-17 | 184,870 | `sos3s` | 1 h, `[-5, +16) s` | 671 cal, 0 fallback, 3,149 no_pulse |
| `oberlin01` | Magnetometer | 2025-07-01 to 07-30 | 32,536 | `sos3s` | 1 h, `[-5, +16) s` | 488 cal, 1 fallback, 208 no_pulse |
| `krakow01` | K-3He comag | 2025-04-16 to 08-20 | 146,565 | `padniuk` | 1 h, `[-5, +20) s` | 1,507 cal, 409 fallback, 1,100 no_pulse |
| `mainz02` | K-3He comag | 2025-04-07 to 07-23 | 91,887 | `padniuk` | 1 h, `[-5, +20) s` | 218 cal, 229 fallback, 2,117 no_pulse |
| `canberra01` | ANU comag | 2025-06-30 to 08-19 | 23,624 | `canberra_precalibrated` | 1 h, `[-5, +62) s` | 1,202 precalibrated |
| `berkeley02` | Magnetometer | 2025-03-17 to 05-23 | 54,174 | `magfieldeq_only` | `[-5, +16) s` | 1,595 magfieldeq_only |
| `beijing01` | FID Cs mag | 2025-03-11 to 08-04 | 94,734 | `magfieldeq_only` | `[-5, +16) s` | 3,515 magfieldeq_only |
| `beersheba01` | K-3He comag | 2025-06-03 to 06-04 | 1,423 | `magfieldeq_only` | `[-5, +16) s` | 25 magfieldeq_only |
| `vassouras01` | Magnetometer | 2025-05-27 to 08-20 | 119,933 | `magfieldeq_only` | `[-5, +16) s` | 2,021 magfieldeq_only |

### Station-specific details

- **`lewisburg01` 9.0-second pulses and 2-hour cadence**: before June 9, Lewisburg injected 9.0-second 20 pT pulses on even UTC hours; after June 9, it switched to 10.0-second 100 pT pulses on odd UTC hours. Pulse detection accepts durations from 8.5 to 10.5 s while full 100 pT `sos3s` shape QC still enforces `10.0 +- 0.10 s`. Because Lewisburg only pulses every 2 hours by design, `SR6_STATION_PULSE_CADENCE_H = {"lewisburg01": 2}` lets an unpulsed hour with data inherit the immediately preceding hour's real pulse record, yielding 90 `calibrated_sos3s` hours, 46 direct and 44 inherited, and 2,147 `fallback_magfieldeq` hours, 1,077 direct and 1,070 inherited. Multi-hour stretches with no pulses still blank to `NaN`.
- **`canberra01` four-channel processing**: Canberra stores four pre-calibrated channels in its raw files: `MagneticFields` as `pseudo_x`, `MagneticFields2` as `pseudo_y`, `MagneticFields_aux` as `mag_x`, and `MagneticFields_aux2` as `mag_y`. All four originals move to `/Raw/*`, scale to picotesla, undergo `[-5, +62) s` hourly excision to remove Canberra's longer calibration sequence, and pass through the 120 Hz anti-image low-pass, 1/60 Hz high-pass, and 50 Hz notch filters. Daily least-squares magnetic-noise subtraction then removes correlated `mag_x` and `mag_y` leakage from `pseudo_x` and `pseudo_y`.
- **Why four stations use `magfieldeq_only`**: none of these four stations have usable 100 pT SR6 square or K-3He Padniuk calibration pulses in the raw SR6 archive. They are processed with their file `MagFieldEq`, standard filtering, and `[-5, +16) s` excision, with `SecondCalibrationOk = False`:
  - **`berkeley02`**: went offline May 23, more than two weeks before the June 9 switch to 100 pT pulses, and injected older SR5 9-second stepped-sine pulses rather than SR6 square steps.
  - **`beijing01`**: before June 6, pulses read 44 to 45 pT on an FID Cs sensor under `2857*MagneticFields[pT]`; from June 6 onward `MagFieldEq` changed to `1*MagneticFields[pT]`, the signal dropped about 2800x, and pulses stopped completely.
  - **`beersheba01`**: has only about 24 hours of data at 1024 Hz in the entire SR6 archive and zero calibration pulses across all 24 hours.
  - **`vassouras01`**: has no regular hourly calibration pulses across its 85-day run, only 57 stray step files out of roughly 2,000 hours.

## Working with the output HDF5 files

Each preprocessed minute file keeps the same filename and relative directory path as the raw file. Existing analysis tools can read root `/MagneticFields` and `/SanityChannel` directly.

### Per-minute HDF5 schema

- `/MagneticFields`: `float32` calibrated and filtered signal at 512 Hz, set to `NaN` wherever `SanityChannel` is `False`. `Units` is `"pT"` for magnetometers, Canberra, and `MagFieldEq` fallback hours, or `"pT (proton-coupling exotic-equivalent)"` / `"pT (neutron-coupling exotic-equivalent)"` for calibrated K-3He comagnetometer hours. For `canberra01`, `/MagneticFields2`, `/MagneticFields_aux`, and `/MagneticFields_aux2` are also written at root.
- `/SanityChannel`: 1 Hz `bool` analysis sanity mask, identical to `/Processed/SecondAnalysisSane`.
- `/Raw/*`: untouched original `/Raw/MagneticFields`, `/Raw/SanityChannel`, plus all extra Canberra channels, with byte-identical data and attributes.
- `/Processed/SecondReportedSane`: 1 Hz `bool`, the station's original reported sanity.
- `/Processed/SecondAnalysisSane`: 1 Hz `bool`, reported sanity minus pulse excision, duplicate seconds, comag leakage QC blanks, and blanked `no_pulse` hours.
- `/Processed/SecondCalibrationOk`: 1 Hz `bool`, `True` only when full `sos3s`, `padniuk`, or `canberra_precalibrated` calibration was applied to that second.
- `/Processed/SecondSinceFilterStart`: 1 Hz `int32`, seconds elapsed since the last filter restart, or `-1` where masked.
- `/Processed/Calibration`: group attributes recording calibration method, coupling, UTC hours touched, per-hour statuses and reasons, QC-blanked second count, and fitted parameters such as `pT_per_V`, `f0_hz`, `Q`, and `fp_hz` for `sos3s`, or `fit_params_a_dBz_we_wn_re_theta` and `fit_relative_residual` for `padniuk`.

### Quick Python example

```python
import h5py
import numpy as np

with h5py.File("hayward01_20250612_000100.hdf5", "r") as f:
    fs = int(f["MagneticFields"].attrs["SamplingRate(Hz)"])  # 512
    data_pT = f["MagneticFields"][:]                         # float32, NaN where insane
    sane = f["SanityChannel"][:]                             # 1 Hz analysis sanity
    cal_ok = f["Processed/SecondCalibrationOk"][:]           # True if full pulse cal applied
    age_s = f["Processed/SecondSinceFilterStart"][:]         # seconds since filter restart

    # Strict selection: fully calibrated, sane, and past 30 s filter warm-up
    good_sec = sane & cal_ok & (age_s >= 30)
    good_samples = data_pT.reshape(-1, fs)[good_sec]
```

### Output directory layout

```text
Pre-Processed_<input>/
  <station>/YYYY/MM/DD/<same-filename>.hdf5
  analysis/
    run_summary.json
    calibration/
      <station>_calibration.json
    stations/
      <station>_1s.h5
      <station>_hourly.h5
    network_sensitivity_sr6.h5
    plots/
      activity_map_sr6.png
      activity_map_sr6_processed.png
      concurrency_pie_1s_raw.png
      concurrency_pie_1s_processed.png
      network_sensitivity_sr6.png
```

## Running the preprocessor

### Standard full run

```bash
python3 gnome-preprocessor-sr6.py \
  --input RawData-SR6-20250311-to-20250819 \
  --output Pre-Processed_RawData-SR6-20250311-to-20250819
```

If `--output` is omitted, the script writes to a sibling directory named `Pre-Processed_<input-name>`.

### Common recipes

```bash
# Reprocess one or two stations using all CPU cores
python3 gnome-preprocessor-sr6.py --input <raw_dir> --output <out_dir> --stations hayward01,krakow01

# Output neutron coupling instead of proton coupling on K-3He comagnetometers
python3 gnome-preprocessor-sr6.py --input <raw_dir> --output <out_dir> --comag-coupling neutron

# Keep MagFieldEq fallback on no_pulse hours instead of blanking them to NaN
echo '{"blank_no_pulse_hours": false}' > keep_unpulsed.json
python3 gnome-preprocessor-sr6.py --input <raw_dir> --output <out_dir> --config keep_unpulsed.json

# Rebuild network sensitivity and plots from existing analysis/stations/*_1s.h5
python3 gnome-preprocessor-sr6.py --network-only --output <out_dir>
```

### CLI options

- `--input <path>`: input directory containing raw minute `.hdf5` or `.h5` files.
- `--output <path>`: output directory.
- `--workers <int>`: worker process count; `0`, the default, uses all CPU cores and pins BLAS threads to 1 per worker.
- `--stations <csv>`: comma-separated station subset.
- `--comag-coupling proton|neutron`: exotic coupling written to root `MagneticFields` for `krakow01` and `mainz02`. Defaults to `proton`.
- `--calibration auto|none`: `auto`, the default, runs full station calibration; `none` runs `MagFieldEq` conversion and filtering only.
- `--config <path.json>`: JSON file overriding any `PreprocessSR6Config` field, such as `blank_no_pulse_hours` or `station_pulse_cadence_h`.
- `--no-plots`: skip PNG generation.
- `--no-minute-files`: write only `analysis/` products and skip Mode B minute HDF5 files.
- `--network-only`: recompute `analysis/network_sensitivity_sr6.h5` and plots from existing `analysis/stations/*_1s.h5`.
- `--plots-only`: regenerate PNGs from existing `analysis/` files.
