#!/usr/bin/env python3
"""
Official GNOME raw-HDF5 preprocessor for Science Run 6 (SR6).

Consolidates raw ingestion, frequency-domain hourly pulse calibration, streaming
filtering, Mode B HDF5 output, and Greg-style network sensitivity diagnostics
into one self-contained script with no external GNOME package dependencies.

Calibration modes by station sensor type:
- Magnetometers (hayward01, lewisburg01, moxa01, oberlin01):
  Physical 3-pole sensor model (sos3s: complex pole pair f0/Q times real pole fp)
  fitted through the sampled-step measurement operator on each UTC hour's falling
  10 s calibration pulse edge, applied to raw volts in memory before filtering.
- Self-compensated K-3He comagnetometers (krakow01, mainz02):
  Dileep's port of Padniuk et al. (PRR 6, 013339, 2024) fitted to each UTC hour's
  oscillatory pulse, computing both proton and neutron exotic transfer functions
  and applying the configured coupling (default: proton; configurable via
  --comag-coupling proton|neutron) with in-memory leakage and gap-bridge QC.
- ANU pulsed comagnetometer (canberra01):
  Pre-calibrated by ANU in pT across 4 field channels (MagneticFields = pseudo_x,
  MagneticFields2 = pseudo_y, MagneticFields_aux = mag_x, MagneticFields_aux2 = mag_y).
  All 4 channels have originals preserved under /Raw/*, unit conversion to pT
  ([nT] -> x1000), [-5, +62) s hourly calibration-block excision, 120 Hz anti-image
  low-pass (native 256 Hz inside 512 Hz files), 1/60 Hz high-pass, 50 Hz mains notch,
  and daily least-squares magnetic-noise subtraction on the pseudo channels.
- Uncalibrated stations (berkeley02, beijing01, beersheba01, vassouras01):
  MagFieldEq conversion plus standard SR6 filtering and pulse-window excision.
  (berkeley02 used SR5-style 9 s sine pulses and ended 2025-05-23 before the
  June 9 100 pT switch; beersheba01 has no hourly pulses in its ~1 day of data;
  beijing01 and vassouras01 have no usable 100 pT hourly pulses.)

Hourly calibration fallback rules (for calibrated stations):
- No pulse detected or missing boundary data (status = "no_pulse"): blanks the
  entire UTC hour to NaN with SanityChannel = False and SecondCalibrationOk = False
  (default blank_no_pulse_hours = True; pass blank_no_pulse_hours = False via
  --config to fall back to MagFieldEq instead).
- Weak pulse (20 pT magnetometer pulse), unknown nominal injection, failed pulse
  or shape QC, or poor Padniuk fit (rel_resid > 0.2): fall back to MagFieldEq
  for that hour, filter normally, and flag the hour in /Processed/Calibration
  and analysis/calibration/<station>_calibration.json.

- Multi-hour pulse cadence stations (lewisburg01 pulses every 2 hours, switching
  phase from even to odd UTC hours around 2025-06-09): each detected pulse covers
  its configured cadence window (2 hours for lewisburg01), so the unpulsed second
  hour inherits the preceding hour's calibration record when data are present.
  Consecutive unpulsed hours beyond the cadence still blank to NaN.

Pulse minute files are treated uniformly across magnetometers and comags:
the pulse window is masked to NaN in analysis_sanity and remaining sane seconds
are filtered normally.
"""

from __future__ import annotations

import os

# Prevent BLAS thread oversubscription when multiprocessing workers run in parallel.
for _env_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_var, "1")

import argparse
import bisect
import calendar
import json
import math
import re
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import signal
from scipy.interpolate import interp1d
from scipy.optimize import curve_fit, differential_evolution, least_squares
from tqdm import tqdm

try:
    import h5py
except Exception as e:  # pragma: no cover
    raise RuntimeError("h5py is required. Install it into your venv.") from e


# =============================================================================
# SR6 station registry and defaults
# =============================================================================

PIPELINE_NAME = "gnome-preprocessor-sr6"
PIPELINE_VERSION = "2.2"

DEFAULT_GPS_UTC_OFFSET_S = 18
DEFAULT_TARGET_FS_HZ = 512

SR6_ACTIVITY_MAP_STATIONS = (
    "beijing01",
    "berkeley02",
    "hayward01",
    "beersheba01",
    "krakow01",
    "lewisburg01",
    "mainz02",
    "moxa01",
    "vassouras01",
    "oberlin01",
)

SR6_WIKI_PLOT_START_UNIX = 1741651200  # 2025-03-11 00:00:00 UTC
SR6_WIKI_PLOT_END_EXCL_UNIX = 1755648000  # 2025-08-20 00:00:00 UTC

# Default calibration method per SR6 station.
SR6_STATION_CALIBRATION_MODE: dict[str, str] = {
    "hayward01": "sos3s",
    "lewisburg01": "sos3s",
    "moxa01": "sos3s",
    "oberlin01": "sos3s",
    "krakow01": "padniuk",
    "mainz02": "padniuk",
    "berkeley02": "magfieldeq_only",  # SR5-style 9 s sine pulses; ended 2025-05-23
    "beijing01": "magfieldeq_only",
    "beersheba01": "magfieldeq_only",
    "vassouras01": "magfieldeq_only",
    "canberra01": "canberra_precalibrated",  # ANU 4-channel pre-calibrated comag
}

# Default pulse cadence in hours per SR6 station (stations omitted default to 1 h).
SR6_STATION_PULSE_CADENCE_H: dict[str, int] = {
    "lewisburg01": 2,  # pulses every 2 hours (even UTC hours pre-June-9, odd UTC hours post-June-9)
}

SR6_EXPLICIT_MAINS_HZ: dict[str, int] = {
    "beijing01": 50,
    "beersheba01": 50,
    "belgrade01": 50,
    "berkeley02": 60,
    "canberra01": 50,
    "daejeon01": 60,
    "hayward01": 60,
    "krakow01": 50,
    "lewisburg01": 60,
    "losangeles01": 60,
    "mainz01": 50,
    "mainz02": 50,
    "moxa01": 50,
    "oberlin01": 60,
    "vassouras01": 60,
}

# Persistent narrow lines (>=100x above local spectral floor) notched in addition to mains.
SR6_EXTRA_NOTCH_HZ: dict[str, tuple[float, ...]] = {
    "beersheba01": (40.0,),
    "berkeley02": (101.0,),
    "hayward01": (101.0,),
    "krakow01": (64.0, 224.0),
    "lewisburg01": (120.0, 180.0),
    "mainz02": (39.25, 45.75, 85.0, 130.75, 150.0),
}

# Time-dependent nominal injected magnetometer square pulse (pT); None = unknown.
SR6_NOMINAL_INJECTION_PT: dict[str, tuple[tuple[str, float | None], ...]] = {
    "berkeley02": (("2025-03-01T00:00", 20.0), ("2025-06-09T23:00", 100.0)),
    "hayward01": (("2025-03-01T00:00", 20.0), ("2025-05-22T23:00", None), ("2025-06-09T23:00", 100.0)),
    "lewisburg01": (("2025-03-01T00:00", 20.0), ("2025-06-09T23:00", 100.0)),
    "moxa01": (("2025-03-01T00:00", 20.0), ("2025-06-09T23:00", 100.0)),
    "oberlin01": (("2025-06-09T23:00", 100.0),),
}

# Reference station geometry from Greg's SR6 analysis.ipynb (including rotated SR6 krakow01).
SR6_REFERENCE_GEOMETRY: dict[str, dict[str, float]] = {
    "beijing01": {"lon": 116.1867609, "lat": 40.2457021, "az": 251.0, "alt": 0.0},
    "belgrade01": {"lon": 20.3907638, "lat": 44.8552321, "az": 295.0, "alt": 70.0},
    "berkeley01": {"lon": -122.2570305, "lat": 37.8723240, "az": 28.0, "alt": 0.0},
    "berkeley02": {"lon": -122.2569852, "lat": 37.8723064, "az": 0.0, "alt": 90.0},
    "beersheba01": {"lon": 31.2575, "lat": 34.7953, "az": 0.0, "alt": 90.0},
    "canberra01": {"lon": 149.1184603, "lat": -35.2744694, "az": 0.0, "alt": 90.0},
    "daejeon01": {"lon": 127.3990705, "lat": 36.3909963, "az": 0.0, "alt": 90.0},
    "fribourg01": {"lon": 11.5663813, "lat": 50.9086984, "az": 190.0, "alt": 0.0},
    "hayward01": {"lon": -122.0539447, "lat": 37.6563650, "az": 0.0, "alt": 90.0},
    "hefei01": {"lon": 117.2526066, "lat": 31.8428765, "az": 90.0, "alt": 0.0},
    "jena01": {"lon": 11.5663813, "lat": 50.9086984, "az": 245.0, "alt": 0.0},
    "krakow01": {"lon": 19.9048205, "lat": 50.0289190, "az": 20.0, "alt": 50.0},
    "lewisburg01": {"lon": -76.8825145, "lat": 40.9557046, "az": 0.0, "alt": 90.0},
    "losangeles01": {"lon": -118.4408242, "lat": 34.0704622, "az": 270.0, "alt": 0.0},
    "mainz01": {"lon": 8.2354350, "lat": 49.9914612, "az": 0.0, "alt": -90.0},
    "mainz02": {"lon": 8.2354350, "lat": 49.9914612, "az": 0.0, "alt": -90.0},
    "moxa01": {"lon": 11.6147045, "lat": 50.6449857, "az": 270.0, "alt": 0.0},
    "oberlin01": {"lon": -82.2203959, "lat": 41.2949631, "az": 300.0, "alt": 0.0},
    "stuttgart01": {"lon": 9.1036305, "lat": 48.7442923, "az": 9.10354328156, "alt": 48.7447471619},
    "vassouras01": {"lon": -22.4039, "lat": -43.6628, "az": 0.0, "alt": 90.0},
}

HP_CUTOFF_HZ = 1.0 / 60.0
PULSE_EXCISE_PRE_S = 5
PULSE_EXCISE_POST_S = 6
CAL_PULSE_DUR_S = 10.0
COMAG_PULSE_EXCISE_PRE_S = 5
COMAG_PULSE_EXCISE_POST_S = 20
CANBERRA_PULSE_EXCISE_PRE_S = 5
CANBERRA_PULSE_EXCISE_POST_S = 62
CANBERRA_ANTI_IMAGE_HZ = 120.0
CANBERRA_FIELD_DATASETS = ("MagneticFields", "MagneticFields2", "MagneticFields_aux", "MagneticFields_aux2")
_CANBERRA_ROLE_RE = re.compile(r"(pseudo)?\s*magnetic fields.*?\b([xy]) axis", re.IGNORECASE)
_CANBERRA_SPECIES_RE = re.compile(r"\b(\d{1,3})\s*(Xe|Ne)\b")
_CANBERRA_UNIT_TO_PT = {"pT": 1.0, "nT": 1e3, "fT": 1e-3}
_CANBERRA_FALLBACK_ROLE = {
    "MagneticFields": "pseudo_x",
    "MagneticFields2": "pseudo_y",
    "MagneticFields_aux": "mag_x",
    "MagneticFields_aux2": "mag_y",
}

SR6_SUSPICIOUSLY_LOW_NOISE_PT = 5.0e-3
SR6_ACTIVITY_MIN_SEGMENT_S = 30 * 60
SR6_SENS_ROLL_TIME_S = 24 * 60 * 60 / 4.0  # 6 hours
GREG_PIECE_S = 1800
GREG_SETTLE_S = 30
PKL_TO_LABEL_S = 315964819  # Greg pickle time + this = file-label unix seconds (UTC + 18)


# =============================================================================
# Configuration dataclass
# =============================================================================

@dataclass
class PreprocessSR6Config:
    gps_utc_offset_s: int = DEFAULT_GPS_UTC_OFFSET_S
    target_fs_hz: int = DEFAULT_TARGET_FS_HZ

    # Calibration selection
    calibration_mode: str = "auto"  # "auto" (sos3s + padniuk) or "none" (MagFieldEq only)
    comag_coupling: str = "proton"  # "proton" (default) or "neutron"
    blank_no_pulse_hours: bool = True  # True = NaN entire no_pulse hour; False = fall back to MagFieldEq & flag
    station_calibration_mode: dict[str, str] | None = None
    station_pulse_cadence_h: dict[str, int] | None = None  # optional override for SR6_STATION_PULSE_CADENCE_H

    # Pulse excision windows (relative to UTC hour boundary)
    pulse_dur_s: float = CAL_PULSE_DUR_S
    pulse_excision_pre_s: int = PULSE_EXCISE_PRE_S
    pulse_excision_post_s: int = PULSE_EXCISE_POST_S
    comag_pulse_excision_pre_s: int = COMAG_PULSE_EXCISE_PRE_S
    comag_pulse_excision_post_s: int = COMAG_PULSE_EXCISE_POST_S
    canberra_pulse_excision_pre_s: int = CANBERRA_PULSE_EXCISE_PRE_S
    canberra_pulse_excision_post_s: int = CANBERRA_PULSE_EXCISE_POST_S
    canberra_anti_image_hz: float | None = CANBERRA_ANTI_IMAGE_HZ
    canberra_mag_subtract: bool = True

    # sos3s magnetometer calibration settings
    nominal_injection_pT: dict[str, list[list[Any]]] | None = None
    sos3s_min_nominal_pT: float = 50.0  # pulses below this (20 pT) fall back to MagFieldEq
    sos3s_fit_max_hz: float = 250.0
    sos3s_erase_bw_hz: float = 3.0
    sos3s_deconv_pad_s: int = 20
    sos3s_max_boost: float = 10.0  # cap 1/|P(f)| near Nyquist so rolled-off sensors do not blow up
    sos3s_max_rel_dev: float = 0.25
    sos3s_max_dc_mismatch: float = 0.05
    sos3s_max_peak_P: float = 1.8

    # Padniuk comagnetometer calibration settings
    comag_f_max_hz: float = 20.0
    comag_buffer_s: float = 3600.0
    comag_max_rel_resid: float = 0.20
    comag_pulse_detect_ratio: float = 2.0
    comag_qc_tol: float = 0.10
    comag_qc_grow_s: int = 5
    comag_qc_max_rounds: int = 15
    comag_enable_leakage_qc: bool = True

    # Streaming filters
    hp_cutoff_hz: float = HP_CUTOFF_HZ
    notch_q: float = 60.0
    station_mains_hz: dict[str, int] | None = None
    extra_notch_hz: dict[str, list[float]] | None = None
    mains_50hz_default: tuple[str, ...] = (
        "beijing01",
        "beersheba01",
        "belgrade01",
        "canberra01",
        "krakow01",
        "mainz01",
        "mainz02",
        "moxa01",
    )

    # Processing & output
    chunk_hours: int = 24
    preferred_station_order: tuple[str, ...] = SR6_ACTIVITY_MAP_STATIONS
    compression: str | None = "lzf"
    write_minute_files: bool = True


# =============================================================================
# Runtime scratch and general helpers
# =============================================================================

@dataclass(frozen=True)
class _RuntimeScratch:
    tmpdir: tempfile.TemporaryDirectory[str]
    root: Path

    def cleanup(self) -> None:
        try:
            self.tmpdir.cleanup()
        except Exception:
            pass


def _make_runtime_scratch() -> _RuntimeScratch:
    td = tempfile.TemporaryDirectory(prefix="gnome-preprocessor-sr6-")
    root = Path(td.name)
    mpl = root / "matplotlib"
    xdg = root / "xdg_cache"
    mpl.mkdir(parents=True, exist_ok=True)
    xdg.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(mpl)
    os.environ["XDG_CACHE_HOME"] = str(xdg)
    return _RuntimeScratch(tmpdir=td, root=root)


def _mkdir_parent(p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)


def _fmt_utc_hour(u: int) -> str:
    return time.strftime("%Y-%m-%dT%H:%M", time.gmtime(int(u)))


def _station_cal_mode(station: str, cfg: PreprocessSR6Config) -> str:
    if cfg.calibration_mode == "none":
        return "magfieldeq_only"
    if cfg.station_calibration_mode and station in cfg.station_calibration_mode:
        return str(cfg.station_calibration_mode[station])
    return SR6_STATION_CALIBRATION_MODE.get(station, "magfieldeq_only")


def _station_pulse_cadence_h(station: str, cfg: PreprocessSR6Config) -> int:
    if cfg.station_pulse_cadence_h and station in cfg.station_pulse_cadence_h:
        return max(1, int(cfg.station_pulse_cadence_h[station]))
    return max(1, int(SR6_STATION_PULSE_CADENCE_H.get(station, 1)))


def _apply_pulse_cadence_inheritance(
    station: str,
    records: list[dict[str, Any]],
    cfg: PreprocessSR6Config,
) -> list[dict[str, Any]]:
    """For stations with pulse cadence > 1 h (e.g. lewisburg01 every 2 h),
    carry a real pulse's calibration record across the unpulsed hours within
    its scheduled cadence window."""
    cadence_h = _station_pulse_cadence_h(station, cfg)
    if cadence_h <= 1 or not records:
        return records
    ordered = sorted(records, key=lambda r: int(r["u"]))
    by_u: dict[int, dict[str, Any]] = {int(r["u"]): dict(r) for r in ordered}
    for r in ordered:
        u = int(r["u"])
        cur = by_u[u]
        if cur.get("status") != "no_pulse":
            continue
        if cur.get("reason") not in ("no_pulse_detected", "incomplete_pulse_window"):
            continue
        for k in range(1, cadence_h):
            prev = by_u.get(u - k * 3600)
            if (
                prev is not None
                and prev.get("status") in ("calibrated_sos3s", "calibrated_padniuk", "fallback_magfieldeq")
                and not prev.get("inherited_from_u")
            ):
                inherited = dict(prev)
                inherited["u"] = u
                inherited["hour_utc"] = cur["hour_utc"]
                inherited["inherited_from_u"] = int(prev["u"])
                inherited["inherited_from_hour_utc"] = str(prev["hour_utc"])
                inherited["reason"] = f"cadence_{cadence_h}h_from_{prev['hour_utc']}:{prev.get('reason', 'ok')}"
                by_u[u] = inherited
                break
    return [by_u[int(r["u"])] for r in ordered]


def _infer_station_mains_hz(station: str, cfg: PreprocessSR6Config) -> int:
    if cfg.station_mains_hz and station in cfg.station_mains_hz:
        return int(cfg.station_mains_hz[station])
    if station in SR6_EXPLICIT_MAINS_HZ:
        return int(SR6_EXPLICIT_MAINS_HZ[station])
    if station in set(cfg.mains_50hz_default):
        return 50
    return 60


def _station_notch_hz(station: str, mains_hz: float, cfg: PreprocessSR6Config) -> list[float]:
    extra = cfg.extra_notch_hz.get(station) if cfg.extra_notch_hz else SR6_EXTRA_NOTCH_HZ.get(station, ())
    return sorted({float(mains_hz), *(float(f) for f in (extra or ()))})


def _ordered_station_names(stations: list[str], cfg: PreprocessSR6Config) -> list[str]:
    pref = list(cfg.preferred_station_order)
    rank = {name: i for i, name in enumerate(pref)}
    return sorted(stations, key=lambda s: (rank.get(s, len(pref)), s))


def _extract_station_name(input_root: Path, file_path: Path) -> str:
    try:
        rel = file_path.relative_to(input_root)
        if len(rel.parts) >= 2:
            return rel.parts[0]
    except Exception:
        pass
    m = re.match(r"^([A-Za-z0-9]+)_\d{8}_\d{6}", file_path.name)
    if m:
        return m.group(1)
    return file_path.parent.name


def _iter_raw_hdf5_files(input_root: Path) -> list[Path]:
    files: list[Path] = []
    for p in input_root.rglob("*"):
        if p.is_file() and p.suffix.lower() in (".hdf5", ".h5"):
            files.append(p)
    return sorted(files)


def _mirror_tree_and_copy_non_hdf5_files(*, input_root: Path, output_root: Path) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    for root, dirs, files in os.walk(input_root):
        rel_root = Path(root).relative_to(input_root)
        dst_root = output_root / rel_root
        dst_root.mkdir(parents=True, exist_ok=True)
        for d in dirs:
            (dst_root / d).mkdir(parents=True, exist_ok=True)
        for fn in files:
            src_f = Path(root) / fn
            if src_f.suffix.lower() in (".hdf5", ".h5"):
                continue
            dst_f = dst_root / fn
            try:
                shutil.copy2(src_f, dst_f)
            except Exception:
                shutil.copyfile(src_f, dst_f)


def _parse_date_time_attrs(date_str: str, time_str: str, gps_utc_offset_s: int) -> float:
    if "." in time_str:
        base, frac = time_str.split(".", 1)
        frac = "".join(ch for ch in frac if ch.isdigit())
        frac = (frac + "000000")[:6]
        dt = datetime.strptime(f"{date_str} {base}", "%Y/%m/%d %H:%M:%S").replace(tzinfo=timezone.utc)
        return (dt.timestamp() + int(frac) / 1e6) - int(gps_utc_offset_s)
    dt = datetime.strptime(f"{date_str} {time_str}", "%Y/%m/%d %H:%M:%S").replace(tzinfo=timezone.utc)
    return dt.timestamp() - int(gps_utc_offset_s)


def _parse_filename_time_guess_unix(path: Path, gps_utc_offset_s: int) -> int | None:
    m = re.search(r"_(\d{8})_(\d{6})", path.name)
    if not m:
        return None
    dt = datetime.strptime(f"{m.group(1)} {m.group(2)}", "%Y%m%d %H%M%S").replace(tzinfo=timezone.utc)
    return int(dt.timestamp()) - int(gps_utc_offset_s)


def _safe_eval_magfieldeq(h5: h5py.File, mag: np.ndarray, eq: str) -> np.ndarray:
    expr = re.sub(r"\[[^\]]+\]", "", str(eq))
    names = set(re.findall(r"[A-Za-z_]\w*", expr))
    env: dict[str, object] = {
        "np": np,
        "numpy": np,
        "sin": np.sin,
        "cos": np.cos,
        "tan": np.tan,
        "arctan": np.arctan,
        "atan": np.arctan,
        "arctan2": np.arctan2,
        "atan2": np.arctan2,
        "arcsin": np.arcsin,
        "asin": np.arcsin,
        "arccos": np.arccos,
        "acos": np.arccos,
        "sqrt": np.sqrt,
        "abs": np.abs,
        "sign": np.sign,
        "exp": np.exp,
        "log": np.log,
        "log10": np.log10,
        "where": np.where,
        "clip": np.clip,
        "pi": np.pi,
        "e": np.e,
        "MagneticFields": mag,
    }
    for n in names:
        if n in env:
            continue
        if n in h5 and isinstance(h5[n], h5py.Dataset):
            env[n] = np.asarray(h5[n][()], dtype=np.float64)
    try:
        out = eval(expr, {"__builtins__": {}}, env)  # noqa: S307
    except Exception as e:
        raise ValueError(f"Failed evaluating MagFieldEq={eq!r}: {e}") from e
    arr = np.asarray(out, dtype=np.float64)
    if arr.shape != mag.shape:
        arr = np.broadcast_to(arr, mag.shape).astype(np.float64, copy=True)
    return arr


@dataclass(frozen=True)
class RawMinute:
    t0_unix: float
    raw_fs_hz: float
    fs_hz: int
    signal: np.ndarray  # float64 at target_fs_hz
    sanity: np.ndarray  # bool at 1 Hz
    magfieldeq: str
    raw_mag_attrs: dict[str, Any]
    raw_sane_attrs: dict[str, Any]


def _read_raw_hdf5_minute(
    path: Path,
    *,
    gps_utc_offset_s: int,
    target_fs_hz: int,
    apply_magfieldeq: bool = True,
) -> RawMinute:
    with h5py.File(path, "r") as h5:
        if "MagneticFields" not in h5 or "SanityChannel" not in h5:
            raise KeyError(f"{path}: missing MagneticFields or SanityChannel")
        d_mag = h5["MagneticFields"]
        d_sane = h5["SanityChannel"]
        mag_attrs = dict(d_mag.attrs)
        sane_attrs = dict(d_sane.attrs)

        raw_fs = float(mag_attrs.get("SamplingRate(Hz)", target_fs_hz))
        date_str = str(mag_attrs["Date"])
        t0_str = str(mag_attrs["t0"])
        t0_unix = _parse_date_time_attrs(date_str, t0_str, gps_utc_offset_s)

        raw_mag = np.asarray(d_mag[()], dtype=np.float64)
        eq = str(mag_attrs.get("MagFieldEq", "1*MagneticFields[pT]"))
        sig = _safe_eval_magfieldeq(h5, raw_mag, eq) if apply_magfieldeq else raw_mag

        sane_raw = np.asarray(d_sane[()])
        if sane_raw.dtype == np.bool_:
            sane = sane_raw
        else:
            sane = sane_raw.astype(np.float64) > 0.5

    if abs(raw_fs - float(target_fs_hz)) > 1e-6:
        frac = Fraction(float(target_fs_hz) / raw_fs).limit_denominator(1000)
        sig = signal.resample_poly(sig, frac.numerator, frac.denominator, padtype="line").astype(np.float64, copy=False)

    return RawMinute(
        t0_unix=float(t0_unix),
        raw_fs_hz=float(raw_fs),
        fs_hz=int(target_fs_hz),
        signal=sig,
        sanity=sane.astype(np.bool_, copy=False),
        magfieldeq=eq,
        raw_mag_attrs=mag_attrs,
        raw_sane_attrs=sane_attrs,
    )


def _build_file_index(station_files: list[Path], gps_utc_offset_s: int) -> tuple[list[int], list[Path]]:
    items: list[tuple[int, Path]] = []
    for p in station_files:
        t = _parse_filename_time_guess_unix(p, gps_utc_offset_s)
        if t is not None:
            items.append((t, p))
    items.sort(key=lambda x: x[0])
    return [t for t, _ in items], [p for _, p in items]


def _select_files_for_window(times: list[int], paths: list[Path], start_t: int, end_t: int) -> list[Path]:
    lo = bisect.bisect_left(times, int(start_t) - 120)
    hi = bisect.bisect_right(times, int(end_t) + 120)
    return paths[lo:hi]


def _nominal_injection_at(station: str, t_unix: int, cfg: PreprocessSR6Config) -> float | None:
    table = cfg.nominal_injection_pT if cfg.nominal_injection_pT is not None else SR6_NOMINAL_INJECTION_PT
    steps = table.get(station)
    if not steps:
        return None
    val: float | None = None
    for iso, amp in steps:
        ts = calendar.timegm(time.strptime(str(iso), "%Y-%m-%dT%H:%M"))
        if t_unix >= ts:
            val = None if amp is None else float(amp)
    return val


# =============================================================================
# Streaming filters and pulse excision
# =============================================================================

def _build_filter_bank(fs_hz: float, notch_hz: list[float], cfg: PreprocessSR6Config) -> tuple[np.ndarray, np.ndarray]:
    hp_one = signal.butter(1, cfg.hp_cutoff_hz, btype="highpass", fs=fs_hz, output="sos")
    hp_sos = np.vstack([hp_one, hp_one])
    blocks: list[np.ndarray] = []
    for f0 in notch_hz:
        if 0.0 < float(f0) < 0.5 * fs_hz:
            b, a = signal.iirnotch(w0=float(f0), Q=float(cfg.notch_q), fs=fs_hz)
            sos1 = signal.tf2sos(b, a)
            blocks.extend([sos1, sos1])
    notch_sos = np.vstack(blocks) if blocks else np.zeros((0, 6), dtype=np.float64)
    return hp_sos, notch_sos


def _is_excision_second(t_unix: int, cal_mode: str, cfg: PreprocessSR6Config) -> bool:
    sec_in_hour = int(t_unix % 3600)
    if cal_mode == "canberra_precalibrated":
        pre_s = max(0, int(cfg.canberra_pulse_excision_pre_s))
        post_s = max(0, int(cfg.canberra_pulse_excision_post_s))
        if sec_in_hour < post_s:
            return True
        if pre_s > 0 and sec_in_hour >= 3600 - pre_s:
            return True
        return False
    if cal_mode == "padniuk":
        pre_s = max(0, int(cfg.comag_pulse_excision_pre_s))
        post_s = max(0, int(cfg.comag_pulse_excision_post_s))
        if sec_in_hour < post_s:
            return True
        if pre_s > 0 and sec_in_hour >= 3600 - pre_s:
            return True
        return False
    pre_s = max(0, int(cfg.pulse_excision_pre_s))
    post_end = max(0, int(math.ceil(float(cfg.pulse_dur_s) + float(cfg.pulse_excision_post_s))))
    if sec_in_hour < post_end:
        return True
    if pre_s > 0 and sec_in_hour >= 3600 - pre_s:
        return True
    return False


def _filter_chunk_in_memory(
    sig_samples: np.ndarray,
    sane_seconds: np.ndarray,
    fs: int,
    hp_sos: np.ndarray,
    notch_sos: np.ndarray,
) -> np.ndarray:
    """Apply the exact SR6 chunked high-pass + notch filter bank in memory.

    Restarts filter state at every non-sane second, matching the main write pass.
    """
    nsec = len(sane_seconds)
    out = np.full(nsec * fs, np.nan, dtype=np.float64)
    hp_zi = signal.sosfilt_zi(hp_sos)
    has_notch = notch_sos.shape[0] > 0
    notch_zi = signal.sosfilt_zi(notch_sos) if has_notch else None
    hp_state: np.ndarray | None = None
    notch_state: np.ndarray | None = None

    for s in range(nsec):
        if not sane_seconds[s]:
            hp_state = None
            notch_state = None
            continue
        s0, s1 = s * fs, (s + 1) * fs
        blk = sig_samples[s0:s1]
        if not np.isfinite(blk).all():
            hp_state = None
            notch_state = None
            continue
        if hp_state is None:
            hp_state = hp_zi * blk[0]
        f_hp, hp_state = signal.sosfilt(hp_sos, blk, zi=hp_state)
        if has_notch:
            if notch_state is None:
                notch_state = notch_zi * f_hp[0]
            f_out, notch_state = signal.sosfilt(notch_sos, f_hp, zi=notch_state)
        else:
            f_out = f_hp
        out[s0:s1] = f_out
    return out


# =============================================================================
# Magnetometer calibration: physical sos3s sensor model
# =============================================================================

SOS3S_N_ALIAS = 4
SOS3S_NAMES = ("A", "tau", "f0", "Q", "fp")


def _sos3s_physical(f: np.ndarray, f0: float, Q: float, fp: float = np.inf) -> np.ndarray:
    """Complex pole pair (f0, Q) times optional real pole fp, normalized so P(0) = 1."""
    s = 2j * np.pi * f
    w0 = 2.0 * np.pi * f0
    P = (w0 * w0) / (s * s + (w0 / Q) * s + w0 * w0)
    return P / (1.0 + 1j * f / fp) if np.isfinite(fp) else P


def _get_step_frequency_response(
    t: np.ndarray,
    x: np.ndarray,
    delay: float,
    pulse_amp: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Step-response derivative FFT (equivalent to comag_reading.step_response.get_frequency_response)."""
    dt = float(t[1] - t[0])
    diff1 = np.diff(x) / dt
    f = np.fft.rfftfreq(len(diff1), d=dt)
    H = (dt / float(pulse_amp)) * np.fft.rfft(diff1) * np.exp(2j * np.pi * f * float(delay))
    return f, H


def _erase_lines_for_station(station: str, max_hz: float, cfg: PreprocessSR6Config) -> list[float]:
    mains = float(_infer_station_mains_hz(station, cfg))
    lines = [mains * k for k in range(1, int(max_hz // mains) + 1)]
    extra = cfg.extra_notch_hz.get(station) if cfg.extra_notch_hz else SR6_EXTRA_NOTCH_HZ.get(station, ())
    lines.extend(float(x) for x in (extra or ()))
    return sorted(set(lines))


def _erase_frequencies(
    f: np.ndarray,
    H: np.ndarray,
    cutoff_hz: float,
    station: str,
    cfg: PreprocessSR6Config,
) -> tuple[np.ndarray, np.ndarray]:
    keep = (f > 0.0) & (f <= float(cutoff_hz))
    bw = float(cfg.sos3s_erase_bw_hz)
    for ln in _erase_lines_for_station(station, cutoff_hz, cfg):
        keep &= np.abs(f - ln) > bw
    return f[keep], H[keep]


def _find_square_pulse_edges(t: np.ndarray, x: np.ndarray, u_hour: int, smooth: int = 11) -> dict[str, float]:
    """Find 50% rising and falling crossings of the top-of-hour square pulse."""
    sm = np.convolve(x, np.ones(smooth, dtype=np.float64) / float(smooth), mode="same")

    def levels(r0: float) -> tuple[float, float, float]:
        rel = t - r0
        m_base = (rel > -7.0) & (rel < -1.0)
        m_plat = (rel > 2.0) & (rel < 8.0)
        m_after = (rel > 13.0) & (rel < 20.0)
        b = float(np.nanmedian(x[m_base])) if np.any(m_base) else float("nan")
        p = float(np.nanmedian(x[m_plat])) if np.any(m_plat) else float("nan")
        a = float(np.nanmedian(x[m_after])) if np.any(m_after) else float("nan")
        return b, p, a

    def cross(lo: float, hi: float, rising: bool, base: float, plat: float) -> float:
        if not (np.isfinite(base) and np.isfinite(plat)):
            return float("nan")
        mid = 0.5 * (base + plat)
        sgn = np.sign(plat - base)
        if sgn == 0.0:
            return float("nan")
        idx = np.nonzero((t - u_hour >= lo) & (t - u_hour < hi))[0]
        if idx.size < 2:
            return float("nan")
        above = sgn * (sm[idx] - mid) > 0.0
        k = np.nonzero(above if rising else ~above)[0]
        if k.size == 0 or idx[k[0]] == 0:
            return float("nan")
        i = int(idx[k[0]])
        y0 = float(sm[i - 1] - mid)
        y1 = float(sm[i] - mid)
        frac = y0 / (y0 - y1) if y1 != y0 else 0.0
        return float(t[i - 1] + (t[i] - t[i - 1]) * frac)

    base, plat, after = levels(float(u_hour))
    rise = cross(-3.0, 4.0, True, base, plat)
    if np.isfinite(rise):
        base, plat, after = levels(rise)
        rise = cross(-3.0, 4.0, True, base, plat)
    fall = cross(rise - u_hour + 2.0, rise - u_hour + 14.0, False, base, plat) if np.isfinite(rise) else float("nan")
    return {
        "rise": rise,
        "fall": fall,
        "amp": float(plat - base) if (np.isfinite(plat) and np.isfinite(base)) else float("nan"),
        "base": base,
        "plat": plat,
        "after": after,
    }


def _fit_sos3s_complex(
    fk: np.ndarray,
    Hk: np.ndarray,
    d: float,
    fs: int,
    max_peak_P: float = 1.8,
) -> tuple[dict[str, float], dict[str, float], float] | None:
    """Complex least-squares fit of sos3s through the sampled-step measurement operator.

    Precomputes the constant alias frequency matrix once per pulse for speed,
    polishes the winning seed, and refits with tighter bounds if a spurious
    high-frequency resonance appears.
    """
    low_f = fk < 10.0
    if not np.any(low_f):
        return None
    A0 = float(np.median(np.abs(Hk[low_f])))
    if not np.isfinite(A0) or A0 <= 0.0:
        return None

    sigma = 1.0 + 0.1 * fk
    ks = np.arange(-SOS3S_N_ALIAS, SOS3S_N_ALIAS + 1, dtype=np.float64)[:, None]
    fk_mat = fk[None, :] - ks * float(fs)
    s_mat = 2j * np.pi * fk_mat
    s2_mat = s_mat * s_mat
    base_phase = np.exp(-s_mat * float(d)) / s_mat
    pref = np.exp(2j * np.pi * fk * float(d)) * (np.exp(2j * np.pi * fk / float(fs)) - 1.0) * float(fs)
    inv_sig = 1.0 / (sigma * A0)

    def res(p: np.ndarray) -> np.ndarray:
        A, tau, f0, Q, fp = p
        w0 = 2.0 * np.pi * f0
        P = (w0 * w0) / (s2_mat + (w0 / Q) * s_mat + w0 * w0)
        if np.isfinite(fp):
            P = P / (1.0 + 1j * fk_mat / fp)
        acc = np.sum(P * base_phase * np.exp(-s_mat * tau), axis=0)
        G = A * pref * acc
        r = (Hk - G) * inv_sig
        return np.concatenate([r.real, r.imag])

    def run_search(lo: list[float], hi: list[float], f0_seeds: tuple[float, ...], Q_seeds: tuple[float, ...]) -> Any:
        best = None
        for f0 in f0_seeds:
            if not (lo[2] < f0 < hi[2]):
                continue
            for Q in Q_seeds:
                if not (lo[3] < Q < hi[3]):
                    continue
                for tau in (-3e-3, -1.5e-3, 0.0):
                    p0 = [A0, tau, f0, Q, min(400.0, hi[4] * 0.9)]
                    r = least_squares(res, p0, bounds=(lo, hi), max_nfev=150, ftol=1e-5, xtol=1e-5)
                    if best is None or r.cost < best.cost:
                        best = r
        if best is None:
            return None
        return least_squares(res, best.x, bounds=(lo, hi), max_nfev=800, ftol=1e-10, xtol=1e-10)

    lo = [0.0, -0.02, 20.0, 0.2, 5.0]
    hi = [max(1.0, A0 * 10.0), 0.02, 3000.0, 5.0, 20000.0]
    best = run_search(lo, hi, (80.0, 160.0, 250.0), (0.5, 0.7, 1.0))
    if best is None:
        return None

    f_grid = np.linspace(1.0, min(250.0, 0.49 * fs), 250)
    peak_P = float(np.max(np.abs(_sos3s_physical(f_grid, best.x[2], best.x[3], best.x[4]))))

    # Guard against the spurious high-frequency resonance mode (~390 Hz, Q~1.5) seen on full-run Hayward.
    if peak_P > max_peak_P or (best.x[2] > 350.0 and best.x[3] > 1.2):
        lo2 = [0.0, -0.02, 20.0, 0.2, 5.0]
        hi2 = [max(1.0, A0 * 10.0), 0.02, 300.0, 1.5, 20000.0]
        alt = run_search(lo2, hi2, (80.0, 150.0, 220.0), (0.5, 0.7, 1.0))
        if alt is not None:
            alt_peak = float(np.max(np.abs(_sos3s_physical(f_grid, alt.x[2], alt.x[3], alt.x[4]))))
            if alt_peak <= max_peak_P and alt.cost <= best.cost * 1.25:
                best = alt
                peak_P = alt_peak

    J = best.jac
    dof = max(1, J.shape[0] - J.shape[1])
    cov = np.linalg.pinv(J.T @ J) * (2.0 * best.cost / dof)
    errs = np.sqrt(np.maximum(0.0, np.diag(cov)))
    params = dict(zip(SOS3S_NAMES, (float(v) for v in best.x)))
    param_errs = dict(zip(SOS3S_NAMES, (float(v) for v in errs)))
    return params, param_errs, peak_P


def _sos3s_shape_fn(params: dict[str, float], f_max: float, max_boost: float) -> Any:
    """Amplitude-only correction shape S(f) = max(|P(min(f, f_max))|, 1/max_boost)."""
    f0 = float(params["f0"])
    Q = float(params["Q"])
    fp = float(params["fp"])
    floor = 1.0 / float(max_boost) if max_boost > 0 else 0.0

    def S(f: np.ndarray) -> np.ndarray:
        vals = np.abs(_sos3s_physical(np.minimum(f, f_max), f0, Q, fp))
        return np.maximum(vals, floor) if floor > 0.0 else vals

    return S


def _deconvolve_sos3s(
    volts: np.ndarray,
    C_signed: float,
    S_fn: Any,
    fs: int,
    pad_s: int = 20,
) -> np.ndarray:
    """Divide one contiguous finite run of raw volts by C_signed * S(f) with reflect padding."""
    pad = min(int(pad_s * fs), len(volts) - 1)
    if pad > 0:
        vp = np.concatenate([volts[pad:0:-1], volts, volts[-2 : -pad - 2 : -1]])
    else:
        vp = volts
    f = np.fft.rfftfreq(len(vp), d=1.0 / float(fs))
    out = np.fft.irfft(np.fft.rfft(vp) / (float(C_signed) * S_fn(f)), n=len(vp))
    return out[pad : pad + len(volts)]


def _load_pulse_window_exact(
    window_files: list[Path],
    u0: float,
    u1: float,
    *,
    gps_utc_offset_s: int,
    target_fs_hz: int,
    apply_magfieldeq: bool,
) -> tuple[np.ndarray, np.ndarray, list[str], float] | None:
    """Load raw volts or MagFieldEq pT onto one contiguous grid over UTC [u0, u1)."""
    if not window_files:
        return None
    fs = int(target_fs_hz)
    n = int(round((u1 - u0) * fs))
    grid = np.full(n, np.nan, dtype=np.float64)
    eqs: set[str] = set()
    min_raw_fs = float(target_fs_hz)
    any_loaded = False
    for p in window_files:
        try:
            mn = _read_raw_hdf5_minute(
                p,
                gps_utc_offset_s=gps_utc_offset_s,
                target_fs_hz=target_fs_hz,
                apply_magfieldeq=apply_magfieldeq,
            )
        except Exception:
            continue
        any_loaded = True
        eqs.add(mn.magfieldeq)
        min_raw_fs = min(min_raw_fs, mn.raw_fs_hz)
        k0 = int(round((mn.t0_unix - u0) * fs))
        s0 = max(0, -k0)
        d0 = max(0, k0)
        ln = min(len(mn.signal) - s0, n - d0)
        if ln > 0:
            grid[d0 : d0 + ln] = mn.signal[s0 : s0 + ln]
    if not any_loaded:
        return None
    t = u0 + np.arange(n, dtype=np.float64) / float(fs)
    return t, grid, sorted(eqs), min_raw_fs


def _fit_sos3s_hour(
    station: str,
    u_hour: int,
    window_files: list[Path],
    cfg: PreprocessSR6Config,
) -> dict[str, Any]:
    """Fit sos3s to one UTC hour boundary for a magnetometer station."""
    fs = int(cfg.target_fs_hz)
    rec: dict[str, Any] = {
        "station": station,
        "method": "sos3s",
        "u": int(u_hour),
        "hour_utc": _fmt_utc_hour(u_hour),
        "nominal_pT": _nominal_injection_at(station, u_hour, cfg),
        "status": "no_pulse",
        "reason": "missing_data",
    }
    w_v = _load_pulse_window_exact(
        window_files, u_hour - 30.0, u_hour + 40.0,
        gps_utc_offset_s=cfg.gps_utc_offset_s, target_fs_hz=fs, apply_magfieldeq=False,
    )
    w_p = _load_pulse_window_exact(
        window_files, u_hour - 30.0, u_hour + 40.0,
        gps_utc_offset_s=cfg.gps_utc_offset_s, target_fs_hz=fs, apply_magfieldeq=True,
    )
    if w_v is None or w_p is None:
        return rec
    t, xv, eqs, min_raw_fs = w_v
    _, xp, _, _ = w_p

    # Require finite coverage across the core pulse window [-10, +22) s.
    core = (t >= u_hour - 10.0) & (t < u_hour + 22.0)
    if not np.any(core) or not (np.isfinite(xv[core]).all() and np.isfinite(xp[core]).all()):
        rec["reason"] = "incomplete_pulse_window"
        return rec

    rec["magfieldeq"] = eqs[0] if eqs else ""
    rec["raw_fs_hz"] = float(min_raw_fs)

    ev = _find_square_pulse_edges(t, xv, u_hour)
    ep = _find_square_pulse_edges(t, xp, u_hour)

    amp_V = ev["amp"]
    amp_pT = ep["amp"]
    rise_s = float(ep["rise"] - u_hour) if np.isfinite(ep["rise"]) else float("nan")
    fall_s = float(ep["fall"] - u_hour) if np.isfinite(ep["fall"]) else float("nan")
    dur_s = float(ep["fall"] - ep["rise"]) if (np.isfinite(ep["rise"]) and np.isfinite(ep["fall"])) else float("nan")

    rec["pulse_step_V"] = float(amp_V) if np.isfinite(amp_V) else None
    rec["pulse_step_magfieldeq_pT"] = float(amp_pT) if np.isfinite(amp_pT) else None
    rec["rise_s"] = rise_s if np.isfinite(rise_s) else None
    rec["fall_s"] = fall_s if np.isfinite(fall_s) else None
    rec["duration_s"] = dur_s if np.isfinite(dur_s) else None

    # Detect whether any ~9 to 10 s square pulse is present (lewisburg01 used 9.0 s 20 pT pulses pre-June 9).
    has_pulse = (
        np.isfinite(amp_V)
        and np.isfinite(amp_pT)
        and abs(amp_V) > 0.0
        and abs(amp_pT) >= 5.0
        and np.isfinite(dur_s)
        and (float(cfg.pulse_dur_s) - 1.5) <= dur_s <= (float(cfg.pulse_dur_s) + 0.5)
        and -2.5 < rise_s < 3.5
    )
    if not has_pulse:
        rec["status"] = "no_pulse"
        rec["reason"] = "no_pulse_detected"
        return rec

    # A pulse exists. Check if nominal injection is known and strong enough (>=50 pT) for sos3s shape fitting.
    nom = rec["nominal_pT"]
    if nom is None:
        rec["status"] = "fallback_magfieldeq"
        rec["reason"] = "unknown_nominal_injection"
        return rec
    if float(nom) < float(cfg.sos3s_min_nominal_pT):
        rec["status"] = "fallback_magfieldeq"
        rec["reason"] = f"weak_pulse_{int(round(nom))}pT"
        return rec

    ret_frac = abs(ep["after"] - ep["base"]) / abs(amp_pT)
    size_dev = abs(abs(amp_pT) / float(nom) - 1.0)
    qc = {
        "rise_offset_ok": bool(-1.5 < rise_s < 2.5),
        "duration_ok": bool(abs(dur_s - float(cfg.pulse_dur_s)) < 0.10),
        "returns_to_baseline": bool(np.isfinite(ret_frac) and ret_frac < 0.15),
        "size_matches_nominal": bool(size_dev < float(cfg.sos3s_max_rel_dev)),
    }
    rec["qc"] = qc
    if not all(qc.values()):
        failed = [k for k, v in qc.items() if not v]
        rec["status"] = "fallback_magfieldeq"
        rec["reason"] = "pulse_qc_failed:" + ",".join(failed)
        return rec

    # Falling-edge window [fall - 8, fall + 10) on raw volts.
    fall_t = float(ev["fall"]) if np.isfinite(ev["fall"]) else float(ep["fall"])
    m_edge = (t >= fall_t - 8.0) & (t < fall_t + 10.0)
    if not np.any(m_edge) or not np.isfinite(xv[m_edge]).all():
        rec["status"] = "fallback_magfieldeq"
        rec["reason"] = "incomplete_falling_edge_window"
        return rec

    sgn_fall = -1.0 if amp_V > 0.0 else 1.0
    tw = t[m_edge]
    xw = sgn_fall * xv[m_edge]
    delay = float(fall_t - tw[0])
    f_max = min(float(cfg.sos3s_fit_max_hz), 0.48 * float(min_raw_fs))
    f, H = _get_step_frequency_response(tw, xw, delay=delay, pulse_amp=float(nom))
    fk, Hk = _erase_frequencies(f, H, f_max, station, cfg)

    fit_res = _fit_sos3s_complex(fk, Hk, delay, fs=fs, max_peak_P=float(cfg.sos3s_max_peak_P))
    if fit_res is None:
        rec["status"] = "fallback_magfieldeq"
        rec["reason"] = "sos3s_fit_failed"
        return rec

    params, param_errs, peak_P = fit_res
    C_abs = abs(amp_V) / float(nom)
    sign_out = 1.0 if (amp_pT * amp_V >= 0.0) else -1.0
    C_signed = sign_out * C_abs
    eq_pT_per_V = float(amp_pT / amp_V)

    qc["fit_dc_matches_plateau"] = bool(abs(params["A"] / C_abs - 1.0) < float(cfg.sos3s_max_dc_mismatch))
    qc["f0_in_range"] = bool(20.0 < params["f0"] < 1000.0)
    qc["peak_P_ok"] = bool(peak_P <= float(cfg.sos3s_max_peak_P))

    rec.update(
        pT_per_V=float(1.0 / C_signed),
        C_signed_V_per_pT=float(C_signed),
        magfieldeq_pT_per_V=eq_pT_per_V,
        fit_band_hz=[0.0, float(f_max)],
        peak_abs_P=float(peak_P),
        params={**params, **{f"{k}_err": v for k, v in param_errs.items()}},
        qc=qc,
    )
    if not all(qc.values()):
        failed = [k for k, v in qc.items() if not v]
        rec["status"] = "fallback_magfieldeq"
        rec["reason"] = "shape_qc_failed:" + ",".join(failed)
        return rec

    rec["status"] = "calibrated_sos3s"
    rec["reason"] = "ok"
    return rec


# =============================================================================
# Comagnetometer calibration: Dileep's Padniuk-2024 model (verbatim physics)
# =============================================================================

PADNIUK_Q_INV1 = 1.0 / 6.0
PADNIUK_GAMMA_N = -32.434 * 2.0 * np.pi * 1e6 * 1e-9
PADNIUK_GAMMA_E = -PADNIUK_Q_INV1 * 28024.951 * 2.0 * np.pi * 1e6 * 1e-9
PADNIUK_GAMMA_EF = -PADNIUK_Q_INV1 * 2.0 * 14.0 * 1e3 * 2.0 * np.pi * 1e6 * 1e-9

PADNIUK_SIGMA_NEU_N = 0.856
PADNIUK_SIGMA_P_N = -0.029
PADNIUK_SIGMA_P_E = -0.123
PADNIUK_SIGMA_NEU_E = 0.036
PADNIUK_Q_EX = 1.0 / PADNIUK_Q_INV1
PADNIUK_ALPHA_E_PRO = (PADNIUK_Q_EX - 1.0) * (PADNIUK_GAMMA_N / PADNIUK_GAMMA_E) * (PADNIUK_SIGMA_P_E / PADNIUK_SIGMA_P_N)
PADNIUK_ALPHA_E_NEU = (PADNIUK_Q_EX - 1.0) * (PADNIUK_GAMMA_N / PADNIUK_GAMMA_E) * (PADNIUK_SIGMA_NEU_E / PADNIUK_SIGMA_NEU_N)

PADNIUK_PULSE_AMP_PT = 100.0
PADNIUK_ONSET = 0.0
PADNIUK_MAX_POST = 6.0
PADNIUK_PRE_PULSE = -0.4
PADNIUK_FIN_FREQ = 20.0
PADNIUK_REG_FRAC = 1e-8

PADNIUK_STATION_SETTINGS: dict[str, dict[str, Any]] = {
    "krakow01": {
        "shift": 0.0,
        "dBz_fixed": None,
        "lo": [-15.0, -5.0, 1.0, 1.0, 10.0, -np.pi],
        "hi": [-0.1, 1.0, 80.0, 50.0, 200.0, np.pi],
        "fplot": "fit_band",
    },
    "mainz02": {
        "shift": -0.2,
        "dBz_fixed": 0.03,
        "lo": [-15.0, 1.0, 1.0, 10.0, -2.0 * np.pi],
        "hi": [-0.1, 1000.0, 100.0, 600.0, 2.0 * np.pi],
        "fplot": "wide",
    },
}


def _padniuk_APlus(f: np.ndarray, a: float, dBz: float, we: float, wn: float, re_: float, rn: float, q_inv: float) -> np.ndarray:
    w = 2.0 * np.pi * f
    A = w + PADNIUK_GAMMA_N * dBz - 1j * np.sqrt(rn * rn)
    B = (
        (w + we + PADNIUK_GAMMA_EF * q_inv * dBz - 1j * np.sqrt(re_ * re_))
        * (w + wn + PADNIUK_GAMMA_N * dBz - 1j * np.sqrt(rn * rn))
        - we * wn
    )
    return -a * a * A / B


def _padniuk_complex_fit_fn(f: np.ndarray, a: float, dBz: float, we: float, wn: float, re_: float, theta: float) -> np.ndarray:
    rn = 0.0001
    return 1j * (
        -np.conjugate(_padniuk_APlus(-f, a, dBz, we, wn, re_, rn, PADNIUK_Q_INV1))
        + _padniuk_APlus(f, a, dBz, we, wn, re_, rn, PADNIUK_Q_INV1)
    ) * np.exp(1j * theta)


def _padniuk_RPlus_generic(
    f: np.ndarray,
    a: float,
    dBz: float,
    we: float,
    wn: float,
    re_: float,
    rn: float,
    q_inv: float,
    alpha_e: float,
    alpha_n: float,
) -> np.ndarray:
    w = 2.0 * np.pi * f
    num = wn * (alpha_e - alpha_n) + (w + PADNIUK_GAMMA_N * dBz - 1j * np.sqrt(rn * rn)) * alpha_e
    den = (
        (w + we + PADNIUK_GAMMA_EF * q_inv * dBz - 1j * np.sqrt(re_ * re_))
        * (w + wn + PADNIUK_GAMMA_N * dBz - 1j * np.sqrt(rn * rn))
        - we * wn
    )
    return -a * a * num / den


def _padniuk_exotic_primary_response(
    f: np.ndarray,
    a: float,
    dBz: float,
    we: float,
    wn: float,
    re_: float,
    theta: float,
    alpha_e: float,
    alpha_n: float = 1.0,
) -> np.ndarray:
    rn = 0.0
    Fn_plus = _padniuk_RPlus_generic(f, a, dBz, we, wn, re_, rn, PADNIUK_Q_INV1, alpha_e, alpha_n)
    Fn_minus = _padniuk_RPlus_generic(-f, a, dBz, we, wn, re_, rn, PADNIUK_Q_INV1, alpha_e, alpha_n)
    return (Fn_plus - np.conjugate(Fn_minus)) * np.exp(1j * (theta + np.pi / 2.0))


def _padniuk_interp_complex_log(f_src: np.ndarray, H_src: np.ndarray, f_dst: np.ndarray) -> np.ndarray:
    f_src = np.asarray(f_src)
    H_src = np.asarray(H_src)
    pos_src = f_src > 0.0
    lf_src = np.log10(f_src[pos_src])
    H_dst = np.zeros_like(f_dst, dtype=complex)
    H_dst[0] = H_src[pos_src][0]
    pos_dst = f_dst > 0.0
    lf_dst = np.log10(np.clip(f_dst[pos_dst], f_src[pos_src][0], f_src[pos_src][-1]))
    H_dst[pos_dst] = np.interp(lf_dst, lf_src, H_src[pos_src].real) + 1j * np.interp(lf_dst, lf_src, H_src[pos_src].imag)
    return H_dst


def _padniuk_complex_div_reg(num: np.ndarray, den: np.ndarray, eps: float) -> np.ndarray:
    if eps == 0.0:
        return num / den
    return num * np.conjugate(den) / (np.abs(den) ** 2 + eps * eps)


def _padniuk_get_freq_response(t: np.ndarray, sig: np.ndarray, pulse_amp: float) -> tuple[np.ndarray, np.ndarray]:
    dt = float(t[1] - t[0])
    diff1 = np.diff(sig) / dt
    f = np.fft.rfftfreq(len(diff1), d=dt)
    fft = (dt / float(pulse_amp)) * np.fft.rfft(diff1)
    return f, fft


def _padniuk_exotic_tfs(p_fit: list[float], f_rot_plot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return (
        _padniuk_exotic_primary_response(f_rot_plot, *p_fit, alpha_e=PADNIUK_ALPHA_E_PRO),
        _padniuk_exotic_primary_response(f_rot_plot, *p_fit, alpha_e=PADNIUK_ALPHA_E_NEU),
    )


def _padniuk_apply_exotic_calibration(
    p_fit: list[float],
    f_rot_plot: np.ndarray,
    s: np.ndarray,
    dt: float,
    coupling: str,
    f_max: float = PADNIUK_FIN_FREQ,
) -> np.ndarray:
    """Apply Dileep's Eq. 9 inverse exotic transfer function b(w) = S(w) / F_exo(w) for 0 < f <= f_max."""
    alpha_e = PADNIUK_ALPHA_E_PRO if coupling == "proton" else PADNIUK_ALPHA_E_NEU
    Fe = _padniuk_exotic_primary_response(f_rot_plot, *p_fit, alpha_e=alpha_e)
    n = len(s)
    f_lin = np.fft.rfftfreq(n, d=dt)
    S = np.fft.rfft(s)
    freq_use = (f_lin > 0.0) & (f_lin <= float(f_max))
    Fx = _padniuk_interp_complex_log(f_rot_plot, Fe, f_lin)
    eps = PADNIUK_REG_FRAC * float(np.nanmax(np.abs(Fx[freq_use])))
    B = np.zeros_like(S)
    B[freq_use] = _padniuk_complex_div_reg(S[freq_use], Fx[freq_use], eps)
    B[0] = _padniuk_complex_div_reg(S[0], Fx[0], eps)
    return np.fft.irfft(B, n=n)


def _padniuk_fit_pulse(station: str, t_rel: np.ndarray, sig_pT: np.ndarray) -> dict[str, Any]:
    """Dileep's exact Padniuk-2024 fit on one hourly comag pulse."""
    cfg_st = PADNIUK_STATION_SETTINGS[station]
    b_csv = float(np.nanmedian(sig_pT[(t_rel >= -0.4) & (t_rel < 0.0)]))
    y = sig_pT - b_csv
    t = t_rel + float(cfg_st["shift"])
    idx = np.argsort(t)
    t = t[idx]
    y = y[idx]

    baseline_mask = (t >= PADNIUK_PRE_PULSE) & (t <= PADNIUK_ONSET)
    baseline = float(np.median(y[baseline_mask]))
    y_corrected = y - baseline

    fit_mask = (t >= PADNIUK_ONSET) & (t <= PADNIUK_MAX_POST)
    t_post = t[fit_mask]
    y_post = y_corrected[fit_mask]

    # Decaying-sine diagnostic fit (optional QC info)
    sine = None
    try:
        def _sine_fn(x: np.ndarray, a: float, f0_: float, b: float, k: float, c: float) -> np.ndarray:
            return a * np.sin(x * 2.0 * np.pi * f0_ + b) * np.exp(-k * x) + c

        dtg = float(np.median(np.diff(t_post)))
        yc = y_post - np.mean(y_post)
        fg = np.fft.rfftfreq(len(yc), d=dtg)
        ag = np.abs(np.fft.rfft(yc))
        f0_g = float(fg[1:][np.argmax(ag[1:])])
        p0 = [float(np.max(y_post) - np.min(y_post)) / 2.0, f0_g, 0.0, 0.0, float(np.mean(y_post))]
        popt_sine, _ = curve_fit(_sine_fn, t_post, y_post, p0=p0, maxfev=20000)
        sine = [float(v) for v in popt_sine]
    except Exception:
        sine = None

    dt = float(np.median(np.diff(t_post)))
    t_uniform = np.arange(0.0, float(t_post[-1]), dt)
    y_uniform = interp1d(t_post, y_post, fill_value="extrapolate")(t_uniform)
    f, Fm = _padniuk_get_freq_response(t_uniform, y_uniform, PADNIUK_PULSE_AMP_PT)

    bad_mask = np.isclose(f, 29.0, atol=1.0) | np.isclose(f, 40.0, atol=2.0) | np.isclose(f, 50.0, atol=2.0)
    init_freq = float(f[0]) + 1e-7
    keep = (~bad_mask) & (f >= init_freq) & (f <= PADNIUK_FIN_FREQ)
    DC = Fm[0]

    f_rem = f[keep]
    Fm_rem = Fm[keep] - DC
    Fm_abs = np.abs(Fm_rem)
    w_vec = np.maximum(Fm_abs / float(np.max(Fm_abs)), 0.02)
    W = np.concatenate([w_vec, w_vec])
    fixed = cfg_st["dBz_fixed"]

    def residual(p: np.ndarray) -> np.ndarray:
        if fixed is None:
            a, dBz, we, wn, re_, theta = p
        else:
            a, we, wn, re_, theta = p
            dBz = float(fixed)
        model = _padniuk_complex_fit_fn(f_rem, a, dBz, we, wn, re_, theta)
        return W * np.concatenate([model.real - Fm_rem.real, model.imag - Fm_rem.imag])

    lo, hi = cfg_st["lo"], cfg_st["hi"]

    def _cost_wl2(p: np.ndarray) -> float:
        r = residual(p)
        return float(0.5 * np.dot(r, r))

    res_de = differential_evolution(
        _cost_wl2,
        list(zip(lo, hi)),
        seed=42,
        maxiter=3000,
        tol=1e-12,
        popsize=15,
        mutation=(0.5, 1.5),
        recombination=0.9,
        polish=False,
    )
    r_rms = float(np.sqrt(2.0 * res_de.fun / len(residual(res_de.x))))
    f_scale = max(2.0 * r_rms, 1e-4)
    res = least_squares(
        residual,
        res_de.x,
        bounds=(lo, hi),
        method="trf",
        loss="soft_l1",
        f_scale=f_scale,
        ftol=1e-15,
        xtol=1e-15,
        gtol=1e-15,
        max_nfev=100000,
    )
    p_fit = list(res.x) if fixed is None else [float(res.x[0]), float(fixed), *(float(v) for v in res.x[1:])]
    names = ["a", "dBz", "we", "wn", "re", "theta"] if fixed is None else ["a", "we", "wn", "re", "theta"]
    at_bound = [
        names[i]
        for i, (v, l, h) in enumerate(zip(res.x, lo, hi))
        if abs(v - l) < 1e-6 * max(1.0, abs(l)) or abs(v - h) < 1e-6 * max(1.0, abs(h))
    ]

    f_rot_plot = np.logspace(np.log10(float(f[0]) + 1e-6), np.log10(float(f[-1])), 1537)
    model_rem = _padniuk_complex_fit_fn(f_rem, *p_fit)
    rel_resid = float(np.linalg.norm(model_rem - Fm_rem) / np.linalg.norm(Fm_rem))

    # Compute BOTH proton and neutron exotic transfer functions so both are recorded in calibration summaries.
    Fp, Fn = _padniuk_exotic_tfs(p_fit, f_rot_plot)
    probe_hz = np.array([0.5, 1.0, 2.0, 5.0, 10.0, 20.0])
    Fp_probe = _padniuk_interp_complex_log(f_rot_plot, Fp, probe_hz)
    Fn_probe = _padniuk_interp_complex_log(f_rot_plot, Fn, probe_hz)

    return {
        "p_fit": [float(v) for v in p_fit],
        "de_cost": float(res_de.fun),
        "ls_cost": float(res.cost),
        "rel_resid": rel_resid,
        "params_at_bound": at_bound,
        "baseline_csv": b_csv,
        "baseline_nb": baseline,
        "DC": [float(DC.real), float(DC.imag)],
        "dt": dt,
        "sine_fit": sine,
        "n_fit_bins": int(keep.sum()),
        "f_rot_bounds": [float(f_rot_plot[0]), float(f_rot_plot[-1])],
        "f_rot_len": int(len(f_rot_plot)),
        "exotic_tf_abs_at_hz": {
            "hz": probe_hz.tolist(),
            "proton": [float(v) for v in np.abs(Fp_probe)],
            "neutron": [float(v) for v in np.abs(Fn_probe)],
        },
    }


def _fit_padniuk_hour(
    station: str,
    u_hour: int,
    window_files: list[Path],
    cfg: PreprocessSR6Config,
) -> dict[str, Any]:
    """Extract whole-second aligned comag pulse [u-15, u+10) and run Dileep's Padniuk fit."""
    fs = int(cfg.target_fs_hz)
    rec: dict[str, Any] = {
        "station": station,
        "method": "padniuk_exotic",
        "coupling": str(cfg.comag_coupling),
        "u": int(u_hour),
        "hour_utc": _fmt_utc_hour(u_hour),
        "status": "no_pulse",
        "reason": "missing_data",
    }
    if station not in PADNIUK_STATION_SETTINGS:
        rec["status"] = "magfieldeq_only"
        rec["reason"] = "no_padniuk_station_config"
        return rec

    tp: list[np.ndarray] = []
    yp: list[np.ndarray] = []
    eqs: set[str] = set()
    for p in window_files:
        try:
            mn = _read_raw_hdf5_minute(
                p,
                gps_utc_offset_s=cfg.gps_utc_offset_s,
                target_fs_hz=fs,
                apply_magfieldeq=True,
            )
        except Exception:
            continue
        eqs.add(mn.magfieldeq)
        # Whole-second floored placement matching Dileep's pipeline.
        t0 = int(math.floor(float(mn.t0_unix)))
        tt = (t0 - int(u_hour)) + np.arange(len(mn.signal), dtype=np.float64) / float(fs)
        m = (tt >= -15.0) & (tt < 10.0)
        if np.any(m):
            tp.append(tt[m])
            yp.append(mn.signal[m])

    if not tp:
        return rec
    t_rel = np.concatenate(tp)
    sig_pT = np.concatenate(yp)
    order = np.argsort(t_rel)
    t_rel = t_rel[order]
    sig_pT = sig_pT[order]

    # Deduplicate overlapping file samples if any.
    if len(t_rel) > 1:
        uniq = np.concatenate([[True], np.diff(t_rel) > (0.5 / float(fs))])
        t_rel = t_rel[uniq]
        sig_pT = sig_pT[uniq]

    rec["magfieldeq"] = sorted(eqs)[0] if eqs else ""

    # Require clean coverage across [-14, +6] s (before Krakow's -5 s coil switch through fit end).
    m_pre = (t_rel >= -14.0) & (t_rel < -7.0)
    m_mid = (t_rel >= 0.0) & (t_rel < 6.0)
    m_base = (t_rel >= -0.4) & (t_rel < 0.0)
    if (
        m_pre.sum() < int(5 * fs)
        or m_mid.sum() < int(5.5 * fs)
        or m_base.sum() < int(0.3 * fs)
        or not (np.isfinite(sig_pT[m_pre]).all() and np.isfinite(sig_pT[m_mid]).all())
    ):
        rec["reason"] = "incomplete_pulse_window"
        return rec

    pre_std = float(np.std(sig_pT[m_pre]))
    mid_std = float(np.std(sig_pT[m_mid]))
    ratio = mid_std / max(pre_std, 1e-12)
    rec["pre_std_pT"] = pre_std
    rec["mid_std_pT"] = mid_std
    rec["pulse_std_ratio"] = ratio

    if ratio < float(cfg.comag_pulse_detect_ratio):
        rec["status"] = "no_pulse"
        rec["reason"] = f"no_pulse_detected(ratio={ratio:.2f})"
        return rec

    try:
        fit = _padniuk_fit_pulse(station, t_rel, sig_pT)
    except Exception as e:
        rec["status"] = "fallback_magfieldeq"
        rec["reason"] = f"padniuk_fit_error:{str(e)[:120]}"
        return rec

    rec.update(fit)
    if float(fit["rel_resid"]) > float(cfg.comag_max_rel_resid):
        rec["status"] = "fallback_magfieldeq"
        rec["reason"] = f"poor_padniuk_fit(rel_resid={fit['rel_resid']:.3f})"
        return rec

    rec["status"] = "calibrated_padniuk"
    rec["reason"] = "ok"
    return rec


def _fit_hour_worker(args: tuple[str, str, int, list[str], str]) -> dict[str, Any]:
    """Top-level multiprocessing worker for Stage 1 per-hour pulse fitting."""
    station, cal_mode, u_hour, file_strs, cfg_json = args
    cfg = PreprocessSR6Config(**json.loads(cfg_json))
    paths = [Path(s) for s in file_strs]
    if cal_mode == "sos3s":
        return _fit_sos3s_hour(station, u_hour, paths, cfg)
    if cal_mode == "padniuk":
        return _fit_padniuk_hour(station, u_hour, paths, cfg)
    return {
        "station": station,
        "method": "magfieldeq_only",
        "u": int(u_hour),
        "hour_utc": _fmt_utc_hour(u_hour),
        "status": "magfieldeq_only",
        "reason": "uncalibrated_station",
    }


# =============================================================================
# HDF5 Mode B writer and station 1s analysis writers
# =============================================================================

def _h5_move_if_exists(h5: h5py.File, src: str, dst: str) -> None:
    if src in h5:
        if dst in h5:
            del h5[dst]
        h5.move(src, dst)


def _h5_set_attrs(dset_or_group: Any, attrs: dict[str, Any]) -> None:
    for k, v in attrs.items():
        try:
            dset_or_group.attrs[k] = v
        except Exception:
            try:
                dset_or_group.attrs[k] = str(v)
            except Exception:
                continue


def _write_calibration_group_attrs(
    g_cal: h5py.Group,
    *,
    station: str,
    cal_mode: str,
    rows: list[dict[str, Any]],
    qc_blanked_s: int,
    cfg: PreprocessSR6Config,
) -> None:
    g_cal.attrs["station"] = station
    g_cal.attrs["method"] = cal_mode if cal_mode != "padniuk" else "padniuk_exotic"
    g_cal.attrs["hours_utc"] = [r["hour_utc"] for r in rows] if rows else ["none"]
    g_cal.attrs["statuses"] = [r["status"] for r in rows] if rows else ["none"]
    g_cal.attrs["reasons"] = [r.get("reason", "") for r in rows] if rows else ["none"]
    g_cal.attrs["seconds_blanked_by_qc"] = int(qc_blanked_s)

    if cal_mode == "sos3s":
        g_cal.attrs["description"] = (
            "Hourly 10 s falling-edge sos3s physical sensor calibration applied to raw volts "
            "before high-pass and notch filtering (amplitude only)."
        )
        cal_rows = [r for r in rows if r.get("status") == "calibrated_sos3s"]
        if cal_rows:
            g_cal.attrs["pT_per_V"] = np.asarray([r["pT_per_V"] for r in cal_rows], dtype=np.float64)
            g_cal.attrs["nominal_pT"] = np.asarray([r["nominal_pT"] for r in cal_rows], dtype=np.float64)
            g_cal.attrs["f0_hz"] = np.asarray([r["params"]["f0"] for r in cal_rows], dtype=np.float64)
            g_cal.attrs["Q"] = np.asarray([r["params"]["Q"] for r in cal_rows], dtype=np.float64)
            g_cal.attrs["fp_hz"] = np.asarray([r["params"]["fp"] for r in cal_rows], dtype=np.float64)
            g_cal.attrs["fit_band_hz"] = np.asarray(cal_rows[0]["fit_band_hz"], dtype=np.float64)
            g_cal.attrs["max_boost"] = float(cfg.sos3s_max_boost)
    elif cal_mode == "padniuk":
        coupling = str(cfg.comag_coupling)
        g_cal.attrs["coupling"] = coupling
        g_cal.attrs["description"] = (
            f"Dileep's Padniuk et al. (PRR 6, 013339, 2024) exotic ({coupling}-coupling) equivalent "
            f"field calibration (0 < f <= {cfg.comag_f_max_hz:g} Hz) applied before high-pass and notch filtering."
        )
        g_cal.attrs["q_inv"] = float(PADNIUK_Q_INV1)
        g_cal.attrs["alpha_e"] = float(PADNIUK_ALPHA_E_PRO if coupling == "proton" else PADNIUK_ALPHA_E_NEU)
        g_cal.attrs["band_hz"] = np.asarray([0.0, float(cfg.comag_f_max_hz)], dtype=np.float64)
        g_cal.attrs["reg_frac"] = float(PADNIUK_REG_FRAC)
        g_cal.attrs["fft_buffer_s"] = float(cfg.comag_buffer_s)
        cal_rows = [r for r in rows if r.get("status") == "calibrated_padniuk"]
        if cal_rows:
            g_cal.attrs["fit_params_a_dBz_we_wn_re_theta"] = np.asarray(
                [r["p_fit"] for r in cal_rows], dtype=np.float64
            )
            g_cal.attrs["fit_relative_residual"] = np.asarray(
                [r["rel_resid"] for r in cal_rows], dtype=np.float64
            )
            g_cal.attrs["fit_params_at_bound"] = [
                ",".join(r.get("params_at_bound", [])) or "none" for r in cal_rows
            ]
    elif cal_mode == "canberra_precalibrated":
        g_cal.attrs["description"] = (
            "ANU pre-calibrated 4-channel comagnetometer (pseudo_x, pseudo_y, mag_x, mag_y): "
            "unit conversion to pT, [-5, +62) s calibration-block excision, 120 Hz anti-image "
            "low-pass, 1/60 Hz high-pass, 50 Hz mains notch, and daily magnetic-noise subtraction."
        )
        g_cal.attrs["pulse_excision_s"] = np.asarray(
            [-int(cfg.canberra_pulse_excision_pre_s), int(cfg.canberra_pulse_excision_post_s)], dtype=np.int32
        )
        g_cal.attrs["anti_image_lp_hz"] = float(cfg.canberra_anti_image_hz) if cfg.canberra_anti_image_hz else 0.0
        g_cal.attrs["mag_noise_subtraction_enabled"] = bool(cfg.canberra_mag_subtract)
    else:
        g_cal.attrs["description"] = "MagFieldEq conversion only (no hourly pulse deconvolution)."


def _write_output_minute_file_mode_b(
    *,
    src_path: Path,
    dst_path: Path,
    station: str,
    cal_mode: str,
    raw_mag_attrs: dict[str, Any],
    raw_sane_attrs: dict[str, Any],
    proc_signal: np.ndarray,
    reported_sanity: np.ndarray,
    analysis_sanity: np.ndarray,
    second_cal_ok: np.ndarray,
    second_filter_age: np.ndarray,
    hour_rows: list[dict[str, Any]],
    qc_blanked_s: int,
    cfg: PreprocessSR6Config,
    extra_processed_channels: dict[str, tuple[np.ndarray, dict[str, Any]]] | None = None,
    extra_cal_attrs: dict[str, Any] | None = None,
) -> None:
    _mkdir_parent(dst_path)
    shutil.copy2(src_path, dst_path)

    with h5py.File(dst_path, "r+") as h5:
        if "Raw" not in h5:
            h5.create_group("Raw")
        _h5_move_if_exists(h5, "MagneticFields", "Raw/MagneticFields")
        _h5_move_if_exists(h5, "SanityChannel", "Raw/SanityChannel")
        if extra_processed_channels:
            for ch_name in extra_processed_channels:
                _h5_move_if_exists(h5, ch_name, f"Raw/{ch_name}")

        comp = cfg.compression
        d_mag = h5.create_dataset(
            "MagneticFields",
            data=np.asarray(proc_signal, dtype=np.float32),
            compression=comp,
            shuffle=True if comp else False,
        )
        mag_attrs = dict(raw_mag_attrs)
        mag_attrs["SamplingRate(Hz)"] = float(cfg.target_fs_hz)
        mag_attrs["MagFieldEq"] = "APPLIED"
        any_padniuk = any(r.get("status") == "calibrated_padniuk" for r in hour_rows)
        if cal_mode == "padniuk" and any_padniuk:
            mag_attrs["Units"] = f"pT ({cfg.comag_coupling}-coupling exotic-equivalent)"
        else:
            mag_attrs["Units"] = "pT"
        mag_attrs["Processed"] = True
        mag_attrs["CalibrationMethod"] = cal_mode if cal_mode != "padniuk" else "padniuk_exotic"
        _h5_set_attrs(d_mag, mag_attrs)

        if extra_processed_channels:
            for ch_name, (ch_data, ch_attrs) in extra_processed_channels.items():
                d_ex = h5.create_dataset(
                    ch_name,
                    data=np.asarray(ch_data, dtype=np.float32),
                    compression=comp,
                    shuffle=True if comp else False,
                )
                ea = dict(ch_attrs)
                ea["SamplingRate(Hz)"] = float(cfg.target_fs_hz)
                ea["MagFieldEq"] = "APPLIED"
                ea["Units"] = "pT"
                ea["Processed"] = True
                ea["CalibrationMethod"] = cal_mode
                _h5_set_attrs(d_ex, ea)

        d_sane = h5.create_dataset(
            "SanityChannel",
            data=np.asarray(analysis_sanity, dtype=np.bool_),
            compression=comp,
            shuffle=True if comp else False,
        )
        sane_attrs = dict(raw_sane_attrs)
        sane_attrs["SamplingRate(Hz)"] = 1.0
        sane_attrs["Processed"] = True
        _h5_set_attrs(d_sane, sane_attrs)

        g = h5["Processed"] if "Processed" in h5 else h5.create_group("Processed")
        g.attrs["pipeline"] = PIPELINE_NAME
        g.attrs["pipeline_version"] = PIPELINE_VERSION
        g.attrs["pipeline_mode"] = "B"
        g.attrs["calibration_mode"] = cal_mode if cal_mode != "padniuk" else "padniuk_exotic"
        g.attrs["comag_coupling"] = str(cfg.comag_coupling) if cal_mode == "padniuk" else "n/a"
        g.attrs["gps_utc_offset_s"] = int(cfg.gps_utc_offset_s)
        g.attrs["target_fs_hz"] = int(cfg.target_fs_hz)
        g.attrs["created_utc"] = datetime.now(timezone.utc).isoformat()
        g.attrs["pulse_calibration_applied"] = bool(np.any(second_cal_ok))

        for name in (
            "SecondReportedSane",
            "SecondAnalysisSane",
            "SecondCalibrationOk",
            "SecondSinceFilterStart",
            "Calibration",
        ):
            if name in g:
                del g[name]
        g.create_dataset("SecondReportedSane", data=np.asarray(reported_sanity, dtype=np.bool_), compression=comp)
        g.create_dataset("SecondAnalysisSane", data=np.asarray(analysis_sanity, dtype=np.bool_), compression=comp)
        g.create_dataset("SecondCalibrationOk", data=np.asarray(second_cal_ok, dtype=np.bool_), compression=comp)
        g.create_dataset("SecondSinceFilterStart", data=np.asarray(second_filter_age, dtype=np.int32), compression=comp)

        g_cal = g.create_group("Calibration")
        _write_calibration_group_attrs(
            g_cal,
            station=station,
            cal_mode=cal_mode,
            rows=hour_rows,
            qc_blanked_s=qc_blanked_s,
            cfg=cfg,
        )
        if extra_cal_attrs:
            _h5_set_attrs(g_cal, extra_cal_attrs)


def _station_analysis_open(path: Path, station: str, cfg: PreprocessSR6Config) -> h5py.File:
    _mkdir_parent(path)
    h5 = h5py.File(path, "w")
    h5.attrs["station"] = station
    h5.attrs["gps_utc_offset_s"] = int(cfg.gps_utc_offset_s)
    h5.attrs["target_fs_hz"] = int(cfg.target_fs_hz)
    comp = cfg.compression
    for name, dtype in (
        ("sec_start_unix", np.int64),
        ("reported_sane", np.uint8),
        ("sane", np.uint8),
        ("analysis_sane", np.uint8),
        ("has_data", np.uint8),
        ("mean_pT_1s", np.float32),
        ("std_pT_1s", np.float32),
    ):
        h5.create_dataset(name, shape=(0,), maxshape=(None,), dtype=dtype, chunks=(4096,), compression=comp)
    return h5


def _station_analysis_append(
    h5: h5py.File,
    sec: np.ndarray,
    reported_sane: np.ndarray,
    analysis_sane: np.ndarray,
    has_data: np.ndarray,
    mean_1s: np.ndarray,
    std_1s: np.ndarray,
) -> None:
    n = int(len(sec))
    if n <= 0:
        return
    old = int(h5["sec_start_unix"].shape[0])
    new = old + n
    for name, arr in (
        ("sec_start_unix", sec),
        ("reported_sane", reported_sane),
        ("sane", analysis_sane),
        ("analysis_sane", analysis_sane),
        ("has_data", has_data),
        ("mean_pT_1s", mean_1s),
        ("std_pT_1s", std_1s),
    ):
        ds = h5[name]
        ds.resize((new,))
        ds[old:new] = arr


# =============================================================================
# Stage 2+3: Station calibration, in-memory QC, chunked filtering, and writing
# =============================================================================

def _bridge_missing(grid: np.ndarray, present: np.ndarray, mode: str = "linear") -> np.ndarray:
    """Fill NaN gaps inside the FFT buffer only (linear or previous-value hold)."""
    g = grid.copy()
    if present.all() or not present.any():
        return np.nan_to_num(g, nan=0.0)
    k = np.arange(g.size)
    if mode == "linear":
        return np.interp(k, k[present], g[present])
    idx = np.where(present, k, 0)
    np.maximum.accumulate(idx, out=idx)
    first_valid = int(np.nonzero(present)[0][0])
    idx[:first_valid] = first_valid
    return g[idx]


def _run_comag_chunk_calibration_and_qc(
    *,
    chunk_t0: int,
    chunk_t1: int,
    g0: int,
    g1: int,
    raw_eq_grid: np.ndarray,
    present_grid: np.ndarray,
    reported_sane_chunk: np.ndarray,
    cal_by_hour: dict[int, dict[str, Any]],
    hp_sos: np.ndarray,
    notch_sos: np.ndarray,
    fs: int,
    cfg: PreprocessSR6Config,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Calibrate one multi-hour comag chunk and compute its in-memory leakage/bridge blank mask."""
    nsec_chunk = int(chunk_t1 - chunk_t0)
    coupling = str(cfg.comag_coupling)
    buf_s = float(cfg.comag_buffer_s)
    f_max = float(cfg.comag_f_max_hz)
    dt = 1.0 / float(fs)

    def _calibrate_series(sig_full: np.ndarray) -> np.ndarray:
        out = np.full(nsec_chunk * fs, np.nan, dtype=np.float64)
        for u in range(chunk_t0, chunk_t1, 3600):
            rec = cal_by_hour.get(u)
            if rec is None or rec.get("status") != "calibrated_padniuk":
                continue
            w0 = max(g0, int(u - buf_s))
            w1 = min(g1, int(u + 3600 + buf_s))
            seg = sig_full[(w0 - g0) * fs : (w1 - g0) * fs]
            if seg.size < 2:
                continue
            f_rot_plot = np.logspace(
                np.log10(rec["f_rot_bounds"][0]),
                np.log10(rec["f_rot_bounds"][1]),
                int(rec["f_rot_len"]),
            )
            cal_w = _padniuk_apply_exotic_calibration(
                rec["p_fit"], f_rot_plot, seg, dt, coupling=coupling, f_max=f_max
            )
            b0 = max(u, chunk_t0)
            b1 = min(u + 3600, chunk_t1)
            out[(b0 - chunk_t0) * fs : (b1 - chunk_t0) * fs] = cal_w[(b0 - w0) * fs : (b1 - w0) * fs]
        return out

    x_lin = _bridge_missing(raw_eq_grid, present_grid, mode="linear")
    cal_chunk = _calibrate_series(x_lin)

    # Fill fallback_magfieldeq (and no_pulse when not blanking) hours directly from MagFieldEq grid.
    for u in range(chunk_t0, chunk_t1, 3600):
        rec = cal_by_hour.get(u)
        st_u = rec.get("status", "no_pulse") if rec else "no_pulse"
        if st_u == "fallback_magfieldeq" or (st_u == "no_pulse" and not cfg.blank_no_pulse_hours):
            b0 = max(u, chunk_t0)
            b1 = min(u + 3600, chunk_t1)
            cal_chunk[(b0 - chunk_t0) * fs : (b1 - chunk_t0) * fs] = raw_eq_grid[
                (b0 - g0) * fs : (b1 - g0) * fs
            ]

    qc_blank = np.zeros(nsec_chunk, dtype=np.bool_)
    qc_info: dict[str, Any] = {"rounds": 0, "converged": True, "n_blank_s": 0, "worst_x_noise": {}}

    any_cal = any(
        (cal_by_hour.get(u) or {}).get("status") == "calibrated_padniuk"
        for u in range(chunk_t0, chunk_t1, 3600)
    )
    if not (cfg.comag_enable_leakage_qc and any_cal):
        return cal_chunk, qc_blank, qc_info

    # Base analysis mask before QC blanks (pulse window + reported sanity + calibrated/present).
    base_sane = reported_sane_chunk.copy()
    for s in range(nsec_chunk):
        t_u = chunk_t0 + s
        h0 = (t_u // 3600) * 3600
        st_h = (cal_by_hour.get(h0) or {}).get("status", "no_pulse")
        if (st_h == "no_pulse" and cfg.blank_no_pulse_hours) or _is_excision_second(t_u, "padniuk", cfg):
            base_sane[s] = False
        if not present_grid[(t_u - g0) * fs : (t_u - g0 + 1) * fs].all():
            base_sane[s] = False

    # Estimate per-hour reference noise (median 1 s std of filtered calibrated signal).
    filt_ref = _filter_chunk_in_memory(cal_chunk, base_sane, fs, hp_sos, notch_sos)
    hour_noise: dict[int, float] = {}
    for u in range(chunk_t0, chunk_t1, 3600):
        rec = cal_by_hour.get(u)
        if not rec or rec.get("status") != "calibrated_padniuk":
            continue
        i0 = u - chunk_t0
        i1 = min(nsec_chunk, i0 + 3600)
        sub = filt_ref[i0 * fs : i1 * fs].reshape(-1, fs)
        ok = np.isfinite(sub).all(axis=1)
        if ok.sum() >= 10:
            hour_noise[u] = float(np.median(np.std(sub[ok], axis=1)))
        else:
            hour_noise[u] = float("nan")

    # Build pulse-only difference input (`leak`) across chunk and bordering +/-buffer hours.
    x_pulse = np.zeros_like(raw_eq_grid)
    u_first = (g0 // 3600) * 3600
    u_last = ((g1 + 3599) // 3600) * 3600
    for u in range(u_first, u_last + 1, 3600):
        # Include any hour boundary inside [g0, g1) whose raw window is present.
        p0 = max(g0, u - 8)
        p1 = min(g1, u + 28)
        if p1 - p0 < 10:
            continue
        sl = slice((p0 - g0) * fs, (p1 - g0) * fs)
        if not present_grid[sl].all():
            continue
        v = raw_eq_grid[sl]
        end_n = min(2 * fs, v.size // 4)
        x_pulse[sl] = v - np.linspace(float(np.mean(v[:end_n])), float(np.mean(v[-end_n:])), v.size)

    diff_signals: dict[str, np.ndarray] = {"leak": _calibrate_series(x_pulse)}

    if not present_grid.all():
        x_hold = _bridge_missing(raw_eq_grid, present_grid, mode="hold")
        diff_signals["bridge"] = cal_chunk - _calibrate_series(x_hold)

    tol = float(cfg.comag_qc_tol)
    grow_s = int(cfg.comag_qc_grow_s)
    max_rounds = int(cfg.comag_qc_max_rounds)

    worst: dict[str, float] = {}
    converged = False
    rounds = 0
    for it in range(max_rounds):
        rounds = it + 1
        cur_sane = base_sane & (~qc_blank)
        new_blank = np.zeros(nsec_chunk, dtype=np.bool_)
        for kind, dsig in diff_signals.items():
            fd = _filter_chunk_in_memory(dsig, cur_sane, fs, hp_sos, notch_sos)
            m_worst = 0.0
            for u, n_pT in hour_noise.items():
                if not (np.isfinite(n_pT) and n_pT > 0.0):
                    continue
                i0 = u - chunk_t0
                i1 = min(nsec_chunk, i0 + 3600)
                blk = np.abs(fd[i0 * fs : i1 * fs].reshape(-1, fs))
                r = np.zeros(blk.shape[0], dtype=np.float64)
                any_fin = np.isfinite(blk).any(axis=1)
                if np.any(any_fin):
                    r[any_fin] = np.nanmax(blk[any_fin], axis=1) / n_pT
                if r.size:
                    m_worst = max(m_worst, float(r.max()))
                    exceed = r > tol
                    if np.any(exceed):
                        new_blank[i0:i1] |= exceed
            worst[kind] = round(m_worst, 4)
        newly_added = new_blank & (~qc_blank)
        if not np.any(newly_added):
            converged = True
            break
        # Grow newly blanked seconds by +/- grow_s to absorb moved filter restarts.
        idx_add = np.nonzero(newly_added)[0]
        for idx in idx_add:
            lo_g = max(0, int(idx) - grow_s)
            hi_g = min(nsec_chunk, int(idx) + grow_s + 1)
            qc_blank[lo_g:hi_g] = True
        qc_blank &= base_sane

    qc_info = {
        "rounds": rounds,
        "converged": converged,
        "n_blank_s": int(qc_blank.sum()),
        "worst_x_noise": worst,
    }
    return cal_chunk, qc_blank, qc_info


def _read_canberra_minute(
    path: Path,
    *,
    gps_utc_offset_s: int,
    target_fs_hz: int,
) -> dict[str, Any]:
    """Read all populated field channels of an ANU Canberra minute file in pT at target_fs_hz."""
    with h5py.File(path, "r") as h5:
        if "MagneticFields" not in h5 or "SanityChannel" not in h5:
            raise KeyError(f"{path}: missing MagneticFields or SanityChannel")
        d_sane = h5["SanityChannel"]
        sane_raw = np.asarray(d_sane[()])
        sanity = sane_raw if sane_raw.dtype == np.bool_ else (sane_raw.astype(np.float64) > 0.5)
        sane_attrs = dict(d_sane.attrs)

        channels: dict[str, np.ndarray] = {}
        ch_attrs: dict[str, dict[str, Any]] = {}
        ch_roles: dict[str, str] = {}
        species_found: set[str] = set()
        t0_unix: float | None = None

        for ds_name in CANBERRA_FIELD_DATASETS:
            if ds_name not in h5 or not isinstance(h5[ds_name], h5py.Dataset):
                continue
            ds = h5[ds_name]
            if ds.size == 0:
                continue
            attrs = dict(ds.attrs)
            raw_fs = float(attrs.get("SamplingRate(Hz)", target_fs_hz))
            if t0_unix is None:
                t0_unix = _parse_date_time_attrs(str(attrs["Date"]), str(attrs["t0"]), gps_utc_offset_s)
            raw_arr = np.asarray(ds[()], dtype=np.float64)
            eq = str(attrs.get("MagFieldEq", f"{ds_name}[pT]"))
            sig = _safe_eval_magfieldeq(h5, raw_arr, eq)
            m_u = re.search(r"\[([^\]]+)\]", eq)
            unit_str = m_u.group(1).strip() if m_u else str(attrs.get("Units", "pT")).strip()
            sig = sig * _CANBERRA_UNIT_TO_PT.get(unit_str, 1.0)
            if abs(raw_fs - float(target_fs_hz)) > 1e-6:
                frac = Fraction(float(target_fs_hz) / raw_fs).limit_denominator(1000)
                sig = signal.resample_poly(sig, frac.numerator, frac.denominator, padtype="line").astype(
                    np.float64, copy=False
                )
            notes = str(attrs.get("Notes", ""))
            m_role = _CANBERRA_ROLE_RE.search(notes)
            if m_role:
                role = f"{'pseudo' if m_role.group(1) else 'mag'}_{m_role.group(2).lower()}"
            else:
                role = _CANBERRA_FALLBACK_ROLE.get(ds_name, ds_name)
            m_sp = _CANBERRA_SPECIES_RE.search(notes)
            if m_sp:
                species_found.add(f"{m_sp.group(1)}{m_sp.group(2)}")
            channels[ds_name] = sig
            ch_attrs[ds_name] = attrs
            ch_roles[ds_name] = role

    if t0_unix is None or "MagneticFields" not in channels:
        raise ValueError(f"{path}: no usable MagneticFields channel")
    return {
        "t0_unix": float(t0_unix),
        "sanity": sanity.astype(np.bool_, copy=False),
        "sane_attrs": sane_attrs,
        "channels": channels,
        "ch_attrs": ch_attrs,
        "ch_roles": ch_roles,
        "species": sorted(species_found),
    }


def _process_canberra_station_worker(
    station: str,
    station_files: list[Path],
    cal_records: list[dict[str, Any]],
    input_root_p: Path,
    output_root_p: Path,
    cfg: PreprocessSR6Config,
) -> dict[str, Any]:
    """Process ANU Canberra 4-channel pre-calibrated comagnetometer files."""
    fs = int(cfg.target_fs_hz)
    times_idx, paths_idx = _build_file_index(station_files, gps_utc_offset_s=cfg.gps_utc_offset_s)
    if not times_idx:
        return {"station": station, "ok": False, "reason": "no parseable files"}

    start_unix = (min(times_idx) // 3600) * 3600
    end_unix_excl = ((max(times_idx) + 120 + 3599) // 3600) * 3600
    if end_unix_excl <= start_unix:
        end_unix_excl = start_unix + 3600

    mains = int(_infer_station_mains_hz(station, cfg))
    notch_hz = _station_notch_hz(station, mains, cfg)
    hp_sos, notch_sos = _build_filter_bank(float(fs), notch_hz, cfg)
    lp_sos = (
        signal.butter(4, float(cfg.canberra_anti_image_hz), btype="lowpass", fs=float(fs), output="sos")
        if cfg.canberra_anti_image_hz and float(cfg.canberra_anti_image_hz) < 0.5 * fs
        else None
    )
    # Build single combined SOS chain for Canberra (low-pass -> high-pass -> 50 Hz notch).
    sos_parts = [s for s in (lp_sos, hp_sos, notch_sos) if s is not None and s.shape[0] > 0]
    comb_sos = np.vstack(sos_parts)
    comb_zi = signal.sosfilt_zi(comb_sos)

    st_analysis_path = output_root_p / "analysis" / "stations" / f"{station}_1s.h5"
    st_h5 = _station_analysis_open(st_analysis_path, station, cfg)

    hour_active: dict[int, bool] = {}
    mag_sub_chunks: list[dict[str, Any]] = []
    all_species: set[str] = set()
    written_files: set[Path] = set()
    n_minutes = 0
    n_written = 0
    n_errors = 0

    chunk_step = max(1, int(cfg.chunk_hours)) * 3600
    last_t_end_global: int | None = None

    for chunk_t0 in range(start_unix, end_unix_excl, chunk_step):
        chunk_t1 = min(end_unix_excl, chunk_t0 + chunk_step)
        win_paths = _select_files_for_window(times_idx, paths_idx, chunk_t0, chunk_t1)
        if not win_paths:
            continue

        chunk_files: list[tuple[Path, dict[str, Any], int, int]] = []
        for p in win_paths:
            if p in written_files:
                continue
            try:
                mn = _read_canberra_minute(p, gps_utc_offset_s=cfg.gps_utc_offset_s, target_fs_hz=fs)
            except Exception:
                n_errors += 1
                continue
            file_t0 = int(math.floor(mn["t0_unix"]))
            nsec = int(min(len(mn["sanity"]), len(mn["channels"]["MagneticFields"]) // fs))
            if nsec <= 0:
                continue
            in_chunk = (chunk_t0 <= file_t0 < chunk_t1) or (
                chunk_t0 == start_unix and file_t0 < chunk_t0 and file_t0 + nsec > chunk_t0
            )
            if in_chunk:
                chunk_files.append((p, mn, file_t0, nsec))
                all_species.update(mn["species"])

        chunk_files.sort(key=lambda x: (x[2], str(x[0])))
        if not chunk_files:
            continue

        eff_t0 = min(ft for _, _, ft, _ in chunk_files)
        eff_t1 = max(ft + ns for _, _, ft, ns in chunk_files)
        eff_nsec = int(eff_t1 - eff_t0)

        # Discover all field datasets present across this chunk and map dataset <-> role.
        ds_names_present = sorted({k for _, mn, _, _ in chunk_files for k in mn["channels"]})
        role_to_ds: dict[str, str] = {}
        for _, mn, _, _ in chunk_files:
            for dsn, role in mn["ch_roles"].items():
                role_to_ds.setdefault(role, dsn)

        raw_grids = {dsn: np.full(eff_nsec * fs, np.nan, dtype=np.float64) for dsn in ds_names_present}
        present_sec = np.zeros(eff_nsec, dtype=np.bool_)
        reported_grid = np.zeros(eff_nsec, dtype=np.bool_)
        file_first_s: list[int] = []

        for _, mn, file_t0, nsec in chunk_files:
            first_s = 0
            if last_t_end_global is not None:
                first_s = min(nsec, max(0, last_t_end_global - file_t0))
            last_t_end_global = max(last_t_end_global or 0, file_t0 + nsec)
            file_first_s.append(first_s)
            for s in range(first_s, nsec):
                gi = (file_t0 + s) - eff_t0
                if not present_sec[gi]:
                    present_sec[gi] = True
                    reported_grid[gi] = bool(mn["sanity"][s])
                    for dsn, arr in mn["channels"].items():
                        if (s + 1) * fs <= len(arr):
                            raw_grids[dsn][gi * fs : (gi + 1) * fs] = arr[s * fs : (s + 1) * fs]

        # Build analysis_sanity mask (reported sanity minus [-5, +62) s pulse block minus non-finite).
        analysis_grid = np.zeros(eff_nsec, dtype=np.bool_)
        filter_age_grid = np.full(eff_nsec, -1, dtype=np.int32)
        age = -1
        for gi in range(eff_nsec):
            t_u = eff_t0 + gi
            if not present_sec[gi]:
                age = -1
                continue
            is_rep = bool(reported_grid[gi])
            is_exc = _is_excision_second(t_u, "canberra_precalibrated", cfg)
            fin_ok = bool(np.isfinite(raw_grids["MagneticFields"][gi * fs : (gi + 1) * fs]).all())
            is_ana = bool(is_rep and not is_exc and fin_ok)
            analysis_grid[gi] = is_ana
            if is_ana:
                age += 1
                filter_age_grid[gi] = age
            else:
                age = -1

        # Filter all present Canberra channels independently on contiguous analysis-sane seconds.
        filt_grids: dict[str, np.ndarray] = {}
        for dsn in ds_names_present:
            sig = raw_grids[dsn]
            out_sig = np.full(eff_nsec * fs, np.nan, dtype=np.float64)
            state: np.ndarray | None = None
            for gi in range(eff_nsec):
                if not analysis_grid[gi]:
                    state = None
                    continue
                s0, s1 = gi * fs, (gi + 1) * fs
                blk = sig[s0:s1]
                if not np.isfinite(blk).all():
                    state = None
                    continue
                if state is None:
                    state = comb_zi * blk[0]
                y_blk, state = signal.sosfilt(comb_sos, blk, zi=state)
                out_sig[s0:s1] = y_blk
            filt_grids[dsn] = out_sig

        # Daily least-squares magnetic-noise subtraction on pseudo_x and pseudo_y using mag_x and mag_y.
        mag_sub_info: dict[str, Any] = {}
        subtracted_ds: set[str] = set()
        if (
            cfg.canberra_mag_subtract
            and "mag_x" in role_to_ds
            and "mag_y" in role_to_ds
            and role_to_ds["mag_x"] in filt_grids
            and role_to_ds["mag_y"] in filt_grids
        ):
            mx_ds, my_ds = role_to_ds["mag_x"], role_to_ds["mag_y"]
            settled = analysis_grid & (filter_age_grid >= 30)
            mx_blk = filt_grids[mx_ds].reshape(eff_nsec, fs)
            my_blk = filt_grids[my_ds].reshape(eff_nsec, fs)
            mx_1s = np.full(eff_nsec, np.nan, dtype=np.float64)
            my_1s = np.full(eff_nsec, np.nan, dtype=np.float64)
            mx_fin = settled & np.isfinite(mx_blk).all(axis=1)
            my_fin = settled & np.isfinite(my_blk).all(axis=1)
            if np.any(mx_fin):
                mx_1s[mx_fin] = mx_blk[mx_fin].mean(axis=1)
            if np.any(my_fin):
                my_1s[my_fin] = my_blk[my_fin].mean(axis=1)
            for p_role in ("pseudo_x", "pseudo_y"):
                p_ds = role_to_ds.get(p_role)
                if not p_ds or p_ds not in filt_grids:
                    continue
                p_blk = filt_grids[p_ds].reshape(eff_nsec, fs)
                py_1s = np.full(eff_nsec, np.nan, dtype=np.float64)
                p_fin = settled & np.isfinite(p_blk).all(axis=1)
                if np.any(p_fin):
                    py_1s[p_fin] = p_blk[p_fin].mean(axis=1)
                ok = settled & np.isfinite(py_1s) & np.isfinite(mx_1s) & np.isfinite(my_1s)
                if int(ok.sum()) < 600:
                    continue
                X = np.column_stack([mx_1s[ok], my_1s[ok]])
                coef, *_ = np.linalg.lstsq(X, py_1s[ok], rcond=None)
                before_std = float(np.std(py_1s[ok]))
                clean_1s = py_1s[ok] - X @ coef
                after_std = float(np.std(clean_1s))
                # Apply subtraction at full sample rate wherever both magnetic channels are finite.
                mx_full = filt_grids[mx_ds]
                my_full = filt_grids[my_ds]
                valid_samp = np.isfinite(filt_grids[p_ds]) & np.isfinite(mx_full) & np.isfinite(my_full)
                filt_grids[p_ds][valid_samp] = (
                    filt_grids[p_ds][valid_samp]
                    - float(coef[0]) * mx_full[valid_samp]
                    - float(coef[1]) * my_full[valid_samp]
                )
                subtracted_ds.add(p_ds)
                mag_sub_info[p_role] = {
                    "dataset": p_ds,
                    "coef_mag_x": float(coef[0]),
                    "coef_mag_y": float(coef[1]),
                    "n_s": int(ok.sum()),
                    "std_before_pT": before_std,
                    "std_after_pT": after_std,
                }
        mag_sub_chunks.append({"chunk_utc": _fmt_utc_hour(chunk_t0), "mag_subtract": mag_sub_info})

        # Write Mode B minute files and append 1s analysis summaries for MagneticFields (pseudo_x).
        sec_buf: list[int] = []
        rep_buf: list[int] = []
        ana_buf: list[int] = []
        has_buf: list[int] = []
        mean_buf: list[float] = []
        std_buf: list[float] = []

        extra_cal_attrs: dict[str, Any] = {
            "channels_processed": ds_names_present,
            "species": ",".join(sorted(all_species)) or "unknown",
        }
        for p_role, info in mag_sub_info.items():
            extra_cal_attrs[f"magsub_{p_role}_coef_mag_x"] = info["coef_mag_x"]
            extra_cal_attrs[f"magsub_{p_role}_coef_mag_y"] = info["coef_mag_y"]

        for (src, mn, file_t0, nsec), first_s in zip(chunk_files, file_first_s):
            written_files.add(src)
            reported_sanity = mn["sanity"][:nsec].astype(np.bool_, copy=True)
            analysis_sanity = np.zeros(nsec, dtype=np.bool_)
            second_cal_ok = np.ones(nsec, dtype=np.bool_)
            second_filter_age = np.full(nsec, -1, dtype=np.int32)
            proc_primary = np.full(nsec * fs, np.nan, dtype=np.float32)
            extra_proc: dict[str, tuple[np.ndarray, dict[str, Any]]] = {}
            for dsn in mn["channels"]:
                if dsn != "MagneticFields":
                    ea = dict(mn["ch_attrs"][dsn])
                    if dsn in subtracted_ds:
                        ea["MagNoiseSubtracted"] = True
                    extra_proc[dsn] = (np.full(nsec * fs, np.nan, dtype=np.float32), ea)

            for s in range(first_s, nsec):
                t_u = file_t0 + s
                h0 = (t_u // 3600) * 3600
                if reported_sanity[s]:
                    hour_active[int(h0)] = True
                else:
                    hour_active.setdefault(int(h0), False)
                gi = t_u - eff_t0
                is_ana = bool(analysis_grid[gi])
                analysis_sanity[s] = is_ana
                second_filter_age[s] = int(filter_age_grid[gi])
                s0, s1 = s * fs, (s + 1) * fs
                if is_ana:
                    blk_p = filt_grids["MagneticFields"][gi * fs : (gi + 1) * fs]
                    proc_primary[s0:s1] = blk_p.astype(np.float32, copy=False)
                    for dsn, (arr_out, _) in extra_proc.items():
                        arr_out[s0:s1] = filt_grids[dsn][gi * fs : (gi + 1) * fs].astype(np.float32, copy=False)
                    mean_v = float(np.mean(blk_p))
                    std_v = float(np.std(blk_p))
                else:
                    mean_v = float("nan")
                    std_v = float("nan")
                sec_buf.append(int(t_u))
                rep_buf.append(1 if reported_sanity[s] else 0)
                ana_buf.append(1 if is_ana else 0)
                has_buf.append(1)
                mean_buf.append(mean_v)
                std_buf.append(std_v)

            touched_hours = sorted({int(((file_t0 + s) // 3600) * 3600) for s in range(nsec)})
            hour_rows = [
                {
                    "station": station,
                    "method": "canberra_precalibrated",
                    "u": h,
                    "hour_utc": _fmt_utc_hour(h),
                    "status": "canberra_precalibrated",
                    "reason": "precalibrated_by_anu",
                }
                for h in touched_hours
            ]
            prim_attrs = dict(mn["ch_attrs"]["MagneticFields"])
            if "MagneticFields" in subtracted_ds:
                prim_attrs["MagNoiseSubtracted"] = True

            if cfg.write_minute_files:
                rel = src.relative_to(input_root_p)
                dst = output_root_p / rel
                try:
                    _write_output_minute_file_mode_b(
                        src_path=src,
                        dst_path=dst,
                        station=station,
                        cal_mode="canberra_precalibrated",
                        raw_mag_attrs=prim_attrs,
                        raw_sane_attrs=mn["sane_attrs"],
                        proc_signal=proc_primary,
                        reported_sanity=reported_sanity,
                        analysis_sanity=analysis_sanity,
                        second_cal_ok=second_cal_ok,
                        second_filter_age=second_filter_age,
                        hour_rows=hour_rows,
                        qc_blanked_s=0,
                        cfg=cfg,
                        extra_processed_channels=extra_proc,
                        extra_cal_attrs=extra_cal_attrs,
                    )
                    n_written += 1
                except Exception:
                    n_errors += 1
            n_minutes += 1

        if sec_buf:
            _station_analysis_append(
                st_h5,
                np.asarray(sec_buf, dtype=np.int64),
                np.asarray(rep_buf, dtype=np.uint8),
                np.asarray(ana_buf, dtype=np.uint8),
                np.asarray(has_buf, dtype=np.uint8),
                np.asarray(mean_buf, dtype=np.float32),
                np.asarray(std_buf, dtype=np.float32),
            )

    cal_path = output_root_p / "analysis" / "calibration" / f"{station}_calibration.json"
    _mkdir_parent(cal_path)
    status_counts = {"canberra_precalibrated": len(cal_records)}
    cal_payload = {
        "station": station,
        "pipeline": PIPELINE_NAME,
        "pipeline_version": PIPELINE_VERSION,
        "calibration_mode": "canberra_precalibrated",
        "species": sorted(all_species),
        "pulse_excision_s": [-int(cfg.canberra_pulse_excision_pre_s), int(cfg.canberra_pulse_excision_post_s)],
        "anti_image_lp_hz": cfg.canberra_anti_image_hz,
        "mag_subtract_chunks": mag_sub_chunks,
        "status_counts": status_counts,
        "hours": sorted(cal_records, key=lambda r: int(r["u"])),
    }
    cal_path.write_text(json.dumps(cal_payload, indent=1))

    hour_items = sorted(hour_active.items())
    hpath = output_root_p / "analysis" / "stations" / f"{station}_hourly.h5"
    _mkdir_parent(hpath)
    with h5py.File(hpath, "w") as hh:
        hh.attrs["station"] = station
        hh.create_dataset("hour_start_unix", data=np.asarray([k for k, _ in hour_items], dtype=np.int64))
        hh.create_dataset("hour_active", data=np.asarray([1 if v else 0 for _, v in hour_items], dtype=np.uint8))

    st_h5.close()
    return {
        "station": station,
        "ok": True,
        "calibration_mode": "canberra_precalibrated",
        "status_counts": status_counts,
        "minutes_seen": int(n_minutes),
        "minutes_written": int(n_written),
        "errors": int(n_errors),
        "analysis_1s_path": str(st_analysis_path),
        "analysis_hourly_path": str(hpath),
        "calibration_json_path": str(cal_path),
        "span_start_unix": int(start_unix),
        "span_end_unix_excl": int(end_unix_excl),
    }


def _process_station_worker(
    station: str,
    station_files_str: list[str],
    cal_records: list[dict[str, Any]],
    input_root: str,
    output_root: str,
    cfg_json: str,
) -> dict[str, Any]:
    """Stage 2+3 worker for one station: calibrate in memory, filter, write Mode B files and 1s analysis."""
    cfg = PreprocessSR6Config(**json.loads(cfg_json))
    input_root_p = Path(input_root)
    output_root_p = Path(output_root)
    station_files = [Path(p) for p in station_files_str]
    cal_mode = _station_cal_mode(station, cfg)
    if cal_mode == "canberra_precalibrated":
        return _process_canberra_station_worker(
            station, station_files, cal_records, input_root_p, output_root_p, cfg
        )
    fs = int(cfg.target_fs_hz)

    times_idx, paths_idx = _build_file_index(station_files, gps_utc_offset_s=cfg.gps_utc_offset_s)
    if not times_idx:
        return {"station": station, "ok": False, "reason": "no parseable files"}

    cal_by_hour: dict[int, dict[str, Any]] = {int(r["u"]): r for r in cal_records}

    start_unix = (min(times_idx) // 3600) * 3600
    end_unix_excl = ((max(times_idx) + 120 + 3599) // 3600) * 3600
    if end_unix_excl <= start_unix:
        end_unix_excl = start_unix + 3600

    mains = int(_infer_station_mains_hz(station, cfg))
    notch_hz = _station_notch_hz(station, mains, cfg)
    hp_sos, notch_sos = _build_filter_bank(float(fs), notch_hz, cfg)
    hp_zi = signal.sosfilt_zi(hp_sos)
    has_notch = notch_sos.shape[0] > 0
    notch_zi = signal.sosfilt_zi(notch_sos) if has_notch else None

    hp_state: np.ndarray | None = None
    notch_state: np.ndarray | None = None
    last_t_end: int | None = None
    filter_age_s = -1

    st_analysis_path = output_root_p / "analysis" / "stations" / f"{station}_1s.h5"
    st_h5 = _station_analysis_open(st_analysis_path, station, cfg)

    hour_active: dict[int, bool] = {}
    qc_summary_chunks: list[dict[str, Any]] = []
    written_files: set[Path] = set()
    n_minutes = 0
    n_written = 0
    n_errors = 0

    # Pre-sort all station files by approximate start time and process in 24-hour UTC chunks.
    chunk_step = max(1, int(cfg.chunk_hours)) * 3600
    buf_s = int(cfg.comag_buffer_s) if cal_mode == "padniuk" else 120

    # Keep small per-second buffers flushed at each chunk boundary.
    for chunk_t0 in range(start_unix, end_unix_excl, chunk_step):
        chunk_t1 = min(end_unix_excl, chunk_t0 + chunk_step)
        g0 = chunk_t0 - buf_s
        g1 = chunk_t1 + buf_s
        n_grid_s = int(g1 - g0)

        win_paths = _select_files_for_window(times_idx, paths_idx, g0, g1)
        if not win_paths:
            continue

        # Load raw files covering [g0, g1) once per chunk.
        loaded_eq: list[tuple[Path, RawMinute, int, int]] = []
        raw_eq_grid = np.full(n_grid_s * fs, np.nan, dtype=np.float64)
        present_grid = np.zeros(n_grid_s * fs, dtype=np.bool_)
        reported_sane_grid = np.zeros(n_grid_s, dtype=np.bool_)

        need_volts = cal_mode == "sos3s" and any(
            (cal_by_hour.get(u) or {}).get("status") == "calibrated_sos3s"
            for u in range(chunk_t0, chunk_t1, 3600)
        )
        raw_volts_grid = np.full(n_grid_s * fs, np.nan, dtype=np.float64) if need_volts else None

        for p in win_paths:
            try:
                mn = _read_raw_hdf5_minute(
                    p,
                    gps_utc_offset_s=cfg.gps_utc_offset_s,
                    target_fs_hz=fs,
                    apply_magfieldeq=True,
                )
            except Exception:
                if p not in written_files:
                    n_errors += 1
                continue
            file_t0 = int(math.floor(float(mn.t0_unix)))
            nsec = int(min(len(mn.sanity), len(mn.signal) // fs))
            if nsec <= 0:
                continue
            loaded_eq.append((p, mn, file_t0, nsec))

            # Place into chunk grid (earlier file wins on overlapping seconds).
            for s in range(nsec):
                ts = file_t0 + s
                if g0 <= ts < g1:
                    gi = ts - g0
                    sl = slice(gi * fs, (gi + 1) * fs)
                    if not present_grid[sl].any():
                        raw_eq_grid[sl] = mn.signal[s * fs : (s + 1) * fs]
                        present_grid[sl] = True
                        reported_sane_grid[gi] = bool(mn.sanity[s])

            if need_volts and raw_volts_grid is not None and (file_t0 + nsec > chunk_t0 and file_t0 < chunk_t1):
                try:
                    mn_v = _read_raw_hdf5_minute(
                        p,
                        gps_utc_offset_s=cfg.gps_utc_offset_s,
                        target_fs_hz=fs,
                        apply_magfieldeq=False,
                    )
                    for s in range(min(nsec, len(mn_v.signal) // fs)):
                        ts = file_t0 + s
                        if g0 <= ts < g1:
                            gi = ts - g0
                            sl = slice(gi * fs, (gi + 1) * fs)
                            if not np.isfinite(raw_volts_grid[sl]).any():
                                raw_volts_grid[sl] = mn_v.signal[s * fs : (s + 1) * fs]
                except Exception:
                    pass

        # Identify files belonging to this chunk (start inside [chunk_t0, chunk_t1), or before first chunk).
        chunk_files: list[tuple[Path, RawMinute, int, int]] = []
        for p, mn, file_t0, nsec in loaded_eq:
            if p in written_files:
                continue
            in_this_chunk = (chunk_t0 <= file_t0 < chunk_t1) or (chunk_t0 == start_unix and file_t0 < chunk_t0 and file_t0 + nsec > chunk_t0)
            if in_this_chunk:
                chunk_files.append((p, mn, file_t0, nsec))
        chunk_files.sort(key=lambda x: (x[2], str(x[0])))
        if not chunk_files:
            continue

        # Stage 2: Calibrate chunk in memory onto [chunk_t0, chunk_t1) (plus any leading seconds < chunk_t0).
        eff_t0 = min(chunk_t0, chunk_files[0][2])
        eff_t1 = max(chunk_t1, max(ft + ns for _, _, ft, ns in chunk_files))
        eff_nsec = int(eff_t1 - eff_t0)
        cal_grid = np.full(eff_nsec * fs, np.nan, dtype=np.float64)
        qc_blank_grid = np.zeros(eff_nsec, dtype=np.bool_)

        if cal_mode == "padniuk":
            rep_sub = reported_sane_grid[(chunk_t0 - g0) : (chunk_t1 - g0)]
            cal_c, qcb_c, qc_info = _run_comag_chunk_calibration_and_qc(
                chunk_t0=chunk_t0,
                chunk_t1=chunk_t1,
                g0=g0,
                g1=g1,
                raw_eq_grid=raw_eq_grid,
                present_grid=present_grid,
                reported_sane_chunk=rep_sub,
                cal_by_hour=cal_by_hour,
                hp_sos=hp_sos,
                notch_sos=notch_sos,
                fs=fs,
                cfg=cfg,
            )
            off = chunk_t0 - eff_t0
            if off > 0:
                u_prev = (eff_t0 // 3600) * 3600
                rec_prev = cal_by_hour.get(u_prev)
                st_prev = rec_prev.get("status", "no_pulse") if rec_prev else "no_pulse"
                if st_prev == "fallback_magfieldeq" or (st_prev == "no_pulse" and not cfg.blank_no_pulse_hours):
                    cal_grid[: off * fs] = raw_eq_grid[(eff_t0 - g0) * fs : (chunk_t0 - g0) * fs]
            cal_grid[off * fs : (off + (chunk_t1 - chunk_t0)) * fs] = cal_c
            qc_blank_grid[off : off + (chunk_t1 - chunk_t0)] = qcb_c
            qc_summary_chunks.append({"chunk_utc": _fmt_utc_hour(chunk_t0), **qc_info})
            # If the last file extends slightly past chunk_t1 into the next hour, fill those trailing seconds too.
            if eff_t1 > chunk_t1:
                u_next = chunk_t1
                rec_n = cal_by_hour.get(u_next)
                st_next = rec_n.get("status", "no_pulse") if rec_n else "no_pulse"
                if st_next == "calibrated_padniuk":
                    cal_tail, qcb_tail, _ = _run_comag_chunk_calibration_and_qc(
                        chunk_t0=u_next,
                        chunk_t1=u_next + 3600,
                        g0=g0,
                        g1=g1,
                        raw_eq_grid=raw_eq_grid,
                        present_grid=present_grid,
                        reported_sane_chunk=reported_sane_grid[(u_next - g0) : (u_next + 3600 - g0)],
                        cal_by_hour=cal_by_hour,
                        hp_sos=hp_sos,
                        notch_sos=notch_sos,
                        fs=fs,
                        cfg=cfg,
                    )
                    n_tail = eff_t1 - chunk_t1
                    t_off = chunk_t1 - eff_t0
                    cal_grid[t_off * fs : (t_off + n_tail) * fs] = cal_tail[: n_tail * fs]
                    qc_blank_grid[t_off : t_off + n_tail] = qcb_tail[:n_tail]
                elif st_next == "fallback_magfieldeq" or (
                    st_next == "no_pulse" and not cfg.blank_no_pulse_hours
                ):
                    n_tail = eff_t1 - chunk_t1
                    t_off = chunk_t1 - eff_t0
                    cal_grid[t_off * fs : (t_off + n_tail) * fs] = raw_eq_grid[
                        (chunk_t1 - g0) * fs : (chunk_t1 - g0 + n_tail) * fs
                    ]
        elif cal_mode == "sos3s":
            # Default to MagFieldEq everywhere, then overwrite calibrated_sos3s hours with deconvolved raw volts.
            for ts in range(eff_t0, eff_t1):
                if g0 <= ts < g1 and present_grid[(ts - g0) * fs : (ts - g0 + 1) * fs].all():
                    cal_grid[(ts - eff_t0) * fs : (ts - eff_t0 + 1) * fs] = raw_eq_grid[
                        (ts - g0) * fs : (ts - g0 + 1) * fs
                    ]
            u_lo = (eff_t0 // 3600) * 3600
            u_hi = ((eff_t1 + 3599) // 3600) * 3600
            for u in range(u_lo, u_hi, 3600):
                rec = cal_by_hour.get(u)
                if not rec or rec.get("status") != "calibrated_sos3s" or raw_volts_grid is None:
                    continue
                b0 = max(u, eff_t0, g0)
                b1 = min(u + 3600, eff_t1, g1)
                if b1 <= b0:
                    continue
                v_hour = raw_volts_grid[(b0 - g0) * fs : (b1 - g0) * fs]
                finite_idx = np.nonzero(np.isfinite(v_hour))[0]
                if finite_idx.size <= 1:
                    continue
                S_fn = _sos3s_shape_fn(rec["params"], rec["fit_band_hz"][1], float(cfg.sos3s_max_boost))
                C_signed = float(rec["C_signed_V_per_pT"])
                cal_h = np.full_like(v_hour, np.nan)
                for run in np.split(finite_idx, np.nonzero(np.diff(finite_idx) != 1)[0] + 1):
                    if len(run) > 1:
                        cal_h[run] = _deconvolve_sos3s(
                            v_hour[run], C_signed, S_fn, fs=fs, pad_s=int(cfg.sos3s_deconv_pad_s)
                        )
                cal_grid[(b0 - eff_t0) * fs : (b1 - eff_t0) * fs] = cal_h
        else:
            # magfieldeq_only
            for ts in range(eff_t0, eff_t1):
                if g0 <= ts < g1 and present_grid[(ts - g0) * fs : (ts - g0 + 1) * fs].all():
                    cal_grid[(ts - eff_t0) * fs : (ts - eff_t0 + 1) * fs] = raw_eq_grid[
                        (ts - g0) * fs : (ts - g0 + 1) * fs
                    ]

        # Stage 3: Stream-filter chunk files in strict time order and write Mode B output once.
        sec_buf: list[int] = []
        rep_buf: list[int] = []
        ana_buf: list[int] = []
        has_buf: list[int] = []
        mean_buf: list[float] = []
        std_buf: list[float] = []

        for src, mn, file_t0, nsec in chunk_files:
            written_files.add(src)
            first_s = 0
            if last_t_end is not None:
                if file_t0 > last_t_end:
                    hp_state = None
                    notch_state = None
                    filter_age_s = -1
                first_s = min(nsec, max(0, last_t_end - file_t0))
            last_t_end = max(last_t_end or 0, file_t0 + nsec)

            reported_sanity = np.zeros(nsec, dtype=np.bool_)
            analysis_sanity = np.zeros(nsec, dtype=np.bool_)
            second_cal_ok = np.zeros(nsec, dtype=np.bool_)
            second_filter_age = np.full(nsec, -1, dtype=np.int32)
            proc_signal = np.full(nsec * fs, np.nan, dtype=np.float32)
            file_qc_blanked = 0

            touched_hours = sorted({int(((file_t0 + s) // 3600) * 3600) for s in range(nsec)})
            hour_rows = [
                cal_by_hour.get(
                    h,
                    {
                        "station": station,
                        "method": cal_mode,
                        "u": h,
                        "hour_utc": _fmt_utc_hour(h),
                        "status": "no_pulse" if cal_mode in ("sos3s", "padniuk") else "magfieldeq_only",
                        "reason": "outside_fit_span" if cal_mode in ("sos3s", "padniuk") else "uncalibrated_station",
                    },
                )
                for h in touched_hours
            ]

            for s in range(nsec):
                t_u = file_t0 + s
                h0 = (t_u // 3600) * 3600
                rec_h = cal_by_hour.get(h0)
                st_h = rec_h["status"] if rec_h else ("no_pulse" if cal_mode in ("sos3s", "padniuk") else "magfieldeq_only")
                is_reported = bool(mn.sanity[s])
                reported_sanity[s] = is_reported
                second_cal_ok[s] = st_h in ("calibrated_sos3s", "calibrated_padniuk")

                if s < first_s:
                    continue

                if is_reported:
                    hour_active[int(h0)] = True
                else:
                    hour_active.setdefault(int(h0), False)

                is_excised = _is_excision_second(t_u, cal_mode, cfg)
                is_no_pulse = bool(cfg.blank_no_pulse_hours and (st_h == "no_pulse") and (cal_mode in ("sos3s", "padniuk")))
                is_qc_blank = bool(qc_blank_grid[t_u - eff_t0]) if (eff_t0 <= t_u < eff_t1) else False
                if is_qc_blank and is_reported and not is_excised and not is_no_pulse:
                    file_qc_blanked += 1

                ci = t_u - eff_t0
                raw_block = cal_grid[ci * fs : (ci + 1) * fs] if (0 <= ci < eff_nsec) else np.full(fs, np.nan)
                finite_block = bool(raw_block.size == fs and np.isfinite(raw_block).all())

                is_analysis = bool(is_reported and not is_excised and not is_no_pulse and not is_qc_blank and finite_block)
                analysis_sanity[s] = is_analysis

                s0, s1 = s * fs, (s + 1) * fs
                if is_analysis:
                    if hp_state is None:
                        hp_state = hp_zi * raw_block[0]
                    f_hp, hp_state = signal.sosfilt(hp_sos, raw_block, zi=hp_state)
                    if has_notch:
                        if notch_state is None:
                            notch_state = notch_zi * f_hp[0]
                        f_blk, notch_state = signal.sosfilt(notch_sos, f_hp, zi=notch_state)
                    else:
                        f_blk = f_hp
                    proc_signal[s0:s1] = f_blk.astype(np.float32, copy=False)
                    filter_age_s += 1
                    second_filter_age[s] = filter_age_s
                    mean_v = float(np.mean(f_blk))
                    std_v = float(np.std(f_blk))
                else:
                    hp_state = None
                    notch_state = None
                    filter_age_s = -1
                    proc_signal[s0:s1] = np.nan
                    mean_v = float("nan")
                    std_v = float("nan")

                sec_buf.append(int(t_u))
                rep_buf.append(1 if is_reported else 0)
                ana_buf.append(1 if is_analysis else 0)
                has_buf.append(1)
                mean_buf.append(mean_v)
                std_buf.append(std_v)

            if cfg.write_minute_files:
                rel = src.relative_to(input_root_p)
                dst = output_root_p / rel
                try:
                    _write_output_minute_file_mode_b(
                        src_path=src,
                        dst_path=dst,
                        station=station,
                        cal_mode=cal_mode,
                        raw_mag_attrs=mn.raw_mag_attrs,
                        raw_sane_attrs=mn.raw_sane_attrs,
                        proc_signal=proc_signal,
                        reported_sanity=reported_sanity,
                        analysis_sanity=analysis_sanity,
                        second_cal_ok=second_cal_ok,
                        second_filter_age=second_filter_age,
                        hour_rows=hour_rows,
                        qc_blanked_s=file_qc_blanked,
                        cfg=cfg,
                    )
                    n_written += 1
                except Exception:
                    n_errors += 1
            n_minutes += 1

        if sec_buf:
            _station_analysis_append(
                st_h5,
                np.asarray(sec_buf, dtype=np.int64),
                np.asarray(rep_buf, dtype=np.uint8),
                np.asarray(ana_buf, dtype=np.uint8),
                np.asarray(has_buf, dtype=np.uint8),
                np.asarray(mean_buf, dtype=np.float32),
                np.asarray(std_buf, dtype=np.float32),
            )

    # Save unified per-station calibration JSON summary.
    cal_path = output_root_p / "analysis" / "calibration" / f"{station}_calibration.json"
    _mkdir_parent(cal_path)
    status_counts: dict[str, int] = {}
    for r in cal_records:
        st_k = str(r.get("status", "unknown"))
        status_counts[st_k] = status_counts.get(st_k, 0) + 1
    cal_payload = {
        "station": station,
        "pipeline": PIPELINE_NAME,
        "pipeline_version": PIPELINE_VERSION,
        "calibration_mode": cal_mode if cal_mode != "padniuk" else "padniuk_exotic",
        "comag_coupling": str(cfg.comag_coupling) if cal_mode == "padniuk" else None,
        "status_counts": status_counts,
        "comag_qc_chunks": qc_summary_chunks if cal_mode == "padniuk" else [],
        "hours": sorted(cal_records, key=lambda r: int(r["u"])),
    }
    cal_path.write_text(json.dumps(cal_payload, indent=1))

    # Hourly activity file.
    hour_items = sorted(hour_active.items())
    hpath = output_root_p / "analysis" / "stations" / f"{station}_hourly.h5"
    _mkdir_parent(hpath)
    with h5py.File(hpath, "w") as hh:
        hh.attrs["station"] = station
        hh.create_dataset("hour_start_unix", data=np.asarray([k for k, _ in hour_items], dtype=np.int64))
        hh.create_dataset("hour_active", data=np.asarray([1 if v else 0 for _, v in hour_items], dtype=np.uint8))

    st_h5.close()
    return {
        "station": station,
        "ok": True,
        "calibration_mode": cal_mode,
        "status_counts": status_counts,
        "minutes_seen": int(n_minutes),
        "minutes_written": int(n_written),
        "errors": int(n_errors),
        "analysis_1s_path": str(st_analysis_path),
        "analysis_hourly_path": str(hpath),
        "calibration_json_path": str(cal_path),
        "span_start_unix": int(start_unix),
        "span_end_unix_excl": int(end_unix_excl),
    }


# =============================================================================
# Greg's verbatim SR6 network sensitivity chain (30-min pieces + getMin2Norm)
# =============================================================================

def _rot_vect_simple(vect: list[float], axis: int, angle: float) -> list[float]:
    rot = [[0.0] * 3 for _ in range(3)]
    c, s = float(np.cos(angle)), float(np.sin(angle))
    rot[axis][axis] = 1.0
    rot[(axis + 1) % 3][(axis + 1) % 3] = c
    rot[(axis + 2) % 3][(axis + 2) % 3] = c
    rot[(axis + 2) % 3][(axis + 1) % 3] = s
    rot[(axis + 1) % 3][(axis + 2) % 3] = -s
    return [sum(rot[i][j] * vect[j] for j in range(3)) for i in range(3)]


def _earth_cartesian_dir(alt: float, az: float, lon: float, lat: float) -> list[float]:
    phi = np.pi / 2.0 - alt
    theta = np.pi - az
    direct = [float(np.cos(theta) * np.sin(phi)), float(np.sin(theta) * np.sin(phi)), float(np.cos(phi))]
    direct = _rot_vect_simple(direct, 1, np.pi / 2.0 - lat)
    direct = _rot_vect_simple(direct, 2, lon)
    return direct


def _reference_dir_dict() -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for st, g in SR6_REFERENCE_GEOMETRY.items():
        out[st] = _earth_cartesian_dir(
            math.radians(g["alt"]), math.radians(g["az"]), math.radians(g["lon"]), math.radians(g["lat"])
        )
    return out


def _get_min_2norm(mat: list[list[float]]) -> tuple[float, np.ndarray]:
    arr = np.asarray(mat, dtype=np.float64)
    mat2 = arr.T @ arr
    evals, evects = np.linalg.eigh(mat2)
    i_min = int(np.argmin(evals))
    val = float(max(0.0, evals[i_min])) ** 0.5
    return val, evects[:, i_min]


def _greg_refine_times(
    segments: dict[str, list[list[float]]],
    sens_uncert: dict[str, list[float]],
) -> tuple[list[list[float]], list[dict[str, float]]]:
    """Greg Lukasiewicz's refineTimes: split overlapping station intervals into atomic pieces."""
    all_pts = sorted(set.union(*(set(np.asarray(segments[st], dtype=np.float64).ravel().tolist()) for st in segments)))
    if len(all_pts) < 2:
        return [], []
    ref_segs = [[all_pts[i - 1], all_pts[i]] for i in range(1, len(all_pts))]
    seg_idx = {st: len(segments[st]) - 1 for st in segments}
    ref_uncert: list[dict[str, float]] = [{} for _ in ref_segs]
    keep_segs: list[list[float]] = []
    keep_unc: list[dict[str, float]] = []

    for seg_i in range(len(ref_segs) - 1, -1, -1):
        a, b = ref_segs[seg_i]
        u_map: dict[str, float] = {}
        for st in segments:
            while seg_idx[st] >= 0 and segments[st][seg_idx[st]][0] >= b:
                seg_idx[st] -= 1
            if seg_idx[st] >= 0 and segments[st][seg_idx[st]][1] > a and segments[st][seg_idx[st]][0] <= a:
                u_map[st] = float(sens_uncert[st][seg_idx[st]])
        if u_map:
            ref_uncert[seg_i] = u_map
            keep_segs.append(ref_segs[seg_i])
            keep_unc.append(u_map)
    keep_segs.reverse()
    keep_unc.reverse()
    return keep_segs, keep_unc


def _greg_overall_sensitivity(
    noises: list[dict[str, float]],
    dir_dict: dict[str, list[float]],
) -> np.ndarray:
    out = np.full(len(noises), np.nan, dtype=np.float64)
    for i, u_map in enumerate(noises):
        if not u_map:
            continue
        amat = [[v / u_map[st] for v in dir_dict[st]] for st in u_map if st in dir_dict]
        if not amat:
            continue
        try:
            smin, _ = _get_min_2norm(amat)
            out[i] = float("inf") if smin <= 0.0 else (1.0 / smin)
        except np.linalg.LinAlgError:
            pass
    return out


def _greg_calc_roll_avg(
    xranges: list[list[float]],
    ydata: np.ndarray,
    roll_time: float,
    npts_roll: int,
    ypow: float,
    ignore_nan: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    if not xranges or npts_roll <= 1:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    span = xranges[-1][1] - xranges[0][0]
    if span <= roll_time:
        return np.array([0.5 * (xranges[0][0] + xranges[-1][1])]), np.array([float(np.nanmedian(ydata))])

    roll_x = np.linspace(xranges[0][0] + roll_time / 2.0, xranges[-1][1] - roll_time / 2.0, npts_roll)
    roll_y = np.zeros_like(roll_x)
    n_xr = len(xranges)

    for i in range(len(roll_y)):
        lo_w = roll_x[i] - roll_time / 2.0
        hi_w = roll_x[i] + roll_time / 2.0
        s_pos, e_pos = 0, n_xr
        while s_pos + 1 < e_pos:
            m_pos = (s_pos + e_pos) // 2
            if xranges[m_pos][0] <= lo_w:
                s_pos = m_pos
            else:
                e_pos = m_pos
        ti = s_pos
        if xranges[ti][1] > lo_w and not (ignore_nan and np.isnan(ydata[ti])):
            val = float(ydata[ti])
            if np.isfinite(val) or ypow < 0:
                roll_y[i] += (val ** ypow) * (min(xranges[ti][1], hi_w) - lo_w)
        ti += 1
        while ti < n_xr and xranges[ti][1] < hi_w:
            if not (ignore_nan and np.isnan(ydata[ti])):
                val = float(ydata[ti])
                if np.isfinite(val) or ypow < 0:
                    roll_y[i] += (val ** ypow) * (xranges[ti][1] - xranges[ti][0])
            ti += 1
        if ti < n_xr and xranges[ti][0] < hi_w and not (ignore_nan and np.isnan(ydata[ti])):
            val = float(ydata[ti])
            if np.isfinite(val) or ypow < 0:
                roll_y[i] += (val ** ypow) * (hi_w - xranges[ti][0])
        if ypow > 0 or roll_y[i] > 0.0:
            roll_y[i] = (roll_y[i] / roll_time) ** (1.0 / ypow)
        else:
            roll_y[i] = np.nan
    return roll_x, roll_y


def _mask_runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]


def _station_greg_pieces(path: Path, gps_utc_offset_s: int) -> tuple[list[list[float]], list[float]]:
    """Compute Greg-style 30-min piece intervals and 1s-mean sigmas from <station>_1s.h5."""
    with h5py.File(path, "r") as f:
        t = f["sec_start_unix"][:].astype(np.int64)
        rep = f["reported_sane"][:].astype(bool)
        ana = f["analysis_sane"][:].astype(bool)
        m = f["mean_pT_1s"][:].astype(np.float64)
    if t.size == 0:
        return [], []
    gap = np.concatenate([[True], np.diff(t) != 1])
    use = ana & np.isfinite(m)
    starts = use & (gap | ~np.concatenate([[False], use[:-1]]))
    settle = np.zeros_like(use)
    for a in np.nonzero(starts)[0]:
        settle[a : a + GREG_SETTLE_S] = True
    use &= ~settle

    T_out: list[list[float]] = []
    N_out: list[float] = []
    r0, r1 = _mask_runs(rep)
    for a, b in zip(r0, r1):
        cuts = [int(a)] + [int(i) for i in (np.nonzero(gap[a + 1 : b])[0] + a + 1)] + [int(b)]
        for c0, c1 in zip(cuts[:-1], cuts[1:]):
            n_pieces = int(math.ceil((c1 - c0) / float(GREG_PIECE_S)))
            for k in range(n_pieces):
                p0 = c0 + k * (c1 - c0) // n_pieces
                p1 = c0 + (k + 1) * (c1 - c0) // n_pieces
                sel = use[p0:p1]
                if sel.sum() > 1:
                    sigma = float(np.std(m[p0:p1][sel]))
                    if sigma > SR6_SUSPICIOUSLY_LOW_NOISE_PT:
                        T_out.append([
                            float(t[p0]) + gps_utc_offset_s - PKL_TO_LABEL_S,
                            float(t[p1 - 1] + 1) + gps_utc_offset_s - PKL_TO_LABEL_S,
                        ])
                        N_out.append(sigma)
    return T_out, N_out


def _compute_network_products(output_root: Path, cfg: PreprocessSR6Config) -> Path:
    """Compute Greg-chain network sensitivity and 1s concurrency into analysis/network_sensitivity_sr6.h5."""
    stations_dir = output_root / "analysis" / "stations"
    st_paths = sorted(stations_dir.glob("*_1s.h5"))
    dir_dict = _reference_dir_dict()

    T_map: dict[str, list[list[float]]] = {}
    N_map: dict[str, list[float]] = {}
    raw_conc: dict[int, int] = {}
    proc_conc: dict[int, int] = {}

    for p in st_paths:
        st = p.name[:-6]
        t_st, n_st = _station_greg_pieces(p, int(cfg.gps_utc_offset_s))
        if t_st and st in dir_dict:
            T_map[st] = t_st
            N_map[st] = n_st
        with h5py.File(p, "r") as f:
            sec = f["sec_start_unix"][:].astype(np.int64)
            rep = f["reported_sane"][:].astype(bool)
            ana = f["analysis_sane"][:].astype(bool)
        for u in sec[rep]:
            iu = int(u)
            raw_conc[iu] = raw_conc.get(iu, 0) + 1
        for u in sec[ana]:
            iu = int(u)
            proc_conc[iu] = proc_conc.get(iu, 0) + 1

    if T_map:
        times_list, noises = _greg_refine_times(T_map, N_map)
        sens = _greg_overall_sensitivity(noises, dir_dict)
        nact = np.asarray([len(n) for n in noises], dtype=np.int32)
        times_arr = np.asarray(times_list, dtype=np.float64)
        span = float(times_arr[-1, 1] - times_arr[0, 0]) if times_arr.size else 0.0
        npts = max(2, int(10.0 * span / SR6_SENS_ROLL_TIME_S)) if span > SR6_SENS_ROLL_TIME_S else 2
        rx, ry = _greg_calc_roll_avg(times_list, sens, SR6_SENS_ROLL_TIME_S, npts, -1.0, ignore_nan=True)
        _, rn = _greg_calc_roll_avg(times_list, nact.astype(np.float64), SR6_SENS_ROLL_TIME_S, npts, 1.0, ignore_nan=True)
    else:
        times_arr = np.zeros((0, 2), dtype=np.float64)
        sens = np.zeros((0,), dtype=np.float64)
        nact = np.zeros((0,), dtype=np.int32)
        rx = np.zeros((0,), dtype=np.float64)
        ry = np.zeros((0,), dtype=np.float64)
        rn = np.zeros((0,), dtype=np.float64)

    net_path = output_root / "analysis" / "network_sensitivity_sr6.h5"
    _mkdir_parent(net_path)
    with h5py.File(net_path, "w") as h5:
        h5.attrs["pipeline"] = PIPELINE_NAME
        h5.attrs["pipeline_version"] = PIPELINE_VERSION
        h5.attrs["method"] = "greg_30min_getMin2Norm"
        h5.attrs["gps_utc_offset_s"] = int(cfg.gps_utc_offset_s)
        h5.attrs["pkl_to_label_s"] = int(PKL_TO_LABEL_S)
        h5.create_dataset("greg_times", data=times_arr)
        h5.create_dataset("greg_sens", data=sens)
        h5.create_dataset("greg_nact", data=nact)
        h5.create_dataset("greg_roll_x", data=rx)
        h5.create_dataset("greg_roll_y", data=ry)
        h5.create_dataset("greg_roll_n", data=rn)

        raw_ts = np.asarray(sorted(raw_conc.keys()), dtype=np.int64)
        raw_c = np.asarray([raw_conc[int(u)] for u in raw_ts], dtype=np.int16)
        proc_ts = np.asarray(sorted(proc_conc.keys()), dtype=np.int64)
        proc_c = np.asarray([proc_conc[int(u)] for u in proc_ts], dtype=np.int16)
        h5.create_dataset("concurrency_raw_ts_unix", data=raw_ts)
        h5.create_dataset("concurrency_raw", data=raw_c)
        h5.create_dataset("concurrency_processed_ts_unix", data=proc_ts)
        h5.create_dataset("concurrency_processed", data=proc_c)

    return net_path


# =============================================================================
# Plots: activity maps, concurrency pies, and Greg-style network sensitivity
# =============================================================================

def _extract_sanity_segments(sec: np.ndarray, mask: np.ndarray, min_len_s: int) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    if sec.size == 0:
        return [], []
    gap = np.concatenate([[True], np.diff(sec) != 1])
    good_segs: list[tuple[int, int]] = []
    bad_segs: list[tuple[int, int]] = []
    for want, target in ((True, good_segs), (False, bad_segs)):
        m = mask == want
        r0, r1 = _mask_runs(m)
        for a, b in zip(r0, r1):
            cuts = [int(a)] + [int(i) for i in (np.nonzero(gap[a + 1 : b])[0] + a + 1)] + [int(b)]
            for c0, c1 in zip(cuts[:-1], cuts[1:]):
                dur = int(sec[c1 - 1] - sec[c0] + 1)
                if dur >= min_len_s:
                    target.append((int(sec[c0]), int(sec[c1 - 1] + 1)))
    return good_segs, bad_segs


def _make_plots(output_root: Path, cfg: PreprocessSR6Config) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection, PatchCollection
    from matplotlib.patches import Rectangle

    plots_dir = output_root / "analysis" / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    stations_dir = output_root / "analysis" / "stations"
    st_paths = sorted(stations_dir.glob("*_1s.h5"))
    st_names = _ordered_station_names([p.name[:-6] for p in st_paths], cfg)
    path_by_st = {p.name[:-6]: p for p in st_paths}

    # 1. Activity maps (reported and processed)
    for col, fname, title in (
        ("reported_sane", "activity_map_sr6.png", "SR6 station activity (reported sanity)"),
        ("analysis_sane", "activity_map_sr6_processed.png", "SR6 station activity (analysis sanity)"),
    ):
        fig, ax = plt.subplots(figsize=(9.0, max(3.0, 0.45 * max(1, len(st_names)))), dpi=180)
        good_patches: list[Rectangle] = []
        bad_patches: list[Rectangle] = []
        all_t: list[int] = []
        for idx, st in enumerate(st_names):
            with h5py.File(path_by_st[st], "r") as f:
                sec = f["sec_start_unix"][:].astype(np.int64)
                msk = f[col][:].astype(bool)
            if sec.size:
                all_t.extend([int(sec[0]), int(sec[-1])])
            min_seg = SR6_ACTIVITY_MIN_SEGMENT_S if (all_t and max(all_t) - min(all_t) > 3 * 86400) else 60
            g_segs, b_segs = _extract_sanity_segments(sec, msk, min_seg)
            for a, b in g_segs:
                x0 = mdates.date2num(datetime.fromtimestamp(a, timezone.utc))
                x1 = mdates.date2num(datetime.fromtimestamp(b, timezone.utc))
                good_patches.append(Rectangle((x0, idx - 0.38), x1 - x0, 0.76))
            for a, b in b_segs:
                x0 = mdates.date2num(datetime.fromtimestamp(a, timezone.utc))
                x1 = mdates.date2num(datetime.fromtimestamp(b, timezone.utc))
                bad_patches.append(Rectangle((x0, idx - 0.38), x1 - x0, 0.76))
        if good_patches:
            ax.add_collection(PatchCollection(good_patches, facecolor="#2ca02c", edgecolor="none"))
        if bad_patches:
            ax.add_collection(PatchCollection(bad_patches, facecolor="#d62728", edgecolor="none"))
        ax.set_yticks(range(len(st_names)))
        ax.set_yticklabels(st_names, fontsize=8)
        ax.set_ylim(-0.6, max(0.6, len(st_names) - 0.4))
        if all_t:
            t_lo, t_hi = min(all_t), max(all_t)
            if t_hi - t_lo > 120 * 86400:
                t_lo = max(t_lo, SR6_WIKI_PLOT_START_UNIX)
                t_hi = min(t_hi, SR6_WIKI_PLOT_END_EXCL_UNIX)
            ax.set_xlim(
                mdates.date2num(datetime.fromtimestamp(t_lo, timezone.utc)),
                mdates.date2num(datetime.fromtimestamp(max(t_hi, t_lo + 60), timezone.utc)),
            )
        ax.xaxis_date()
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        ax.grid(True, axis="x", alpha=0.35)
        ax.set_title(title, fontsize=9)
        fig.tight_layout()
        fig.savefig(plots_dir / fname)
        plt.close(fig)

    # 2. Concurrency pies & Greg-style network sensitivity
    net_path = output_root / "analysis" / "network_sensitivity_sr6.h5"
    if not net_path.exists():
        return
    with h5py.File(net_path, "r") as h5:
        for ds_name, fname, title in (
            ("concurrency_raw", "concurrency_pie_1s_raw.png", "SR6 1 s concurrency (reported sanity)"),
            ("concurrency_processed", "concurrency_pie_1s_processed.png", "SR6 1 s concurrency (analysis sanity)"),
        ):
            vals = h5[ds_name][:]
            if vals.size == 0:
                continue
            uniq, cnts = np.unique(vals, return_counts=True)
            fig, ax = plt.subplots(figsize=(5.5, 4.5), dpi=180)
            ax.pie(cnts, labels=[f"{int(u)} st" for u in uniq], autopct="%1.1f%%", textprops={"fontsize": 8})
            ax.set_title(title, fontsize=9)
            fig.tight_layout()
            fig.savefig(plots_dir / fname)
            plt.close(fig)

        times = h5["greg_times"][:]
        sens = h5["greg_sens"][:]
        nact = h5["greg_nact"][:]
        rx = h5["greg_roll_x"][:]
        ry = h5["greg_roll_y"][:]
        rn = h5["greg_roll_n"][:]

    if times.size > 0 and nact.size > 0:
        gps_to_unix = PKL_TO_LABEL_S - int(cfg.gps_utc_offset_s)

        def to_dt(g_arr: np.ndarray) -> list[datetime]:
            return [datetime.fromtimestamp(float(g) + gps_to_unix, timezone.utc) for g in np.atleast_1d(g_arr)]

        cmap = matplotlib.colormaps["CMRmap_r"]
        mx = max(1, int(nact.max()))
        cols = [cmap(cmap.N * i // mx) for i in range(mx + 1)]

        fig = plt.figure(figsize=(7.5, 4.2), dpi=200)
        gs = plt.GridSpec(2, 1, fig, height_ratios=[1, 2])
        ax = fig.add_subplot(gs[1])
        for a in np.unique(nact):
            m = (nact == a) & (times[:, 0] < times[:, 1])
            if np.any(m):
                ax.hlines(sens[m], to_dt(times[m, 0]), to_dt(times[m, 1]), colors=[cols[int(a)]], linewidths=3)
        if rx.size >= 2:
            xs = mdates.date2num(to_dt(rx))
            pts = np.array([xs, ry]).T.reshape(-1, 1, 2)
            lc = LineCollection(np.concatenate([pts[:-1], pts[1:]], axis=1), cmap=cmap, norm=plt.Normalize(0, mx))
            lc.set_array(np.asarray(rn[1:]))
            ax.add_collection(lc)
        ax.set_yscale("log")
        ax.set_ylim(1e-2, 3e4)
        ax.set_ylabel("Sensitivity (pT)")
        ax.set_xlim(to_dt(times[0, 0])[0], to_dt(times[-1, 1])[0])
        ax.grid(True, which="major")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b %H:%M" if (times[-1, 1] - times[0, 0]) < 5 * 86400 else "%d %b"))
        ax.tick_params(axis="x", rotation=35, labelsize=7)

        axn = fig.add_subplot(gs[0], sharex=ax)
        if rx.size >= 2:
            axn.plot(to_dt(rx), rn)
        else:
            axn.hlines(nact, to_dt(times[:, 0]), to_dt(times[:, 1]))
        axn.set_ylabel("# active")
        axn.grid(True)
        axn.tick_params(labelbottom=False)
        axn.set_title(f"SR6 network sensitivity (Greg chain, comag={cfg.comag_coupling})", fontsize=8)
        fig.tight_layout()
        fig.savefig(plots_dir / "network_sensitivity_sr6.png")
        plt.close(fig)


# =============================================================================
# CLI and orchestration
# =============================================================================

def _parse_args(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Official GNOME Science Run 6 (SR6) raw-HDF5 preprocessor (sos3s + Padniuk).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--input", type=str, default=None, help="Input directory containing raw minute HDF5 files.")
    ap.add_argument("--output", type=str, default=None, help="Output directory (default: Pre-Processed_<input_name>).")
    ap.add_argument("--config", type=str, default=None, help="Optional JSON file overriding PreprocessSR6Config fields.")
    ap.add_argument("--workers", type=int, default=0, help="Worker processes (0 = all available CPU cores).")
    ap.add_argument("--stations", type=str, default=None, help="Optional comma-separated station subset to process.")
    ap.add_argument(
        "--calibration",
        choices=("auto", "none"),
        default=None,
        help="Calibration mode: 'auto' (sos3s + Padniuk) or 'none' (MagFieldEq only).",
    )
    ap.add_argument(
        "--comag-coupling",
        choices=("proton", "neutron"),
        default=None,
        help="Exotic coupling stored in root MagneticFields for comagnetometers (default: proton).",
    )
    ap.add_argument("--no-plots", action="store_true", help="Skip generating PNG plots.")
    ap.add_argument("--no-minute-files", action="store_true", help="Write only analysis/ outputs (skip Mode B minute HDF5s).")
    ap.add_argument("--network-only", action="store_true", help="Recompute network_sensitivity_sr6.h5 and plots from existing analysis/stations/.")
    ap.add_argument("--plots-only", action="store_true", help="Regenerate plots from existing analysis/ outputs.")
    return ap.parse_args(argv)


def main(argv: list[str]) -> int:
    t_all = time.time()
    args = _parse_args(argv)
    scratch = _make_runtime_scratch()
    try:
        cfg_dict = asdict(PreprocessSR6Config())
        if args.config:
            user_cfg = json.loads(Path(args.config).read_text())
            for k, v in user_cfg.items():
                if k not in cfg_dict:
                    raise ValueError(f"Unknown config key: {k!r}")
                cfg_dict[k] = v
        if args.calibration is not None:
            cfg_dict["calibration_mode"] = args.calibration
        if args.comag_coupling is not None:
            cfg_dict["comag_coupling"] = args.comag_coupling
        if args.no_minute_files:
            cfg_dict["write_minute_files"] = False
        cfg = PreprocessSR6Config(**cfg_dict)

        if args.plots_only or args.network_only:
            if not args.output:
                raise SystemExit("--output is required with --plots-only or --network-only")
            out_root = Path(args.output).resolve()
            if args.network_only:
                _compute_network_products(out_root, cfg)
            if not args.no_plots:
                _make_plots(out_root, cfg)
            print(f"Done in {time.time() - t_all:.1f}s -> {out_root}")
            return 0

        if not args.input:
            raise SystemExit("--input is required")
        in_root = Path(args.input).resolve()
        if not in_root.is_dir():
            raise SystemExit(f"Input directory not found: {in_root}")
        out_root = Path(args.output).resolve() if args.output else (in_root.parent / f"Pre-Processed_{in_root.name}")

        workers = int(args.workers) if int(args.workers) > 0 else max(1, os.cpu_count() or 1)
        all_files = _iter_raw_hdf5_files(in_root)
        if not all_files:
            raise SystemExit(f"No .hdf5/.h5 files found under {in_root}")

        by_station: dict[str, list[Path]] = {}
        for p in all_files:
            st = _extract_station_name(in_root, p)
            by_station.setdefault(st, []).append(p)

        if args.stations:
            wanted = {s.strip() for s in args.stations.split(",") if s.strip()}
            by_station = {st: fs for st, fs in by_station.items() if st in wanted}
            if not by_station:
                raise SystemExit(f"None of --stations={args.stations!r} found under {in_root}")

        stations = _ordered_station_names(list(by_station.keys()), cfg)
        print(
            f"[{PIPELINE_NAME} v{PIPELINE_VERSION}] stations={len(stations)} "
            f"calibration={cfg.calibration_mode} comag_coupling={cfg.comag_coupling} workers={workers}",
            flush=True,
        )

        if cfg.write_minute_files:
            _mirror_tree_and_copy_non_hdf5_files(input_root=in_root, output_root=out_root)
        else:
            out_root.mkdir(parents=True, exist_ok=True)

        cfg_json = json.dumps(asdict(cfg))

        # ------------------------------------------------------------------
        # Stage 1: Per-hour pulse fitting across ALL stations in parallel
        # ------------------------------------------------------------------
        fit_jobs: list[tuple[str, str, int, list[str], str]] = []
        cal_records_by_station: dict[str, list[dict[str, Any]]] = {st: [] for st in stations}

        for st in stations:
            cal_mode = _station_cal_mode(st, cfg)
            times_idx, paths_idx = _build_file_index(by_station[st], gps_utc_offset_s=cfg.gps_utc_offset_s)
            if not times_idx:
                continue
            u_start = (min(times_idx) // 3600) * 3600
            u_end = ((max(times_idx) + 120 + 3599) // 3600) * 3600
            for u in range(u_start, u_end, 3600):
                if cal_mode in ("magfieldeq_only", "canberra_precalibrated"):
                    cal_records_by_station[st].append({
                        "station": st,
                        "method": cal_mode,
                        "u": int(u),
                        "hour_utc": _fmt_utc_hour(u),
                        "status": cal_mode,
                        "reason": "precalibrated_by_anu" if cal_mode == "canberra_precalibrated" else "uncalibrated_station",
                    })
                else:
                    win_p = _select_files_for_window(times_idx, paths_idx, u - 60, u + 60)
                    fit_jobs.append((st, cal_mode, int(u), [str(p) for p in win_p], cfg_json))

        if fit_jobs:
            print(f"Stage 1/3: fitting {len(fit_jobs)} hourly pulses across {min(workers, len(fit_jobs))} workers...", flush=True)
            if workers == 1 or len(fit_jobs) == 1:
                for job in tqdm(fit_jobs, desc="Stage 1/3 pulse fits", unit="hr"):
                    rec = _fit_hour_worker(job)
                    cal_records_by_station[rec["station"]].append(rec)
            else:
                with ProcessPoolExecutor(max_workers=min(workers, len(fit_jobs))) as ex:
                    for rec in tqdm(ex.map(_fit_hour_worker, fit_jobs, chunksize=1), total=len(fit_jobs), desc="Stage 1/3 pulse fits", unit="hr"):
                        cal_records_by_station[rec["station"]].append(rec)
        else:
            print("Stage 1/3: no pulse fits needed (magfieldeq_only).", flush=True)

        for st in stations:
            cal_records_by_station[st] = _apply_pulse_cadence_inheritance(st, cal_records_by_station[st], cfg)

        # ------------------------------------------------------------------
        # Stage 2+3: Station calibration, in-memory QC, filtering & writing
        # ------------------------------------------------------------------
        print(f"Stage 2-3/3: calibrating, filtering, and writing {len(stations)} station(s)...", flush=True)
        st_args = [
            (st, [str(p) for p in by_station[st]], cal_records_by_station[st], str(in_root), str(out_root), cfg_json)
            for st in stations
        ]
        summaries: list[dict[str, Any]] = []
        if workers == 1 or len(st_args) == 1:
            for sa in st_args:
                res = _process_station_worker(*sa)
                summaries.append(res)
                print(
                    f"  {res['station']:12s} mode={res.get('calibration_mode')} "
                    f"written={res.get('minutes_written')}/{res.get('minutes_seen')} "
                    f"hours={res.get('status_counts')}",
                    flush=True,
                )
        else:
            with ProcessPoolExecutor(max_workers=min(workers, len(st_args))) as ex:
                futs = [ex.submit(_process_station_worker, *sa) for sa in st_args]
                for fut in futs:
                    res = fut.result()
                    summaries.append(res)
                    print(
                        f"  {res['station']:12s} mode={res.get('calibration_mode')} "
                        f"written={res.get('minutes_written')}/{res.get('minutes_seen')} "
                        f"hours={res.get('status_counts')}",
                        flush=True,
                    )

        # Network sensitivity and plots
        net_path = _compute_network_products(out_root, cfg)
        if not args.no_plots:
            _make_plots(out_root, cfg)

        run_summary = {
            "pipeline": PIPELINE_NAME,
            "pipeline_version": PIPELINE_VERSION,
            "input": str(in_root),
            "output": str(out_root),
            "calibration_mode": cfg.calibration_mode,
            "comag_coupling": cfg.comag_coupling,
            "elapsed_s": round(time.time() - t_all, 2),
            "network_sensitivity_h5": str(net_path),
            "stations": summaries,
        }
        (out_root / "analysis" / "run_summary.json").write_text(json.dumps(run_summary, indent=1))
        print(f"Done in {run_summary['elapsed_s']}s -> {out_root}", flush=True)
        return 0
    finally:
        scratch.cleanup()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
