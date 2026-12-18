"""Importers for PEER NGA-West2 and PEER-LBNL SGMD ground motion data.

Supports:
- PEER .AT2 / .VT2 / .DT2 multi-column ASCII time series (used by NGA-West2 & SGMD)
- PEER NGA-West2 `_SearchResults.csv` response-spectrum files and generic 2-column CSVs
- PEER-LBNL SGMD `.xlsx` flatfiles containing spectral acceleration columns
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
import io
import math
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import openpyxl

from .simqke1 import G_M_S2, compute_response_spectra, pltx2
from .simqke2 import estimate_evolutionary_psd


@dataclass
class PeerTimeSeries:
    source: str
    event_station: str
    units_raw: str
    npts: int
    dt: float
    time: np.ndarray
    acc_g: np.ndarray
    acc_m_s2: np.ndarray
    pga_g: float
    duration_s: float
    suggested_subwindows: List[int]


def suggest_power_of_two_windows(npts: int) -> List[int]:
    """Choose 1 to 3 power-of-2 subwindows that cover (or closely match) npts for SIMQKE-II."""
    if npts <= 256:
        p = 1 << max(6, int(math.ceil(math.log2(max(npts, 64)))))
        return [p]
    # Standard 3-window evolutionary decomposition (ramp, strong motion, coda) when npts >= 1024
    if npts >= 2048:
        # Target total close to npts using 3 power-of-2 windows (e.g., 256, 1024, 2048 -> 3328)
        best = [256, 1024, 2048]
        best_diff = abs(sum(best) - npts)
        powers = [128, 256, 512, 1024, 2048, 4096]
        for w1 in powers[:4]:
            for w2 in powers[1:5]:
                for w3 in powers[1:]:
                    if w1 <= w2 and sum((w1, w2, w3)) <= 8192:
                        diff = abs(w1 + w2 + w3 - npts)
                        if diff < best_diff:
                            best_diff = diff
                            best = [w1, w2, w3]
        return best
    p = 1 << int(round(math.log2(npts)))
    p = max(128, min(p, 2048))
    return [p // 2, p // 2]


def _unit_to_g_factor(units_line: str) -> float:
    u = units_line.upper()
    if "CM/S" in u or "CM/SEC" in u or "GAL" in u:
        return 1.0 / (G_M_S2 * 100.0)
    if "M/S" in u or "M/SEC" in u:
        return 1.0 / G_M_S2
    if "IN/S" in u or "IN/SEC" in u:
        return 1.0 / 386.4
    # Default PEER .AT2 is in units of g
    return 1.0


def parse_peer_at2(text: str) -> PeerTimeSeries:
    """Parse a PEER NGA-West2 or SGMD `.AT2` ASCII ground motion file."""
    lines = [ln.rstrip("\r\n") for ln in text.splitlines() if ln.strip()]
    if len(lines) < 5:
        raise ValueError("File is too short to be a valid PEER .AT2 time-series file.")

    source = lines[0].strip()
    event_station = lines[1].strip()
    units_raw = lines[2].strip()
    meta_line = lines[3].strip()

    npts_match = re.search(r"NPTS\s*=\s*(\d+)", meta_line, re.IGNORECASE)
    dt_match = re.search(
        r"DT\s*=\s*([+-]?\d*\.?\d+(?:[eEdD][+-]?\d+)?)", meta_line, re.IGNORECASE
    )

    if npts_match and dt_match:
        npts = int(npts_match.group(1))
        dt = float(dt_match.group(1).replace("D", "E").replace("d", "e"))
    else:
        # Fallback: some PEER/SGMD files put "NPTS DT" as two raw numbers on line 4
        toks = meta_line.replace(",", " ").split()
        if len(toks) >= 2:
            npts = int(float(toks[0]))
            dt = float(toks[1].replace("D", "E").replace("d", "e"))
        else:
            raise ValueError(
                f"Could not parse NPTS and DT from header line: '{meta_line}'"
            )

    if dt <= 0 or npts < 4:
        raise ValueError(f"Invalid header values: NPTS={npts}, DT={dt}")

    # Parse all numeric tokens from line 5 onward
    vals: List[float] = []
    for ln in lines[4:]:
        for tok in ln.replace(",", " ").split():
            vals.append(float(tok.replace("D", "E").replace("d", "e")))

    if len(vals) < 4:
        raise ValueError("No numeric time-series values found after the 4-line header.")

    arr = np.asarray(vals[:npts] if len(vals) >= npts else vals, dtype=np.float64)
    actual_npts = len(arr)
    g_factor = _unit_to_g_factor(units_raw)
    acc_g = arr * g_factor
    acc_m_s2 = acc_g * G_M_S2
    time_arr = np.arange(actual_npts, dtype=np.float64) * dt

    return PeerTimeSeries(
        source=source,
        event_station=event_station,
        units_raw=units_raw,
        npts=actual_npts,
        dt=dt,
        time=time_arr,
        acc_g=acc_g,
        acc_m_s2=acc_m_s2,
        pga_g=float(np.max(np.abs(acc_g))),
        duration_s=float(time_arr[-1]),
        suggested_subwindows=suggest_power_of_two_windows(actual_npts),
    )


def at2_to_simqke1_target(
    record: PeerTimeSeries,
    damping: float = 0.05,
    n_points: int = 35,
    t_min: float = 0.02,
    t_max: float = 4.0,
) -> Dict[str, object]:
    """Compute a smooth target response spectrum from a PEER .AT2 record for SIMQKE-1."""
    periods = pltx2(t_min, t_max, n_points)
    vmax_m_s, _, _ = compute_response_spectra(
        record.acc_m_s2, record.dt, periods, [damping]
    )
    sv_m_s = np.maximum(np.abs(vmax_m_s[0]), 1e-6)
    sa_g = (sv_m_s * (2.0 * math.pi / periods)) / G_M_S2
    return {
        "title": f"Target from {record.event_station}",
        "pga_g": round(record.pga_g, 4),
        "dt": record.dt,
        "duration_s": round(record.duration_s, 3),
        "damping": damping,
        "periods": [round(float(p), 5) for p in periods],
        "sa_g": [round(float(a), 5) for a in sa_g],
        "sv_m_s": [round(float(v), 5) for v in sv_m_s],
    }


def at2_to_simqke2_conditioning(
    record: PeerTimeSeries,
    subwindow_sizes: Optional[List[int]] = None,
) -> Dict[str, object]:
    """Prepare a PEER .AT2 record as a known station + evolutionary PSD for SIMQKE-II."""
    windows = subwindow_sizes or record.suggested_subwindows
    nts = sum(windows)
    sig = record.acc_m_s2
    if len(sig) < nts:
        padded = np.zeros(nts, dtype=np.float64)
        padded[: len(sig)] = sig
        sig = padded
    else:
        sig = sig[:nts]
    psd_windows = estimate_evolutionary_psd(sig, record.dt, windows)
    return {
        "title": f"Conditioned on {record.event_station}",
        "dt": record.dt,
        "subwindow_sizes": windows,
        "nts": nts,
        "pga_m_s2": round(float(np.max(np.abs(sig))), 4),
        "known_history": sig.tolist(),
        "psd_windows": psd_windows,
    }


def parse_nga_west2_csv(text: str) -> Dict[str, object]:
    """Parse a PEER NGA-West2 `_SearchResults.csv` or 2-column `(Period, Sa_g)` CSV.

    Returns dict with `periods`, `series` (mapping label -> Sa_g list), and `default_key`.
    """
    rows = list(csv.reader(io.StringIO(text)))
    if not rows:
        raise ValueError("CSV file is empty.")

    # Look for NGA-West2 response spectra section header: "Period (sec)"
    header_idx: Optional[int] = None
    for idx, row in enumerate(rows):
        if row and re.search(r"period", row[0], re.IGNORECASE):
            header_idx = idx
            break

    if header_idx is None:
        # Fallback: pure numeric 2-column (period, value) CSV without header
        periods: List[float] = []
        values: List[float] = []
        for row in rows:
            if len(row) < 2:
                continue
            try:
                p, v = float(row[0]), float(row[1])
                if p > 0 and v > 0:
                    periods.append(p)
                    values.append(v)
            except ValueError:
                continue
        if len(periods) < 2:
            raise ValueError(
                "Could not find a 'Period' header or numeric (Period, Value) pairs in CSV."
            )
        return {
            "periods": periods,
            "series": {"Imported Spectrum": values},
            "default_key": "Imported Spectrum",
        }

    headers = [h.strip() for h in rows[header_idx]]
    col_names = [h if h else f"Col_{i}" for i, h in enumerate(headers)]

    periods_list: List[float] = []
    col_data: Dict[str, List[float]] = {name: [] for name in col_names[1:]}

    for row in rows[header_idx + 1 :]:
        if not row or not row[0].strip():
            if periods_list:
                break
            continue
        try:
            p = float(row[0])
        except ValueError:
            if periods_list:
                break
            continue
        if p <= 0:
            continue
        periods_list.append(p)
        for col_i, name in enumerate(col_names[1:], start=1):
            val = float("nan")
            if col_i < len(row) and row[col_i].strip():
                try:
                    val = float(row[col_i])
                except ValueError:
                    pass
            col_data[name].append(val)

    valid_series: Dict[str, List[float]] = {}
    for name, vals in col_data.items():
        if len(vals) == len(periods_list) and all(
            not math.isnan(v) and v > 0 for v in vals
        ):
            valid_series[name] = vals

    if len(periods_list) < 2 or not valid_series:
        raise ValueError("No valid positive response spectrum columns found in CSV.")

    # Prefer 'Target' column if present
    default_key = next(
        (k for k in valid_series if "target" in k.lower()),
        next(iter(valid_series)),
    )
    return {
        "periods": periods_list,
        "series": valid_series,
        "default_key": default_key,
    }


def parse_sgmd_xlsx(file_bytes: bytes, max_stations: int = 50) -> Dict[str, object]:
    """Parse an SGMD / PEER Excel flatfile (`.xlsx`) containing spectral columns like
    `T0.010S`, `Sa(0.2)`, `T=0.5s`, etc.
    """
    wb = openpyxl.load_workbook(io.BytesIO(file_bytes), read_only=True, data_only=True)
    ws = wb.active
    row_iter = ws.iter_rows(values_only=True)
    try:
        headers = [str(c).strip() if c is not None else "" for c in next(row_iter)]
    except StopIteration:
        raise ValueError("Excel workbook is empty.")

    # Detect spectral acceleration columns by regex (e.g., T0.010S, Sa(0.1), SA_0.5, T=1.0)
    period_cols: List[Tuple[int, float]] = []
    pat = re.compile(
        r"^(?:T|SA|PSA)[_\s\(\=]*(\d+(?:\.\d+)?)\s*(?:S|SEC)?\)?$", re.IGNORECASE
    )
    for idx, h in enumerate(headers):
        m = pat.match(h)
        if m:
            p = float(m.group(1))
            if 0.005 <= p <= 20.0:
                period_cols.append((idx, p))

    if len(period_cols) < 2:
        raise ValueError(
            "No spectral period columns (e.g., T0.010S, Sa(0.1), SA_1.0) found in Excel sheet."
        )
    period_cols.sort(key=lambda pair: pair[1])

    # Identify station label column if available
    label_idx = next(
        (
            i
            for i, h in enumerate(headers)
            if any(k in h.lower() for k in ("station", "site", "rsn", "name", "id"))
        ),
        0,
    )

    periods = [p for _, p in period_cols]
    series: Dict[str, List[float]] = {}
    for r_i, row in enumerate(row_iter):
        if len(series) >= max_stations:
            break
        vals: List[float] = []
        ok = True
        for col_idx, _ in period_cols:
            cell = row[col_idx] if col_idx < len(row) else None
            if cell is None:
                ok = False
                break
            try:
                v = float(cell)
            except (TypeError, ValueError):
                ok = False
                break
            if v <= 0:
                ok = False
                break
            vals.append(v)
        if ok:
            raw_lbl = row[label_idx] if label_idx < len(row) and row[label_idx] else f"Row {r_i + 2}"
            label = str(raw_lbl).strip()
            if label in series:
                label = f"{label}_{r_i + 2}"
            series[label] = vals

    wb.close()
    if not series:
        raise ValueError("No rows with valid positive spectral values found in Excel file.")

    return {
        "periods": periods,
        "series": series,
        "default_key": next(iter(series)),
    }
