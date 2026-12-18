"""Unit tests for PEER NGA-West2 and SGMD importers (.AT2, .csv, .xlsx)."""
import io
import numpy as np
import openpyxl
import pytest

from simqke_core.peer_io import (
    at2_to_simqke1_target,
    at2_to_simqke2_conditioning,
    parse_nga_west2_csv,
    parse_peer_at2,
    parse_sgmd_xlsx,
)
from simqke_core.simqke1 import Simqke1Config, run_simqke1
from simqke_core.simqke2 import Simqke2Config, run_simqke2


SAMPLE_AT2 = """PEER NGA STRONG MOTION DATABASE RECORD
NORTHRIDGE-01 01/17/94 12:31, SYLMAR - OLIVE VIEW, 090
ACCELERATION TIME SERIES IN UNITS OF G
NPTS=   512, DT=   .0100 SEC,
  0.000000E+00  1.250000E-02  2.500000E-02  3.100000E-02  1.800000E-02
"""


def _build_realistic_at2(npts: int = 512, dt: float = 0.01) -> str:
    t = np.arange(npts) * dt
    acc_g = 0.35 * np.sin(2.0 * np.pi * 3.0 * t) * np.exp(-0.5 * t) * (1.0 - np.exp(-3.0 * t))
    lines = [
        "PEER NGA STRONG MOTION DATABASE RECORD",
        "HAYWARD M7 SCENARIO, STATION BERK-01, FN",
        "ACCELERATION TIME SERIES IN UNITS OF G",
        f"NPTS=  {npts}, DT=  {dt:.4f} SEC,",
    ]
    for i in range(0, npts, 5):
        lines.append("".join(f"{v:14.6e}" for v in acc_g[i : i + 5]))
    return "\n".join(lines) + "\n"


def test_parse_peer_at2_and_bridge_to_simqke1_and_simqke2():
    rec = parse_peer_at2(_build_realistic_at2(512, 0.01))
    assert rec.npts == 512
    assert rec.dt == pytest.approx(0.01)
    assert rec.pga_g > 0.15

    # Feed into SIMQKE-1
    target = at2_to_simqke1_target(rec, damping=0.05, n_points=25)
    cfg1 = Simqke1Config(
        title=target["title"],
        ts=0.05,
        tl=2.5,
        dur=5.0,
        trise=0.8,
        tlvl=3.5,
        delt=0.01,
        agmx=target["pga_g"],
        nkk=30,
        ncycle=2,
        damping_ratios=[0.05],
        target_periods=target["periods"],
        target_values=target["sa_g"],
        target_type="sa_g",
        unit_system="si",
        apply_booth_fixes=True,
    )
    res1 = run_simqke1(cfg1)
    assert res1.motions[0].pga_g > 0.1

    # Feed into SIMQKE-II
    cond = at2_to_simqke2_conditioning(rec)
    cfg2 = Simqke2Config(
        title=cond["title"],
        coords=[(0.0, 0.0, 0.0), (15.0, 0.0, 0.0), (200.0, 0.0, 0.0)],
        dt=cond["dt"],
        subwindow_sizes=cond["subwindow_sizes"],
        corr_func="exprw",
        corr_params=[3000.0],
        psd_windows=cond["psd_windows"],
        known_histories=[cond["known_history"]],
        seed=7,
    )
    res2 = run_simqke2(cfg2)
    assert res2.histories.shape == (3, cond["nts"])
    corr_near = np.corrcoef(res2.histories[0], res2.histories[1])[0, 1]
    assert corr_near > 0.8


def test_parse_nga_west2_csv():
    csv_text = """PEER NGA-West2 Ground Motion Database Search Results
Metadata, Value
Damping, 0.05

Period (sec), Target Spectrum (g), RSN-1084 (g)
0.01, 0.35, 0.32
0.05, 0.55, 0.50
0.20, 0.95, 1.02
0.50, 0.85, 0.78
1.00, 0.48, 0.44
3.00, 0.15, 0.12
"""
    parsed = parse_nga_west2_csv(csv_text)
    assert parsed["default_key"] == "Target Spectrum (g)"
    assert len(parsed["periods"]) == 6
    assert parsed["series"]["Target Spectrum (g)"][2] == pytest.approx(0.95)


def test_parse_sgmd_xlsx():
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["Station_ID", "Vs30", "T0.010S", "T0.100S", "T0.500S", "T1.000S", "T3.000S"])
    ws.append(["HAY-001", 360, 0.42, 0.88, 0.95, 0.52, 0.18])
    ws.append(["HAY-002", 760, 0.31, 0.65, 0.72, 0.38, 0.12])
    buf = io.BytesIO()
    wb.save(buf)

    parsed = parse_sgmd_xlsx(buf.getvalue())
    assert parsed["periods"] == [0.01, 0.1, 0.5, 1.0, 3.0]
    assert "HAY-001" in parsed["series"]
    assert parsed["series"]["HAY-001"][2] == pytest.approx(0.95)
