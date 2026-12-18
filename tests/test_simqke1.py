"""Tests for SIMQKE-1 Python engine against legacy SIMQKE.DAT / SIMQKE.OUT."""
from pathlib import Path
import zipfile
import numpy as np
import pytest

from simqke_core.simqke1 import (
    Simqke1Config,
    export_simqke1_at2,
    export_simqke1_csv,
    parse_simqke1_dat,
    run_simqke1,
)

APP_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_DAT = REPO_ROOT / "SIMQKE - ALL" / "SIMQKE1" / "PCDOS" / "INPUT" / "SIMQKE.DAT"
SIMQKE1_ZIP = APP_ROOT / "docs" / "SIMQKE1.zip"


def _load_legacy_dat() -> str:
    if SAMPLE_DAT.is_file():
        return SAMPLE_DAT.read_text(encoding="latin-1")
    with zipfile.ZipFile(SIMQKE1_ZIP) as zf:
        return zf.read("SIMQKE1/PCDOS/INPUT/SIMQKE.DAT").decode("latin-1")


def test_simqke1_matches_legacy_pcdos_output():
    """Verify exact numerical match against SIMQKE1/PCDOS/OUTPUT/SIMQKE.OUT."""
    cfg = parse_simqke1_dat(_load_legacy_dat())
    assert cfg.ts == pytest.approx(0.02)
    assert cfg.tl == pytest.approx(3.0)
    assert cfg.icase == 2
    assert cfg.nkk == 200
    assert cfg.seed == 1235

    res = run_simqke1(cfg)
    assert res.wcp == pytest.approx(42.480, rel=1e-3)
    assert res.qp == pytest.approx(0.632, abs=2e-3)
    assert res.process_std_g == pytest.approx(0.3137, rel=1e-3)

    m = res.motions[0]
    assert m.num_phase_angles == 1283
    assert m.central_freq_rad == pytest.approx(42.7583, rel=1e-3)
    assert m.central_period_s == pytest.approx(0.1469, abs=1e-3)
    assert m.w_begin == pytest.approx(1.04720, rel=1e-4)
    assert m.w_end == pytest.approx(628.32, rel=1e-4)

    # Peak before correction from SIMQKE.OUT lines 267-269
    assert m.max_acc_before_correction == pytest.approx(439.164, rel=2e-3)
    assert m.time_max_before_correction == pytest.approx(14.69, abs=0.02)

    # PGA from SIMQKE.OUT line 274 (PGV/PGD are integrated on the final post-clip record)
    assert m.pga_g == pytest.approx(1.000, abs=1e-3)
    assert m.pgv == pytest.approx(44.808, rel=1e-2)

    # First 15 acceleration values in g from SIMQKE.OUT line 283 match to 4 decimal places!
    expected_first15 = np.array([
        -0.0016, -0.0022, -0.0012, 0.0011, 0.0041,
        0.0105, 0.0186, 0.0188, 0.0130, 0.0077,
        0.0070, 0.0011, -0.0070, -0.0082, -0.0106,
    ])
    np.testing.assert_allclose(m.acc_g[:15], expected_first15, atol=1e-4)


def test_simqke1_booth_fixes_zero_final_velocity_and_independent_npa():
    """Verify Booth (1999) fixes guarantee zero initial acc, zero final vel, and independent records."""
    cfg = Simqke1Config(
        icase=2,
        trise=2.0,
        tlvl=12.0,
        dur=15.0,
        delt=0.01,
        agmx=0.5,
        nkk=60,
        ncycle=4,
        npa=2,
        damping_ratios=[0.05],
        target_periods=[0.0143, 0.0263, 0.1064, 0.2444, 3.333, 5.0],
        target_values=[0.015, 0.03, 0.35, 1.0, 1.2, 0.8],
        target_type="sv",
        apply_booth_fixes=True,
        unit_system="si",
    )
    res = run_simqke1(cfg)
    assert len(res.motions) == 2
    assert res.velocity_unit == "m/s"
    assert res.displacement_unit == "m"

    m0, m1 = res.motions
    assert abs(m0.acc_g[0]) < 1e-12
    assert abs(m0.final_velocity) < 1e-10
    assert abs(m1.final_velocity) < 1e-10
    # Statistically independent realizations
    corr = np.corrcoef(m0.acc_g, m1.acc_g)[0, 1]
    assert abs(corr) < 0.25
    # Cycling reduces spectral mismatch
    assert m0.cycle_errors_pct[-1] < m0.cycle_errors_pct[0]


def test_simqke1_sa_target_and_exports():
    cfg = Simqke1Config(
        ts=0.05,
        tl=2.0,
        dur=8.0,
        trise=1.0,
        tlvl=5.0,
        delt=0.01,
        agmx=0.4,
        nkk=40,
        ncycle=2,
        damping_ratios=[0.05],
        target_periods=[0.02, 0.1, 0.5, 1.0, 3.0],
        target_values=[0.4, 0.9, 1.0, 0.5, 0.18],
        target_type="sa_g",
        unit_system="si",
        apply_booth_fixes=True,
    )
    res = run_simqke1(cfg)
    csv_text = export_simqke1_csv(res, 0)
    assert csv_text.startswith("time_s,acc_g,vel_m_per_s,disp_m")
    at2_text = export_simqke1_at2(res, 0)
    assert "NPTS=" in at2_text and "DT=" in at2_text
