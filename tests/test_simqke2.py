"""Tests for SIMQKE-II Python engine against legacy samples/examp.dat & examp.stt."""
from pathlib import Path
import zipfile
import numpy as np
import pytest

from simqke_core.simqke2 import (
    Simqke2Config,
    export_simqke2_csv,
    export_simqke2_tym,
    parse_simqke2_dat,
    parse_simqke2_sdf,
    parse_simqke2_tym,
    run_simqke2,
)

APP_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLES_DIR = REPO_ROOT / "SIMQKE - ALL" / "simqke2.1" / "samples"
SIMQKE2_ZIP = APP_ROOT / "docs" / "SIMQKE2.zip"


def _read_sample(name: str) -> str:
    p = SAMPLES_DIR / name
    if p.is_file():
        return p.read_text(encoding="latin-1")
    with zipfile.ZipFile(SIMQKE2_ZIP) as zf:
        return zf.read(f"simqke2.1/samples/{name}").decode("latin-1")


def test_simqke2_matches_legacy_examp_stt():
    """Verify exact spectral/window/distance setup and conditioning physics vs examp.stt."""
    meta = parse_simqke2_dat(_read_sample("examp.dat"))
    psd_windows, mtype = parse_simqke2_sdf(_read_sample(meta["sdf_file"]))
    _, known_hist, _, _ = parse_simqke2_tym(_read_sample(meta["tym_file"]))

    cfg = Simqke2Config(
        title=meta["title"],
        coords=meta["coords"],
        dt=meta["dt"],
        subwindow_sizes=meta["subwindow_sizes"],
        corr_func=meta["corr_func"],
        corr_params=meta["corr_params"],
        psd_windows=psd_windows,
        known_histories=known_hist.tolist(),
        motion_type=mtype,
        seed=6459,
    )
    res = run_simqke2(cfg)

    # Exact numbers from samples/examp.stt lines 31-58:
    assert res.target_variances == pytest.approx([0.0220256, 0.7707890, 0.0144998], rel=2e-3)
    assert res.dw_list == pytest.approx([3.06796, 0.76699, 0.38350], rel=1e-4)
    assert res.nv == 32
    assert res.dv == pytest.approx(0.015625, rel=1e-4)

    # sg(1..5) from examp.stt lines 51-53
    np.testing.assert_allclose(res.sg_first5[0], [0.00081, 0.00020, 0.00020, 0.00021, 0.00021], atol=2e-5)
    np.testing.assert_allclose(res.sg_first5[1], [0.04001, 0.00990, 0.00979, 0.00968, 0.00943], atol=2e-5)
    np.testing.assert_allclose(res.sg_first5[2], [0.00040, 0.00010, 0.00010, 0.00010, 0.00010], atol=2e-5)

    # Inter-point distance matrix
    expected_dist = np.array([
        [0.0, 10.0, 500.0],
        [10.0, 0.0, 490.0],
        [500.0, 490.0, 0.0],
    ])
    np.testing.assert_allclose(res.distances, expected_dist, atol=1e-6)

    # Known station (row 0) preserved verbatim
    np.testing.assert_allclose(res.histories[0], known_hist[0], atol=1e-12)

    # Conditioning physics: station 2 (10 m away) is tightly correlated with station 1,
    # whereas station 3 (500 m away) is weakly correlated
    corr_near = np.corrcoef(res.histories[0], res.histories[1])[0, 1]
    corr_far = np.corrcoef(res.histories[0], res.histories[2])[0, 1]
    assert corr_near > 0.85
    assert corr_near > corr_far + 0.3

    # Export checks
    csv_out = export_simqke2_csv(res)
    assert "pt1_known" in csv_out and "pt2_sim" in csv_out
    tym_out = export_simqke2_tym(res)
    assert "3328 3 1" in tym_out


def test_simqke2_unconditioned_alnrw_and_auto_psd():
    """Verify logarithmic correlation (alnrw), unconditioned runs, and auto-estimated PSD."""
    # Auto-estimated PSD from a known synthetic wave
    dt = 0.01
    t = np.arange(512) * dt
    known = np.sin(2.0 * np.pi * 2.5 * t) * np.exp(-0.4 * t)

    cfg_cond = Simqke2Config(
        title="Auto-PSD + alnrw test",
        coords=[(0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (150.0, 0.0, 0.0)],
        dt=dt,
        subwindow_sizes=[256, 256],
        corr_func="alnrw",
        corr_params=[100.0, 10.0, 1000.0],
        psd_windows=[],  # auto-estimate from known
        known_histories=[known.tolist()],
        seed=42,
    )
    res_cond = run_simqke2(cfg_cond)
    # Co-located point (distance=0) reproduces known interior signal closely
    corr_colocated = np.corrcoef(res_cond.histories[0, 40:200], res_cond.histories[1, 40:200])[0, 1]
    assert corr_colocated > 0.99

    # Unconditioned run using a simple analytical PSD
    wg = np.linspace(0.0, 100.0, 50).tolist()
    gw = (0.05 * np.exp(-((np.linspace(0.0, 100.0, 50) - 15.0) / 10.0) ** 2)).tolist()
    cfg_uncond = Simqke2Config(
        title="Unconditioned test",
        coords=[(0.0, 0.0, 0.0), (25.0, 0.0, 0.0)],
        dt=0.01,
        subwindow_sizes=[512],
        corr_func="exprw",
        corr_params=[2000.0],
        psd_windows=[(wg, gw)],
        known_histories=None,
        seed=99,
    )
    res_uncond = run_simqke2(cfg_uncond)
    assert res_uncond.nkp == 0
    assert res_uncond.histories.shape == (2, 512)
    assert np.std(res_uncond.histories[0]) > 0.1
