"""SIMQKE-II: Conditioned Earthquake Ground Motion Simulator (v2.1).

Pure-Python / NumPy / SciPy port of Vanmarcke, Fenton & Heredia-Zavoni (1997-1999):
- Multi-point 3D spatially correlated ground-motion field simulation
- Evolutionary (non-stationary) power spectral density via power-of-2 time subwindows
  with smooth window transitions
- Optional conditioning on known/recorded station time histories via frequency-domain
  Best Linear Unbiased Estimation (BLUE)
- Built-in exponential (`exprw`) and logarithmic (`alnrw`) space-frequency correlation
  models, plus legacy `.dat`, `.sdf`, and `.tym` parsers.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import welch

TWO_PI = 2.0 * math.pi
CMN = 0.05
CMX = 0.99
G_M_S2 = 9.80665


@dataclass
class Simqke2Config:
    title: str = "SIMQKE-II Multi-Point Ground Motion Simulation"
    coords: List[Tuple[float, float, float]] = field(
        default_factory=lambda: [(0.0, 0.0, 0.0), (10.0, 0.0, 0.0), (500.0, 0.0, 0.0)]
    )
    dt: float = 0.008
    subwindow_sizes: List[int] = field(default_factory=lambda: [256, 1024, 2048])
    corr_func: str = "exprw"  # 'exprw' or 'alnrw'
    corr_params: List[float] = field(default_factory=lambda: [4084.1])
    # Each entry is (wg_rad_per_s, g_values) for one evolutionary subwindow
    psd_windows: List[Tuple[List[float], List[float]]] = field(default_factory=list)
    # Known time histories for the first NKP points: shape (nkp, nts), in motion_unit
    known_histories: Optional[List[List[float]]] = None
    motion_type: str = "acceleration"  # 'acceleration', 'velocity', 'displacement'
    seed: int = 0  # 0 => random seed


@dataclass
class Simqke2Result:
    config: Simqke2Config
    seed_used: int
    time: np.ndarray  # shape (nts,)
    histories: np.ndarray  # shape (npt, nts), first nkp rows are known, rest simulated
    npt: int
    nkp: int
    nts: int
    distances: np.ndarray  # shape (npt, npt)
    target_variances: List[float]
    variance_above_wmax_pct: List[int]
    dw_list: List[float]
    sg_first5: List[List[float]]
    nv: int
    dv: float
    unit_label: str
    psd_unit_label: str
    pga_values: List[float]  # max abs value per station (in unit_label)


def _is_power_of_two(n: int) -> bool:
    return n >= 2 and (n & (n - 1)) == 0


def exprw(r: np.ndarray, w: float, params: Sequence[float]) -> np.ndarray:
    """Isotropic exponential space-frequency correlation: exp(-w * r / pa)."""
    pa = float(params[0])
    if pa <= 0:
        raise ValueError("exprw parameter pa must be > 0.")
    return np.exp(-w * r / pa)


def alnrw(r: np.ndarray, w: float, params: Sequence[float]) -> np.ndarray:
    """Isotropic logarithmic space-frequency correlation:
    ln((pa + w*r/pc) / (pb + w*r/pc)) / ln(pa / pb).
    """
    if len(params) < 3:
        raise ValueError("alnrw requires 3 parameters: [pa, pb, pc].")
    pa, pb, pc = float(params[0]), float(params[1]), float(params[2])
    if pa <= 0 or pb <= 0 or pc <= 0 or abs(pa - pb) < 1e-12:
        raise ValueError("alnrw requires pa > 0, pb > 0, pc > 0, and pa != pb.")
    return np.log((pa + w * r / pc) / (pb + w * r / pc)) / math.log(pa / pb)


def _get_corr_fn(name: str) -> Callable[[np.ndarray, float, Sequence[float]], np.ndarray]:
    key = name.strip().lower()
    if key == "exprw":
        return exprw
    if key == "alnrw":
        return alnrw
    raise ValueError(f"Unknown correlation function '{name}'. Supported: exprw, alnrw.")


def _getgw(g: np.ndarray, wg: np.ndarray, w_query: np.ndarray) -> np.ndarray:
    """Interpolate discrete PSD G(w) matching SIMQKE-II getgw.f."""
    out = np.zeros_like(w_query, dtype=np.float64)
    if len(wg) < 2:
        return out
    below = w_query <= wg[0]
    slope0 = (g[1] - g[0]) / max(wg[1] - wg[0], 1e-12)
    out[below] = np.maximum(g[1] - (wg[1] - w_query[below]) * slope0, 0.0)

    inside = (w_query > wg[0]) & (w_query <= wg[-1])
    if np.any(inside):
        out[inside] = np.maximum(np.interp(w_query[inside], wg, g), 0.0)
    # Above wg[-1] remains 0.0
    return out


def _cor_offdiag_minmax(cmat: np.ndarray) -> Tuple[float, float]:
    n = cmat.shape[0]
    if n <= 1:
        return 0.0, 1.0
    mask = ~np.eye(n, dtype=bool)
    off = cmat[mask]
    return float(np.max(off)), float(np.min(off))


def _modified_cholesky_factor(cov: np.ndarray) -> np.ndarray:
    """Compute lower-triangular factor L such that L @ L.T ≈ cov, handling PSD/singular matrices."""
    sym = 0.5 * (cov + cov.T)
    try:
        return np.linalg.cholesky(sym)
    except np.linalg.LinAlgError:
        # Modified PSD factorization via eigendecomposition (handles perfect correlation / rank deficiency)
        eigvals, eigvecs = np.linalg.eigh(sym)
        eigvals = np.maximum(eigvals, 0.0)
        return eigvecs * np.sqrt(eigvals)[None, :]


def _gen_correlated_normals(
    cmat: np.ndarray,
    var: float,
    rng: np.random.Generator,
    two_vectors: bool,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Generate 1 or 2 correlated zero-mean Gaussian vectors with covariance var * cmat."""
    n = cmat.shape[0]
    if var <= 0.0:
        z = np.zeros(n, dtype=np.float64)
        return z, (z.copy() if two_vectors else None)

    std = math.sqrt(var)
    cmax, cmin = _cor_offdiag_minmax(cmat)
    if cmax < CMN:
        a = rng.normal(0.0, std, size=n)
        b = rng.normal(0.0, std, size=n) if two_vectors else None
        return a, b
    if cmin >= CMX:
        a0 = rng.normal(0.0, std)
        a = np.full(n, a0, dtype=np.float64)
        if two_vectors:
            b0 = rng.normal(0.0, std)
            b = np.full(n, b0, dtype=np.float64)
            return a, b
        return a, None

    lmat = _modified_cholesky_factor(var * cmat)
    a = lmat @ rng.standard_normal(n)
    b = (lmat @ rng.standard_normal(n)) if two_vectors else None
    return a, b


def _blues_estimate(
    a_k: np.ndarray,
    b_k: Optional[np.ndarray],
    ak_k: np.ndarray,
    bk_k: Optional[np.ndarray],
    cmat: np.ndarray,
    nkp: int,
) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray, Optional[np.ndarray]]:
    """Best Linear Unbiased Estimation (BLUE) matching blues.f / reduce.f.

    Collapses known points whose mutual correlation >= CMX by averaging them,
    then predicts unknown points m = nkp..npt-1 from essential known points.
    """
    npt = cmat.shape[0]
    # Group perfectly correlated known points (correlation >= CMX)
    groups: List[List[int]] = []
    assigned = [False] * nkp
    for i in range(nkp):
        if assigned[i]:
            continue
        grp = [i]
        assigned[i] = True
        for j in range(i + 1, nkp):
            if not assigned[j] and cmat[i, j] >= CMX:
                grp.append(j)
                assigned[j] = True
        groups.append(grp)

    nkpn = len(groups)
    reps = [g[0] for g in groups]

    # Average known values within each collapsed group
    a_red = np.array([np.mean(a_k[g]) for g in groups], dtype=np.float64)
    ak_red = np.array([np.mean(ak_k[g]) for g in groups], dtype=np.float64)
    b_red = (
        np.array([np.mean(b_k[g]) for g in groups], dtype=np.float64)
        if b_k is not None
        else None
    )
    bk_red = (
        np.array([np.mean(bk_k[g]) for g in groups], dtype=np.float64)
        if bk_k is not None
        else None
    )

    q_mat = cmat[np.ix_(reps, reps)].copy()
    rhs = cmat[np.ix_(reps, range(nkp, npt))]  # shape (nkpn, n_unknown)

    # Solve Q * W = rhs (with ridge/pinv safeguard if nearly singular)
    try:
        weights = np.linalg.solve(q_mat, rhs)
    except np.linalg.LinAlgError:
        weights = np.linalg.pinv(q_mat, rcond=1e-10) @ rhs

    a_est = weights.T @ a_red
    ak_est = weights.T @ ak_red
    b_est = (weights.T @ b_red) if b_red is not None else None
    bk_est = (weights.T @ bk_red) if bk_red is not None else None
    return a_est, b_est, ak_est, bk_est


def _simulate_window(
    known_fft: Optional[np.ndarray],
    sg: np.ndarray,
    rx: np.ndarray,
    npt: int,
    nkp: int,
    nt: int,
    dw: float,
    corr_fn: Callable[[np.ndarray, float, Sequence[float]], np.ndarray],
    corr_params: Sequence[float],
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate one stationary window of length nt for all unknown points (nkp..npt-1)."""
    ntb2 = nt // 2
    # Store half-spectrum X[k] = A[k] + i * B[k] for k = 0..ntb2 (matches np.fft.rfft / nt)
    spec_unknown = np.zeros((npt - nkp, ntb2 + 1), dtype=np.complex128)

    for k in range(ntb2 + 1):
        w = k * dw
        is_interior = 0 < k < ntb2
        var_k = float(sg[k])
        cmat = corr_fn(rx, w, corr_params)

        a_sim, b_sim = _gen_correlated_normals(cmat, var_k, rng, two_vectors=is_interior)

        if nkp == 0:
            if is_interior:
                spec_unknown[:, k] = a_sim + 1j * b_sim
            else:
                spec_unknown[:, k] = a_sim
        else:
            assert known_fft is not None
            ak_k = np.real(known_fft[:, k])
            bk_k = np.imag(known_fft[:, k]) if is_interior else None
            a_hat, b_hat, ak_hat, bk_hat = _blues_estimate(
                a_sim[:nkp],
                b_sim[:nkp] if b_sim is not None else None,
                ak_k,
                bk_k,
                cmat,
                nkp,
            )
            a_cond = a_sim[nkp:] + ak_hat - a_hat
            if is_interior:
                assert b_sim is not None and b_hat is not None and bk_hat is not None
                b_cond = b_sim[nkp:] + bk_hat - b_hat
                spec_unknown[:, k] = a_cond + 1j * b_cond
            else:
                spec_unknown[:, k] = a_cond

    # Inverse real FFT matching fft1d.f (INV=.true.): x(t) = sum X(k) exp(+i 2pi k t / N)
    return np.fft.irfft(spec_unknown, n=nt, axis=1) * nt


def run_simqke2(cfg: Simqke2Config) -> Simqke2Result:
    """Execute a full SIMQKE-II multi-point evolutionary simulation."""
    npt = len(cfg.coords)
    if npt < 1:
        raise ValueError("At least 1 spatial point is required.")
    if cfg.dt <= 0:
        raise ValueError("Time step dt must be positive.")
    if not cfg.subwindow_sizes:
        raise ValueError("At least one subwindow size is required.")
    for idx, sz in enumerate(cfg.subwindow_sizes):
        if not _is_power_of_two(sz):
            raise ValueError(
                f"Subwindow {idx + 1} size ({sz}) must be a power of 2 (e.g., 256, 512, 1024)."
            )

    nev = len(cfg.subwindow_sizes)
    nts = int(sum(cfg.subwindow_sizes))

    nkp = 0
    known_arr: Optional[np.ndarray] = None
    if cfg.known_histories:
        known_arr = np.asarray(cfg.known_histories, dtype=np.float64)
        if known_arr.ndim == 1:
            known_arr = known_arr[None, :]
        nkp = known_arr.shape[0]
        if nkp >= npt:
            raise ValueError(
                f"Number of known histories ({nkp}) must be less than total field points ({npt})."
            )
        if known_arr.shape[1] < nts:
            # Zero-pad if shorter than total nts
            padded = np.zeros((nkp, nts), dtype=np.float64)
            padded[:, : known_arr.shape[1]] = known_arr
            known_arr = padded
        elif known_arr.shape[1] > nts:
            known_arr = known_arr[:, :nts]

    # PSD windows: if not provided, estimate from known_histories if available
    psd_windows = list(cfg.psd_windows)
    if not psd_windows:
        if known_arr is not None:
            psd_windows = estimate_evolutionary_psd(
                known_arr[0], cfg.dt, cfg.subwindow_sizes
            )
        else:
            raise ValueError(
                "No PSD windows provided and no known time history available to estimate PSD."
            )
    if len(psd_windows) == 1 and nev > 1:
        psd_windows = psd_windows * nev
    if len(psd_windows) != nev:
        raise ValueError(
            f"Number of PSD windows ({len(psd_windows)}) must match number of subwindows ({nev})."
        )

    corr_fn = _get_corr_fn(cfg.corr_func)

    # Inter-point Euclidean distance matrix
    pts = np.asarray(cfg.coords, dtype=np.float64)
    diff = pts[:, None, :] - pts[None, :, :]
    rx = np.sqrt(np.sum(diff ** 2, axis=2))

    # Prepare FFT spectral variances per window (exact match to window.f)
    sg_windows: List[np.ndarray] = []
    sg_first5: List[List[float]] = []
    dw_list: List[float] = []
    target_vars: List[float] = []
    var_above_pct: List[int] = []
    nv = 0
    nt_min = min(cfg.subwindow_sizes)

    for i in range(nev):
        nt_i = cfg.subwindow_sizes[i]
        ntb2 = nt_i // 2
        dw_i = TWO_PI / (cfg.dt * float(nt_i))
        dw_list.append(dw_i)

        wg_i = np.asarray(psd_windows[i][0], dtype=np.float64)
        g_i = np.asarray(psd_windows[i][1], dtype=np.float64)
        order = np.argsort(wg_i)
        wg_i = wg_i[order]
        g_i = g_i[order]

        tvar_i = float(np.trapezoid(g_i, wg_i))
        target_vars.append(tvar_i)

        w_grid = np.arange(nt_i, dtype=np.float64) * dw_i
        g_interp = _getgw(g_i, wg_i, w_grid)

        sg_i = np.zeros(ntb2 + 1, dtype=np.float64)
        sg_i[0] = dw_i * g_interp[0]
        sg_i[ntb2] = dw_i * g_interp[ntb2]

        var_below = sg_i[0] + sg_i[ntb2]
        bvar = (2.0 / 3.0) * tvar_i
        im = 0
        for j in range(1, ntb2):
            var_below += dw_i * g_interp[j]
            if var_below > bvar and im == 0:
                im = j
            sg_i[j] = 0.25 * dw_i * (g_interp[j] + g_interp[nt_i - j])

        if im == 0:
            im = max(ntb2 // 2, 1)
        mn = int(2.0 * TWO_PI / (float(im) * dw_i * cfg.dt))
        if mn > nv:
            nv = mn

        if tvar_i > 0:
            ipow = int(math.floor(0.5 + 100.0 * (tvar_i - var_below) / tvar_i))
        else:
            ipow = 0
        var_above_pct.append(ipow)

        sg_windows.append(sg_i)
        sg_first5.append([float(v) for v in sg_i[:5]])

    nv = max(5, nv)
    nv = min(nv, max(1, nt_min // 8))
    nv = max(1, nv)
    dv = 1.0 / float(2 * nv)

    seed_used = (
        int(cfg.seed)
        if cfg.seed and int(cfg.seed) > 0
        else int(np.random.default_rng().integers(1, 2**31 - 1))
    )
    rng = np.random.default_rng(seed_used)

    # Output time history array: rows 0..nkp-1 are known, nkp..npt-1 are simulated
    th = np.zeros((npt, nts), dtype=np.float64)
    if known_arr is not None:
        th[:nkp, :] = known_arr

    # Simulate each subwindow and join with smooth transition (window.f lines 293-318)
    offset = 0
    for i in range(nev):
        nt_i = cfg.subwindow_sizes[i]
        known_fft: Optional[np.ndarray] = None
        if nkp > 0 and known_arr is not None:
            win_known = known_arr[:, offset : offset + nt_i]
            known_fft = np.fft.rfft(win_known, axis=1) / float(nt_i)

        sim_win = _simulate_window(
            known_fft=known_fft,
            sg=sg_windows[i],
            rx=rx,
            npt=npt,
            nkp=nkp,
            nt=nt_i,
            dw=dw_list[i],
            corr_fn=corr_fn,
            corr_params=cfg.corr_params,
            rng=rng,
        )
        th[nkp:, offset : offset + nt_i] = sim_win

        if i > 0:
            prev_nt = cfg.subwindow_sizes[i - 1]
            # Exact transition blend from window.f lines 305-316 (0-based index n = offset)
            for j in range(-nv, 1):
                ta = dv * float(nv - j)
                tb = dv * float(nv + j)
                # Fortran: th(k, n-1+j) = ta*th(k, n-1+j) + tb*th(k, n+nstw(i)-1+j)
                idx_left = offset - 1 + j
                idx_wrap = offset + nt_i - 1 + j
                if 0 <= idx_left < nts and 0 <= idx_wrap < nts:
                    th[nkp:, idx_left] = ta * th[nkp:, idx_left] + tb * th[nkp:, idx_wrap]
            for j in range(1, nv + 1):
                ta = dv * float(nv - j)
                tb = dv * float(nv + j)
                # Fortran: th(k, n-1+j) = ta*th(k, n-nstw(i-1)-1+j) + tb*th(k, n-1+j)
                idx_right = offset - 1 + j
                idx_prev_wrap = offset - prev_nt - 1 + j
                if 0 <= idx_right < nts and 0 <= idx_prev_wrap < nts:
                    th[nkp:, idx_right] = (
                        ta * th[nkp:, idx_prev_wrap] + tb * th[nkp:, idx_right]
                    )

        offset += nt_i

    mtype = cfg.motion_type.lower()
    if mtype == "velocity":
        unit_label, psd_unit_label = "m/s", "m^2/s"
    elif mtype == "displacement":
        unit_label, psd_unit_label = "m", "m^2*s"
    else:
        unit_label, psd_unit_label = "m/s^2", "m^2/s^3"

    time_arr = np.arange(nts, dtype=np.float64) * cfg.dt
    pga_values = [float(np.max(np.abs(th[k]))) for k in range(npt)]

    return Simqke2Result(
        config=cfg,
        seed_used=seed_used,
        time=time_arr,
        histories=th,
        npt=npt,
        nkp=nkp,
        nts=nts,
        distances=rx,
        target_variances=target_vars,
        variance_above_wmax_pct=var_above_pct,
        dw_list=dw_list,
        sg_first5=sg_first5,
        nv=nv,
        dv=dv,
        unit_label=unit_label,
        psd_unit_label=psd_unit_label,
        pga_values=pga_values,
    )


def estimate_evolutionary_psd(
    signal: np.ndarray,
    dt: float,
    subwindow_sizes: Sequence[int],
) -> List[Tuple[List[float], List[float]]]:
    """Estimate one-sided angular-frequency PSD G(w) [unit^2 * s / rad] per subwindow
    from a known time history using Welch's method (ready for SIMQKE-II).
    """
    sig = np.asarray(signal, dtype=np.float64)
    fs = 1.0 / dt
    windows: List[Tuple[List[float], List[float]]] = []
    offset = 0
    for sz in subwindow_sizes:
        seg = sig[offset : offset + sz]
        if len(seg) < sz:
            pad = np.zeros(sz, dtype=np.float64)
            pad[: len(seg)] = seg
            seg = pad
        nperseg = min(sz, max(32, sz // 4))
        freqs_hz, pxx_hz = welch(seg, fs=fs, nperseg=nperseg, scaling="density")
        # Convert one-sided G(f) [unit^2/Hz] to G(w) [unit^2/(rad/s)]: G(w) = G(f) / (2*pi)
        omega = freqs_hz * TWO_PI
        gw = pxx_hz / TWO_PI
        windows.append((omega.tolist(), gw.tolist()))
        offset += sz
    return windows


def _length_scale_to_meters(unit_str: str) -> float:
    u = unit_str.lower()
    if "cm" in u:
        return 0.01
    if "ft" in u or "feet" in u:
        return 0.3048
    if "in" in u:
        return 0.0254
    if "g" in u and "m" not in u:
        return G_M_S2
    return 1.0


def parse_simqke2_sdf(text: str) -> Tuple[List[Tuple[List[float], List[float]]], str]:
    """Parse SIMQKE-II ASCII `.sdf` spectral density file.

    Returns (list of (wg_rad_s, g_m2_s3) windows, motion_type).
    """
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    pos = 0
    windows: List[Tuple[List[float], List[float]]] = []
    motion_type = "acceleration"

    first_hdr = lines[pos].split()
    nev = int(first_hdr[0])

    for _ in range(nev):
        hdr = lines[pos].split()
        nw = int(hdr[1]) if len(hdr) > 1 else int(hdr[0])
        pos += 1
        axis_type = lines[pos].lower()
        pos += 1
        unit_str = lines[pos]
        pos += 1

        u_low = unit_str.lower()
        if "*sec" in u_low or "*s" in u_low:
            motion_type = "displacement"
        elif "/sec^3" in u_low or "/sec**3" in u_low or "/s^3" in u_low:
            motion_type = "acceleration"
        elif "/sec" in u_low or "/s" in u_low:
            motion_type = "velocity"

        lscale = _length_scale_to_meters(unit_str)
        g_scale = lscale ** 2

        wg: List[float] = []
        gv: List[float] = []
        for _k in range(nw):
            toks = lines[pos].split()
            pos += 1
            xval, yval = float(toks[0]), float(toks[1])
            if "period" in axis_type:
                xval = (TWO_PI / xval) if xval > 0 else 1e15
            wg.append(xval)
            gv.append(yval * g_scale)
        windows.append((wg, gv))

    return windows, motion_type


def parse_simqke2_tym(text: str) -> Tuple[np.ndarray, np.ndarray, List[Tuple[float, float, float]], str]:
    """Parse SIMQKE-II ASCII `.tym` time history file.

    Returns (time_arr, histories [nkp, nts] in m/s^2, coords, unit_str).
    """
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    # Line 0: title, Line 1: units, Line 2: NTS NPT [NKP]
    unit_str = lines[1]
    lscale = _length_scale_to_meters(unit_str)
    meta = [int(t) for t in lines[2].split()]
    nts, npt = meta[0], meta[1]

    coords: List[Tuple[float, float, float]] = []
    pos = 3
    for _ in range(npt):
        c = [float(t) for t in lines[pos].split()]
        coords.append((c[0], c[1], c[2]))
        pos += 1

    times = np.zeros(nts, dtype=np.float64)
    hist = np.zeros((npt, nts), dtype=np.float64)
    for j in range(nts):
        vals = [float(t) for t in lines[pos].split()]
        pos += 1
        times[j] = vals[0]
        for i in range(npt):
            hist[i, j] = vals[i + 1] * lscale

    return times, hist, coords, unit_str


def parse_simqke2_dat(text: str) -> dict:
    """Parse a SIMQKE-II job control `.dat` file (e.g., examp.dat) into structured fields."""
    lines = [ln.rstrip("\r\n") for ln in text.splitlines() if ln.strip()]

    def _after_dots(ln: str) -> str:
        # SIMQKE-II .dat lines use spaced dots like ". . . . .  value"
        if ". ." in ln or ".." in ln:
            parts = ln.split(". ")
            return parts[-1].strip().lstrip(".").strip()
        return ln.strip()

    title = lines[0].strip()
    npt = int(_after_dots(lines[3]).split()[0])
    nkp = int(_after_dots(lines[4]).split()[0])
    tym_file = _after_dots(lines[5]).split()[0]
    sdf_file = _after_dots(lines[6]).split()[0]
    dt = float(_after_dots(lines[7]).split()[0])
    nts = int(_after_dots(lines[8]).split()[0])
    sub_toks = [int(x) for x in _after_dots(lines[9]).split()]
    nev = sub_toks[0]
    subwindow_sizes = sub_toks[1 : 1 + nev]
    corr_func = _after_dots(lines[10]).split()[0]
    corr_params = [float(x) for x in _after_dots(lines[11]).split()]
    seed = int(_after_dots(lines[15]).split()[0])

    coords: List[Tuple[float, float, float]] = []
    for ln in lines[17 : 17 + npt]:
        toks = ln.split()
        coords.append((float(toks[1]), float(toks[2]), float(toks[3])))

    return {
        "title": title,
        "npt": npt,
        "nkp": nkp,
        "tym_file": tym_file,
        "sdf_file": sdf_file,
        "dt": dt,
        "nts": nts,
        "subwindow_sizes": subwindow_sizes,
        "corr_func": corr_func,
        "corr_params": corr_params,
        "seed": seed,
        "coords": coords,
    }


def export_simqke2_csv(result: Simqke2Result) -> str:
    """Export all SIMQKE-II station histories as CSV."""
    header = ["time_s"] + [
        f"pt{i + 1}_{'known' if i < result.nkp else 'sim'}_{result.unit_label.replace('/', '_per_').replace('^', '')}"
        for i in range(result.npt)
    ]
    lines = [",".join(header)]
    for j in range(result.nts):
        row = [f"{result.time[j]:.5f}"] + [
            f"{result.histories[i, j]:.6e}" for i in range(result.npt)
        ]
        lines.append(",".join(row))
    return "\n".join(lines) + "\n"


def export_simqke2_tym(result: Simqke2Result) -> str:
    """Export SIMQKE-II histories in classic `.tym` ASCII format."""
    lines = [
        result.config.title,
        result.unit_label.replace("/s^2", "/sec^2").replace("/s", "/sec"),
        f"{result.nts} {result.npt} {result.nkp}",
    ]
    for x, y, z in result.config.coords:
        lines.append(f"{x:.4f} {y:.4f} {z:.4f}")
    for j in range(result.nts):
        vals = " ".join(f"{result.histories[i, j]:14.6e}" for i in range(result.npt))
        lines.append(f"{result.time[j]:14.6e} {vals}")
    return "\n".join(lines) + "\n"
