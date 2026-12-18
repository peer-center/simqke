"""SIMQKE-1: Simulation of Earthquake Ground Motions (MIT 1976 / Blake 1988).

Pure-Python / NumPy implementation reproducing the original Fortran 77
algorithm (Vanmarcke, Cornell, Gasparini, Hou 1976) with optional
Edmund Booth (1999) bug fixes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

G_IN_S2 = 386.4  # 32.2 ft/s^2 * 12 in/ft (exact SIMQKE-1 constant)
G_M_S2 = 9.80665
IN_TO_M = 0.0254
TWO_PI_LEGACY = 6.2832  # Used in SIMQKE.FOR main routine
TWO_PI_SPECT = 6.2831854  # Used in SIMQKE.FOR SPECT routine


@dataclass
class Simqke1Config:
    title: str = "SIMQKE-1 Synthetic Ground Motion"
    ts: float = 0.02
    tl: float = 3.0
    tmin: float = 0.0
    tmax: float = 0.0
    icase: int = 2  # 1=2s ramp+stationary, 2=trapezoidal, 3=exponential, 4=compound
    trise: float = 2.0
    tlvl: float = 15.0
    dur: float = 20.0
    ao: float = 0.0
    alfao: float = 0.0
    betao: float = 0.0
    ipow: int = 2
    delt: float = 0.01
    agmx: float = 1.0  # Peak ground acceleration in g
    seed: int = 1235
    damping_ratios: List[float] = field(default_factory=lambda: [0.02, 0.05, 0.10])
    ncycle: int = 1
    npa: int = 1
    nkk: int = 200
    target_periods: List[float] = field(
        default_factory=lambda: [0.0143, 0.0263, 0.1064, 0.2444, 3.333, 5.0]
    )
    # Target pseudo-velocity spectrum Sv in in/s (when unit_system='imperial')
    # or m/s (when unit_system='si'), OR target Sa in g when target_type='sa_g'
    target_values: List[float] = field(
        default_factory=lambda: [1.0, 1.9, 22.0, 75.0, 95.0, 60.0]
    )
    target_type: str = "sv"  # 'sv' (velocity spectrum) or 'sa_g' (accel spectrum in g)
    unit_system: str = "imperial"  # 'imperial' (in, in/s, g) or 'si' (m, m/s, g)
    custom_psd_w: Optional[List[float]] = None
    custom_psd_g: Optional[List[float]] = None
    apply_booth_fixes: bool = False


@dataclass
class Simqke1MotionResult:
    index: int
    seed_used: int
    time: np.ndarray  # seconds
    acc_g: np.ndarray  # g
    vel: np.ndarray  # in/s or m/s depending on unit_system
    disp: np.ndarray  # in or m depending on unit_system
    pga_g: float
    pgv: float
    pgd: float
    arias_intensity: float  # m/s
    final_velocity: float
    max_acc_before_correction: float
    time_max_before_correction: float
    central_freq_rad: float
    central_period_s: float
    num_phase_angles: int
    w_begin: float
    w_end: float
    # Response spectra: shape (ndamp, nkk)
    sv_calc: np.ndarray  # in/s or m/s
    sa_calc_g: np.ndarray  # pseudo-acceleration in g
    sd_calc: np.ndarray  # in or m
    time_of_max: np.ndarray  # seconds
    final_gwk: np.ndarray  # PSD in increasing frequency order
    cycle_errors_pct: List[float] = field(default_factory=list)


@dataclass
class Simqke1Result:
    config: Simqke1Config
    periods: np.ndarray  # seconds, ascending (length nkk)
    frequencies_hz: np.ndarray  # Hz
    omega: np.ndarray  # rad/s, ascending (wb)
    target_sv: Optional[np.ndarray]  # in/s or m/s
    target_sa_g: Optional[np.ndarray]  # g
    initial_gwk: np.ndarray  # aligned with omega (ascending frequency)
    peak_factors_r: Optional[np.ndarray]
    wcp: Optional[float]
    qp: Optional[float]
    process_std_g: Optional[float]
    motions: List[Simqke1MotionResult]
    velocity_unit: str
    displacement_unit: str


def pltx2(xmin: float, xmax: float, npoint: int) -> np.ndarray:
    """Logarithmically spaced periods matching SIMQKE.FOR PLTX2."""
    if npoint < 2:
        raise ValueError("nkk must be at least 2")
    idx = np.arange(npoint, dtype=np.float64)
    space = math.log10(xmax / xmin) / (npoint - 1)
    x = xmin * np.power(10.0, space * idx)
    x[0] = xmin
    x[-1] = xmax
    return x


def polate(
    xin: Sequence[float], yin: Sequence[float], xout: np.ndarray
) -> np.ndarray:
    """Log-log interpolation matching SIMQKE.FOR POLATE."""
    xa = np.asarray(xin, dtype=np.float64)
    ya = np.asarray(yin, dtype=np.float64)
    if len(xa) < 2 or len(xa) != len(ya):
        raise ValueError("Target spectrum requires at least 2 (period, value) pairs.")
    order = np.argsort(xa)
    xa = xa[order]
    ya = ya[order]
    if np.any(xa <= 0) or np.any(ya <= 0):
        raise ValueError("Target spectrum periods and values must be strictly positive.")
    # Clamp slightly out-of-range queries or raise? Raise if strictly outside
    # (with tiny float tolerance).
    if xout[0] < xa[0] * (1.0 - 1e-9) or xout[-1] > xa[-1] * (1.0 + 1e-9):
        raise ValueError(
            f"Requested period range [{xout[0]:.4g}, {xout[-1]:.4g}] s exceeds "
            f"target spectrum range [{xa[0]:.4g}, {xa[-1]:.4g}] s."
        )
    xc = np.clip(xout, xa[0], xa[-1])
    log_y = np.interp(np.log(xc), np.log(xa), np.log(ya))
    return np.exp(log_y)


def svgw(
    w: np.ndarray,
    sv: np.ndarray,
    s: float,
    beta: float,
    p: float = 0.368,
) -> Tuple[np.ndarray, np.ndarray, float, float, float]:
    """Vanmarcke iterative spectral density from target velocity spectrum (SVGW)."""
    nkk = len(w)
    pi = 3.14159
    pi2 = 6.2831852
    gw = np.zeros(nkk, dtype=np.float64)
    rr = np.zeros(nkk, dtype=np.float64)
    gsum = 0.0
    ln_p = math.log(p)

    for i in range(nkk):
        nw = nkk - 1 - i
        wi = float(w[i])
        pow_val = 2.0 * beta * wi * s
        trans = 1.0 if pow_val > 50.0 else (1.0 - math.exp(-pow_val))
        bs = beta / max(trans, 1e-12)
        qys = math.sqrt(4.0 * bs / pi)
        xsp = -wi * s / (pi2 * ln_p)
        rstar = math.sqrt(max(2.0 * math.log(max(2.0 * xsp, 1.0001)), 1e-12))
        et = -rstar * qys * math.sqrt(pi / 2.0)
        arg = max(2.0 * xsp * (1.0 - math.exp(et)), 1.0001)
        rsp = math.sqrt(2.0 * math.log(arg))
        rr[i] = rsp
        val = (4.0 * bs / (wi * pi)) * ((float(sv[nw]) * wi / rsp) ** 2 - gsum)
        if val <= 0.01:
            val = 0.01
        gw[i] = val
        if i == 0:
            gsum = 0.5 * wi * val
        else:
            gsum += val * (wi - float(w[i - 1]))

    xlam0 = 0.0
    xlam1 = 0.0
    xlam2 = 0.0
    for i in range(1, nkk):
        dumx = 0.5 * (gw[i] + gw[i - 1])
        dumy = w[i] - w[i - 1]
        if gw[i] < gw[i - 1]:
            a_val, b_val = gw[i], gw[i - 1]
            wbar = dumy * (2.0 * b_val + a_val) / (3.0 * (a_val + b_val))
            wstar = w[i] - wbar
        else:
            a_val, b_val = gw[i - 1], gw[i]
            wbar = dumy * (2.0 * b_val + a_val) / (3.0 * (a_val + b_val))
            wstar = w[i - 1] + wbar
        area = dumx * dumy
        xlam0 += area
        xlam1 += wstar * area
        xlam2 += (wstar ** 2) * area

    wcp = math.sqrt(xlam2 / xlam0) if xlam0 > 0 else 0.0
    ratio = (xlam1 ** 2) / (xlam0 * xlam2) if (xlam0 > 0 and xlam2 > 0) else 1.0
    qp = math.sqrt(max(0.0, 1.0 - ratio))
    return gw, rr, wcp, qp, xlam0


def _interp_dummy(fq: np.ndarray, wb: np.ndarray, gwk: np.ndarray) -> np.ndarray:
    """Piecewise linear interpolation with constant end clamping (DUMMY)."""
    return np.interp(fq, wb, gwk, left=gwk[0], right=gwk[-1])


def _interp_dummx(fq: np.ndarray, wb: np.ndarray, gwk: np.ndarray) -> np.ndarray:
    """Nearest-midpoint step interpolation matching SIMQKE.FOR DUMMX."""
    idx = np.searchsorted(wb, fq, side="left")
    out = np.empty_like(fq)
    for k, (w, j) in enumerate(zip(fq, idx)):
        if j <= 0:
            out[k] = gwk[0]
        elif j >= len(wb):
            out[k] = gwk[-1]
        elif w == wb[j]:
            out[k] = gwk[j]
        else:
            mid = 0.5 * (wb[j] + wb[j - 1])
            out[k] = gwk[j - 1] if w <= mid else gwk[j]
    return out


def _legacy_phases(ix: int, nfq: int) -> Tuple[np.ndarray, int]:
    """Exact PC-DOS SIMQKE.FOR LCG random phase generator."""
    pa = np.empty(nfq, dtype=np.float64)
    for i in range(nfq):
        iy = (ix * 106 + 1283) % 6075
        yfl = int((1001 * iy) / 6075) / 1000.0
        pa[i] = TWO_PI_LEGACY * yfl
        ix = iy
    return pa, ix


def _compute_envelope(
    cfg: Simqke1Config, t: np.ndarray
) -> np.ndarray:
    """Compute intensity envelope I(t) for icase 1..4."""
    n = len(t)
    env = np.zeros(n, dtype=np.float64)
    ti = t[1:]  # SIMQKE leaves index 0 at 0.0

    trise = cfg.trise
    tlvl = cfg.tlvl
    dur = cfg.dur

    if cfg.icase <= 2:
        if trise <= 0.0:
            trise = 0.25 * dur
            tlvl = 0.0
        if cfg.icase == 1:
            tx = 2.0
            ftc1 = 0.5
            ft = np.where(ti <= tx, ftc1 * ti, 1.0)
        else:
            # Trapezoidal envelope
            ftc1 = 1.0 / trise
            if cfg.apply_booth_fixes:
                # Booth A4: tlvl is elapsed time at end of plateau
                t_end_plateau = tlvl if tlvl > trise else trise + tlvl
            else:
                t_end_plateau = trise + tlvl
            decay_len = max(dur - t_end_plateau, 1e-9)
            ftc2 = -1.0 / decay_len
            ft = np.where(
                ti <= trise,
                ftc1 * ti,
                np.where(ti <= t_end_plateau, 1.0, 1.0 + (ti - t_end_plateau) * ftc2),
            )
            ft = np.maximum(ft, 0.0)
    elif cfg.icase == 3:
        # Exponential envelope: AO * (exp(-alfao*t) - exp(-betao*t))
        alfao = cfg.alfao
        betao = cfg.betao
        if cfg.apply_booth_fixes and alfao > 0 and betao > 0 and abs(betao - alfao) > 1e-12:
            t00 = (math.log(betao) - math.log(alfao)) / (betao - alfao)
            denom = math.exp(-alfao * t00) - math.exp(-betao * t00)
            ao = 1.0 / denom if abs(denom) > 1e-12 else 1.0
        else:
            ao = cfg.ao if cfg.ao != 0.0 else 1.0
        ft = ao * (np.exp(-alfao * ti) - np.exp(-betao * ti))
    elif cfg.icase == 4:
        # Compound envelope
        ipow = max(int(cfg.ipow), 1)
        t_rise = max(trise, 1e-9)
        if cfg.apply_booth_fixes:
            t_end_plateau = tlvl if tlvl > t_rise else t_rise + tlvl
            ft = np.where(
                ti < t_rise,
                np.power(ti / t_rise, ipow),
                np.where(
                    ti < t_end_plateau,
                    1.0,
                    np.exp(-cfg.alfao * (ti - t_end_plateau)),
                ),
            )
        else:
            # Original Fortran quirk: checks ti < tlvl + trise, decays as exp(-alfao*(ti - tlvl))
            ft = np.where(
                ti < t_rise,
                np.power(ti / t_rise, ipow),
                np.where(
                    ti < (tlvl + t_rise),
                    1.0,
                    np.exp(-cfg.alfao * (ti - tlvl)),
                ),
            )
    else:
        raise ValueError(f"Unsupported icase={cfg.icase}. Must be 1, 2, 3, or 4.")

    env[1:] = ft
    return env


def _pcn04_vectorized(
    d: float, w: np.ndarray, delt: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact Nigam-Jennings transition matrices A and B from SIMQKE.FOR PCN04."""
    dw = d * w
    d2 = d * d
    a0 = np.exp(-dw * delt)
    a1 = w * np.sqrt(1.0 - d2)
    ad1 = a1 * delt
    a2 = np.sin(ad1)
    a3 = np.cos(ad1)
    w2 = w * w
    a4 = (2.0 * d2 - 1.0) / w2
    a5 = d / w
    a6 = 2.0 * a5 / w2
    a7 = 1.0 / w2
    a8 = (a1 * a3 - dw * a2) * a0
    a9 = -(a1 * a2 + dw * a3) * a0
    a10 = a8 / a1
    a11 = a0 / a1
    a12 = a11 * a2
    a13 = a0 * a3
    a14 = a10 * a4
    a15 = a12 * a4
    a16 = a6 * a13
    a17 = a9 * a6

    a11_m = a0 * (dw * a2 / a1 + a3)
    a12_m = a12
    a21_m = a10 * dw + a9
    a22_m = a10

    b11_m = (-a15 - a16 + a6) / delt - a12 * a5 - a7 * a13
    b12_m = (a15 + a16 - a6) / delt + a7
    b21_m = (-a14 - a17 - a7) / delt - a10 * a5 - a9 * a7
    b22_m = (a14 + a17 + a7) / delt

    return a11_m, a12_m, a21_m, a22_m, b11_m, b12_m, b21_m, b22_m


def compute_response_spectra(
    acc: np.ndarray,
    dt: float,
    periods: np.ndarray,
    damping_ratios: Sequence[float],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute SDOF pseudo-velocity (signed/unsigned), max displacement, and time of max.

    Exact vectorized port of SIMQKE.FOR SPECT / PCN04.
    `acc` can be in any acceleration unit (e.g., in/s^2 or m/s^2);
    returned `vmax` is in velocity units (acc_unit * s) and `dmax` in disp units (acc_unit * s^2).
    """
    n = len(acc)
    pd = np.maximum(np.asarray(periods, dtype=np.float64), 0.001)
    n_p = len(pd)
    n_d = len(damping_ratios)

    vmax = np.zeros((n_d, n_p), dtype=np.float64)
    dmax_abs = np.zeros((n_d, n_p), dtype=np.float64)
    t_at_max = np.zeros((n_d, n_p), dtype=np.float64)

    # Sub-step counts L matching SPECT: DELP=P/10; L=INT(DEL/DELP + 1 - 1e-5)
    l_arr = np.floor(dt / (pd / 10.0) + 1.0 - 1e-5).astype(np.int64)
    l_arr = np.maximum(l_arr, 1)
    unique_ls = np.unique(l_arr)

    for j_d, damp in enumerate(damping_ratios):
        for l_val in unique_ls:
            mask = np.where(l_arr == l_val)[0]
            p_grp = pd[mask]
            w_grp = TWO_PI_SPECT / p_grp
            dt_sub = dt / float(l_val)
            a11, a12, a21, a22, b11, b12, b21, b22 = _pcn04_vectorized(
                float(damp), w_grp, np.full_like(w_grp, dt_sub)
            )
            # Free vibration tail length IA = int(2 * P / dt_sub + 1e-5)
            ia_grp = np.floor(2.0 * p_grp / dt_sub + 1e-5).astype(np.int64)
            max_steps = n - 1 + int(ia_grp.max())

            # Build subdivided excitation once for this L value
            total_sub = max_steps * int(l_val)
            g_pad = np.zeros(max_steps + 1, dtype=np.float64)
            g_pad[:n] = acc

            if l_val == 1:
                g1_seq = g_pad[:-1]
                g2_seq = g_pad[1:]
            else:
                frac = np.arange(l_val, dtype=np.float64) / float(l_val)
                slopes = g_pad[1:] - g_pad[:-1]
                g1_seq = (g_pad[:-1, None] + slopes[:, None] * frac[None, :]).ravel()
                g2_seq = (
                    g_pad[:-1, None] + slopes[:, None] * (frac[None, :] + 1.0 / l_val)
                ).ravel()

            # Number of substeps active per period in this group
            active_limit = (n - 1 + ia_grp) * int(l_val)

            x1 = np.zeros(len(mask), dtype=np.float64)
            x2 = np.zeros(len(mask), dtype=np.float64)
            dm = np.zeros(len(mask), dtype=np.float64)
            td = np.zeros(len(mask), dtype=np.float64)

            for step in range(total_sub):
                g1 = g1_seq[step]
                g2 = g2_seq[step]
                ty1 = a11 * x1 + a12 * x2 - b11 * g1 - b12 * g2
                ty2 = a21 * x1 + a22 * x2 - b21 * g1 - b22 * g2
                active = step < active_limit
                better = active & (np.abs(ty1) > np.abs(dm))
                if np.any(better):
                    dm[better] = ty1[better]
                    td[better] = step * dt_sub
                x1 = np.where(active, ty1, x1)
                x2 = np.where(active, ty2, x2)

            vmax[j_d, mask] = w_grp * dm
            dmax_abs[j_d, mask] = np.abs(dm)
            t_at_max[j_d, mask] = td

    return vmax, dmax_abs, t_at_max


def run_simqke1(cfg: Simqke1Config) -> Simqke1Result:
    """Execute a full SIMQKE-1 simulation and return structured results."""
    if cfg.ts <= 0 or cfg.tl <= cfg.ts:
        raise ValueError("Require 0 < ts < tl.")
    if cfg.delt <= 0 or cfg.dur <= cfg.delt:
        raise ValueError("Require 0 < delt < dur.")
    if cfg.agmx <= 0:
        raise ValueError("Peak ground acceleration (agmx) must be positive.")
    if not cfg.damping_ratios:
        raise ValueError("At least one damping ratio is required.")
    if cfg.ncycle < 1 or cfg.npa < 1:
        raise ValueError("ncycle and npa must be >= 1.")

    use_si = cfg.unit_system.lower() == "si"
    vel_unit = "m/s" if use_si else "in/s"
    disp_unit = "m" if use_si else "in"
    in_per_unit = (1.0 / IN_TO_M) if use_si else 1.0  # convert user length -> inches

    # Internal SIMQKE-1 calculation runs in inches & seconds so all legacy
    # constants (386.4, GW floor 0.01, etc.) remain 100% consistent.
    agmx_in = cfg.agmx * G_IN_S2
    tq = pltx2(cfg.ts, cfg.tl, cfg.nkk)
    frq = 1.0 / tq
    wb = (TWO_PI_LEGACY / tq)[::-1]  # ascending angular frequency

    tmin1 = cfg.tmin if cfg.tmin > 0 else cfg.ts
    tmax1 = cfg.tmax if cfg.tmax > 0 else cfg.tl
    wl = TWO_PI_LEGACY / tmin1
    ws = TWO_PI_LEGACY / tmax1

    betas = 0.005
    betal = 0.2
    wend = wl * (1.0 + 5.0 * betal) if (5.0 * betal >= 1.0) else 2.0 * wl
    wbegin = ws * (1.0 - 10.0 * betal) if (betal < 0.05) else 0.5 * ws

    # Target response velocity spectrum in in/s
    sv_in: Optional[np.ndarray] = None
    if cfg.target_periods and cfg.target_values:
        t_in = np.asarray(cfg.target_periods, dtype=np.float64)
        v_in = np.asarray(cfg.target_values, dtype=np.float64)
        if cfg.target_type == "sa_g":
            # Sv [in/s] = Sa [g] * 386.4 * T / (2*pi)
            sv_pts_in = v_in * G_IN_S2 * t_in / (2.0 * math.pi)
        else:
            sv_pts_in = v_in * in_per_unit
        sv_in = polate(t_in, sv_pts_in, tq)

    # Initial power spectral density GWK0 (aligned with wb, ascending omega)
    rr: Optional[np.ndarray] = None
    wcp: Optional[float] = None
    qp: Optional[float] = None
    proc_std_g: Optional[float] = None

    if cfg.custom_psd_w and cfg.custom_psd_g:
        w0 = np.asarray(cfg.custom_psd_w, dtype=np.float64)
        g0 = np.asarray(cfg.custom_psd_g, dtype=np.float64) * (in_per_unit ** 2)
        gwk0 = polate(w0, g0, wb)
    else:
        if sv_in is None:
            raise ValueError("Provide either a target response spectrum or custom PSD.")
        t_eff = (cfg.dur + cfg.tlvl) / 2.0
        gwk0, rr, wcp, qp, xlam0 = svgw(wb, sv_in, t_eff, cfg.damping_ratios[0])
        proc_std_g = math.sqrt(max(xlam0, 0.0)) / G_IN_S2

    # Build discrete frequency grid FQ, DW
    fq_list: List[float] = []
    dw_list: List[float] = []
    w_cur = wbegin
    while True:
        delw = betas * w_cur
        w_cur = w_cur + delw
        fq_list.append(w_cur)
        dw_list.append(delw)
        if w_cur >= wend:
            break
    fq = np.asarray(fq_list, dtype=np.float64)
    dw = np.asarray(dw_list, dtype=np.float64)
    nfq = len(fq)

    naccg = int(cfg.dur / cfg.delt + 1.000001)
    time_arr = np.arange(naccg, dtype=np.float64) * cfg.delt
    envelope = _compute_envelope(cfg, time_arr)

    ix = (int(cfg.seed) // 2) * 2 + 1
    rng_modern = np.random.default_rng(int(cfg.seed))

    motions: List[Simqke1MotionResult] = []

    for m_idx in range(cfg.npa):
        seed_used = ix if not cfg.apply_booth_fixes else int(cfg.seed) + m_idx
        gwk = gwk0.copy()
        gwg_base = _interp_dummy(fq, wb, gwk)
        areag = float(np.sum(gwg_base * dw))
        sigms = float(np.sum(gwg_base * dw * fq * fq))
        wa = math.sqrt(sigms / areag) if areag > 0 else 0.0
        ta = TWO_PI_LEGACY / wa if wa > 0 else 0.0

        # Random phase angles
        if cfg.apply_booth_fixes:
            pa = rng_modern.uniform(0.0, 2.0 * math.pi, size=nfq)
        else:
            pa, ix = _legacy_phases(ix, nfq)

        cycle_errors: List[float] = []
        accg_in = np.zeros(naccg, dtype=np.float64)
        amax_before = 0.0
        tmax_before = 0.0
        vmax_in = np.zeros((len(cfg.damping_ratios), cfg.nkk), dtype=np.float64)
        dmax_in = np.zeros((len(cfg.damping_ratios), cfg.nkk), dtype=np.float64)
        tmd = np.zeros((len(cfg.damping_ratios), cfg.nkk), dtype=np.float64)

        for icycle in range(1, cfg.ncycle + 1):
            if icycle == 1:
                gwg = gwg_base * dw * 2.0
            else:
                gwg = _interp_dummx(fq, wb, gwk) * dw * 2.0
            amps = np.sqrt(np.abs(gwg))

            # Vectorized sinusoid superposition: accg[k] = sum_m A_m sin(pa_m + fq_m * t_k)
            accg_in = np.zeros(naccg, dtype=np.float64)
            # Chunked matrix multiply to keep memory low for large nfq x naccg
            chunk = 256
            t_nz = time_arr[1:]
            for c0 in range(0, nfq, chunk):
                c1 = min(c0 + chunk, nfq)
                phases = pa[c0:c1, None] + fq[c0:c1, None] * t_nz[None, :]
                accg_in[1:] += amps[c0:c1] @ np.sin(phases)

            # Apply intensity envelope
            accg_in = accg_in * envelope

            # Max before baseline correction
            idx_max_b = int(np.argmax(np.abs(accg_in)))
            amax_before = float(accg_in[idx_max_b])
            tmax_before = float(time_arr[idx_max_b])

            if not cfg.apply_booth_fixes:
                # Original SIMQKE-1 quadratic baseline correction
                vel_raw = np.cumsum(accg_in) * cfg.delt
                t1_vec = -0.5 * cfg.delt + (np.arange(1, naccg + 1) * cfg.delt)
                t_end = float(t1_vec[-1])
                beta1 = float(np.sum(vel_raw * t1_vec) * cfg.delt / (t_end ** 3))
                beta2 = float(np.sum(vel_raw * (t1_vec ** 2)) * cfg.delt / (t_end ** 4))
                beta3 = float(np.sum(vel_raw * (t1_vec ** 3)) * cfg.delt / (t_end ** 5))
                c1 = 300.0 * beta1 - 900.0 * beta2 + 630.0 * beta3
                c2 = (-1800.0 * beta1 + 5760.0 * beta2 - 4200.0 * beta3) / t_end
                c3 = (1890.0 * beta1 - 6300.0 * beta2 + 4725.0 * beta3) / (t_end ** 2)
                accg_in = accg_in - c1 - c2 * time_arr - c3 * (time_arr ** 2)

                # Peak adjustment (single peak == agmx_in)
                gamx_idx = int(np.argmax(np.abs(accg_in)))
                gamx = float(np.abs(accg_in[gamx_idx]))
                if gamx > 0:
                    ttt = gamx / agmx_in
                    if ttt > 1.0:
                        over = np.abs(accg_in) > agmx_in
                        accg_in[over] = accg_in[over] / ttt
                    else:
                        accg_in[gamx_idx] = accg_in[gamx_idx] / ttt
            else:
                # Booth (1999) A1 fix: peak adjust first, then apply envelope-shaped
                # acceleration pulse so acc[0] == 0 and final velocity == 0 exactly.
                gamx_idx = int(np.argmax(np.abs(accg_in)))
                gamx = float(np.abs(accg_in[gamx_idx]))
                if gamx > 0:
                    ttt = gamx / agmx_in
                    if ttt > 1.0:
                        over = np.abs(accg_in) > agmx_in
                        accg_in[over] = accg_in[over] / ttt
                    else:
                        accg_in[gamx_idx] = accg_in[gamx_idx] / ttt
                env_area = float(np.sum(envelope) * cfg.delt)
                final_v = float(np.sum(accg_in) * cfg.delt)
                if env_area > 1e-12:
                    accg_in = accg_in - (final_v / env_area) * envelope

            damps_to_run = (
                [cfg.damping_ratios[0]] if icycle < cfg.ncycle else list(cfg.damping_ratios)
            )
            vmax_in, dmax_in, tmd = compute_response_spectra(
                accg_in, cfg.delt, tq, damps_to_run
            )

            if sv_in is not None:
                calc_abs = np.maximum(np.abs(vmax_in[0]), 1e-12)
                pct_err = float(np.mean(np.abs((calc_abs / sv_in - 1.0) * 100.0)))
                cycle_errors.append(pct_err)

                if icycle < cfg.ncycle:
                    amult = sv_in / calc_abs
                    # Update gwk (stored in ascending omega, opposite of tq)
                    gwk = gwk * (amult[::-1] ** 2)

        # Final velocity & displacement integration
        vel_in = np.zeros(naccg, dtype=np.float64)
        vel_in[1:] = np.cumsum(accg_in[1:]) * cfg.delt
        disp_in = np.zeros(naccg, dtype=np.float64)
        disp_in[1:] = np.cumsum(vel_in[1:]) * cfg.delt

        acc_g = accg_in / G_IN_S2
        acc_m_s2 = acc_g * G_M_S2
        arias = float((math.pi / (2.0 * G_M_S2)) * np.trapezoid(acc_m_s2 ** 2, time_arr))

        out_scale = IN_TO_M if use_si else 1.0
        vel_out = vel_in * out_scale
        disp_out = disp_in * out_scale
        sv_out = np.abs(vmax_in) * out_scale
        sd_out = dmax_in * out_scale
        # Pseudo-acceleration Sa [g] = (2*pi/T) * Sv [in/s] / 386.4
        sa_g = (np.abs(vmax_in) * (TWO_PI_SPECT / tq[None, :])) / G_IN_S2

        motions.append(
            Simqke1MotionResult(
                index=m_idx + 1,
                seed_used=seed_used,
                time=time_arr,
                acc_g=acc_g,
                vel=vel_out,
                disp=disp_out,
                pga_g=float(np.max(np.abs(acc_g))),
                pgv=float(np.max(np.abs(vel_out))),
                pgd=float(np.max(np.abs(disp_out))),
                arias_intensity=arias,
                final_velocity=float(vel_out[-1]),
                max_acc_before_correction=amax_before * out_scale,
                time_max_before_correction=tmax_before,
                central_freq_rad=wa,
                central_period_s=ta,
                num_phase_angles=nfq,
                w_begin=wbegin,
                w_end=wend,
                sv_calc=sv_out,
                sa_calc_g=sa_g,
                sd_calc=sd_out,
                time_of_max=tmd,
                final_gwk=gwk * (out_scale ** 2),
                cycle_errors_pct=cycle_errors,
            )
        )

    out_scale = IN_TO_M if use_si else 1.0
    target_sv_out = (sv_in * out_scale) if sv_in is not None else None
    target_sa_out = (
        (sv_in * (TWO_PI_SPECT / tq) / G_IN_S2) if sv_in is not None else None
    )

    return Simqke1Result(
        config=cfg,
        periods=tq,
        frequencies_hz=frq,
        omega=wb,
        target_sv=target_sv_out,
        target_sa_g=target_sa_out,
        initial_gwk=gwk0 * (out_scale ** 2),
        peak_factors_r=rr,
        wcp=wcp,
        qp=qp,
        process_std_g=proc_std_g,
        motions=motions,
        velocity_unit=vel_unit,
        displacement_unit=disp_unit,
    )


def parse_simqke1_dat(text: str) -> Simqke1Config:
    """Parse a classic free-format SIMQKE-1 .DAT input file."""
    raw_lines = [ln.rstrip("\r\n") for ln in text.splitlines() if ln.strip()]
    if len(raw_lines) < 5:
        raise ValueError("SIMQKE-1 .DAT file has too few lines.")

    title = raw_lines[0].strip()

    def _nums(idx: int) -> List[float]:
        return [float(tok) for tok in raw_lines[idx].replace(",", " ").split()]

    l2 = _nums(1)
    ts, tl = l2[0], l2[1]
    tmin = l2[2] if len(l2) > 2 else 0.0
    tmax = l2[3] if len(l2) > 3 else 0.0

    l3 = _nums(2)
    icase = int(l3[0])
    trise, tlvl, dur = l3[1], l3[2], l3[3]
    ao = l3[4] if len(l3) > 4 else 0.0
    alfao = l3[5] if len(l3) > 5 else 0.0
    betao = l3[6] if len(l3) > 6 else 0.0
    ipow = int(l3[7]) if len(l3) > 7 else 2

    l4 = _nums(3)
    delt, agmx = l4[0], l4[1]
    seed = int(l4[2])
    ndamp = int(l4[3])
    ncycle = int(l4[4])
    npa = int(l4[5])
    nkk = abs(int(l4[6]))
    nres = int(l4[7])
    ngwk = int(l4[8]) if len(l4) > 8 else 0

    # Collect remaining numeric tokens for damping, target spectrum, and optional PSD
    rem_tokens: List[float] = []
    for ln in raw_lines[4:]:
        for tok in ln.replace(",", " ").split():
            rem_tokens.append(float(tok))

    pos = 0
    damping_ratios = rem_tokens[pos : pos + ndamp]
    pos += ndamp

    target_periods: List[float] = []
    target_values: List[float] = []
    for _ in range(nres):
        if pos + 1 >= len(rem_tokens):
            break
        target_periods.append(rem_tokens[pos])
        target_values.append(rem_tokens[pos + 1])
        pos += 2

    custom_psd_w: Optional[List[float]] = None
    custom_psd_g: Optional[List[float]] = None
    if ngwk > 0:
        custom_psd_w = []
        custom_psd_g = []
        for _ in range(ngwk):
            if pos + 1 >= len(rem_tokens):
                break
            custom_psd_w.append(rem_tokens[pos])
            custom_psd_g.append(rem_tokens[pos + 1])
            pos += 2

    return Simqke1Config(
        title=title,
        ts=ts,
        tl=tl,
        tmin=tmin,
        tmax=tmax,
        icase=icase,
        trise=trise,
        tlvl=tlvl,
        dur=dur,
        ao=ao,
        alfao=alfao,
        betao=betao,
        ipow=ipow,
        delt=delt,
        agmx=agmx,
        seed=seed,
        damping_ratios=damping_ratios,
        ncycle=ncycle,
        npa=npa,
        nkk=nkk,
        target_periods=target_periods,
        target_values=target_values,
        target_type="sv",
        unit_system="imperial",
        custom_psd_w=custom_psd_w,
        custom_psd_g=custom_psd_g,
        apply_booth_fixes=False,
    )


def export_simqke1_csv(result: Simqke1Result, motion_index: int = 0) -> str:
    """Export simulated time history (t, acc_g, vel, disp) as CSV."""
    m = result.motions[motion_index]
    lines = [
        f"time_s,acc_g,vel_{result.velocity_unit.replace('/', '_per_')},disp_{result.displacement_unit}"
    ]
    for t, a, v, d in zip(m.time, m.acc_g, m.vel, m.disp):
        lines.append(f"{t:.5f},{a:.6e},{v:.6e},{d:.6e}")
    return "\n".join(lines) + "\n"


def export_simqke1_at2(result: Simqke1Result, motion_index: int = 0) -> str:
    """Export simulated accelerogram in PEER NGA .AT2 5-column format."""
    m = result.motions[motion_index]
    npts = len(m.acc_g)
    dt = result.config.delt
    header = [
        "PEER NGA STRONG MOTION DATABASE RECORD (GENERATED BY SIMQKE-1 WEB STUDIO)",
        f"{result.config.title}, REALIZATION {m.index}, SEED={m.seed_used}",
        "ACCELERATION TIME SERIES IN UNITS OF G",
        f"NPTS=  {npts:6d}, DT=   {dt:8.5f} SEC,",
    ]
    rows: List[str] = []
    vals = m.acc_g
    for i in range(0, npts, 5):
        chunk = vals[i : i + 5]
        rows.append("".join(f"{val:15.7e}" for val in chunk))
    return "\n".join(header + rows) + "\n"
