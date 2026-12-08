"""
dbstoi.py — Python implementation of DBSTOI.

Reference:
    A. H. Andersen, J. M. de Haan, Z.-H. Tan, and J. Jensen,
    "Predicting the Intelligibility of Noisy and Non-Linearly Processed
    Binaural Speech," IEEE/ACM TASLP, vol. 24, no. 11, pp. 1908-1920, 2016.
"""
import numpy as np
from scipy.signal import resample_poly
from math import gcd


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def dbstoi(xl, xr, yl, yr, fs):
    """Compute DBSTOI between clean binaural (xl, xr) and processed (yl, yr).

    Parameters
    ----------
    xl, xr : array_like   Clean left / right ear signals.
    yl, yr : array_like   Processed / noisy left / right ear signals.
    fs     : int          Sampling frequency [Hz].

    Returns
    -------
    float   DBSTOI score (higher → more intelligible, ≤ 1).
    """
    # --- Constants -----------------------------------------------------------
    fs_int    = 10000   # internal sample rate [Hz]
    N_frame   = 256     # STFT frame length [samples]
    K_fft     = 512     # FFT size [samples]
    J         = 15      # number of 1/3-octave bands
    mn        = 150     # centre freq of first band [Hz]
    N         = 30      # analysis window length [frames]
    dyn_range = 40      # speech dynamic range [dB]

    tau_min,   tau_max,   ntaus   = -0.001, 0.001, 100
    gamma_min, gamma_max, ngammas = -20.0,  20.0,  40

    sig_del_0  = 65e-6   # ITD jitter [s]
    sig_eps_0  = 1.5     # ILD jitter
    alpha_0_db = 13.0
    tau_0      = 1.6e-3
    p_exp      = 1.6

    # --- Signal preparation --------------------------------------------------
    xl, xr, yl, yr = [np.asarray(s, dtype=float).ravel() for s in (xl, xr, yl, yr)]

    g  = gcd(fs_int, int(fs))
    up, dn = fs_int // g, int(fs) // g
    xl = resample_poly(xl, up, dn)
    xr = resample_poly(xr, up, dn)
    yl = resample_poly(yl, up, dn)
    yr = resample_poly(yr, up, dn)

    xl, xr, yl, yr = _remove_silent_frames(xl, xr, yl, yr, dyn_range, N_frame, N_frame // 2)

    # --- STFT ----------------------------------------------------------------
    H, cf_hz, fids = _thirdoct(fs_int, K_fft, J, mn)
    cf    = 2 * np.pi * cf_hz          # angular centre frequencies
    J_act = H.shape[0]                 # bands that survived the truncation

    hop = N_frame // 2
    xl_hat = _stdft(xl, N_frame, hop, K_fft)[:, :K_fft // 2 + 1].T  # [F, M]
    xr_hat = _stdft(xr, N_frame, hop, K_fft)[:, :K_fft // 2 + 1].T
    yl_hat = _stdft(yl, N_frame, hop, K_fft)[:, :K_fft // 2 + 1].T
    yr_hat = _stdft(yr, N_frame, hop, K_fft)[:, :K_fft // 2 + 1].T

    M     = xl_hat.shape[1]
    n_seg = M - N + 1
    if n_seg <= 0:
        return 0.0

    # --- EC-stage precomputed quantities -------------------------------------
    taus      = np.linspace(tau_min, tau_max, ntaus)
    gammas_db = np.linspace(gamma_min, gamma_max, ngammas)

    # sigma_epsilon and sigma_delta computed from raw dB/seconds values
    sig_eps = (np.sqrt(2) * sig_eps_0
               * (1 + (np.abs(gammas_db) / alpha_0_db) ** p_exp) / 20)  # [ngammas]
    sig_del = np.sqrt(2) * sig_del_0 * (1 + np.abs(taus) / tau_0)       # [ntaus]

    gammas = gammas_db / 20   # log10 amplitude units: 10^gammas = gain

    ln10   = np.log(10)
    pow_2p = 10 ** (2 * gammas)   # [ngammas]
    pow_2n = 10 ** (-2 * gammas)
    pow_p  = 10 **  gammas
    pow_n  = 10 ** (-gammas)
    exp_2s = np.exp(2 * ln10**2 * sig_eps**2)   # [ngammas]

    # --- EC intermediate correlation -----------------------------------------
    d = np.zeros((J_act, n_seg))

    for i in range(J_act):
        fi0, fi1 = fids[i, 0], fids[i, 1]   # 0-indexed inclusive freq edges
        cfi = cf[i]

        e1   = np.exp(-1j * cfi * taus)              # [ntaus]
        e2   = np.exp(-1j * 2 * cfi * taus)          # [ntaus]
        ed   = np.exp(-2 * cfi**2 * sig_del**2)      # [ntaus]
        ejit = np.exp(0.5 * (ln10**2 * sig_eps[None, :]**2
                             - cfi**2 * sig_del[:, None]**2))  # [ntaus, ngammas]

        for j in range(n_seg):
            sx  = xl_hat[fi0:fi1+1, j:j+N]   # [n_freq, N]
            sxr = xr_hat[fi0:fi1+1, j:j+N]
            sy  = yl_hat[fi0:fi1+1, j:j+N]
            syr = yr_hat[fi0:fi1+1, j:j+N]

            # Per-frame power / cross-power, summed over frequency bins
            Lx   = np.sum(np.abs(sx)**2,  axis=0); Lx   -= Lx.mean()    # [N]
            Rx   = np.sum(np.abs(sxr)**2, axis=0); Rx   -= Rx.mean()
            rhox = np.sum(np.conj(sx) * sxr, axis=0); rhox -= rhox.mean()
            Ly   = np.sum(np.abs(sy)**2,  axis=0); Ly   -= Ly.mean()
            Ry   = np.sum(np.abs(syr)**2, axis=0); Ry   -= Ry.mean()
            rhoy = np.sum(np.conj(sy) * syr, axis=0); rhoy -= rhoy.mean()

            # Projections: v[N] @ real(rho[N, ntaus]) → [ntaus]
            # rho[:, None] * e1[None, :] gives [N, ntaus]
            re_rhoy_e1 = np.real(rhoy[:, None] * e1[None, :])   # [N, ntaus]
            re_rhox_e1 = np.real(rhox[:, None] * e1[None, :])

            Lx_rhoy = Lx @ re_rhoy_e1    # [ntaus]
            Ly_rhox = Ly @ re_rhox_e1
            Rx_rhoy = Rx @ re_rhoy_e1
            Ry_rhox = Ry @ re_rhox_e1
            Lx_rhox = Lx @ re_rhox_e1
            Rx_rhox = Rx @ re_rhox_e1
            Ly_rhoy = Ly @ re_rhoy_e1
            Ry_rhoy = Ry @ re_rhoy_e1

            # Scalar inner products (complex, no conjugate) and (conj)
            dot_xx_c = float(np.real(rhox @ np.conj(rhox)))   # = ||rhox||^2
            dot_yy_c = float(np.real(rhoy @ np.conj(rhoy)))
            dot_xy_c = float(np.real(rhox @ np.conj(rhoy)))
            dot_xx   = complex(rhox @ rhox)
            dot_yy   = complex(rhoy @ rhoy)
            dot_xy   = complex(rhox @ rhoy)

            # Term-5 vectors [ntaus]: real(rhox*rhox') + exp(...)*real(rhox*rhox.'*exp(-2i*omega*tau))
            t5_xy = dot_xy_c + ed * np.real(dot_xy * e2)
            t5_xx = dot_xx_c + ed * np.real(dot_xx * e2)
            t5_yy = dot_yy_c + ed * np.real(dot_yy * e2)

            # Assemble [ntaus, ngammas] matrices
            # term-1 sums are scalars; broadcast to [ntaus, ngammas] automatically
            sum_LxLy = float(Lx @ Ly)
            sum_RxRy = float(Rx @ Ry)
            sum_LxRy = float(Lx @ Ry)
            sum_RxLy = float(Rx @ Ly)
            sum_LxLx = float(Lx @ Lx)
            sum_RxRx = float(Rx @ Rx)
            sum_LyLy = float(Ly @ Ly)
            sum_RyRy = float(Ry @ Ry)
            sum_LxRx = float(Lx @ Rx)
            sum_LyRy = float(Ly @ Ry)

            exy = (
                (pow_2p * sum_LxLy + pow_2n * sum_RxRy) * exp_2s         # [ngammas]
                + sum_LxRy + sum_RxLy                                      # scalar
                - 2 * (Lx_rhoy + Ly_rhox)[:, None] * pow_p * ejit        # [ntaus,ng]
                - 2 * (Rx_rhoy + Ry_rhox)[:, None] * pow_n * ejit
                + 2 * t5_xy[:, None]                                       # [ntaus, 1]
            )
            exx = (
                (pow_2p * sum_LxLx + pow_2n * sum_RxRx) * exp_2s
                + 2 * sum_LxRx
                - 4 * Lx_rhox[:, None] * pow_p * ejit
                - 4 * Rx_rhox[:, None] * pow_n * ejit
                + 2 * t5_xx[:, None]
            )
            eyy = (
                (pow_2p * sum_LyLy + pow_2n * sum_RyRy) * exp_2s
                + 2 * sum_LyRy
                - 4 * Ly_rhoy[:, None] * pow_p * ejit
                - 4 * Ry_rhoy[:, None] * pow_n * ejit
                + 2 * t5_yy[:, None]
            )

            denom = np.sqrt(np.maximum(exx * eyy, 0.0))
            denom[denom == 0] = np.finfo(float).tiny
            d[i, j] = np.max(exy / denom)

    # --- Better-ear STOI -----------------------------------------------------
    # 1/3-octave envelope power [J_act, M]
    Xl = H @ np.abs(xl_hat)**2
    Xr = H @ np.abs(xr_hat)**2
    Yl = H @ np.abs(yl_hat)**2
    Yr = H @ np.abs(yr_hat)**2

    dl = np.zeros((J_act, n_seg))
    dr = np.zeros((J_act, n_seg))

    for j in range(n_seg):
        Xl_s = Xl[:, j:j+N]   # [J_act, N]
        Xr_s = Xr[:, j:j+N]
        Yl_s = Yl[:, j:j+N]
        Yr_s = Yr[:, j:j+N]

        xln = Xl_s - Xl_s.mean(axis=1, keepdims=True)   # [J_act, N]
        xrn = Xr_s - Xr_s.mean(axis=1, keepdims=True)
        yln = Yl_s - Yl_s.mean(axis=1, keepdims=True)
        yrn = Yr_s - Yr_s.mean(axis=1, keepdims=True)

        nl = np.linalg.norm(xln, axis=1) * np.linalg.norm(yln, axis=1)   # [J_act]
        nr = np.linalg.norm(xrn, axis=1) * np.linalg.norm(yrn, axis=1)
        nl[nl == 0] = np.finfo(float).tiny
        nr[nr == 0] = np.finfo(float).tiny

        dl[:, j] = np.sum(xln * yln, axis=1) / nl
        dr[:, j] = np.sum(xrn * yrn, axis=1) / nr

    dl = np.nan_to_num(dl)
    dr = np.nan_to_num(dr)
    dbe = np.maximum(dl, dr)

    d = np.maximum(d, dbe)
    return float(np.mean(d))


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _hanning(N):
    """MATLAB-compatible hanning window: 0.5*(1 - cos(2*pi*n/(N+1))), n=1..N."""
    n = np.arange(1, N + 1)
    return 0.5 * (1 - np.cos(2 * np.pi * n / (N + 1)))


def _stdft(x, N, K, N_fft):
    """Short-time Hanning-windowed DFT.

    Returns
    -------
    ndarray of shape [n_frames, N_fft], complex.
    """
    x = x.ravel()
    w = _hanning(N)
    starts = np.arange(0, len(x) - N, K)
    out = np.zeros((len(starts), N_fft), dtype=complex)
    for i, s in enumerate(starts):
        out[i] = np.fft.fft(x[s:s+N] * w, N_fft)
    return out


def _thirdoct(fs, n_fft, num_bands, mn):
    """Build 1/3-octave band matrix and frequency-bin index table.

    Returns
    -------
    A    : [J_act, F] binary band matrix
    cf   : [J_act]   centre frequencies [Hz]
    fids : [J_act, 2] 0-indexed inclusive [lo, hi] bin indices per band
    """
    F = n_fft // 2 + 1
    f = np.linspace(0, fs, n_fft + 1)[:F]
    k = np.arange(num_bands, dtype=float)

    cf = 2 ** (k / 3) * mn
    fl = np.sqrt((2 ** (k / 3) * mn) * (2 ** ((k - 1) / 3) * mn))
    fr = np.sqrt((2 ** (k / 3) * mn) * (2 ** ((k + 1) / 3) * mn))

    A    = np.zeros((num_bands, F))
    fids = np.zeros((num_bands, 2), dtype=int)

    for i in range(num_bands):
        fl_ii = int(np.argmin((f - fl[i]) ** 2))
        fr_ii = int(np.argmin((f - fr[i]) ** 2))
        A[i, fl_ii:fr_ii] = 1          # fl_ii … fr_ii-1 (0-indexed inclusive end)
        fids[i] = [fl_ii, fr_ii - 1]   # store inclusive [lo, hi]

    # Drop bands where bandwidth decreases or is zero (high-freq aliasing)
    rnk  = A.sum(axis=1)
    cond = (rnk[1:] >= rnk[:-1]) & (rnk[1:] != 0)
    idx  = np.where(cond)[0]
    nb   = int(idx[-1]) + 2 if len(idx) > 0 else 1

    return A[:nb], cf[:nb], fids[:nb]


def _remove_silent_frames(xl, xr, yl, yr, dyn_range, N, K):
    """Keep only frames where the target speaker is active (either ear)."""
    w = _hanning(N)
    starts = np.arange(0, len(xl) - N, K)

    msk_l = np.array([20 * np.log10(np.linalg.norm(xl[s:s+N] * w) / np.sqrt(N) + 1e-14)
                       for s in starts])
    msk_r = np.array([20 * np.log10(np.linalg.norm(xr[s:s+N] * w) / np.sqrt(N) + 1e-14)
                       for s in starts])

    peak  = max(msk_l.max(), msk_r.max())
    msk   = ((msk_l - peak + dyn_range) > 0) | ((msk_r - peak + dyn_range) > 0)

    xl_o = np.zeros_like(xl)
    xr_o = np.zeros_like(xr)
    yl_o = np.zeros_like(yl)
    yr_o = np.zeros_like(yr)

    count = 0
    for j, s in enumerate(starts):
        if msk[j]:
            so = starts[count]
            xl_o[so:so+N] += xl[s:s+N] * w
            xr_o[so:so+N] += xr[s:s+N] * w
            yl_o[so:so+N] += yl[s:s+N] * w
            yr_o[so:so+N] += yr[s:s+N] * w
            count += 1

    if count == 0:
        return xl_o, xr_o, yl_o, yr_o

    end = starts[count - 1] + N
    return xl_o[:end], xr_o[:end], yl_o[:end], yr_o[:end]
