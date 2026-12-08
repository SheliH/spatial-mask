import numpy as np
from scipy.signal import correlate, correlation_lags, firwin, lfilter, hilbert, group_delay


def compute_itd(A, B, fs=None, method=2):
    """
    Compute ITD to move signal A to match signal B.

    Parameters
    ----------
    A : array_like
        Signal A (e.g. left HRIR).
    B : array_like
        Signal B (e.g. right HRIR).
    fs : float, optional
        Sample rate in Hz. Required to return tau_microseconds.
    method : int
        1 - Xcorr [Kulkarni 1999]
        2 - Lowpass-filtered xcorr [Jot 1995]  (unstable, avoid)
        3 - IACCe envelope xcorr [Katz 2005]

    Returns
    -------
    tau_samples : int
        ITD in samples.
    tau_microseconds : float or None
        ITD in microseconds (None if fs not provided).
    """
    A = np.asarray(A, dtype=float).ravel()
    B = np.asarray(B, dtype=float).ravel()

    if method == 1:
        # [Kulkarni et al. 1999] — raw cross-correlation
        acor = correlate(B, A, mode="full")
        lags = correlation_lags(len(B), len(A), mode="full")
        tau_samples = int(lags[np.argmax(np.abs(acor))])

    elif method == 2:
        # [Jot et al. 1995] — lowpass-filtered xcorr (UNSTABLE, avoid)
        if fs is None:
            raise ValueError("fs is required for method 2")
        high_freq = 1500.0
        num_taps = 49  # fir1(48, ...) → 49 taps
        b = firwin(num_taps, high_freq / (fs / 2))
        # group delay of a linear-phase FIR is constant = (N-1)/2
        _, gd = group_delay((b, 1))
        delay = int(round(np.mean(gd)))
        A_bp = lfilter(b, 1.0, A)[delay:]
        B_bp = lfilter(b, 1.0, B)[delay:]
        acor = correlate(B_bp, A_bp, mode="full")
        lags = correlation_lags(len(B_bp), len(A_bp), mode="full")
        tau_samples = int(lags[np.argmax(np.abs(acor))])

    elif method == 3:
        # IACCe [Katz et al. 2005] — envelope via Hilbert transform
        A_env = np.abs(hilbert(A))
        B_env = np.abs(hilbert(B))
        acor = correlate(B_env, A_env, mode="full")
        lags = correlation_lags(len(B_env), len(A_env), mode="full")
        tau_samples = int(lags[np.argmax(np.abs(acor))])

    else:
        raise ValueError(f"Unknown method {method}. Choose 1, 2, or 3.")

    tau_microseconds = (tau_samples / fs * 1e6) if fs is not None else None
    return tau_samples, tau_microseconds
