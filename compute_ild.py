import numpy as np
from scipy.signal import firwin, lfilter


def compute_ild(A, B, fs=None, method=3, n_fft=512, freq_range=(1500, 8000), eps=1e-8):
    """
    Compute ILD (Interaural Level Difference) between signals A and B.

    ILD is defined as the level difference A - B in dB, so a positive value
    means A is louder than B.

    Parameters
    ----------
    A : array_like
        Signal A (e.g. left channel).
    B : array_like
        Signal B (e.g. right channel).
    fs : float, optional
        Sample rate in Hz. Required for method 3.
    method : int
        1 - Broadband RMS ILD: 10*log10(rms_A^2 / rms_B^2)  (scalar)
        2 - Bin-wise FFT ILD: 20*log10(|A(f)| / |B(f)|)     (array, shape [n_fft//2+1])
        3 - ERB-filtered ILD: 10*log10(rms_A_band^2 / rms_B_band^2) per Gammatone band
            (array, shape [num_bands])
        4 - AKtools-compatible ERB ILD (mirrors AKerbILD.m): weights the power
            spectrum by the gammatone *magnitude* response |C(f)| (not |C(f)|^2),
            integrates only FFT bins inside freq_range, and keeps the lowest band
            at freq_range[0]. To reproduce a MATLAB run, pass the same f_lim,
            e.g. freq_range=(1500, 7999) — the band count depends on the exact
            upper edge. (array, shape [num_bands])
    n_fft : int
        FFT length used by method 2.
    freq_range : tuple
        (low_freq, high_freq) in Hz used by method 3 to span the Gammatone filterbank.
    eps : float
        Small value for numerical stability inside log.

    Returns
    -------
    ild : float or np.ndarray
        ILD in dB. Scalar for method 1, array for methods 2 and 3.
    center_freqs : np.ndarray or None
        Center frequencies in Hz for each band (only returned for method 3,
        otherwise None).
    """
    A = np.asarray(A, dtype=float).ravel()
    B = np.asarray(B, dtype=float).ravel()

    if method == 1:
        # Broadband RMS ILD
        rms_A = np.sqrt(np.mean(A ** 2))
        rms_B = np.sqrt(np.mean(B ** 2))
        ild = 10 * np.log10((rms_A ** 2 + eps) / (rms_B ** 2 + eps))
        return ild, None

    elif method == 2:
        # Bin-wise FFT ILD (Eq. in reference: 20*log10(|H^l| / |H^r|))
        mag_A = np.abs(np.fft.rfft(A, n=n_fft))
        mag_B = np.abs(np.fft.rfft(B, n=n_fft))
        ild = 20 * np.log10((mag_A + eps) / (mag_B + eps))
        return ild, None

    elif method == 3:
        # ERB-filtered ILD using Gammatone filterbank (mirrors compute_ild_erb_rms)
        if fs is None:
            raise ValueError("fs is required for method 3")
        try:
            from gammatone.filters import make_erb_filters, centre_freqs, erb_filterbank
        except ImportError:
            raise ImportError("gammatone package is required for method 3: pip install gammatone")

        low_freq, high_freq = freq_range

        # ERB-spaced center frequencies (gammatone library returns high-to-low)
        erb_low = 21.4 * np.log10(4.37 * low_freq / 1000 + 1)
        erb_high = 21.4 * np.log10(4.37 * high_freq / 1000 + 1)
        num_bands = int(np.round(erb_high - erb_low))
        cfs = centre_freqs(fs, num_bands, low_freq)
        cfs = np.flip(cfs)

        # Keep only frequencies inside the requested range
        valid = (cfs >= low_freq) & (cfs <= high_freq)
        cfs = cfs[valid]

        # Build filterbank and apply it
        fcoefs = make_erb_filters(fs, cfs)
        A_filtered = erb_filterbank(A, fcoefs)  # [num_bands, time]
        B_filtered = erb_filterbank(B, fcoefs)

        # RMS per band then dB power ratio (matches BinauralLossH.compute_ild_erb_rms)
        rms_A = np.sqrt(np.mean(A_filtered ** 2, axis=1))
        rms_B = np.sqrt(np.mean(B_filtered ** 2, axis=1))
        ild = 10 * np.log10((rms_A ** 2 + eps) / (rms_B ** 2 + eps))
        return ild, cfs

    elif method == 4:
        # AKtools-compatible ERB ILD, mirroring AKerbILD.m (Schaerer/Brinkmann,
        # TU Berlin). Two properties distinguish it from method 3:
        #   * the power spectrum is weighted by the gammatone *magnitude*
        #     response |C(f)|, not by |C(f)|^2 (the implicit weighting of a
        #     time-domain filter-and-square);
        #   * energy is summed only over FFT bins inside freq_range, so out-of-
        #     band skirt leakage is excluded.
        # It also keeps the lowest band (method 3 drops it to float rounding).
        if fs is None:
            raise ValueError("fs is required for method 4")
        try:
            from gammatone.filters import make_erb_filters, centre_freqs, erb_filterbank
        except ImportError:
            raise ImportError("gammatone package is required for method 4: pip install gammatone")

        low_freq, high_freq = freq_range

        # Number of ERB filters spanning freq_range (matches AKerbILD's
        # round(21.4*log10(0.004367*f_hi+1) - 21.4*log10(0.004367*f_lo+1))).
        num_bands = int(round(21.4 * np.log10(0.004367 * high_freq + 1)
                              - 21.4 * np.log10(0.004367 * low_freq + 1)))
        # ERBSpace(low_freq, fs/2, num_bands), ascending like the MATLAB flipud.
        cfs = np.flip(centre_freqs(fs, num_bands, low_freq))
        # Drop filters above the upper limit (AKerbILD keeps f_c <= f_lim(2)).
        cfs = cfs[cfs <= high_freq]

        # Gammatone impulse responses, then their frequency-domain magnitudes.
        fcoefs = make_erb_filters(fs, cfs)
        impulse = np.zeros(max(2 * len(A), 4096))
        impulse[0] = 1.0
        C = erb_filterbank(impulse, fcoefs)  # [num_bands, filt_len]

        n_fft4 = int(2 ** np.ceil(np.log2(max(len(A), C.shape[1]))))
        # FFT bin indices for the integration window; guard against the 0 Hz bin.
        lo_idx = max(int(round(low_freq / (fs / n_fft4))), 1)
        hi_idx = int(round(high_freq / (fs / n_fft4)))

        XA2 = np.abs(np.fft.fft(A, n_fft4)) ** 2
        XB2 = np.abs(np.fft.fft(B, n_fft4)) ** 2

        ild = np.zeros(len(cfs))
        for k in range(len(cfs)):
            Cmag = np.abs(np.fft.fft(C[k], n_fft4))
            energy_A = np.sum(Cmag[lo_idx:hi_idx + 1] * XA2[lo_idx:hi_idx + 1])
            energy_B = np.sum(Cmag[lo_idx:hi_idx + 1] * XB2[lo_idx:hi_idx + 1])
            ild[k] = 10 * np.log10((energy_A + eps) / (energy_B + eps))
        return ild, cfs

    else:
        raise ValueError(f"Unknown method {method}. Choose 1, 2, 3, or 4.")
