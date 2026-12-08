import os
import glob
import json
import argparse
import datetime
import torch
import torch.nn as nn
import scipy.io
import scipy.io.wavfile
import numpy as np
from pesq import pesq
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation
from scipy.signal import correlate
from compute_ild import compute_ild
from compute_itd import compute_itd
from dbstoi import dbstoi
from shroom.acoustics.spatial_signal import SpatialSignal
from shroom.acoustics.processors import BinauralDecoder, ArrayDecoder
from shroom.acoustics.spherical_array import SphericalArray
from shroom.utils.file_utils import load_file
from shroom.utils.grid_utils import from_fibonacci_grid
from shroom.paths import DEFAULT_HRTF_PATH
from shroom_dev.sound import play_audio

SH_ORDER = 1
SH_ORDER_SIM = 10     # higher SH order used only for the mic-array rigid-sphere model
N_CHANNELS = (SH_ORDER + 1) ** 2
N_CHANNELS_SIM = (SH_ORDER_SIM + 1) ** 2
FS = 16000
N_SPATIAL = 4       # PWD directions / microphones
R_SPHERE  = 0.042    # rigid sphere radius (m)
DURATION = 0.008       # 50 ms IR duration for the mic decoder (long enough for rigid-sphere ringing)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_default_device(device)

# STFT params must match training (ANN-LSTM.py): a 512-sample Hamming window,
# 256-sample hop (50% overlap), n_fft=512. The network sees this exact
# time-frequency representation, so any mismatch here feeds it an out-of-
# distribution input.
N_FFT = 512
WIN_LENGTH = 512
HOP_LENGTH = WIN_LENGTH // 2    # 256 samples (50% overlap)
stft_window = torch.hamming_window(WIN_LENGTH, periodic=True, device=device)



class FT_JNF(nn.Module):
    def __init__(self, input_dim, hidden1_dim, hidden2_dim, output_dim):
        super().__init__()
        self.LSTM1 = nn.LSTM(input_size=input_dim, hidden_size=hidden1_dim, num_layers=1, batch_first=True, bidirectional=True)
        self.LSTM2 = nn.LSTM(input_size=2 * hidden1_dim, hidden_size=hidden2_dim, num_layers=1, batch_first=True, bidirectional=True)
        self.linear = nn.Linear(2 * hidden2_dim, output_dim)

    def forward(self, x):
        x, _ = self.LSTM1(x.view(x.shape[1], x.shape[2], x.shape[3]))
        x, _ = self.LSTM2(x.permute(1, 0, 2))
        x = self.linear(x)
        return x.permute(1, 0, 2)


def find_latest_checkpoint(folder, ref_channel=None):
    """Return path to the most recently modified .pt file in `folder`, or None.

    If `ref_channel` is given, only checkpoints whose filename contains
    `ref{ref_channel}` followed by `_` or `,` are considered. This matches the
    `ANN_LSTM,{domain},ref{N}[_,]{date}.pt` naming used by ANN-LSTM.py so the
    `ref{N}` token is not confused with `ref{N}{M}` (e.g. ref1 vs ref10).
    """
    paths = glob.glob(os.path.join(folder, '*.pt'))
    if ref_channel is not None:
        tokens = (f'ref{ref_channel}_', f'ref{ref_channel},')
        paths = [p for p in paths if any(t in os.path.basename(p) for t in tokens)]
    if not paths:
        return None
    return max(paths, key=os.path.getmtime)


def load_network_from_checkpoint(checkpoint_path):
    """Build an FT_JNF whose dims match the checkpoint and load its weights.

    LSTM weight_ih is shaped (4 * hidden, input). Reading both layers lets us
    accept checkpoints trained at different SH_ORDER or hidden sizes without
    hard-coding them here.
    """
    ckpt = torch.load(checkpoint_path, map_location=device)
    sd = ckpt['model_state_dict']
    input_dim   = sd['LSTM1.weight_ih_l0'].shape[1]
    hidden1_dim = sd['LSTM1.weight_ih_l0'].shape[0] // 4
    hidden2_dim = sd['LSTM2.weight_ih_l0'].shape[0] // 4
    output_dim  = sd['linear.weight'].shape[0]
    net = FT_JNF(input_dim=input_dim, hidden1_dim=hidden1_dim,
                 hidden2_dim=hidden2_dim, output_dim=output_dim).to(device)
    net.load_state_dict(sd)
    net.eval()
    return net, ckpt.get('epoch')


def _stft(x):
    """Two-sided complex STFT (matches MATLAB's stft on complex signals).
    x: real or complex tensor with last dim = time.
    Returns [T_frames, N_FFT, ...] complex.
    """
    return torch.stft(x, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=WIN_LENGTH,
                      window=stft_window, center=True, normalized=False,
                      onesided=False, return_complex=True).transpose(0, 2)


def _to_two_sided(M, n_fft=N_FFT):
    """Extend a one-sided mask [..., n_fft//2 + 1] to two-sided [..., n_fft]
    by Hermitian conjugation. Used for the BLSTM mask, which was trained on
    the lower 257 bins; this extension makes the mask act on STFT(real) and
    STFT(imag) of the complex signal exactly as the previous split-and-recombine
    code did.
    """
    upper = M[..., 1:n_fft // 2].flip(dims=[-1]).conj()
    return torch.cat([M, upper], dim=-1)


def load_example(file_path):
    """Load an example .mat file generated at SH_ORDER_SIM.

    Returns both full-order (N_CHANNELS_SIM) waveforms — used only for the
    mic-domain forward leg (amb→mic) so the rigid-sphere transfer function
    is rendered at higher accuracy — and truncated (N_CHANNELS) waveforms
    and STFTs used for the network input, ambisonics-domain processing,
    PWD, and binaural rendering. The .mat file must carry at least
    N_CHANNELS_SIM channels.
    """
    ex = scipy.io.loadmat(file_path)
    noisy_full     = torch.from_numpy(ex['anmt'].transpose()).to(torch.complex64).to(device)
    clean_full     = torch.from_numpy(ex['anmtTarget'].transpose()).to(torch.complex64).to(device)
    direct_full    = torch.from_numpy(ex['anmtDirect'].transpose()).to(torch.complex64).to(device)
    interf_dir_full = torch.from_numpy(ex['interfDirect'].transpose()).to(torch.complex64).to(device)
    target_c50_full_sim = torch.from_numpy(ex['anmtTargetC50'].transpose()).to(torch.complex64).to(device)

    if noisy_full.shape[0] < N_CHANNELS_SIM:
        raise ValueError(
            f"{file_path}: expected at least {N_CHANNELS_SIM} channels "
            f"(SH_ORDER_SIM={SH_ORDER_SIM}), got {noisy_full.shape[0]}. "
            f"Regenerate data with --sh_order {SH_ORDER_SIM}."
        )

    # Truncate to N_CHANNELS for everything except the mic-domain forward leg.
    noisy_speech   = noisy_full[:N_CHANNELS]
    clean_speech   = clean_full[:N_CHANNELS]
    direct_speech  = direct_full[:N_CHANNELS]
    interf_direct  = interf_dir_full[:N_CHANNELS]
    target_c50     = target_c50_full_sim[:N_CHANNELS]
    noise          = noisy_speech - clean_speech  # interference + white noise

    noisy_tf         = _stft(noisy_speech)
    clean_tf         = _stft(clean_speech)
    noise_tf         = _stft(noise)
    direct_tf        = _stft(direct_speech)
    interf_direct_tf = _stft(interf_direct)
    target_c50_tf    = _stft(target_c50)

    max_val = noisy_tf.abs().max().item()
    noisy_tf         = noisy_tf         / max_val
    clean_tf         = clean_tf         / max_val
    noise_tf         = noise_tf         / max_val
    direct_tf        = direct_tf        / max_val
    interf_direct_tf = interf_direct_tf / max_val
    target_c50_tf    = target_c50_tf    / max_val
    noisy_speech     = noisy_speech     / max_val
    clean_speech     = clean_speech     / max_val
    direct_speech    = direct_speech    / max_val
    interf_direct    = interf_direct    / max_val
    target_c50       = target_c50       / max_val
    target_c50_full_sim = target_c50_full_sim / max_val
    noisy_full       = noisy_full       / max_val
    clean_full       = clean_full       / max_val
    direct_full      = direct_full      / max_val
    interf_dir_full  = interf_dir_full  / max_val

    # The network input is built per-domain in the main loop via
    # build_network_input(d_mix_tf), so each domain's checkpoint sees a noisy
    # mixture in its own domain rather than the ambisonic one.
    return (clean_tf, noise_tf, direct_tf, interf_direct_tf, target_c50_tf,
            noisy_speech, clean_speech, direct_speech, interf_direct, target_c50,
            noisy_full, clean_full, direct_full, interf_dir_full, target_c50_full_sim,
            max_val)


def apply_mask_and_istft(M, S, ref_length):
    """Apply mask M to a channel's two-sided complex STFT and reconstruct.
    M: [T, F] (real or complex), F = N_FFT
    S: [T, F] complex, two-sided
    Returns complex waveform [ref_length].
    """
    # The network mask is computed from the original-length ambisonic input,
    # but mic/beam-domain STFTs can have a different frame count (amb_to_mic
    # convolves with the array IR, lengthening the signal). Align on the frame
    # axis before the element-wise multiply; the dropped trailing frame is just
    # the IR tail and length=ref_length still sets the output sample count.
    # T = min(M.shape[0], S.shape[0])
    # M, S = M[:T], S[:T]
    return torch.istft((M * S).T, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=WIN_LENGTH,
                       window=stft_window, center=True, normalized=False,
                       onesided=False, return_complex=True, length=ref_length)


def build_network_input(noisy_domain_tf):
    """Build the BLSTM input [1, T, 257, 2*C] from a domain's two-sided noisy
    STFT [T, N_FFT, C].

    The network must be fed input in its OWN domain: the mic/beam checkpoints
    were trained on mic/beam signals (ANN-LSTM.py), not ambisonics, so the
    estimate must come from the domain-converted noisy mixture rather than the
    ambisonic one. Takes the lower 257 bins, normalizes by the noisy-magnitude
    max, and concatenates real/imag along the channel axis — exactly the input
    construction used in training (ANN-LSTM.py:150-157).
    """
    nrm = noisy_domain_tf.abs().max()
    lower = noisy_domain_tf[:, :N_FFT // 2 + 1, :] / nrm
    return torch.cat((lower.real, lower.imag), 2).unsqueeze(0)


def compute_network_mask(net, noisy_input):
    """Run the BLSTM and return a two-sided complex mask [T, N_FFT]."""
    with torch.no_grad():
        M = net(noisy_input)
    M_one = M[:, :, 0] + 1j * M[:, :, 1]   # [T, 257]
    return _to_two_sided(M_one)            # [T, N_FFT]


def compute_irm_all_channels(clean_tf, noise_tf):
    """Per-channel IRM: returns [T, F, N_CHANNELS] (real-valued)."""
    S_pow = clean_tf.abs().pow(2)   # [T, F, N_CHANNELS]
    N_pow = noise_tf.abs().pow(2)
    return S_pow / (S_pow + N_pow + 1e-8)


def reconstruct_all_channels(masks, stft_full, ref_length, per_channel):
    """
    Reconstruct all N_CHANNELS waveforms through the mask(s).
    masks:     [T, F]             if per_channel=False
               [T, F, N_CHANNELS] if per_channel=True
    stft_full: [T, F, N_CHANNELS] two-sided complex STFT (F = N_FFT)
    Returns    [N_CHANNELS, T] complex.
    """
    n_ch = stft_full.shape[2]
    waves = []
    for ch in range(n_ch):
        M_ch = masks[:, :, ch] if per_channel else masks
        waves.append(apply_mask_and_istft(M_ch, stft_full[:, :, ch], ref_length))
    return torch.stack(waves, dim=0)


def find_onset(sig, threshold_ratio=1e-1):
    """Works with torch tensors or 1-D numpy arrays."""
    a = np.abs(sig.cpu().numpy() if isinstance(sig, torch.Tensor) else sig)
    candidates = np.where(a > threshold_ratio * a.max())[0]
    return int(candidates[0]) if len(candidates) > 0 else 0


def compute_c50_decomposed(early, total):
    """C50 from a precomputed early-RIR-convolved signal and the full signal.

    `early` is target_sig convolved with the ARIR truncated to the first 50 ms
    after the direct arrival (anmtTargetC50); `total` is target_sig convolved
    with the full ARIR (anmtTarget). The late part is `total - early`.
    Accepts torch tensors or numpy arrays, real or complex.
    """
    e = early.cpu().numpy() if isinstance(early, torch.Tensor) else np.asarray(early)
    t = total.cpu().numpy() if isinstance(total, torch.Tensor) else np.asarray(total)
    n = min(len(e), len(t))
    E_early = max(np.sum(np.abs(e[:n]) ** 2), 1e-12)
    E_late  = max(np.sum(np.abs(t[:n] - e[:n]) ** 2), 1e-12)
    return float(10 * np.log10(E_early / E_late))


def compute_drr(signal, direct_signal):
    """DRR = 10*log10(E_direct / E_reverb), reverb = signal − direct.
    Accepts 1-D torch tensors or numpy arrays, real or complex.
    |.|^2 generalizes the real pow(2) to the complex ambisonic SH channels and
    reduces to it exactly for real inputs (binaural ears, beam/mic channels)."""
    s = signal.cpu().numpy() if isinstance(signal, torch.Tensor) else np.asarray(signal)
    d = direct_signal.cpu().numpy() if isinstance(direct_signal, torch.Tensor) else np.asarray(direct_signal)
    n = min(len(s), len(d))
    E_direct = max(np.sum(np.abs(d[:n]) ** 2), 1e-12)
    E_reverb = max(np.sum(np.abs(s[:n] - d[:n]) ** 2), 1e-12)
    return float(10 * np.log10(E_direct / E_reverb))


def setup_binaural_decoder(fs, sh_order, head_rotation=None):
    hrtf = load_file(DEFAULT_HRTF_PATH)
    hrtf.resample(desired_fs=fs)
    if head_rotation is not None:
        rot = Rotation.from_euler("zxy", head_rotation, degrees=True)
        hrtf.rotate_space_domain(rot)
    hrtf.toSH(N_sp=sh_order)
    return BinauralDecoder(hrtf, sh_order=sh_order)


def setup_beam_grid(n_points=N_SPATIAL):
    """Fibonacci grid for beamformer look directions.

    Rotated so that beam 0 points at the target look direction (az=0, el=0)
    -> +x axis. The raw Fibonacci grid starts near the north pole; without
    this rotation, channel 0 would not correspond to the target source set
    by generate_data.py. Keeps the grid consistent with ANN-LSTM.py.
    """
    grid = from_fibonacci_grid(n_points, sh_type="complex")
    target_dir = np.array([[1.0, 0.0, 0.0]])
    rot, _ = Rotation.align_vectors(target_dir, grid.vecs[0:1])
    grid.rotate(rot)
    return grid


def setup_mic_decoder(fs, sh_order_sim, sh_order, n_mics=N_SPATIAL, r_sphere=R_SPHERE):
    """ArrayDecoder for a rigid spherical microphone array.

    sh_order_sim is the SH order used to model the rigid-sphere transfer
    function and to define the expected ambisonic input order. We pass
    SH_ORDER_SIM here so the forward (amb→mic) leg uses the higher-order
    ambisonic data straight from the .mat files for a more accurate
    spatial rendering. The mic→amb back-conversion in domain_to_amb
    truncates back to SH_ORDER to match the network's ambisonic order.
    """
    sim_grid = from_fibonacci_grid(480)
    grid = from_fibonacci_grid(n_mics, sh_type="complex")
    # Align mic 0 with the target look direction (az=0, el=0) -> +x axis, same
    # convention as setup_beam_grid. Keeps channel 0 consistent across domains.
    target_dir = np.array([[1.0, 0.0, 0.0]])
    rot, _ = Rotation.align_vectors(target_dir, grid.vecs[0:1])
    grid.rotate(rot)
    array = SphericalArray(
        fs=fs,
        duration=DURATION,                   # 50 ms IR — enough for rigid-sphere ringing
        r_sphere=r_sphere,
        r_mics=np.full(n_mics, r_sphere),
        source_grid=sim_grid,
        mics_grid=grid,
        sphere_type="rigid",
        sh_order_for_sm_calc=sh_order_sim,
        convert_to_time=True,
    )
    array.toSH(N_sp=sh_order)
    return ArrayDecoder(array, sh_order=sh_order), grid


def amb_to_beam(signal_all, grid):
    """Ambisonics → beamformed signals via SH synthesis on a spatial grid.

    signal_all : [N_CHANNELS, T] complex64 torch tensor (complex SH waveforms)
    Returns    : (n_points, T) float32 numpy array
    """
    data = signal_all.detach().cpu().numpy()[np.newaxis, :, :]   # (1, N_CH, T)
    sig = SpatialSignal(data=data, fs=FS, is_time=True, is_space=False)
    sig.toSpace(grid)
    return np.array(sig.data)[0].astype(np.complex64)          # (n_points, T)


def amb_to_mic(signal_all, mic_decoder):
    """Ambisonics → microphone array signals via ArrayDecoder.

    signal_all  : [N_CHANNELS, T] float32 torch tensor
    Returns     : (n_mics, T) float32 numpy array
    The output length may differ from T due to convolution with the array IR.
    """
    data = signal_all.detach().cpu().numpy()[np.newaxis, :, :]   # (1, N_CH, T)
    sig = SpatialSignal(data=data, fs=FS, is_time=True, is_space=False)
    out = mic_decoder.process(sig)
    result = np.array(out.data)                                   # (n_mics, 1, T')
    if result.ndim == 3:
        result = result[:, 0, :]                                  # (n_mics, T')
    return result.astype(np.complex64)


def waveform_to_domain(waveform, domain, beam_grid=None, mic_dec=None):
    """[N_CH, T] float32 torch → (n_ch_d, T') float32 numpy in the requested domain."""
    if domain == 'amb':
        return waveform.detach().cpu().numpy()
    elif domain == 'beam':
        return amb_to_beam(waveform, beam_grid)
    else:  # mic
        return amb_to_mic(waveform, mic_dec)


def domain_to_amb(domain_wav_np, domain, grid):
    """(n_ch_d, T) float32 numpy → [N_CHANNELS, T] float32 torch on device.

    For beam and mic: SH analysis at SH_ORDER (the network's ambisonic order).
    For mic this is still an approximation (ignores sphere-scattering deconvolution).
    """
    if domain == 'amb':
        return torch.from_numpy(domain_wav_np).to(device)
    analysis_order = SH_ORDER
    # The domain signals are complex (complex-SH convention); the spatial
    # pressure they encode is the real part. Take it explicitly before SH
    # analysis so the complex→real cast is intentional, not an implicit drop.
    data = domain_wav_np.real.astype(np.float64)[np.newaxis, :, :]   # (1, n_ch_d, T)
    sig = SpatialSignal(data=data, fs=FS, is_time=True, is_space=True, grid=grid)
    sig.toSH(N_sp=analysis_order)
    result = np.array(sig.data)[0].astype(np.complex64)         # (n_ch_analysis, T)
    return torch.from_numpy(result[:N_CHANNELS]).to(device)     # truncate to network order


def to_binaural(signal_all, decoder):
    """
    signal_all: [N_CHANNELS, T] torch tensor (ambisonic channels)
    Returns:    (T, 2) float32 numpy array (L, R)
    """
    data = signal_all.detach().cpu().numpy()[np.newaxis, :, :]  # (1, N_CHANNELS, T)
    amb = SpatialSignal(data=data, fs=FS, is_time=True, is_space=False)
    binaural = decoder.process(amb)
    data = np.array(binaural.data) if hasattr(binaural, 'data') else np.array(binaural)
    if data.ndim == 3:       # (2, 1, T)
        data = data[:, 0, :].T
    elif data.ndim == 2 and data.shape[1] != 2:  # (2, T) → (T, 2)
        data = data.T
    # Complex-SH decode leaves a small imaginary residual; the ear signal is
    # the real part. Take it explicitly to avoid the implicit complex→real cast.
    return data.real.astype(np.float32)  # (T, 2)


def save_binaural_wav(path, audio, fs):
    """Save (T, 2) float32 array as a stereo wav."""
    # Normalize to [-1, 1] to avoid clipping
    peak = np.abs(audio).max()
    if peak > 0:
        audio = audio / peak
    scipy.io.wavfile.write(path, fs, audio)


def shift_ref(ref, n_samples):
    """Prepend `n_samples` zeros to a (T, C) array, simulating a delay.

    Used to align binaural references with mic-domain estimates: shroom's
    rigid-sphere ArrayDecoder uses point-source Bn (r_s = 2.0 m), embedding
    a propagation delay of r_s/c ≈ 93 samples at 16 kHz into the array IR.
    """
    if n_samples <= 0:
        return ref
    pad = np.zeros((n_samples, ref.shape[1]), dtype=ref.dtype)
    return np.concatenate([pad, ref], axis=0)


# Propagation delay (in samples) baked into shroom's array IR by the
# point-source Bn at r_s = DEFAULT_SOURCE_DISTANCE = 2.0 m.
MIC_REF_DELAY = round(2.0 / 343.0 * FS)

# Search window for the xcorr alignment refinement (±10 ms at 16 kHz).
# Wide enough to catch rigid-sphere ringing or a wrong static shift,
# narrow enough to avoid spurious matches on long similar signals.
ALIGN_MAX_SHIFT = round(0.010 * FS)


def find_alignment_lag(est, ref, max_shift):
    """Integer sample lag (positive = est is delayed) that best aligns est with ref.

    Uses channel 0 of (T, C) binaural arrays. Search restricted to
    |lag| <= max_shift to avoid spurious peaks on long, similar signals.
    """
    e = est[:, 0] if est.ndim == 2 else est
    r = ref[:, 0] if ref.ndim == 2 else ref
    n = min(len(e), len(r))
    if n < 2:
        return 0
    e = e[:n] - e[:n].mean()
    r = r[:n] - r[:n].mean()
    xc = correlate(e, r, mode='full', method='fft')
    lags = np.arange(-(n - 1), n)
    mask = np.abs(lags) <= max_shift
    return int(lags[mask][np.argmax(xc[mask])])


def align_pair(est, ref, lag):
    """Trim leading samples so est and ref line up at the given integer lag.

    Positive lag: est is delayed by `lag` samples relative to ref → drop `lag` from start of est.
    Negative lag: ref is delayed by `|lag|` samples → drop `|lag|` from start of ref.
    Returns (est, ref) trimmed to common length.
    """
    if lag > 0:
        est = est[lag:]
    elif lag < 0:
        ref = ref[-lag:]
    n = min(len(est), len(ref))
    return est[:n], ref[:n]


def si_sdr(estimate, reference, epsilon=1e-8):
    """SI-SDR. Accepts 1-D numpy arrays or torch tensors."""
    est = np.asarray(estimate, dtype=np.float64)
    ref = np.asarray(reference if not isinstance(reference, torch.Tensor)
                     else reference.cpu().numpy(), dtype=np.float64)
    est = est - est.mean()
    ref = ref - ref.mean()
    scale = np.dot(est, ref) / (np.dot(ref, ref) + epsilon)
    ref_scaled = scale * ref
    error = est - ref_scaled
    return float(10 * np.log10((np.dot(ref_scaled, ref_scaled) + epsilon) /
                                (np.dot(error, error) + epsilon)))


def complex_sh_to_real_sh(a_complex):
    a = np.asarray(a_complex)
    n_ch = a.shape[0]
    order = int(round(np.sqrt(n_ch))) -1
    if (order + 1) ** 2 != n_ch:
        raise ValueError(f"{n_ch} channels is not a full SH ser (N+1)^2")
    out = np.empty_like(a, dtype=np.complex128)
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    for n in range(order+1):
        base = n*n+n
        out[base] = a[base]
        for m in range(1, n+1):
            a_pos = a[base+m]
            a_neg = a[base-m]
            sign =(-1.0) ** m
            out[base+m] = inv_sqrt2 * (a_neg +sign * a_pos)
            out[base-m] = -1j * inv_sqrt2 * (a_neg - sign * a_pos)
    return out.real.astype(np.float64)

def domain_channels_to_real(x, domain='amb'):
    """[C, T] domain signal -> real-valued [C, T] float64.

    For the ambisonic domain the complex SH channels are converted to the
    *real* SH formulation (complex_sh_to_real_sh) rather than just taking the
    real part — a real-SH channel is the physically meaningful real signal.
    For beam/mic the channels are already real, so the real part is taken.
    Used by every per-domain-channel metric (SI-SDR, PESQ, DBSTOI) so they all
    see the same signals.
    """
    a = x.cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
    if domain == 'amb':
        return complex_sh_to_real_sh(a)
    return np.ascontiguousarray(a.real, dtype=np.float64)


def si_sdr_channel(estimate, reference, domain = 'amb', epsilon=1e-8):
    est = estimate.cpu().numpy() if isinstance(estimate, torch.Tensor) else np.asarray(estimate)
    ref = reference.cpu().numpy() if isinstance(reference, torch.Tensor) else np.asarray(reference)
    n = min(est.shape[-1], ref.shape[-1])
    est, ref = est[:,:n], ref[:,:n]
    est = domain_channels_to_real(est, domain)
    ref = domain_channels_to_real(ref, domain)
    return [si_sdr(est[c], ref[c], epsilon) for c in range(est.shape[0])]



def si_sdr_channel_complex(estimate, reference, epsilon=1e-8):
    """Complex-aware SI-SDR for a single domain channel (amb SH / beam / mic).

    The domain signals are complex (amb) or real (beam/mic); this uses the
    optimal complex projection so it degrades to the real si_sdr() for real
    inputs. Accepts 1-D numpy arrays or torch tensors.
    """
    est = estimate.cpu().numpy() if isinstance(estimate, torch.Tensor) else np.asarray(estimate)
    ref = reference.cpu().numpy() if isinstance(reference, torch.Tensor) else np.asarray(reference)
    est = est - est.mean()
    ref = ref - ref.mean()
    scale = np.vdot(ref, est) / (np.vdot(ref, ref) + epsilon)   # <ref,est>/<ref,ref>
    ref_scaled = scale * ref
    error = est - ref_scaled
    num = float(np.sum(np.abs(ref_scaled) ** 2)) + epsilon
    den = float(np.sum(np.abs(error) ** 2)) + epsilon
    return float(10 * np.log10(num / den))


def si_sdr_channel_complex_all(estimate, reference, epsilon=1e-8):
    """Per-channel complex SI-SDR over a [C, T] domain signal.

    Unlike si_sdr_channel this keeps the ambisonic channels in their *complex*
    form (no real-SH conversion, no real part) and uses the complex projection
    of si_sdr_channel_complex. For real domains (beam/mic) it reduces to the
    ordinary real SI-SDR.
    """
    est = estimate.cpu().numpy() if isinstance(estimate, torch.Tensor) else np.asarray(estimate)
    ref = reference.cpu().numpy() if isinstance(reference, torch.Tensor) else np.asarray(reference)
    n = min(est.shape[-1], ref.shape[-1])
    est, ref = est[:, :n], ref[:, :n]
    return [si_sdr_channel_complex(est[c], ref[c], epsilon) for c in range(est.shape[0])]


def sdr_channel(estimate, reference, epsilon=1e-8):
    """Non-scale-invariant SDR for a single domain channel, matching the
    training loss in ANN-LSTM.py (sdr):
        10*log10(|ref|^2) - 10*log10(|est-ref|^2).
    Unlike si_sdr_channel there is no optimal scaling and no mean removal.
    |.|^2 generalizes the real pow(2) used in training to the complex domain
    signals; it reduces to the training formula for real inputs. Accepts 1-D
    numpy arrays or torch tensors.
    """
    est = estimate.cpu().numpy() if isinstance(estimate, torch.Tensor) else np.asarray(estimate)
    ref = reference.cpu().numpy() if isinstance(reference, torch.Tensor) else np.asarray(reference)
    ref_pow = float(np.mean(np.abs(ref) ** 2))
    err_pow = float(np.mean(np.abs(est - ref) ** 2))
    return float(10 * np.log10(ref_pow + epsilon) - 10 * np.log10(err_pow + epsilon))


def compute_drr_channels(signal, direct_signal, domain='amb'):
    """Per-channel DRR over [C, T] domain signals (amb SH / beam / mic).

    The ambisonic channels are kept in their *complex* SH form (like
    si_sdr_ch_complex_all, not si_sdr_channel): DRR is an energy ratio, and
    compute_drr's |.|^2 is well defined on a complex SH channel, so there is no
    need to go through the real-SH formulation. For beam/mic the real part is
    taken, since the spatial pressure those channels encode is real.

    `signal` is the full reverberant target and `direct_signal` its direct-path
    counterpart, both passed through the same mask (or through an all-ones mask
    for the before-mask baseline).
    """
    s = signal.cpu().numpy() if isinstance(signal, torch.Tensor) else np.asarray(signal)
    d = direct_signal.cpu().numpy() if isinstance(direct_signal, torch.Tensor) else np.asarray(direct_signal)
    n = min(s.shape[-1], d.shape[-1])
    s, d = s[:, :n], d[:, :n]
    if domain != 'amb':
        s, d = s.real, d.real
    return [compute_drr(s[c], d[c]) for c in range(s.shape[0])]


def _fmt_ch_list(vals, prec=1, sign=True):
    """Format a per-channel list as '[+1.2, N/A, +0.7]' (NaN -> N/A)."""
    fmt = f"{{:+.{prec}f}}" if sign else f"{{:.{prec}f}}"
    return "[" + ", ".join("N/A" if v != v else fmt.format(v) for v in vals) + "]"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default=None,
                        help='Optional checkpoint .pt path override applied to every domain. '
                             'When unset, each domain loads the most recent .pt from '
                             'checkpoints/{domain}/.')
    parser.add_argument('--checkpoints_dir', type=str, default='checkpoints',
                        help='Root directory holding per-domain checkpoint subfolders.')
    parser.add_argument('--data_dir', type=str, default='sim_dataset_ambisonics/si_dt_05')
    parser.add_argument('--num_examples', type=int, default=10)
    parser.add_argument('--mask', type=str, default='network', choices=['network', 'irm', 'ones'],
                        help='"network" (BLSTM), "irm" (ideal ratio mask), or "ones" (identity sanity check)')
    parser.add_argument('--ref_channel', type=int, default=0,
                        help='Reference channel of the network checkpoint to load. Selects the  '
                             'most recent .pt in checkpoints/{domain}/ whose filename contains '
                             '"ref{N}". Only used when --mask=network and --model is not set. '
                             'Ignored when --per_channel_mask is set.')
    parser.add_argument('--per_channel_mask', type=int, default=1,
                        help='Use a separate network mask for each channel: channel k is '
                             'reconstructed with the checkpoint trained at ref_channel=k '
                             '(ANN_LSTM,{domain},ref{k}). Loads one network per channel from '
                             'checkpoints/{domain}/. Only applies when --mask=network; --model '
                             'and --ref_channel are ignored in this mode.')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Directory to save binaural wav files (skipped if not set)')
    parser.add_argument('--save_audio_exp', type=int, default=0,
                        help='Save binaural wavs to audio_exp/: per-example references '
                             '(ref_clean, ref_interf, ref_mix) and per-domain estimates '
                             '(bin_clean_hat, mix_hat, interf_direct_hat). Off by default.')
    parser.add_argument('--results_file', type=str, default=None,
                        help='Path to save the printed results. Writes a human-readable '
                             '.txt with everything printed and a sibling .json with the '
                             'per-example metrics and aggregate means. If not set, defaults '
                             'to results/simulation_<timestamp>.txt')
    parser.add_argument('--head_rotation', type=float, nargs=3, default=None,
                        metavar=('YAW', 'PITCH', 'ROLL'),
                        help='Head rotation in degrees (yaw pitch roll), e.g. 90 0 0')
    parser.add_argument('--domains', type=str, nargs='+',
                        default=['amb'],
                        choices=['amb', 'beam', 'mic'],
                        help='Signal domains to analyse (default: amb beam mic). '
                             'E.g. --domains amb beam mic')
    args = parser.parse_args()

    # Resolve the results path and tee every printed line into a buffer so the
    # full run log can be written to disk alongside the structured metrics.
    # Encode the mask type, e.g. "irm". For a single-channel network mask,
    # also record the reference channel used ("network_ref0"). Used both for
    # the default results filename and the audio_exp output folder.
    tag = args.mask
    if args.mask == 'network' and not args.per_channel_mask:
        tag = f"{tag}_ref{args.ref_channel}"
    if args.results_file:
        results_txt = args.results_file
    else:
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        results_txt = os.path.join("results", f"simulation_{tag}_{ts}.txt")
    results_json = os.path.splitext(results_txt)[0] + ".json"
    results_dir = os.path.dirname(results_txt)
    if results_dir:
        os.makedirs(results_dir, exist_ok=True)

    log_lines = []
    _stdout_print = print

    def log(msg=""):
        _stdout_print(msg)
        log_lines.append(str(msg))

    def log_ch_block(label, arr_list, prec=2, unit="", sign=True):
        """Print per-channel means over examples plus an all-channels mean.
        arr_list is a list (over examples) of per-channel lists; NaN entries
        (metric failures) are ignored via nanmean."""
        if not arr_list:
            return
        arr    = np.array(arr_list, dtype=float)   # [n_ex, n_ch]
        per_ch = np.nanmean(arr, axis=0)
        suffix = f" {unit}" if unit else ""
        fmt    = f"{{:+.{prec}f}}" if sign else f"{{:.{prec}f}}"
        log(f"    {label}:")
        for ci, v in enumerate(per_ch):
            s = "N/A" if np.isnan(v) else fmt.format(v)
            log(f"      ch{ci:<2d} : {s}{suffix}")
        overall = float(np.nanmean(arr))
        s = "N/A" if np.isnan(overall) else fmt.format(overall)
        log(f"      all   : {s}{suffix}")

    # Per-domain network cache; networks are lazy-loaded the first time a domain
    # is processed (see compute_network_mask call below).
    nets = {}
    if args.mask == 'network':
        if args.per_channel_mask:
            log("Network mask (per-channel): channel k uses the ref{k} checkpoint; "
                  "loading per-domain weights on first use.")
        else:
            log("Network mask: loading per-domain weights on first use.")
    elif args.mask == 'irm':
        log("Using ideal ratio mask — model weights not loaded.")
    else:
        log("Using ones mask (identity sanity check) — model weights not loaded.")

    files = sorted([f for f in os.listdir(args.data_dir) if f.startswith('ex_')])[:args.num_examples]
    if not files:
        log(f"No examples found in {args.data_dir}")
        return

    # Set up binaural decoder (once, shared across all examples)
    log("Loading HRTF and setting up binaural decoder...")
    decoder = setup_binaural_decoder(FS, SH_ORDER, head_rotation=args.head_rotation)
    log("Binaural decoder ready.\n")

    beam_grid = None
    mic_dec  = None
    if 'beam' in args.domains:
        log("Setting up beam grid...")
        beam_grid = setup_beam_grid()
        log(f"Beam grid: {beam_grid.n_points} directions\n")
    mic_grid = None
    if 'mic' in args.domains:
        log("Setting up microphone array decoder...")
        mic_dec, mic_grid = setup_mic_decoder(FS, SH_ORDER_SIM, SH_ORDER)
        log(f"Mic decoder: {N_SPATIAL} mics, r={R_SPHERE} m, sim_order={SH_ORDER_SIM}\n")

    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)

    # Audio examples go in a per-mask subfolder, e.g. audio_exp/irm/.
    audio_exp_dir = os.path.join("audio_exp", tag)
    if args.save_audio_exp:
        os.makedirs(audio_exp_dir, exist_ok=True)

    log(f"Mask type: {args.mask.upper()}\n")

    METRIC_KEYS = ['si_sdr', 'si_sdr_interf', 'pesq', 'c50_diff', 'drr_diff', 'drr_ref',
                   'ild_diff', 'itd_diff', 'ild_diff_noise', 'itd_diff_noise', 'dbstoi',
                   'si_sdr_ch', 'sdr_ch', 'si_sdr_ch_noisy',
                   'si_sdr_ch_complex', 'si_sdr_ch_complex_noisy',
                   'pesq_ch', 'pesq_ch_noisy', 'dbstoi_ch', 'dbstoi_ch_noisy',
                   'drr_ch_before', 'drr_ch_after', 'drr_ch_diff']
    metrics = {d: {k: [] for k in METRIC_KEYS} for d in args.domains}
    metrics['unmasked'] = {k: [] for k in METRIC_KEYS}

    # Map each domain to its back-conversion grid (used in domain_to_amb)
    domain_grid = {'amb': None, 'beam': beam_grid, 'mic': mic_grid}

    for fname in files:
        file_path = os.path.join(args.data_dir, fname)
        try:
            (clean_tf, noise_tf, direct_tf, interf_direct_tf, target_c50_tf,
             noisy_waveform_all, clean_waveform_all, direct_waveform_all,
             interf_direct_waveform_all, target_c50_waveform_all,
             noisy_waveform_full, clean_waveform_full, direct_waveform_full,
             interf_direct_waveform_full, target_c50_waveform_full,
             max_val) = load_example(file_path)
        except Exception as e:
            log(f"Skipping {fname}: {e}")
            continue

        noise_waveform_all  = noisy_waveform_all  - clean_waveform_all   # [N_CHANNELS,     T]
        noise_waveform_full = noisy_waveform_full - clean_waveform_full  # [N_CHANNELS_SIM, T]

        # Binaural references are domain-independent (always from ambisonics)
        bin_clean_ref        = to_binaural(clean_waveform_all,        decoder)
        bin_direct_ref       = to_binaural(direct_waveform_all,       decoder)
        # bin_noise_ref        = to_binaural(noise_waveform_all,        decoder)
        bin_interf_direct_ref = to_binaural(interf_direct_waveform_all, decoder)
        bin_noisy_ref         = to_binaural(noisy_waveform_all,         decoder)
        bin_target_c50_ref    = to_binaural(target_c50_waveform_all,    decoder)

        # References are domain-independent — save them once per example.
        if args.save_audio_exp:
            stem = os.path.splitext(fname)[0]
            save_binaural_wav(os.path.join(audio_exp_dir, f"{stem}_ref_clean.wav"),  bin_clean_ref,         FS)
            save_binaural_wav(os.path.join(audio_exp_dir, f"{stem}_ref_interf.wav"), bin_interf_direct_ref, FS)
            save_binaural_wav(os.path.join(audio_exp_dir, f"{stem}_ref_mix.wav"),    bin_noisy_ref,         FS)

        log(f"{fname}:")

        # Unmasked baseline: metrics on the raw noisy mixture (anmt) vs clean reference.
        # Domain-independent — computed once per example.
        un_si_sdr, un_pesq, un_c50_diff, un_drr_diff = [], [], [], []
        for ch in range(2):
            ref   = bin_clean_ref[:, ch]
            noisy = bin_noisy_ref[:, ch]
            d_ref = bin_direct_ref[:, ch]
            n = min(len(ref), len(noisy))
            un_si_sdr.append(si_sdr(noisy[:n], ref[:n]))
            try:
                un_pesq.append(pesq(FS, ref[:n], noisy[:n], 'wb'))
            except Exception:
                pass
            ref_c50_val = compute_c50_decomposed(bin_target_c50_ref[:, ch], ref)
            # un_c50_diff.append(abs(ref_c50_val - ref_c50_val))
            # un_drr_diff.append(abs(compute_drr(ref, d_ref) - compute_drr(ref, d_ref)))
            un_c50_diff.append(0)
            un_drr_diff.append(0)

        try:
            un_dbstoi = dbstoi(bin_direct_ref[:, 0], bin_direct_ref[:, 1],
                               bin_noisy_ref[:, 0], bin_noisy_ref[:, 1], FS)
        except Exception:
            un_dbstoi = None

        un_si_sdr_mean   = float(np.mean(un_si_sdr))
        un_pesq_mean     = float(np.mean(un_pesq)) if un_pesq else None
        un_c50_diff_mean = float(np.mean(un_c50_diff))
        un_drr_diff_mean = float(np.mean(un_drr_diff))

        m_un = metrics['unmasked']
        m_un['si_sdr'].append(un_si_sdr_mean)
        if un_pesq_mean is not None: m_un['pesq'].append(un_pesq_mean)
        m_un['c50_diff'].append(un_c50_diff_mean)
        m_un['drr_diff'].append(un_drr_diff_mean)
        if un_dbstoi is not None: m_un['dbstoi'].append(un_dbstoi)

        un_pesq_str   = f"{un_pesq_mean:.3f}"   if un_pesq_mean is not None else "N/A"
        un_dbstoi_str = f"{un_dbstoi:.3f}"      if un_dbstoi    is not None else "N/A"
        log(f"  [unmasked] SI-SDR={un_si_sdr_mean:+.2f} dB  PESQ={un_pesq_str}  DBSTOI={un_dbstoi_str}")
        log(f"             |ΔC50|={un_c50_diff_mean:.2f} dB  |ΔDRR|={un_drr_diff_mean:.2f} dB")

        for domain in args.domains:
            grid = domain_grid[domain]

            # The mic-domain round-trip embeds shroom's array-IR propagation
            # delay (point-source Bn) into the estimate but not into the
            # ambisonic-derived reference. Pad the references with leading
            # zeros so SI-SDR / C50 onset alignment are correct.
            ref_delay = MIC_REF_DELAY if domain == 'mic' else 0
            ref_clean      = shift_ref(bin_clean_ref,         ref_delay-1)
            ref_direct     = shift_ref(bin_direct_ref,        ref_delay-1)
            ref_interf     = shift_ref(bin_interf_direct_ref, ref_delay-1)
            ref_target_c50 = shift_ref(bin_target_c50_ref,    ref_delay-1)
    
            if domain == 'amb':
                d_clean_tf         = clean_tf
                d_noise_tf         = noise_tf
                d_direct_tf        = direct_tf
                d_interf_direct_tf = interf_direct_tf
                d_target_c50_tf    = target_c50_tf
                d_ref_len          = clean_waveform_all.shape[1]
            else:
                # Mic domain consumes the full SH_ORDER_SIM waveforms so the
                # rigid-sphere ArrayDecoder is fed the higher-order ambisonic
                # data straight from the .mat file. Beam stays at SH_ORDER.
                if domain == 'mic':
                    src_clean      = clean_waveform_full
                    src_noise      = noise_waveform_full
                    src_direct     = direct_waveform_full
                    src_interf     = interf_direct_waveform_full
                    src_target_c50 = target_c50_waveform_full
                else:  # beam
                    src_clean      = clean_waveform_all
                    src_noise      = noise_waveform_all
                    src_direct     = direct_waveform_all
                    src_interf     = interf_direct_waveform_all
                    src_target_c50 = target_c50_waveform_all
                c_np   = waveform_to_domain(src_clean,      domain, beam_grid, mic_dec)
                n_np   = waveform_to_domain(src_noise,      domain, beam_grid, mic_dec)
                d_np   = waveform_to_domain(src_direct,     domain, beam_grid, mic_dec)
                id_np  = waveform_to_domain(src_interf,     domain, beam_grid, mic_dec)
                c50_np = waveform_to_domain(src_target_c50, domain, beam_grid, mic_dec)
                d_ref_len = c_np.shape[1]

                def np_to_stft(arr):
                    t = torch.from_numpy(arr).to(torch.complex64).to(device)
                    return _stft(t)
                d_clean_tf         = np_to_stft(c_np)
                d_noise_tf         = np_to_stft(n_np)
                d_direct_tf        = np_to_stft(d_np)
                d_interf_direct_tf = np_to_stft(id_np)
                d_target_c50_tf    = np_to_stft(c50_np)

            d_mix_tf = d_clean_tf + d_noise_tf

            if args.mask == 'network':
                # Feed the network its own-domain noisy mixture, not the
                # ambisonic one. For amb this reproduces the original input
                # exactly (d_mix_tf == noisy_tf); for mic/beam it matches the
                # signals those checkpoints were trained on.
                domain_input = build_network_input(d_mix_tf)
                n_ch = d_clean_tf.shape[2]
                # Per-channel: channel k uses the ref{k} network. Single-channel:
                # one ref network's mask is shared across all channels (per_channel=False).
                if args.per_channel_mask:
                    ref_channels = list(range(n_ch))
                    # For the amb domain, channels 1 and 3 reuse the ref0 network
                    # instead of their own ref{k} checkpoint.
                    if domain == 'amb_2':
                        for k in (1, 3):
                            if k < n_ch:
                                ref_channels[k] = 0
                else:
                    ref_channels = [args.ref_channel]

                def get_net(rc):
                    cache_key = (domain, rc)
                    if cache_key not in nets:
                        # --model override only applies in single-channel mode; in
                        # per-channel mode each channel needs its own ref{k} checkpoint.
                        ckpt_path = (None if args.per_channel_mask else args.model) or \
                            find_latest_checkpoint(
                                os.path.join(args.checkpoints_dir, domain), ref_channel=rc)
                        if ckpt_path is None:
                            raise FileNotFoundError(
                                f"No checkpoint for ref_channel={rc} in "
                                f"{os.path.join(args.checkpoints_dir, domain)}/ "
                                f"(and no --model override given).")
                        nets[cache_key], ep = load_network_from_checkpoint(ckpt_path)
                        log(f"  Loaded {domain} model (ref{rc}) from {ckpt_path}"
                              + (f" (epoch {ep})" if ep is not None else ""))
                    return nets[cache_key]

                ch_masks = [compute_network_mask(get_net(rc), domain_input) for rc in ref_channels]
                if args.per_channel_mask:
                    masks       = torch.stack(ch_masks, dim=2)   # [T, F, n_ch]
                    per_channel = True
                else:
                    masks       = ch_masks[0]                    # [T, F]
                    per_channel = False
            elif args.mask == 'irm':
                masks       = compute_irm_all_channels(d_clean_tf, d_noise_tf)
                per_channel = True
            else:  # ones
                masks       = torch.ones(d_clean_tf.shape, device=device)
                per_channel = True

            s_hat             = reconstruct_all_channels(masks, d_clean_tf,         d_ref_len, per_channel)
            noise_hat         = reconstruct_all_channels(masks, d_noise_tf,         d_ref_len, per_channel)
            direct_hat        = reconstruct_all_channels(masks, d_direct_tf,        d_ref_len, per_channel)
            interf_direct_hat = reconstruct_all_channels(masks, d_interf_direct_tf, d_ref_len, per_channel)
            mix_hat           = reconstruct_all_channels(masks, d_mix_tf,           d_ref_len, per_channel)
            target_c50_hat    = reconstruct_all_channels(masks, d_target_c50_tf,    d_ref_len, per_channel)

            # Per-domain-channel metrics, measured on the domain signals
            # themselves (amb SH / beam / mic channels) BEFORE the binaural
            # decode. All are [C, T] in domain space. The clean reference and
            # the *unmasked* noisy mixture are reconstructed through an all-ones
            # mask so they share the same STFT round-trip as the masked estimate
            # (mix_hat), giving both a masked and an unmasked (noisy) baseline.
            ones_mask_dom    = torch.ones(d_clean_tf.shape, device=device)
            clean_ref_domain = reconstruct_all_channels(ones_mask_dom, d_clean_tf,  d_ref_len, True)
            noisy_ref_domain = reconstruct_all_channels(ones_mask_dom, d_mix_tf,    d_ref_len, True)
            direct_ref_domain = reconstruct_all_channels(ones_mask_dom, d_direct_tf, d_ref_len, True)

            # Per-channel DRR before and after the mask. "Before" is the
            # unmasked reverberant target vs its unmasked direct path (both
            # through the same all-ones STFT round-trip); "after" is the same
            # pair pushed through the mask (s_hat / direct_hat). The signed diff
            # is positive when the mask raises the direct-to-reverberant ratio.
            # Computed here, before the non-amb domains are converted back to
            # ambisonics, so the numbers are in the domain's own channels.
            dom_ch_drr_before = compute_drr_channels(clean_ref_domain, direct_ref_domain, domain)
            dom_ch_drr_after  = compute_drr_channels(s_hat,            direct_hat,        domain)
            dom_ch_drr_diff   = [a - b for a, b in zip(dom_ch_drr_after, dom_ch_drr_before)]

            dom_ch_sdr = []
            dom_ch_pesq, dom_ch_pesq_noisy = [], []
            dom_ch_dbstoi, dom_ch_dbstoi_noisy = [], []
            dom_ch_si_sdr = si_sdr_channel(mix_hat, clean_ref_domain, domain)
            dom_ch_si_sdr_noisy = si_sdr_channel(noisy_ref_domain, clean_ref_domain, domain)
            # Same per-channel SI-SDR, but on the *complex* domain channels
            # (amb SH kept complex) instead of the real-SH formulation.
            dom_ch_si_sdr_cplx = si_sdr_channel_complex_all(mix_hat, clean_ref_domain)
            dom_ch_si_sdr_cplx_noisy = si_sdr_channel_complex_all(noisy_ref_domain, clean_ref_domain)

            # PESQ/DBSTOI need real signals; use the same real formulation the
            # per-channel SI-SDR uses (real SH for amb, real part otherwise).
            mix_hat_real   = domain_channels_to_real(mix_hat,          domain)
            noisy_ref_real = domain_channels_to_real(noisy_ref_domain, domain)
            clean_ref_real = domain_channels_to_real(clean_ref_domain, domain)
            for ch in range(mix_hat.shape[0]):
                est_c   = mix_hat[ch]           # masked mixture (enhanced)
                noisy_c = noisy_ref_domain[ch]  # unmasked mixture (baseline)
                ref_c   = clean_ref_domain[ch]  # clean target
                nc = min(est_c.shape[0],   ref_c.shape[0])
                nn = min(noisy_c.shape[0], ref_c.shape[0])
                # dom_ch_si_sdr.append(si_sdr_channel(est_c[:nc], ref_c[:nc]))
                dom_ch_sdr.append(sdr_channel(est_c[:nc], ref_c[:nc]))
                # dom_ch_si_sdr_noisy.append(si_sdr_channel(noisy_c[:nn], ref_c[:nn]))

                # PESQ (wideband) and DBSTOI on the real-formulation channels.
                # DBSTOI is binaural; per configuration the same channel is fed
                # as both L and R (diotic). NaN marks a channel where the metric
                # raised (e.g. degenerate/silent SH channels), so channel indices
                # stay aligned across examples for the per-channel averages.
                ref_r     = np.ascontiguousarray(clean_ref_real[ch][:nc])
                est_r     = np.ascontiguousarray(mix_hat_real[ch][:nc])
                ref_rn    = np.ascontiguousarray(clean_ref_real[ch][:nn])
                noisy_r   = np.ascontiguousarray(noisy_ref_real[ch][:nn])
                try:    dom_ch_pesq.append(pesq(FS, ref_r, est_r, 'wb'))
                except Exception: dom_ch_pesq.append(np.nan)
                try:    dom_ch_pesq_noisy.append(pesq(FS, ref_rn, noisy_r, 'wb'))
                except Exception: dom_ch_pesq_noisy.append(np.nan)
                try:    dom_ch_dbstoi.append(dbstoi(ref_r, ref_r, est_r, est_r, FS))
                except Exception: dom_ch_dbstoi.append(np.nan)
                try:    dom_ch_dbstoi_noisy.append(dbstoi(ref_rn, ref_rn, noisy_r, noisy_r, FS))
                except Exception: dom_ch_dbstoi_noisy.append(np.nan)

            # Non-amb domains (beam, mic) are converted back to ambisonics via
            # grid SH analysis (domain_to_amb) before the binaural decode.
            if domain != 'amb':
                s_hat             = domain_to_amb(s_hat.cpu().numpy(),             domain, grid)
                noise_hat         = domain_to_amb(noise_hat.cpu().numpy(),         domain, grid)
                direct_hat        = domain_to_amb(direct_hat.cpu().numpy(),        domain, grid)
                interf_direct_hat = domain_to_amb(interf_direct_hat.cpu().numpy(), domain, grid)
                mix_hat           = domain_to_amb(mix_hat.cpu().numpy(),           domain, grid)
                target_c50_hat    = domain_to_amb(target_c50_hat.cpu().numpy(),    domain, grid)

            bin_clean_hat         = to_binaural(s_hat,             decoder)
            bin_direct_hat        = to_binaural(direct_hat,        decoder)
            bin_noise_hat         = to_binaural(noise_hat,         decoder)
            bin_interf_direct_hat = to_binaural(interf_direct_hat, decoder)
            bin_mix_hat           = to_binaural(mix_hat,           decoder)
            bin_target_c50_hat    = to_binaural(target_c50_hat,    decoder)
            xcorr_lag = 0
            # if domain == 'mic':
            # # Xcorr-based alignment refinement on top of the static MIC_REF_DELAY.
            # # Catches anything not modelled by r_s/c (rigid-sphere ringing, IFFT
            # # wrap-around, fractional offsets). Lag is computed once on the clean
            # # pair and applied identically to direct/interf so they stay consistent.
            #     xcorr_lag = find_alignment_lag(bin_clean_hat, ref_clean, ALIGN_MAX_SHIFT)
            #     print(str(xcorr_lag))
            #     xcorr_lag = 1
            #     bin_clean_hat,         ref_clean  = align_pair(bin_clean_hat,         ref_clean,  xcorr_lag)
            #     bin_direct_hat,        ref_direct = align_pair(bin_direct_hat,        ref_direct, xcorr_lag)
            #     bin_interf_direct_hat, ref_interf = align_pair(bin_interf_direct_hat, ref_interf, xcorr_lag)
            #     if xcorr_lag > 0:
            #         bin_mix_hat        = bin_mix_hat[xcorr_lag:]
            #         bin_target_c50_hat = bin_target_c50_hat[xcorr_lag:]
            #         # ref_target_c50     = ref_target_c50[xcorr_lag:]
            #     bin_mix_hat        = bin_mix_hat[:len(bin_clean_hat)]
            #     bin_target_c50_hat = bin_target_c50_hat[:len(bin_clean_hat)]
            #     ref_target_c50     = ref_target_c50[:len(ref_clean)]
            # else:
            #     xcorr_lag = 0


            if args.save_audio_exp:
                stem = os.path.splitext(fname)[0]
                save_binaural_wav(os.path.join(audio_exp_dir, f"{stem}_{domain}_{tag}_bin_clean_hat.wav"),     bin_clean_hat,         FS)
                save_binaural_wav(os.path.join(audio_exp_dir, f"{stem}_{domain}_{tag}_mix_hat.wav"),           bin_mix_hat,           FS)
                save_binaural_wav(os.path.join(audio_exp_dir, f"{stem}_{domain}_{tag}_interf_direct_hat.wav"), bin_interf_direct_hat, FS)

            if args.output_dir:
                stem = os.path.splitext(fname)[0]
                save_binaural_wav(os.path.join(args.output_dir, f"{stem}_{domain}_{tag}_clean.wav"),  bin_clean_hat,  FS)
                save_binaural_wav(os.path.join(args.output_dir, f"{stem}_{domain}_{tag}_noise.wav"),  bin_noise_hat,  FS)
                save_binaural_wav(os.path.join(args.output_dir, f"{stem}_{domain}_{tag}_direct.wav"), bin_direct_hat, FS)

            # Metrics per binaural channel (L=0, R=1), then average
            ch_si_sdr, ch_pesq, ch_c50_diff, ch_drr_diff, ch_drr_ref = [], [], [], [], []
            for ch in range(2):
                ref     = ref_clean[:, ch]
                est     = bin_clean_hat[:, ch]
                est_mix = bin_mix_hat[:, ch]
                d_ref   = ref_direct[:, ch]
                d_est   = bin_direct_hat[:, ch]
                n     = min(len(ref), len(est))
                n_mix = min(len(ref), len(est_mix))

                ch_si_sdr.append(si_sdr(est_mix[:n_mix], ref[:n_mix]))
                try:
                    ch_pesq.append(pesq(FS, ref[:n_mix], est_mix[:n_mix], 'wb'))
                except Exception:
                    pass

                ref_c50_val = compute_c50_decomposed(ref_target_c50[:, ch],     ref)
                est_c50_val = compute_c50_decomposed(bin_target_c50_hat[:, ch], est)
                ch_c50_diff.append(abs(est_c50_val - ref_c50_val))
                drr_ref_val = compute_drr(ref, d_ref)
                ch_drr_ref.append(drr_ref_val)
                ch_drr_diff.append(abs(compute_drr(est, d_est) - drr_ref_val))

            # SI-SDR of the direct interference passed through the mask, vs the
            # direct-interference reference. Computed on the BINAURAL signal with
            # L and R concatenated into a single vector, so one shared scale
            # factor covers both ears (a true binaural SI-SDR that preserves
            # inter-channel level differences) rather than a per-channel average.
            n_interf = min(len(ref_interf), len(bin_interf_direct_hat))
            est_interf_cat = np.concatenate([bin_interf_direct_hat[:n_interf, 0],
                                             bin_interf_direct_hat[:n_interf, 1]])
            ref_interf_cat = np.concatenate([ref_interf[:n_interf, 0],
                                             ref_interf[:n_interf, 1]])
            si_sdr_interf = si_sdr(est_interf_cat, ref_interf_cat)

            si_sdr_score  = float(np.mean(ch_si_sdr))
            pesq_score    = float(np.mean(ch_pesq)) if ch_pesq else None
            c50_diff_mean = float(np.mean(ch_c50_diff))
            drr_diff_mean = float(np.mean(ch_drr_diff))
            drr_ref_mean  = float(np.mean(ch_drr_ref))

            ref_ild, _ = compute_ild(ref_direct[:, 0], ref_direct[:, 1], fs=FS, method=4)
            est_ild, _ = compute_ild(bin_direct_hat[:, 0], bin_direct_hat[:, 1], fs=FS, method=4)
            ild_diff   = float(np.mean(np.abs(est_ild - ref_ild)))

            _, ref_itd_us = compute_itd(ref_direct[:, 0], ref_direct[:, 1], fs=FS, method=3)
            _, est_itd_us = compute_itd(bin_direct_hat[:, 0], bin_direct_hat[:, 1], fs=FS, method=3)
            itd_diff      = abs(est_itd_us - ref_itd_us)

            ref_ild_noise, _ = compute_ild(ref_interf[:, 0], ref_interf[:, 1], fs=FS, method=4)
            est_ild_noise, _ = compute_ild(bin_interf_direct_hat[:, 0], bin_interf_direct_hat[:, 1], fs=FS, method=4)
            ild_diff_noise    = float(np.mean(np.abs(est_ild_noise - ref_ild_noise)))

            _, ref_itd_us_noise = compute_itd(ref_interf[:, 0], ref_interf[:, 1], fs=FS, method=3)
            _, est_itd_us_noise = compute_itd(bin_interf_direct_hat[:, 0], bin_interf_direct_hat[:, 1], fs=FS, method=3)
            itd_diff_noise      = abs(est_itd_us_noise - ref_itd_us_noise)

            try:
                dbstoi_score = dbstoi(ref_direct[:, 0], ref_direct[:, 1],
                                      bin_mix_hat[:, 0],  bin_mix_hat[:, 1], FS)
            except Exception:
                dbstoi_score = None

            m = metrics[domain]
            m['si_sdr'].append(si_sdr_score)
            m['si_sdr_interf'].append(si_sdr_interf)
            if pesq_score  is not None: m['pesq'].append(pesq_score)
            m['c50_diff'].append(c50_diff_mean)
            m['drr_diff'].append(drr_diff_mean)
            m['drr_ref'].append(drr_ref_mean)
            m['ild_diff'].append(ild_diff)
            m['itd_diff'].append(itd_diff)
            m['ild_diff_noise'].append(ild_diff_noise)
            m['itd_diff_noise'].append(itd_diff_noise)
            if dbstoi_score is not None: m['dbstoi'].append(dbstoi_score)
            m['si_sdr_ch'].append(dom_ch_si_sdr)
            m['sdr_ch'].append(dom_ch_sdr)
            m['si_sdr_ch_noisy'].append(dom_ch_si_sdr_noisy)
            m['si_sdr_ch_complex'].append(dom_ch_si_sdr_cplx)
            m['si_sdr_ch_complex_noisy'].append(dom_ch_si_sdr_cplx_noisy)
            m['pesq_ch'].append(dom_ch_pesq)
            m['pesq_ch_noisy'].append(dom_ch_pesq_noisy)
            m['dbstoi_ch'].append(dom_ch_dbstoi)
            m['dbstoi_ch_noisy'].append(dom_ch_dbstoi_noisy)
            m['drr_ch_before'].append(dom_ch_drr_before)
            m['drr_ch_after'].append(dom_ch_drr_after)
            m['drr_ch_diff'].append(dom_ch_drr_diff)

            pesq_str   = f"{pesq_score:.3f}"   if pesq_score   is not None else "N/A"
            dbstoi_str = f"{dbstoi_score:.3f}" if dbstoi_score is not None else "N/A"
            log(f"  [{domain}] SI-SDR={si_sdr_score:+.2f} dB  SI-SDR(interf)={si_sdr_interf:+.2f} dB  PESQ={pesq_str}  DBSTOI={dbstoi_str}  xcorr_lag={xcorr_lag:+d}")
            log(f"           ch SI-SDR       ={_fmt_ch_list(dom_ch_si_sdr)} dB  mean={float(np.mean(dom_ch_si_sdr)):+.2f} dB")
            log(f"           ch SI-SDR noisy ={_fmt_ch_list(dom_ch_si_sdr_noisy)} dB  mean={float(np.mean(dom_ch_si_sdr_noisy)):+.2f} dB")
            log(f"           ch SI-SDR cplx  ={_fmt_ch_list(dom_ch_si_sdr_cplx)} dB  mean={float(np.mean(dom_ch_si_sdr_cplx)):+.2f} dB")
            log(f"           ch SI-SDR cplx n={_fmt_ch_list(dom_ch_si_sdr_cplx_noisy)} dB  mean={float(np.mean(dom_ch_si_sdr_cplx_noisy)):+.2f} dB")
            log(f"           ch SDR          ={_fmt_ch_list(dom_ch_sdr)} dB  mean={float(np.mean(dom_ch_sdr)):+.2f} dB")
            log(f"           ch PESQ         ={_fmt_ch_list(dom_ch_pesq, 2, sign=False)}     mean={float(np.nanmean(dom_ch_pesq)):.3f}")
            log(f"           ch PESQ  noisy  ={_fmt_ch_list(dom_ch_pesq_noisy, 2, sign=False)}     mean={float(np.nanmean(dom_ch_pesq_noisy)):.3f}")
            log(f"           ch DBSTOI       ={_fmt_ch_list(dom_ch_dbstoi, 2, sign=False)}     mean={float(np.nanmean(dom_ch_dbstoi)):.3f}")
            log(f"           ch DBSTOI noisy ={_fmt_ch_list(dom_ch_dbstoi_noisy, 2, sign=False)}     mean={float(np.nanmean(dom_ch_dbstoi_noisy)):.3f}")
            log(f"           ch DRR before   ={_fmt_ch_list(dom_ch_drr_before)} dB  mean={float(np.nanmean(dom_ch_drr_before)):+.2f} dB")
            log(f"           ch DRR after    ={_fmt_ch_list(dom_ch_drr_after)} dB  mean={float(np.nanmean(dom_ch_drr_after)):+.2f} dB")
            log(f"           ch ΔDRR         ={_fmt_ch_list(dom_ch_drr_diff)} dB  mean={float(np.nanmean(dom_ch_drr_diff)):+.2f} dB")
            log(f"           |ΔC50|={c50_diff_mean:.2f} dB  |ΔDRR|={drr_diff_mean:.2f} dB  DRR_ref={drr_ref_mean:+.2f} dB")
            log(f"           |ΔILD|={ild_diff:.2f} dB  |ΔITD|={itd_diff:.1f} µs  (target)")
            log(f"           |ΔILD|={ild_diff_noise:.2f} dB  |ΔITD|={itd_diff_noise:.1f} µs  (noise)")

    log(f"\n{'='*60}")
    n_ex = len(metrics[args.domains[0]]['si_sdr'])
    log(f"Mean over {n_ex} examples (binaural L+R average):\n")

    m = metrics['unmasked']
    log(f"  [unmasked]")
    if m['si_sdr']:   log(f"    SI-SDR : {np.mean(m['si_sdr']):+.2f} dB")
    if m['pesq']:     log(f"    PESQ   : {np.mean(m['pesq']):.3f}")
    if m['c50_diff']: log(f"    |ΔC50| : {np.mean(m['c50_diff']):.2f} dB")
    if m['drr_diff']: log(f"    |ΔDRR| : {np.mean(m['drr_diff']):.2f} dB")
    if m['dbstoi']:   log(f"    DBSTOI : {np.mean(m['dbstoi']):.3f}")
    log()

    for domain in args.domains:
        m = metrics[domain]
        log(f"  [{domain}]")
        if m['si_sdr']:        log(f"    SI-SDR         : {np.mean(m['si_sdr']):+.2f} dB")
        if m['si_sdr_interf']: log(f"    SI-SDR (interf): {np.mean(m['si_sdr_interf']):+.2f} dB")
        if m['pesq']:     log(f"    PESQ   : {np.mean(m['pesq']):.3f}")
        if m['c50_diff']: log(f"    |ΔC50| : {np.mean(m['c50_diff']):.2f} dB")
        if m['drr_diff']: log(f"    |ΔDRR| : {np.mean(m['drr_diff']):.2f} dB")
        if m['drr_ref']:  log(f"    ref DRR: {np.mean(m['drr_ref']):.2f} dB")
        if m['ild_diff']:       log(f"    |ΔILD| (target): {np.mean(m['ild_diff']):.2f} dB")
        if m['itd_diff']:       log(f"    |ΔITD| (target): {np.mean(m['itd_diff']):.1f} µs")
        if m['ild_diff_noise']: log(f"    |ΔILD| (noise) : {np.mean(m['ild_diff_noise']):.2f} dB")
        if m['itd_diff_noise']: log(f"    |ΔITD| (noise) : {np.mean(m['itd_diff_noise']):.1f} µs")
        if m['dbstoi']:         log(f"    DBSTOI : {np.mean(m['dbstoi']):.3f}")
        log_ch_block("SI-SDR (domain channels, masked)", m['si_sdr_ch'],       unit="dB")
        log_ch_block("SI-SDR (domain channels, noisy)",  m['si_sdr_ch_noisy'], unit="dB")
        log_ch_block("SI-SDR complex (domain channels, masked)", m['si_sdr_ch_complex'],       unit="dB")
        log_ch_block("SI-SDR complex (domain channels, noisy)",  m['si_sdr_ch_complex_noisy'], unit="dB")
        log_ch_block("SDR (domain channels, masked)",    m['sdr_ch'],          unit="dB")
        log_ch_block("PESQ (domain channels, masked)",   m['pesq_ch'],         prec=3, sign=False)
        log_ch_block("PESQ (domain channels, noisy)",    m['pesq_ch_noisy'],   prec=3, sign=False)
        log_ch_block("DBSTOI (domain channels, masked)", m['dbstoi_ch'],       prec=3, sign=False)
        log_ch_block("DBSTOI (domain channels, noisy)",  m['dbstoi_ch_noisy'], prec=3, sign=False)
        log_ch_block("DRR (domain channels, before mask)", m['drr_ch_before'], prec=2, unit="dB")
        log_ch_block("DRR (domain channels, after mask)",  m['drr_ch_after'],  prec=2, unit="dB")
        log_ch_block("ΔDRR (domain channels, after-before)", m['drr_ch_diff'], prec=2, unit="dB")
        log()

    # Persist results: the full printed log as .txt and the structured metrics
    # (per-example lists + aggregate means) as .json next to it.
    with open(results_txt, 'w') as f:
        f.write('\n'.join(log_lines) + '\n')

    def _summ(v):
        """Aggregate a metric for the JSON summary. Flat lists -> scalar mean;
        per-channel lists (list-of-lists) -> {per_channel: [...], all: mean}.
        NaN (metric failures) are ignored and serialized as null."""
        if not v:
            return None
        arr = np.array(v, dtype=float)
        if arr.ndim == 2:
            per_ch  = np.nanmean(arr, axis=0)
            overall = float(np.nanmean(arr))
            return {
                'per_channel': [None if np.isnan(x) else float(x) for x in per_ch],
                'all': None if np.isnan(overall) else overall,
            }
        val = float(np.nanmean(arr))
        return None if np.isnan(val) else val

    summary = {
        domain: {k: _summ(v) for k, v in m.items()}
        for domain, m in metrics.items()
    }
    payload = {
        'config': {
            'data_dir': args.data_dir,
            'num_examples': args.num_examples,
            'n_examples_processed': n_ex,
            'mask': args.mask,
            'per_channel_mask': bool(args.per_channel_mask),
            'ref_channel': args.ref_channel,
            'domains': args.domains,
            'head_rotation': args.head_rotation,
            'sh_order': SH_ORDER,
            'sh_order_sim': SH_ORDER_SIM,
        },
        'mean': summary,
        'per_example': metrics,
    }
    with open(results_json, 'w') as f:
        json.dump(payload, f, indent=2)

    log(f"Results written to {results_txt} and {results_json}")


if __name__ == '__main__':
    main()
