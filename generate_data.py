"""
Generate ambisonic training/validation/test data for ANN-LSTM network.

For each sample:
- Loads a target .wav and a randomly chosen interference .wav from the same split
- Creates a random room with shroom (random dimensions, absorption, positions)
- Computes ambisonic signals at the receiver:
    anmtDirect  — direct-path only (max_ism_order=0)
    anmtTarget  — full reverberant target
    anmt        — anmtTarget + scaled interference
- Saves as .mat files compatible with ANN-LSTM.py

Usage:
    python generate_data.py
    python generate_data.py --sh_order 3 --snr_min -5 --snr_max 15
"""

import os
import argparse
import logging
import traceback
import numpy as np
import scipy.io
import scipy.io.wavfile
from scipy.spatial.transform import Rotation
from pathlib import Path
from shroom.acoustics.room import Room
from shroom.acoustics.spatial_signal import SpatialSignal
from shroom.acoustics.processors import ArrayDecoder
from shroom.acoustics.spherical_array import SphericalArray
from shroom.utils.grid_utils import from_fibonacci_grid
# from shroom_dev.sound import play_audio

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

PLOT_C50_RIR = False  # set False to disable the C50 RIR debug plot

# Microphone-domain (rigid spherical array) constants — match simulation.py.
R_SPHERE = 0.042       # rigid sphere radius (m)
MIC_IR_DURATION = 0.008  # array IR duration (s) — enough for rigid-sphere ringing


def parse_args():
    p = argparse.ArgumentParser(description="Generate ambisonic data for ANN-LSTM")
    p.add_argument("--input_dir", default="/gpfs0/bgu-br/projects/wsj0/", help="Raw wav directory")
    p.add_argument("--output_dir", default=None,
                   help="Output .mat directory (default: sim_dataset_ambisonics for "
                        "--domain ambisonic, sim_dataset_mic for --domain microphone)")
    p.add_argument("--sh_order", type=int, default=10,
                   help="Ambisonic order used for the room SIMULATION (minimum 1). "
                        "This is the order at which compute_amb() runs and the mic "
                        "array is rendered.")
    p.add_argument("--amb_sh_order", type=int, default=1,
                   help="Ambisonic order to SAVE the ambisonic database at (the SH "
                        "signals are truncated from --sh_order down to this order). "
                        "Defaults to --sh_order. Must be <= --sh_order.")
    p.add_argument("--max_ism_order", type=int, default=10, help="Max ISM reflection order")
    p.add_argument("--fs", type=int, default=16000, help="Sample rate")
    p.add_argument("--snr_min", type=float, default=-20, help="Min target-to-interference SNR (dB)")
    p.add_argument("--snr_max", type=float, default=10, help="Max target-to-interference SNR (dB)")
    p.add_argument("--wn_snr", type=float, default=20, help="Target-to-corner-noise SNR (dB, fixed)")
    p.add_argument("--noise_type", choices=["babble", "white"], default="babble",
                   help="Type of corner noise source: babble (default, from --babble_wav) "
                        "or white Gaussian noise.")
    p.add_argument("--babble_wav", default="babble.wav",
                   help="Path to the babble noise .wav used when --noise_type babble.")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument("--splits", nargs="+", default=["si_tr_s"], choices=["si_tr_s", "si_dt_05", "si_et_05"])
    p.add_argument("--num_examples", type=int, default=5,
                   help="Max number of examples to generate per split")
    p.add_argument("--mode", choices=["training", "analysis"], default="training",
                   help="training: save only anmt + anmtTarget. "
                        "analysis: also save anmtDirect, anmtTargetC50, interfDirect.")
    p.add_argument("--domain", choices=["ambisonic", "microphone", "both"], default="both",
                   help="ambisonic: save SH-domain signals (truncated to --amb_sh_order). "
                        "microphone: render anmt/anmtTarget (and analysis variants) "
                        "through a rigid spherical mic array and save mic-domain time signals. "
                        "both: simulate once at --sh_order and write BOTH databases from "
                        "the same simulation (amb truncated to --amb_sh_order, mic rendered "
                        "at --sh_order) so they share identical underlying data.")
    p.add_argument("--n_mics", type=int, default=4, help="Number of mics on rigid sphere (microphone domain)")
    return p.parse_args()


def load_wav(path, target_fs=16000):
    """Load a .wav file, normalize to float64 [-1, 1]."""
    fs, data = scipy.io.wavfile.read(path)
    if data.dtype == np.int16:
        data = data.astype(np.float64) / 32768.0
    elif data.dtype == np.int32:
        data = data.astype(np.float64) / 2147483648.0
    elif data.dtype == np.float32 or data.dtype == np.float64:
        data = data.astype(np.float64)
    else:
        data = data.astype(np.float64) / np.abs(data).max()

    if data.ndim > 1:
        data = data[:, 0]

    if fs != target_fs:
        from scipy.signal import resample
        n_samples = int(len(data) * target_fs / fs)
        data = resample(data, n_samples)

    return data


def collect_wav_files(input_dir, split):
    """Recursively collect all .wav files in a split directory."""
    split_dir = Path(input_dir) / split
    if not split_dir.exists():
        log.warning(f"Split directory not found: {split_dir}")
        return []
    wav_files = sorted(split_dir.rglob("*.wav"))
    return [str(p) for p in wav_files]


def random_room_params(rng):
    """Generate random room dimensions and absorption."""
    width = rng.uniform(10.0, 20.0)
    depth = rng.uniform(6.0, 10.0)
    height = rng.uniform(3.2, 4.0)
    absorption = rng.uniform(0.15, 0.5)
    return [width, depth, height], absorption


def random_positions(dims, rng, mode="training"):
    """Generate random receiver, target, interference, and white-noise corner positions.

    Returns (receiver_pos, target_pos, interference_pos, noise_pos, az_offset).
    az_offset is the interferer azimuth offset from the target, in radians.

    In "training" mode the interferer azimuth is drawn uniformly in [30, 330] deg
    (offset from the target) and its height is sampled from N(1.6 m, 0.08 m).
    In "analysis" mode the interferer placement is fixed/discrete (as before).
    """
    wall_margin = 1
    min_src_margin = 0.1

    # Receiver position: well inside the room, at ear height
    rcv = np.array([
        rng.uniform(wall_margin, dims[0] - wall_margin),
        rng.uniform(wall_margin, dims[1] - wall_margin),
        1.5,
    ])

    # Target source: spherical coords relative to receiver
    dist_target = rng.uniform(1, 3.0)
    az_target = 0
    el_target = 0
    # az_target = rng.uniform(0, 2 * np.pi)
    # el_target = rng.uniform(-np.pi / 12, np.pi / 12)  # +/- 15 degrees

    target = rcv + np.array([
        dist_target * np.cos(el_target) * np.cos(az_target),
        dist_target * np.cos(el_target) * np.sin(az_target),
        dist_target * np.sin(el_target),
    ])

    # Interference source: offset azimuth from target
    dist_interf = dist_target #rng.uniform(1.0, 4.0)
    if mode == "training":
        az_offset = rng.uniform(np.radians(30), np.radians(330))
    else:
        az_offset = rng.choice([np.radians(60), np.radians(-100)])
    az_interf = az_target + az_offset
    el_interf = 0 #rng.uniform(-np.pi / 12, np.pi / 12)

    interf = rcv + np.array([
        dist_interf * np.cos(el_interf) * np.cos(az_interf),
        dist_interf * np.cos(el_interf) * np.sin(az_interf),
        dist_interf * np.sin(el_interf),
    ])
    if mode == "training":
        # Sample the interferer height (absolute z) from N(1.6 m, 0.08 m)
        interf[2] = rng.normal(1.6, 0.08)

    # White noise source: randomly choose one of the 8 room corners
    corner_idx = rng.integers(0, 8)
    cx = min_src_margin if (corner_idx & 1) == 0 else dims[0] - min_src_margin
    cy = min_src_margin if (corner_idx & 2) == 0 else dims[1] - min_src_margin
    cz = min_src_margin if (corner_idx & 4) == 0 else dims[2] - min_src_margin
    noise_pos = np.array([cx, cy, cz])

    # Clamp positions inside room
    target = np.clip(target, min_src_margin, np.array(dims) - min_src_margin)
    interf = np.clip(interf, min_src_margin, np.array(dims) - min_src_margin)

    return rcv, target, interf, noise_pos, az_offset


def random_noise_segment(noise_sig, length, rng):
    """Return a `length`-sample segment of `noise_sig` at a random offset.

    If the noise is shorter than `length`, it is tiled to cover it first.
    """
    n = len(noise_sig)
    if n < length:
        reps = int(np.ceil(length / n))
        noise_sig = np.tile(noise_sig, reps)
        n = len(noise_sig)
    start = int(rng.integers(0, n - length + 1))
    return noise_sig[start:start + length].copy()


def match_lengths(target_sig, interf_sig):
    """Truncate both signals to the length of the shorter one."""
    min_len = min(len(target_sig), len(interf_sig))
    return target_sig[:min_len], interf_sig[:min_len]


def compute_snr_scale(target_amb, noise_amb, snr_db):
    """Compute scale factor for noise to achieve target SNR on channel 0."""
    # Use channel 0 (omnidirectional / W channel) for SNR computation
    target_power = np.mean(np.abs(target_amb[0]) ** 2)
    noise_power = np.mean(np.abs(noise_amb[0]) ** 2)

    if noise_power < 1e-20:
        return 1.0

    # SNR = 10*log10(target_power / (scale^2 * noise_power))
    # scale = sqrt(target_power / noise_power) * 10^(-snr_db/20)
    scale = np.sqrt(target_power / noise_power) * (10.0 ** (-snr_db / 20.0))
    return scale


def pad_to_max_length(*signals):
    """Zero-pad signals along time axis (axis=1) to the same length."""
    max_len = max(s.shape[1] for s in signals)
    padded = []
    for s in signals:
        if s.shape[1] < max_len:
            pad_width = max_len - s.shape[1]
            s = np.pad(s, ((0, 0), (0, pad_width)), mode="constant")
        padded.append(s)
    return padded


def setup_mic_decoder(fs, sh_order, n_mics):
    """Build an ArrayDecoder for a rigid spherical microphone array.

    Mirrors the forward (amb -> mic) leg of simulation.py's setup_mic_decoder:
    we use only the time-domain ArrayDecoder branch since generate_data does
    not need the ASM encoder. sh_order_for_sm_calc and array.toSH(N_sp=...)
    both use the same sh_order, since the generated ambisonic data is at
    exactly that order.
    """
    sim_grid = from_fibonacci_grid(480)
    grid = from_fibonacci_grid(n_mics, sh_type="complex")
    # Align mic 0 with the target look direction (az=0, el=0) -> +x axis, same
    # convention as the beam grid in simulation.py / ANN-LSTM.py.
    target_dir = np.array([[1.0, 0.0, 0.0]])
    rot, _ = Rotation.align_vectors(target_dir, grid.vecs[0:1])
    grid.rotate(rot)
    array = SphericalArray(
        fs=fs,
        duration=MIC_IR_DURATION,
        r_sphere=R_SPHERE,
        r_mics=np.full(n_mics, R_SPHERE),
        source_grid=sim_grid,
        mics_grid=grid,
        sphere_type="rigid",
        sh_order_for_sm_calc=sh_order,
        convert_to_time=True,
    )
    array.toSH(N_sp=sh_order)
    return ArrayDecoder(array, sh_order=sh_order)


def amb_to_mic(amb, fs, mic_decoder):
    """Render an ambisonic signal through the rigid-sphere mic array.

    amb : (n_sh_channels, T) numpy array (real or complex)
    Returns (n_mics, T') real-valued numpy array — mic pressure is physically
    real; any imaginary part from the complex-SH decode is numerical residue.
    """
    data = amb[np.newaxis, :, :]   # (1, n_sh_channels, T)
    sig = SpatialSignal(data=data, fs=fs, is_time=True, is_space=False)
    out = mic_decoder.process(sig)
    result = np.array(out.data)
    if result.ndim == 3:
        result = result[:, 0, :]   # (n_mics, T')
    if np.iscomplexobj(result):
        max_real = np.max(np.abs(result.real))
        max_imag = np.max(np.abs(result.imag))
        if max_real > 0 and max_imag / max_real > 1e-6:
            log.warning(
                f"amb_to_mic: imag/real ratio {max_imag / max_real:.2e} exceeds 1e-6 "
                f"(max|imag|={max_imag:.2e}, max|real|={max_real:.2e})"
            )
        result = result.real
    return result


def truncate_amb_order(amb_full, amb_sh_order):
    """Truncate full-order SH signals down to amb_sh_order.

    shroom uses ACN ordering (channels grouped by increasing degree n, see
    sh_matrix in shroom/utils/amb_utils.py), so the leading (amb_sh_order+1)**2
    channels are exactly orders 0..amb_sh_order.

    amb_full : dict of [time, n_sh_channels] arrays at the simulation order.
    Returns a new dict of [time, (amb_sh_order+1)**2] arrays.
    """
    n_keep = (amb_sh_order + 1) ** 2
    return {k: v[:, :n_keep] for k, v in amb_full.items()}


def render_mic_domain(amb_full, fs, mic_decoder):
    """Render full-order SH signals through the rigid spherical mic array.

    amb_full : dict of [time, n_sh_channels] arrays at the simulation order.
    Returns a new dict of [time, n_mics] real-valued time signals.
    """
    return {k: amb_to_mic(v.T, fs, mic_decoder).T for k, v in amb_full.items()}


def generate_one_example(
    target_wav_path, interf_wav_path, rng, sh_order, max_ism_order, fs,
    snr_range=(-5, 15), wn_snr_db=20.0, mode="training",
    noise_type="babble", babble_sig=None,
):
    """Generate one full-order ambisonic example (no domain conversion).

    Returns (signals, config).

    signals is a dict of [time, n_sh_channels] arrays at the simulation order
    `sh_order`:
      mode="training":  'anmt', 'anmtTarget'.
      mode="analysis":  also 'anmtDirect', 'anmtTargetC50', 'interfDirect'.

    config is a dict describing the randomized parameters of this example
    (SNR, room dims, positions, interferer azimuth offset, ...) in analysis
    mode, or None in training mode.

    Domain-specific conversion (SH truncation and/or mic rendering) is applied
    by the caller, so a single simulation can feed multiple databases.
    """
    analysis = (mode == "analysis")
    target_sig = load_wav(target_wav_path, fs)
    interf_sig = load_wav(interf_wav_path, fs)

    if len(target_sig) == 0 or np.abs(target_sig).max() < 1e-10:
        raise ValueError(f"Empty or silent target: {target_wav_path}")
    if len(interf_sig) == 0 or np.abs(interf_sig).max() < 1e-10:
        raise ValueError(f"Empty or silent interference: {interf_wav_path}")

    # Truncate both to the shorter signal's length
    target_sig, interf_sig = match_lengths(target_sig, interf_sig)

    # Random room parameters
    dims, absorption = random_room_params(rng)
    rcv_pos, target_pos, interf_pos, wn_pos, az_offset = random_positions(dims, rng, mode)
    snr_db = rng.uniform(*snr_range)

    # Corner noise signal matching target length.
    if noise_type == "babble":
        if babble_sig is None:
            raise ValueError("noise_type='babble' requires babble_sig to be provided")
        wn_sig = random_noise_segment(babble_sig, len(target_sig), rng)
    else:  # white
        wn_sig = rng.standard_normal(len(target_sig)).astype(np.float64)

    # --- Room A: direct-path-only target (max_ism_order=0) -> anmtDirect ---
    if analysis:
        room_direct = Room(
            dimensions=dims,
            absorption=absorption,
            max_ism_order=0,
            sh_order=sh_order,
            fs=fs,
        )
        room_direct.add_source(target_pos.tolist(), signal=target_sig)
        room_direct.set_receiver(rcv_pos.tolist())
        # compute_amb() returns SpatialSignal with shape (1, n_sh_channels, n_samples)
        anmtDirect = room_direct.compute_amb().data[0]  # (n_sh_channels, n_samples)

    # --- Room B: full reverberant target only -> anmtTarget ---
    room_target = Room(
        dimensions=dims,
        absorption=absorption,
        max_ism_order=max_ism_order,
        sh_order=sh_order,
        fs=fs,
    )
    room_target.add_source(target_pos.tolist(), signal=target_sig)
    room_target.set_receiver(rcv_pos.tolist())
    anmtTarget = room_target.compute_amb().data[0]

    # --- Room B': same target room, ARIR truncated to first 50 ms after direct arrival ---
    if analysis:
        room_target_C50 = Room(
            dimensions=dims,
            absorption=absorption,
            max_ism_order=max_ism_order,
            sh_order=sh_order,
            fs=fs,
        )
        room_target_C50.add_source(target_pos.tolist(), signal=target_sig)
        room_target_C50.set_receiver(rcv_pos.tolist())
        # shroom's arirs return shape (1, n_sh_channels, n_samples); squeeze to 2D.
        arir_full = room_target_C50.arirs[0].data[0].copy()  # (n_sh_channels, n_samples)
        speed_of_sound = 343.0  # m/s (shroom default, temperature=20 C)
        distance = float(np.linalg.norm(target_pos - rcv_pos))
        direct_sample = int(round(distance / speed_of_sound * fs + 0.005 * fs))  # system has some latency, so add 5 ms to direct arrival time to ensure we capture it in the C50 window
        cutoff = direct_sample + int(round(0.050 * fs))
        arir_C50 = arir_full.copy()
        arir_C50[:, cutoff:] = 0

        if PLOT_C50_RIR:
            import matplotlib.pyplot as plt
            arir_direct = room_direct.arirs[0].data[0]  # (n_sh_channels, n_samples)
            n = max(arir_full.shape[-1], arir_direct.shape[-1])
            t = np.arange(n) / fs * 1000.0  # ms

            def pad(x):
                return np.pad(x, (0, n - x.shape[-1])) if x.shape[-1] < n else x

            fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 7))
            axes[0].plot(t, pad(arir_full[0, :].real))
            axes[0].axvline(direct_sample / fs * 1000.0, color="g", ls="--", label="direct arrival")
            axes[0].axvline(cutoff / fs * 1000.0, color="r", ls="--", label="50 ms cutoff")
            axes[0].set_title("ARIR W channel (full)")
            axes[0].set_ylabel("amplitude")
            axes[0].legend()
            axes[1].plot(t, pad(arir_C50[0, :].real))
            axes[1].axvline(direct_sample / fs * 1000.0, color="g", ls="--")
            axes[1].axvline(cutoff / fs * 1000.0, color="r", ls="--")
            axes[1].set_title("ARIR W channel (C50 truncated)")
            axes[1].set_ylabel("amplitude")
            axes[2].plot(t, pad(arir_direct[0, :].real))
            axes[2].axvline(direct_sample / fs * 1000.0, color="g", ls="--")
            axes[2].set_title("ARIR W channel (direct-path only)")
            axes[2].set_xlabel("time (ms)")
            axes[2].set_ylabel("amplitude")
            plt.tight_layout()
            plt.show()

        # Convolve truncated ARIR with target_sig -> anmtTargetC50
        from scipy.signal import fftconvolve
        anmtTargetC50 = fftconvolve(
            arir_C50, target_sig[np.newaxis, :], mode="full", axes=-1
        )  # (n_sh_channels, n_samples)

    # --- Room C: full reverberant interference only -> interf_amb ---
    room_interf = Room(
        dimensions=dims,
        absorption=absorption,
        max_ism_order=max_ism_order,
        sh_order=sh_order,
        fs=fs,
    )
    room_interf.add_source(interf_pos.tolist(), signal=interf_sig)
    room_interf.set_receiver(rcv_pos.tolist())
    interf_amb = room_interf.compute_amb().data[0]

    # --- Room E: direct-path-only interference (max_ism_order=0) -> interfDirect_amb ---
    if analysis:
        room_interf_direct = Room(
            dimensions=dims,
            absorption=absorption,
            max_ism_order=0,
            sh_order=sh_order,
            fs=fs,
        )
        room_interf_direct.add_source(interf_pos.tolist(), signal=interf_sig)
        room_interf_direct.set_receiver(rcv_pos.tolist())
        interfDirect_amb = room_interf_direct.compute_amb().data[0]

    # --- Room D: white noise source in a corner -> wn_amb ---
    room_wn = Room(
        dimensions=dims,
        absorption=absorption,
        max_ism_order=max_ism_order,
        sh_order=sh_order,
        fs=fs,
    )
    room_wn.add_source(wn_pos.tolist(), signal=wn_sig)
    room_wn.set_receiver(rcv_pos.tolist())
    wn_amb = room_wn.compute_amb().data[0]

    # Scale interference and white noise for desired SNRs
    interf_scale = compute_snr_scale(anmtTarget, interf_amb, snr_db)
    interf_amb = interf_amb * interf_scale
    if analysis:
        interfDirect_amb = interfDirect_amb * interf_scale   # same scale as full interf
    wn_amb = wn_amb * compute_snr_scale(anmtTarget, wn_amb, wn_snr_db)

    # Pad all to same length and mix
    if analysis:
        anmtDirect, anmtTarget, anmtTargetC50, interf_amb, interfDirect_amb, wn_amb = pad_to_max_length(
            anmtDirect, anmtTarget, anmtTargetC50, interf_amb, interfDirect_amb, wn_amb
        )
    else:
        anmtTarget, interf_amb, wn_amb = pad_to_max_length(anmtTarget, interf_amb, wn_amb)
    anmt = anmtTarget + interf_amb + wn_amb

    # Transpose to [time_samples, n_sh_channels] for .mat file. These are the
    # full-order SH signals; the caller applies domain conversion.
    result = {
        "anmt": anmt.T,
        "anmtTarget": anmtTarget.T,
    }
    if analysis:
        result["anmtDirect"] = anmtDirect.T
        result["anmtTargetC50"] = anmtTargetC50.T
        result["interfDirect"] = interfDirect_amb.T

    config = None
    if analysis:
        config = {
            "snr_db": float(snr_db),
            "wn_snr_db": float(wn_snr_db),
            "noise_type": str(noise_type),
            "room_dims": np.asarray(dims, dtype=float),       # [width, depth, height]
            "absorption": float(absorption),
            "receiver_pos": np.asarray(rcv_pos, dtype=float),
            "target_pos": np.asarray(target_pos, dtype=float),
            "interf_pos": np.asarray(interf_pos, dtype=float),
            "wn_pos": np.asarray(wn_pos, dtype=float),
            "az_offset_deg": float(np.degrees(az_offset)),
            "dist_target": float(np.linalg.norm(target_pos - rcv_pos)),
            "dist_interf": float(np.linalg.norm(interf_pos - rcv_pos)),
            "interf_scale": float(interf_scale),
            "max_ism_order": int(max_ism_order),
            "sh_order": int(sh_order),
            "fs": int(fs),
            "target_wav": str(target_wav_path),
            "interf_wav": str(interf_wav_path),
        }
    return result, config


def main():
    args = parse_args()

    if args.sh_order < 0:
        log.error("SH order must be >= 0")
        return

    domains = ["ambisonic", "microphone"] if args.domain == "both" else [args.domain]

    # SH order to save the ambisonic database at (defaults to the simulation order).
    amb_sh_order = args.amb_sh_order if args.amb_sh_order is not None else args.sh_order
    if "ambisonic" in domains and amb_sh_order > args.sh_order:
        log.error(f"--amb_sh_order ({amb_sh_order}) cannot exceed --sh_order ({args.sh_order})")
        return

    rng = np.random.default_rng(args.seed)

    # Load the babble noise once (shared across all examples) if requested.
    babble_sig = None
    if args.noise_type == "babble":
        if not Path(args.babble_wav).exists():
            log.error(f"--noise_type babble but babble wav not found: {args.babble_wav}")
            return
        babble_sig = load_wav(args.babble_wav, args.fs)
        log.info(f"Loaded babble noise: {args.babble_wav} ({len(babble_sig)} samples)")

    # Resolve an output directory per requested domain. For a single domain,
    # --output_dir is the dataset directory itself. For "both", --output_dir
    # (if given) is a base directory under which the two per-domain subdirs go,
    # so the databases don't collide.
    def domain_dir(domain):
        sub = "sim_dataset_mic" if domain == "microphone" else "sim_dataset_ambisonics"
        if args.output_dir is None:
            return Path(sub)
        if len(domains) == 1:
            return Path(args.output_dir)
        return Path(args.output_dir) / sub

    out_dirs = {d: domain_dir(d) for d in domains}

    mic_decoder = None
    if "microphone" in domains:
        log.info(f"Setting up mic decoder: {args.n_mics} mics, r={R_SPHERE} m, "
                 f"sh_order={args.sh_order}")
        mic_decoder = setup_mic_decoder(args.fs, args.sh_order, args.n_mics)

    log.info(f"Domains: {domains} | simulation sh_order={args.sh_order}"
             + (f", amb saved at order {amb_sh_order}" if "ambisonic" in domains else ""))

    for split in args.splits:
        wav_files = collect_wav_files(args.input_dir, split)
        if not wav_files:
            log.warning(f"No wav files found for split {split}, skipping")
            continue

        # Create each domain's split dir and find a shared next index so the
        # same ex_NNNN.mat in every domain refers to the same simulation.
        split_dirs = {}
        start_index = 0
        for d in domains:
            p = out_dirs[d] / split
            p.mkdir(parents=True, exist_ok=True)
            split_dirs[d] = p
            existing = sorted(p.glob("ex_*.mat"))
            if existing:
                last = existing[-1].stem  # e.g. "ex_0042"
                start_index = max(start_index, int(last.split("_")[1]) + 1)
        if start_index:
            log.info(f"Split {split}: existing examples found, starting at index {start_index}")

        # Limit to num_examples (randomly sample if fewer wavs than requested would be skipped)
        if args.num_examples is not None and args.num_examples < len(wav_files):
            wav_files = list(rng.choice(wav_files, size=args.num_examples, replace=False))

        log.info(f"Split {split}: generating {len(wav_files)} examples -> "
                 + ", ".join(str(p) for p in split_dirs.values()))

        n_success = 0
        n_fail = 0

        for i, target_path in enumerate(wav_files):
            # Pick a different wav as interference
            interf_idx = rng.integers(0, len(wav_files) - 1)
            if interf_idx >= i:
                interf_idx += 1
            interf_path = wav_files[interf_idx]

            try:
                # One simulation at the full sh_order feeds every domain.
                amb_full, config = generate_one_example(
                    target_path,
                    interf_path,
                    rng,
                    sh_order=args.sh_order,
                    max_ism_order=args.max_ism_order,
                    fs=args.fs,
                    snr_range=(args.snr_min, args.snr_max),
                    wn_snr_db=args.wn_snr,
                    mode=args.mode,
                    noise_type=args.noise_type,
                    babble_sig=babble_sig,
                )

                results = {}
                if "ambisonic" in domains:
                    results["ambisonic"] = truncate_amb_order(amb_full, amb_sh_order)
                if "microphone" in domains:
                    results["microphone"] = render_mic_domain(amb_full, args.fs, mic_decoder)

                for d, result in results.items():
                    # In analysis mode also persist the per-example config as a
                    # MATLAB struct alongside the signals.
                    if config is not None:
                        result = {**result, "config": config}
                    mat_path = split_dirs[d] / f"ex_{start_index + i:04d}.mat"
                    tmp_path = mat_path.with_suffix(".mat.tmp")
                    try:
                        scipy.io.savemat(str(tmp_path), result)
                        tmp_path.rename(mat_path)
                    except Exception:
                        tmp_path.unlink(missing_ok=True)
                        raise
                n_success += 1

                if (i + 1) % 100 == 0:
                    log.info(f"  [{split}] {i + 1}/{len(wav_files)} examples generated")

            except Exception as e:
                log.warning(f"  [{split}] Failed example {i} ({target_path}): {e}")
                log.debug(traceback.format_exc())
                n_fail += 1
                continue

        log.info(f"Split {split} done: {n_success} success, {n_fail} failed")

    log.info("Data generation complete.")


if __name__ == "__main__":
    main()
