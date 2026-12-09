# Mask-Based Speech Enhancement for Spatial Audio

Code for the paper:

> S. Hendel, B. Rafaely, and D. Kolossa, **"Mask-Based Speech Enhancement for Spatial Audio: Effects of Signal Representation and Channel-Specific Masking,"** arXiv:2611.32910, 2026. [[arXiv]](https://arxiv.org/abs/2611.32910)

This work extends our earlier conference paper [3] and builds on Ambisonics-domain masking for binaural reproduction [4].

The code compares time-frequency masking in three signal representations of a spatial audio scene:

- **Microphone domain**: signals from a rigid spherical microphone array
- **Beamformer domain**: plane-wave-decomposition beams steered on a Fibonacci grid
- **Ambisonics domain**: spherical-harmonics (SH) signals, e.g. first-order Ambisonics (FOA)

For each domain, a mask can be estimated **per channel** (one network per channel) or **shared** (one mask from a reference channel applied to all channels). The output is decoded binaurally with an HRTF and evaluated for speech quality, intelligibility, reverberation preservation and binaural spatial-cue preservation.

## Pipeline

```
generate_data.py  →  ANN-LSTM.py  →  simulation.py
 (simulate rooms)     (train mask      (apply mask, binaural decoding,
                       estimator)        compute metrics)
```

| File | Purpose |
|---|---|
| `generate_data.py` | Simulates reverberant rooms with [shroom](https://github.com/Yhonatangayer/shroom) and writes `.mat` datasets in the Ambisonics and/or microphone domain |
| `ANN-LSTM.py` | Trains the mask estimator: an FT-JNF network [1] (2-layer bidirectional LSTM that outputs a complex T-F mask), trained with an SDR loss instead of SI-SDR to keep the scale consistent across channels |
| `simulation.py` | Evaluates a trained network, the ideal ratio mask (IRM) or no mask, and reports SI-SDR, PESQ, DBSTOI, DRR, ILD and ITD |
| `compute_ild.py`, `compute_itd.py`, `dbstoi.py` | Binaural metric helpers used by `simulation.py` |
| `exp.py`, `test.py` | Small standalone experiments / sanity checks |

## Installation

Python 3.11 is recommended.

```bash
git clone https://github.com/SheliH/spatial-mask.git
cd spatial-mask
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` installs PyTorch, NumPy/SciPy, `pesq`, `pystoi` and `pyshroom[dev]` (the room-acoustics simulator, imported as `shroom`).

## Data

- **Speech**: the [WSJ0](https://catalog.ldc.upenn.edu/LDC93S6A) corpus (16 kHz, licensed by the LDC; not included). The splits are used as follows:

  | WSJ0 split | Role |
  |---|---|
  | `si_tr_s` | training |
  | `si_et_05` | validation |
  | `si_dt_05` | test |

- **Diffuse-like noise**: a babble-noise recording, `babble.wav`, placed at a room corner (not included; pass your own with `--babble_wav`, or use `--noise_type white`).

### Scene simulation

Each example simulates a shoebox room (10–20 × 6–10 × 3.2–4 m, absorption 0.15–0.5) with:

- a **target** talker in front of the listener at 1–3 m,
- an **interfering** talker at the same distance, 30°–330° away in azimuth, with target-to-interference ratio drawn from [−20, 10] dB,
- **babble noise** from a random room corner at 20 dB SNR.

One simulation at a high SH order (`--sh_order`, default 10) feeds both domains, so `ex_NNNN.mat` describes the same scene in `sim_dataset_ambisonics/` and `sim_dataset_mic/`.

## Usage

### 1. Generate data

```bash
# Training/validation/test sets, both domains, first-order Ambisonics
python generate_data.py --input_dir /path/to/wsj0/ \
    --splits si_tr_s si_et_05 si_dt_05 --num_examples 600 \
    --sh_order 10 --amb_sh_order 1 --n_mics 4

# Test set with extra reference signals (direct path, C50 target, ...) for evaluation
python generate_data.py --input_dir /path/to/wsj0/ --mode analysis --splits si_dt_05
```

Run `python generate_data.py --help` for all options (SNR ranges, reflection order, noise type, seed, ...).

### 2. Train

```bash
# domain: amb | mic | beam ; ref_channel: the channel whose mask is estimated
python ANN-LSTM.py --domain amb --ref_channel 0 --epochs 20
```

Train one network per channel (`--ref_channel 0 … N-1`) for channel-specific masking. Checkpoints are saved under `checkpoints/<domain>/` and TensorBoard logs under `runs/`. Use `--resume <checkpoint.pt>` to continue training.

> **Important:** `SH_ORDER` is a constant at the top of `ANN-LSTM.py` and `simulation.py`. It must match the data: `(SH_ORDER+1)²` must equal the number of saved Ambisonics channels (`--amb_sh_order`) or microphones (`--n_mics`). For example, `SH_ORDER = 1` ↔ 4 channels.

### 3. Evaluate

```bash
# Trained network, channel-specific masks (one checkpoint per channel in --checkpoints_dir)
python simulation.py --mask network --per_channel_mask 1 \
    --checkpoints_dir checkpoints --data_dir sim_dataset_ambisonics/si_dt_05 --num_examples 100

# Shared mask from a single network
python simulation.py --mask network --per_channel_mask 0 \
    --model checkpoints/amb/<checkpoint>.pt --data_dir sim_dataset_ambisonics/si_dt_05

# Oracle ideal ratio mask
python simulation.py --mask irm --data_dir sim_dataset_ambisonics/si_dt_05
```

Results are written as JSON (`--results_file`). Use `--save_audio_exp 1` to also save binaural audio examples and `--domains` to choose which domains to evaluate.

## Citation

If you use this code, please cite:

```bibtex
@misc{hendel2026spatialmask,
  author        = {Hendel, Sheli and Rafaely, Boaz and Kolossa, Dorothea},
  title         = {Mask-Based Speech Enhancement for Spatial Audio: Effects of Signal
                   Representation and Channel-Specific Masking},
  year          = {2026},
  eprint        = {2611.32910},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2611.32910}
}
```

## Acknowledgments

This work was funded by the Deutsche Forschungsgemeinschaft (DFG, German Research Foundation), project number KO3434/9-1. Room simulation uses the [shroom](https://github.com/Yhonatangayer/shroom) library [2]. The DBSTOI implementation follows Andersen et al., *IEEE/ACM TASLP*, 2016.

## References

[1] K. Tesch and T. Gerkmann, "Insights into deep non-linear filters for improved multi-channel speech enhancement," *IEEE/ACM Transactions on Audio, Speech, and Language Processing*, vol. 31, pp. 563–575, 2023.

[2] Y. Gayer, "SHroom: A Python Framework for Ambisonics Room Acoustics Simulation and Binaural Rendering," arXiv:2603.27342, 2026. [[arXiv]](https://arxiv.org/abs/2603.27342)

[3] S. Hendel, B. Rafaely, and D. Kolossa, "Mask-Based Speech Enhancement for Spatial Audio: A Comparison of Ambisonics, Beamforming, and Microphone Channels," in *Proc. 19th International Workshop on Acoustic Signal Enhancement (IWAENC)*, 2026, pp. 1–5. [[DOI]](https://doi.org/10.1109/IWAENC71538.2026.11798073)

[4] M. Lugasi and B. Rafaely, "Speech enhancement using masking for binaural reproduction of Ambisonics signals," *IEEE/ACM Transactions on Audio, Speech, and Language Processing*, vol. 28, pp. 1767–1777, 2020.

## License

This code is released under the [MIT License](LICENSE).
