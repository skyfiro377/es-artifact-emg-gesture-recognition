import os
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from dataloaders.processes import generate_artifact
from process.filter.advanced_filters import TemporalDenoiser


class ChannelDenoiseDataset(Dataset):
    def __init__(self, clean_segments, noisy_segments):
        self.clean = clean_segments
        self.noisy = noisy_segments

    def __len__(self):
        return self.clean.shape[0]

    def __getitem__(self, idx):
        x = torch.tensor(self.noisy[idx], dtype=torch.float32).unsqueeze(0)
        y = torch.tensor(self.clean[idx], dtype=torch.float32).unsqueeze(0)
        return x, y


def split_segments(signal_1d, seg_len):
    n = signal_1d.shape[0] // seg_len
    if n == 0:
        return np.empty((0, seg_len), dtype=np.float32)
    sig = signal_1d[: n * seg_len]
    return sig.reshape(n, seg_len).astype(np.float32)


def _build_pseudo_clean(signal_1d, fs, fes_freq, notch_q=30.0, max_harmonics=8):
    """
    Build pseudo-clean target from real recorded signal by removing stimulation harmonics.
    This avoids requiring synthetic artifact parameters (amp/waveform).
    """
    clean = signal_1d.astype(np.float64, copy=True)
    if fes_freq is None or fes_freq <= 0:
        return clean.astype(np.float32)

    # FFT-domain harmonic suppression: remove narrow bins around fes harmonics.
    n = clean.shape[0]
    spec = np.fft.rfft(clean)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    nyquist = fs * 0.5
    bandwidth_hz = max(float(fes_freq) / max(notch_q, 1.0), 0.5)
    for h in range(1, max_harmonics + 1):
        f0 = h * float(fes_freq)
        if f0 >= nyquist * 0.98:
            break
        band = np.abs(freqs - f0) <= bandwidth_hz
        spec[band] = 0.0
    clean = np.fft.irfft(spec, n=n)
    return clean.astype(np.float32)


def build_training_pairs(
    root_path,
    fs,
    fes_freq,
    seg_len,
    max_subjects,
    pair_mode="auto",
    wave_form="biosquare",
    amp_ratio=None,
    amp_percent=None,
    uplimit=None,
    downlimit=None,
):
    subjects = sorted([d for d in os.listdir(root_path) if os.path.isdir(os.path.join(root_path, d))])
    if max_subjects > 0:
        subjects = subjects[:max_subjects]
    clean_list = []
    noisy_list = []
    for subj in tqdm(subjects, desc="prepare pairs"):
        sub_dir = os.path.join(root_path, subj)
        emg_path = os.path.join(sub_dir, "emg.txt")
        rst_path = os.path.join(sub_dir, "restimulus.txt")
        if not os.path.exists(emg_path):
            continue
        emgs = np.loadtxt(emg_path)
        labels = np.loadtxt(rst_path) if os.path.exists(rst_path) else None
        if emgs.ndim != 2:
            continue
        n_samples = emgs.shape[0]
        t = np.arange(n_samples) / fs
        current_mode = pair_mode
        if current_mode == "auto":
            # If there is no stimulation label file, fallback to pseudo-clean mode.
            current_mode = "synthetic" if labels is not None else "pseudo_clean"

        if current_mode == "synthetic":
            if amp_percent is not None and uplimit is not None and downlimit is not None:
                uamp = uplimit * amp_percent * 0.01
                damp = downlimit * amp_percent * 0.01
            else:
                max_amp = np.max(np.abs(emgs)) + 1e-8
                stim_amp = (amp_ratio if amp_ratio is not None else 0.2) * max_amp
                uamp = stim_amp
                damp = stim_amp
            artifact = generate_artifact(fs, t, fes_freq, uamp, damp, duty_cycle=0.2, waveform_type=wave_form)
            if labels is not None:
                artifact = artifact * (labels != 0).astype(float)
            else:
                # no label file: treat all samples as potentially stimulated
                artifact = artifact.astype(np.float32)
        else:
            artifact = None

        for ch in range(emgs.shape[1]):
            noisy_ch = emgs[:, ch].astype(np.float32)
            if current_mode == "synthetic":
                clean_ch = noisy_ch
                noisy_ch = clean_ch + artifact
            else:
                clean_ch = _build_pseudo_clean(noisy_ch, fs=fs, fes_freq=fes_freq)
            clean_seg = split_segments(clean_ch, seg_len)
            noisy_seg = split_segments(noisy_ch, seg_len)
            if clean_seg.shape[0] > 0:
                clean_list.append(clean_seg)
                noisy_list.append(noisy_seg)
    if len(clean_list) == 0:
        raise RuntimeError("No valid training pairs were generated.")
    clean_arr = np.concatenate(clean_list, axis=0)
    noisy_arr = np.concatenate(noisy_list, axis=0)
    return clean_arr, noisy_arr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_path", type=str, required=True, help="e.g. data/ninapro/db5_processed")
    parser.add_argument("--fs", type=int, default=200)
    parser.add_argument("--fes_freq", type=float, default=40.0)
    parser.add_argument(
        "--pair_mode",
        type=str,
        default="auto",
        choices=["auto", "synthetic", "pseudo_clean"],
        help=(
            "auto: synthetic if restimulus exists else pseudo_clean; "
            "synthetic: generate artifact by params; "
            "pseudo_clean: train on real recorded signal using harmonic-notch pseudo targets."
        ),
    )
    parser.add_argument("--amp_ratio", type=float, default=0.2)
    parser.add_argument("--amp_percent", type=float, default=None)
    parser.add_argument("--uplimit", type=float, default=None)
    parser.add_argument("--downlimit", type=float, default=None)
    parser.add_argument("--wave_form", type=str, default="biosquare")
    parser.add_argument("--seg_len", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max_subjects", type=int, default=0, help="0 means all subjects")
    parser.add_argument("--output", type=str, default="process/filter/deep_denoiser.pth")
    args = parser.parse_args()

    clean_arr, noisy_arr = build_training_pairs(
        root_path=args.root_path,
        fs=args.fs,
        fes_freq=args.fes_freq,
        seg_len=args.seg_len,
        max_subjects=args.max_subjects,
        pair_mode=args.pair_mode,
        wave_form=args.wave_form,
        amp_ratio=args.amp_ratio,
        amp_percent=args.amp_percent,
        uplimit=args.uplimit,
        downlimit=args.downlimit,
    )
    dataset = ChannelDenoiseDataset(clean_arr, noisy_arr)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TemporalDenoiser().to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    model.train()
    for epoch in range(args.epochs):
        running = 0.0
        for x, y in tqdm(loader, desc=f"train epoch {epoch + 1}/{args.epochs}"):
            x = x.to(device)
            y = y.to(device)
            pred = model(x)
            loss = criterion(pred, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running += loss.item() * x.shape[0]
        print(f"epoch {epoch + 1}: loss={running / len(dataset):.6f}")

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    torch.save(model.state_dict(), args.output)
    print(f"saved checkpoint: {args.output}")


if __name__ == "__main__":
    main()
