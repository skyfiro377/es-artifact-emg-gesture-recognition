import logging
import os
import re
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

_log = logging.getLogger(__name__)


def wavelet_denoise_multichannel(emgs, wavelet="db4", level=4, threshold_scale=1.0):
    """Wavelet denoising for each EMG channel independently."""
    import pywt

    denoised = np.zeros_like(emgs, dtype=np.float64)
    for ch in range(emgs.shape[1]):
        sig = emgs[:, ch]
        coeffs = pywt.wavedec(sig, wavelet=wavelet, level=level)
        sigma = np.median(np.abs(coeffs[-1])) / 0.6745 + 1e-12
        uthresh = threshold_scale * sigma * np.sqrt(2 * np.log(sig.size))
        coeffs_f = [coeffs[0]] + [pywt.threshold(c, uthresh, mode="soft") for c in coeffs[1:]]
        rec = pywt.waverec(coeffs_f, wavelet=wavelet)
        denoised[:, ch] = rec[: sig.size]
    return denoised.astype(emgs.dtype)


def _artifact_power_ratio(component, fs, fes_freq):
    """Estimate how much power is concentrated on stimulation harmonics."""
    if fes_freq is None or fes_freq <= 0:
        return 0.0
    freqs = np.fft.rfftfreq(component.size, d=1.0 / fs)
    power = np.abs(np.fft.rfft(component)) ** 2
    if power.sum() <= 0:
        return 0.0
    harmonic_power = 0.0
    max_h = int((fs * 0.45) // fes_freq)
    for h in range(1, max_h + 1):
        f0 = h * fes_freq
        band = np.where((freqs >= f0 - 1.0) & (freqs <= f0 + 1.0))[0]
        if band.size > 0:
            harmonic_power += power[band].sum()
    return float(harmonic_power / (power.sum() + 1e-12))


def bss_ica_artifact_removal(emgs, fs, fes_freq=None, attenuation=0.25, random_state=21):
    """
    Blind source separation (FastICA) then attenuate the most artifact-like component.
    """
    from sklearn.decomposition import FastICA

    n_samples, n_channels = emgs.shape
    if n_channels < 2:
        return emgs
    ica = FastICA(n_components=n_channels, random_state=random_state, max_iter=1000, whiten="unit-variance")
    sources = ica.fit_transform(emgs)
    mix = ica.mixing_
    ratios = np.array([_artifact_power_ratio(sources[:, i], fs, fes_freq) for i in range(n_channels)])
    target_idx = int(np.argmax(ratios))
    sources[:, target_idx] *= attenuation
    cleaned = np.dot(sources, mix.T) + ica.mean_
    return cleaned.astype(emgs.dtype)


class TemporalDenoiser(nn.Module):
    """Lightweight 1D convolutional denoiser."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=9, padding=4),
            nn.ReLU(inplace=False),
            nn.Conv1d(16, 32, kernel_size=9, padding=4),
            nn.ReLU(inplace=False),
            nn.Conv1d(32, 16, kernel_size=9, padding=4),
            nn.ReLU(inplace=False),
            nn.Conv1d(16, 1, kernel_size=9, padding=4),
        )

    def forward(self, x):
        return self.net(x)


def _unwrap_denoiser_state_dict(raw):
    """Accept bare state_dict or common training checkpoint wrappers."""
    if isinstance(raw, dict):
        for key in ("state_dict", "model_state_dict", "model", "net"):
            inner = raw.get(key)
            if isinstance(inner, dict) and inner:
                return inner
        if raw and all(isinstance(k, str) for k in raw):
            return raw
    raise TypeError(f"Checkpoint must be a state_dict or a dict containing one; got {type(raw)}")


def _strip_dataparallel_prefix(state_dict):
    if not isinstance(state_dict, dict) or not any(k.startswith("module.") for k in state_dict):
        return state_dict
    return {k[len("module.") :]: v for k, v in state_dict.items()}


def _remap_sequential_keys_to_net(state_dict):
    """
    Some exports save only the inner nn.Sequential state_dict (keys like '0.weight').
    TemporalDenoiser expects 'net.0.weight', etc.
    """
    if not state_dict or any(str(k).startswith("net.") for k in state_dict):
        return state_dict
    if all(isinstance(k, str) and re.match(r"^\d+\.", k) for k in state_dict):
        return {f"net.{k}": v for k, v in state_dict.items()}
    return state_dict


def _state_dict_has_nonfinite_tensors(state_dict) -> bool:
    for v in state_dict.values():
        if torch.is_tensor(v) and not bool(torch.isfinite(v).all().item()):
            return True
    return False


def _load_temporal_denoiser_weights(model: nn.Module, state: dict) -> Tuple[bool, list, list]:
    """
    Load weights; return (used_relaxed, missing_keys, unexpected_keys).
    Raises RuntimeError if tensors are non-finite after load.
    """
    state = _remap_sequential_keys_to_net(_strip_dataparallel_prefix(_unwrap_denoiser_state_dict(state)))
    if _state_dict_has_nonfinite_tensors(state):
        raise RuntimeError("Deep denoiser checkpoint contains NaN/Inf tensors; re-export or retrain.")
    used_relaxed = False
    missing, unexpected = [], []
    try:
        incomp = model.load_state_dict(state, strict=True)
        missing, unexpected = list(incomp.missing_keys), list(incomp.unexpected_keys)
    except (RuntimeError, TypeError, KeyError) as ex:
        used_relaxed = True
        _log.warning(
            "TemporalDenoiser: strict load failed (%s); loading with strict=False. "
            "Mismatched checkpoints often produce inf/nan on forward — re-export a bare TemporalDenoiser state_dict.",
            ex,
        )
        incomp = model.load_state_dict(state, strict=False)
        missing, unexpected = list(incomp.missing_keys), list(incomp.unexpected_keys)
        if missing:
            _log.warning(
                "TemporalDenoiser: strict=False load left missing keys (%d): %s%s",
                len(missing),
                missing[:12],
                " ..." if len(missing) > 12 else "",
            )
    if not all(torch.isfinite(p).all().item() for p in model.parameters()):
        raise RuntimeError("TemporalDenoiser has non-finite parameters after load; checkpoint is corrupt.")
    return used_relaxed, missing, unexpected


def deep_filter_denoise_multichannel(
    emgs,
    checkpoint_path,
    device=None,
    batch_channels=8,
    out_report: Optional[Dict[str, Any]] = None,
):
    """
    Apply a pretrained temporal denoiser to each channel.
    checkpoint_path may be a bare TemporalDenoiser state_dict or a training checkpoint
    (e.g. with a 'state_dict' / 'model_state_dict' key).

    If out_report is a dict, it is filled with:
      pass_through_channels: list of channel indices where output was non-finite and replaced by input;
      used_relaxed_state_dict: True if strict=False load was used.
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Deep filter checkpoint not found: {checkpoint_path}. "
            "Please train/export TemporalDenoiser weights first."
        )
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TemporalDenoiser().to(device)
    # PyTorch 2.6+ defaults weights_only=True and rejects many legacy pickles.
    try:
        raw = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        raw = torch.load(checkpoint_path, map_location=device)
    used_relaxed, _missing, _unexpected = _load_temporal_denoiser_weights(model, raw)
    model.eval()
    emg_f = np.asarray(emgs, dtype=np.float32)

    def _forward_batches(mod: nn.Module, dev: torch.device, torch_dtype=torch.float32) -> np.ndarray:
        out = np.zeros_like(emg_f, dtype=np.float32)
        mod = mod.to(device=dev, dtype=torch_dtype)
        mod.eval()
        with torch.inference_mode():
            for start in range(0, emg_f.shape[1], batch_channels):
                end = min(start + batch_channels, emg_f.shape[1])
                batch = emg_f[:, start:end].T  # [C, T]
                batch_t = torch.tensor(batch, dtype=torch_dtype, device=dev).unsqueeze(1)
                pred = mod(batch_t).squeeze(1).detach()
                if torch_dtype == torch.float64:
                    pred = pred.float()
                pred = pred.cpu().numpy()
                out[:, start:end] = pred.T.astype(np.float32, copy=False)
        return out

    outputs = _forward_batches(model, torch.device(device), torch.float32)

    bad_ch = [ch for ch in range(outputs.shape[1]) if not np.all(np.isfinite(outputs[:, ch]))]
    if bad_ch and str(device).startswith("cuda"):
        _log.warning(
            "deep_filter: non-finite on CUDA for channel(s) %s; retrying full inference on CPU float32 once.",
            bad_ch,
        )
        try:
            cpu_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            cpu_model = TemporalDenoiser().cpu()
            cpu_model.load_state_dict(cpu_sd, strict=False)
            cpu_out = _forward_batches(cpu_model, torch.device("cpu"), torch.float32)
            cpu_bad = [ch for ch in range(cpu_out.shape[1]) if not np.all(np.isfinite(cpu_out[:, ch]))]
            if len(cpu_bad) < len(bad_ch) or (len(cpu_bad) == 0 and len(bad_ch) > 0):
                outputs = cpu_out
                bad_ch = cpu_bad
                if not bad_ch:
                    _log.info("deep_filter: CPU float32 fallback produced finite outputs for all channels.")
        except Exception as ex:
            _log.warning("deep_filter: CPU float32 retry failed: %s", ex)

    bad_ch = [ch for ch in range(outputs.shape[1]) if not np.all(np.isfinite(outputs[:, ch]))]
    if bad_ch:
        _log.warning(
            "deep_filter: non-finite on channel(s) %s after primary path; retrying CPU float64 once.",
            bad_ch,
        )
        try:
            fp64 = TemporalDenoiser().cpu()
            fp64.load_state_dict({k: v.detach().cpu() for k, v in model.state_dict().items()}, strict=False)
            fp64 = fp64.double()
            fp64.eval()
            fp64_out = _forward_batches(fp64, torch.device("cpu"), torch.float64)
            fp64_bad = [ch for ch in range(fp64_out.shape[1]) if not np.all(np.isfinite(fp64_out[:, ch]))]
            if len(fp64_bad) < len(bad_ch) or (len(fp64_bad) == 0 and len(bad_ch) > 0):
                outputs = fp64_out
                bad_ch = fp64_bad
                if not bad_ch:
                    _log.info("deep_filter: CPU float64 inference produced finite outputs for all channels.")
        except Exception as ex:
            _log.warning("deep_filter: CPU float64 retry failed: %s", ex)

    bad_ch = [ch for ch in range(outputs.shape[1]) if not np.all(np.isfinite(outputs[:, ch]))]
    if bad_ch:
        _log.warning(
            "deep_filter: non-finite values on channel(s) %s (overflow/nan); using input pass-through on those channels.",
            bad_ch,
        )
        for ch in bad_ch:
            outputs[:, ch] = emg_f[:, ch]
    if out_report is not None:
        out_report["pass_through_channels"] = list(bad_ch)
        out_report["used_relaxed_state_dict"] = used_relaxed
    return outputs.astype(emgs.dtype, copy=False)
