"""Kaldi-style log-mel filterbank features in numpy (what SenseVoice was trained on).

Matches kaldi ``compute-fbank-feats`` / kaldi-native-fbank: 25 ms frames every 10 ms, no
dither, DC offset removed, pre-emphasis 0.97, FFT padded to a power of two, power spectrum,
triangular mel bins on Kaldi's mel scale, natural log. Window and ``snip_edges`` are options
(SenseVoice's ONNX export uses a Hamming window and ``snip_edges=False``).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

EPS = float(np.finfo(np.float32).eps)


def _mel(f):
    return 1127.0 * np.log(1.0 + np.asarray(f, dtype=np.float64) / 700.0)


@lru_cache(maxsize=8)
def mel_banks(num_bins: int, n_fft: int, sample_rate: int, low: float = 20.0, high: float = 0.0):
    """``(num_bins, n_fft // 2 + 1)`` triangular weights, Kaldi's construction."""
    nyquist = sample_rate / 2
    high = high if high > 0 else nyquist + high
    lo_mel, hi_mel = _mel(low), _mel(high)
    delta = (hi_mel - lo_mel) / (num_bins + 1)
    half = n_fft // 2
    fft_mel = _mel(np.arange(half) * sample_rate / n_fft)
    banks = np.zeros((num_bins, half + 1), dtype=np.float32)
    for b in range(num_bins):
        left, center, right = lo_mel + b * delta, lo_mel + (b + 1) * delta, lo_mel + (b + 2) * delta
        up = (fft_mel - left) / (center - left)
        down = (right - fft_mel) / (right - center)
        banks[b, :half] = np.maximum(0.0, np.minimum(up, down))
    return banks


def fbank(
    samples: np.ndarray,
    sample_rate: int = 16000,
    num_bins: int = 80,
    frame_ms: float = 25.0,
    shift_ms: float = 10.0,
    preemph: float = 0.97,
    window: str = "povey",
    snip_edges: bool = True,
) -> np.ndarray:
    """``(frames, num_bins)`` float32 log-mel energies of mono ``samples``."""
    x = np.asarray(samples, dtype=np.float32)
    length = int(sample_rate * frame_ms / 1000)
    shift = int(sample_rate * shift_ms / 1000)
    if snip_edges:
        n = 1 + (len(x) - length) // shift if len(x) >= length else 0
        offset = 0
    else:  # frames centred on m * shift + shift / 2, edges mirrored like Kaldi
        n = (len(x) + shift // 2) // shift
        offset = shift // 2 - length // 2
    if n <= 0 or len(x) == 0:
        return np.zeros((0, num_bins), dtype=np.float32)
    n_fft = 1 << (length - 1).bit_length()
    k = np.arange(length)
    hann = 0.5 - 0.5 * np.cos(2 * np.pi * k / (length - 1))
    win = {
        "povey": hann**0.85,
        "hanning": hann,
        "hamming": 0.54 - 0.46 * np.cos(2 * np.pi * k / (length - 1)),
    }[window]
    banks = mel_banks(num_bins, n_fft, sample_rate)
    out = np.empty((n, num_bins), dtype=np.float32)
    step = 4096  # frames per batch: bounded memory on long audio
    for start in range(0, n, step):
        idx = np.arange(start, min(n, start + step))[:, None] * shift + offset + k
        if not snip_edges:
            idx = np.where(idx < 0, -idx - 1, idx)
            idx = np.where(idx >= len(x), 2 * len(x) - 1 - idx, idx)
        frames = x[idx].astype(np.float64)
        frames -= frames.mean(axis=1, keepdims=True)
        frames[:, 1:] -= preemph * frames[:, :-1]
        frames[:, 0] -= preemph * frames[:, 0]
        frames *= win
        power = np.abs(np.fft.rfft(frames, n=n_fft)) ** 2
        out[start : start + len(idx)] = np.log(np.maximum(power @ banks.T, EPS))
    return out


# ---------- NeMo-style log-mel (Parakeet) ----------


@lru_cache(maxsize=4)
def slaney_mel_banks(num_bins: int, n_fft: int, sample_rate: int) -> np.ndarray:
    """librosa.filters.mel(sr, n_fft, n_mels, fmin=0, fmax=sr/2, htk=False, norm="slaney")."""

    def hz_to_mel(f):
        f = np.asarray(f, dtype=np.float64)
        lin = f / (200.0 / 3)
        log = 15.0 + np.log(np.maximum(f, 1e-10) / 1000.0) / (np.log(6.4) / 27.0)
        return np.where(f >= 1000.0, log, lin)

    def mel_to_hz(m):
        m = np.asarray(m, dtype=np.float64)
        lin = m * (200.0 / 3)
        log = 1000.0 * np.exp((np.log(6.4) / 27.0) * (m - 15.0))
        return np.where(m >= 15.0, log, lin)

    fft_freqs = np.linspace(0, sample_rate / 2, n_fft // 2 + 1)
    pts = mel_to_hz(np.linspace(hz_to_mel(0.0), hz_to_mel(sample_rate / 2), num_bins + 2))
    fdiff = np.diff(pts)
    ramps = pts[:, None] - fft_freqs[None, :]
    lower = -ramps[:-2] / fdiff[:-1, None]
    upper = ramps[2:] / fdiff[1:, None]
    weights = np.maximum(0, np.minimum(lower, upper))
    weights *= (2.0 / (pts[2:] - pts[:-2]))[:, None]
    return weights.astype(np.float32)


def nemo_mel(
    samples: np.ndarray,
    sample_rate: int = 16000,
    num_bins: int = 128,
    n_fft: int = 512,
    win: int = 400,
    hop: int = 160,
    preemph: float = 0.97,
) -> tuple[np.ndarray, int]:
    """NeMo ``AudioToMelSpectrogramPreprocessor`` features: ``(num_bins, frames)`` and the
    number of valid frames. Pre-emphasis on the whole signal, centred STFT with zero padding,
    symmetric Hann window, power spectrum, Slaney mel, log(x + 2**-24), per-feature
    normalisation over the valid frames (unbiased std + 1e-5)."""
    x = np.asarray(samples, dtype=np.float64)
    if preemph:
        x = np.concatenate([x[:1], x[1:] - preemph * x[:-1]])
    valid = len(x) // hop
    pad = n_fft // 2
    x = np.pad(x, (pad, pad))
    n = 1 + (len(x) - n_fft) // hop
    window = np.zeros(n_fft)
    left = (n_fft - win) // 2
    window[left : left + win] = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(win) / (win - 1))
    banks = slaney_mel_banks(num_bins, n_fft, sample_rate).astype(np.float64)
    out = np.empty((n, num_bins), dtype=np.float64)
    step = 4096
    for start in range(0, n, step):
        idx = np.arange(start, min(n, start + step))[:, None] * hop + np.arange(n_fft)
        power = np.abs(np.fft.rfft(x[idx] * window, n=n_fft)) ** 2
        out[start : start + len(idx)] = np.log(power @ banks.T + 2.0**-24)
    feats = out.T  # (bins, frames)
    if valid > 1:
        v = feats[:, :valid]
        mean = v.mean(axis=1, keepdims=True)
        std = v.std(axis=1, ddof=1, keepdims=True) + 1e-5
        feats = (feats - mean) / std
    feats[:, valid:] = 0.0
    return feats.astype(np.float32), valid
