"""Turn RF recordings into OmegaRF events: read and write SigMF, find the signal, cut, store.

Every function is plain numpy and takes samples, not files, except the SigMF helpers. The order
in a pipeline:

    x, meta = read_sigmf("data/raw/c001")                 # or sniff_iq() when the extension lies
    keep, dup = dedupe(bursts)                            # repeated captures
    t0 = onset(x, fs, noise=x[:4000])                     # where the burst switches on
    shift = find_centre(x[t0:], fs, noise=x[:4000])        # where its power is, to the channel grid
    ev = shift_crop(x[t0 - 512: t0 - 512 + 8192], fs, shift, 4096)   # 4,096 samples at fs / 2
    share = power_kept(x[t0:], fs, noise=x[:4000], centre_hz=shift, keep_hz=fs / 2)

Event forms with more time per value than raw IQ: spectrogram_db(), spectrum_db().
Storage: to_int16() / from_int16(). Roles: last_n_per_group(), blocks().
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np

# SigMF core datatypes: numpy scalar type, complex?
SIGMF = {"cf32_le": ("<f4", True), "cf64_le": ("<f8", True), "ci16_le": ("<i2", True), "ci8": ("i1", True),
         "rf32_le": ("<f4", False), "rf64_le": ("<f8", False), "ri16_le": ("<i2", False), "ri8": ("i1", False)}


# --- files -------------------------------------------------------------------------------------

def read_sigmf(base: str) -> tuple[np.ndarray, dict]:
    """`<base>.sigmf-data` as complex64 (or float32 for real types), with the parsed `.sigmf-meta`."""
    meta = json.load(open(base + ".sigmf-meta"))
    dtype = meta["global"]["core:datatype"]
    return decode(np.fromfile(base + ".sigmf-data", dtype=np.uint8).tobytes(), dtype), meta


def decode(raw: bytes, dtype: str) -> np.ndarray:
    scalar, cplx = SIGMF[dtype]
    v = np.frombuffer(raw, scalar)
    if not cplx:
        return v.astype(np.float32)
    v = v.astype(np.float32)
    return (v[0::2] + 1j * v[1::2]).astype(np.complex64)


def write_sigmf(base: str, x: np.ndarray, sample_rate: float, center_freq: float | None = None,
                extra_global: dict | None = None, annotations: list[dict] | None = None) -> None:
    """Write samples as cf32_le (complex) or rf32_le (real) with a minimal SigMF 1.0 meta file."""
    os.makedirs(os.path.dirname(base) or ".", exist_ok=True)
    cplx = np.iscomplexobj(x)
    np.ascontiguousarray(x, "<c8" if cplx else "<f4").tofile(base + ".sigmf-data")
    capture = {"core:sample_start": 0}
    if center_freq is not None:
        capture["core:frequency"] = float(center_freq)
    meta = {"global": {"core:datatype": "cf32_le" if cplx else "rf32_le", "core:sample_rate": float(sample_rate),
                       "core:version": "1.0.0", **(extra_global or {})},
            "captures": [capture], "annotations": annotations or []}
    json.dump(meta, open(base + ".sigmf-meta", "w"), indent=1)


def sniff_iq(raw: bytes) -> str:
    """Guess whether interleaved IQ bytes hold float32 (cf32_le) or int16 (ci16_le) pairs.

    File extensions lie (WIDEFT's `.sc16` files hold cf32). float32 data read as float32 is
    finite with a sane magnitude; int16 data read as float32 is mostly denormals, NaN or huge.
    """
    f = np.frombuffer(raw[: len(raw) // 8 * 8], "<f4")
    finite = np.isfinite(f)
    mag = np.abs(f[finite])
    sane = finite.mean() > 0.999 and mag.size and 1e-9 < np.median(mag) < 1e6
    return "cf32_le" if sane else "ci16_le"


# --- finding the signal --------------------------------------------------------------------------

def psd(x: np.ndarray, nfft: int = 1024) -> np.ndarray:
    """Mean power per FFT bin over the frames of x, zero frequency in the middle."""
    n = len(x) // nfft * nfft
    if n == 0:
        raise ValueError(f"{len(x)} samples: need at least nfft={nfft}")
    frames = x[:n].reshape(-1, nfft)
    return (np.abs(np.fft.fftshift(np.fft.fft(frames, axis=1), axes=1)) ** 2).mean(0)


def freqs(fs: float, nfft: int = 1024) -> np.ndarray:
    return (np.arange(nfft) - nfft // 2) * fs / nfft


def excess_psd(x: np.ndarray, noise: np.ndarray, nfft: int = 1024) -> np.ndarray:
    """Power the signal adds over the noise floor, per bin (clipped at 0)."""
    return np.clip(psd(x, nfft) - psd(noise, nfft), 0, None)


def find_centre(x: np.ndarray, fs: float, noise: np.ndarray, nfft: int = 1024, band_hz: float = 1e6,
                span_hz: float = 10e6, grid_hz: float = 1e6) -> float:
    """Offset of the signal's power from the recording's centre, rounded to `grid_hz`.

    The strongest `band_hz` band of the excess spectrum, then the power-weighted mean frequency
    within `span_hz` of it (so a 20 MHz WiFi channel is centred as a whole), rounded to the
    channel grid. Rounding keeps the transmitter's small frequency error in the event: it is
    part of a fingerprint.
    """
    excess = excess_psd(x, noise, nfft)
    f = freqs(fs, nfft)
    width = max(1, int(round(band_hz / (fs / nfft))))
    peak = f[np.argmax(np.convolve(excess, np.ones(width), "same"))]
    near = np.abs(f - peak) <= span_hz
    centre = np.sum(f[near] * excess[near]) / max(np.sum(excess[near]), 1e-30)
    return float(np.round(centre / grid_hz) * grid_hz)


def power_kept(x: np.ndarray, fs: float, noise: np.ndarray, centre_hz: float, keep_hz: float,
               nfft: int = 1024) -> float:
    """Share of the signal's excess power inside `keep_hz` around `centre_hz` (1.0 = all of it)."""
    excess = excess_psd(x, noise, nfft)
    inside = np.abs(freqs(fs, nfft) - centre_hz) < keep_hz / 2
    return float(excess[inside].sum() / max(excess.sum(), 1e-30))


def band_snr_db(x: np.ndarray, noise: np.ndarray, fs: float, band_hz: float = 1e6, nfft: int = 1024) -> float:
    """Signal over noise in the signal's strongest `band_hz` band, in dB.

    Over a wide recording a narrow signal (a 1 MHz Bluetooth burst in 56 MHz) barely raises the
    total power; per band it stands out. Use this, not broadband SNR, to find weak captures.
    """
    width = max(1, int(round(band_hz / (fs / nfft))))
    ratio = psd(x, nfft) / np.maximum(psd(noise, nfft), 1e-30)
    return float(10 * np.log10(np.convolve(ratio, np.ones(width) / width, "same").max()))


def onset(x: np.ndarray, fs: float, noise: np.ndarray, nfft: int = 256, hop: int = 32,
          band_hz: float = 1e6, k: float = 6.0) -> int | None:
    """Where power in the signal's strongest band first rises `k` noise-spreads above the floor.

    Returns the end of the first `nfft`-sample frame that rises, so it lands at most a frame
    after the true switch-on (a few dozen samples late in practice), or None if it never rises.
    Narrowband on purpose: a broadband energy detector missed most Bluetooth switch-ons in WIDEFT.
    """
    f = freqs(fs, nfft)
    width = max(1, int(round(band_hz / (fs / nfft))))
    peak = np.argmax(np.convolve(excess_psd(x, noise, nfft), np.ones(width), "same"))
    sel = np.abs(f - f[peak]) <= band_hz / 2
    starts = np.arange(0, len(x) - nfft + 1, hop)
    frames = np.stack([x[s:s + nfft] for s in starts])
    p = (np.abs(np.fft.fftshift(np.fft.fft(frames, axis=1), axes=1))[:, sel] ** 2).sum(1)
    q = np.stack([noise[s:s + nfft] for s in range(0, len(noise) - nfft + 1, hop)])
    pn = (np.abs(np.fft.fftshift(np.fft.fft(q, axis=1), axes=1))[:, sel] ** 2).sum(1)
    floor, spread = np.median(pn), np.median(np.abs(pn - np.median(pn))) * 1.4826 + 1e-30
    above = np.nonzero(p > floor + k * spread)[0]
    return int(starts[above[0]] + nfft) if len(above) else None


# --- cutting events ------------------------------------------------------------------------------

def shift_crop(x: np.ndarray, fs: float, shift_hz: float, n_out: int) -> np.ndarray:
    """Mix `shift_hz` to zero, keep the middle n_out FFT bins: n_out samples at fs * n_out / len(x).

    The bandwidth kept is the new sample rate. Halving the samples halves what OmegaRF reads
    and costs a third of the time (4,096 vs 8,192 complex samples).
    """
    n = len(x)
    if n_out > n:
        raise ValueError("n_out must not exceed len(x)")
    mixed = x * np.exp(-2j * np.pi * shift_hz * np.arange(n) / fs)
    spec = np.fft.fftshift(np.fft.fft(mixed))
    mid = spec[n // 2 - n_out // 2: n // 2 - n_out // 2 + n_out]
    return (np.fft.ifft(np.fft.ifftshift(mid)) * (n_out / n)).astype(np.complex64)


def spectrogram_db(x: np.ndarray, fs: float, frames: int, nfft: int) -> tuple[np.ndarray, float, float]:
    """[channels?, frames, nfft] power in dB, each frame the mean of the FFTs that fit; plus axis steps.

    Returns (array, time step in s, bin width in Hz). For real input only the positive half is
    kept (nfft // 2 bins). Fits much more time into OmegaRF's 8,192 values than raw samples:
    DroneRF [2, 32, 128] covered 9.8 ms where raw IQ covers 0.1 ms.
    """
    x = np.atleast_2d(x)
    per = x.shape[-1] // (frames * nfft)
    if per < 1:
        raise ValueError(f"{x.shape[-1]} samples < frames x nfft = {frames * nfft}")
    seg = x[:, : frames * per * nfft].reshape(x.shape[0], frames, per, nfft) * np.hanning(nfft)
    p = np.abs(np.fft.fft(seg, axis=-1)) ** 2
    if np.iscomplexobj(x):
        p, width = np.fft.fftshift(p, axes=-1), nfft
    else:
        p, width = p[..., : nfft // 2], nfft // 2
    out = 10 * np.log10(p.mean(2)[..., :width] + 1e-12)
    return out.squeeze(0) if out.shape[0] == 1 else out, per * nfft / fs, fs / nfft


def spectrum_db(x: np.ndarray, fs: float, nfft: int) -> tuple[np.ndarray, float]:
    """Mean power spectrum in dB over all nfft frames of x; returns (array, bin width in Hz)."""
    return 10 * np.log10(psd(x, nfft) + 1e-12), fs / nfft


def level(x: np.ndarray) -> float:
    """log10 rms: the level-only reference."""
    return float(np.log10(np.sqrt(np.mean(np.abs(x) ** 2)) + 1e-30))


# --- storing -----------------------------------------------------------------------------------

def to_int16(x: np.ndarray) -> tuple[np.ndarray, np.float32]:
    """Complex samples -> int16 [n, 2] (I, Q) and one float scale: x ≈ (I + jQ) * scale. Halves the size."""
    peak = float(np.max(np.abs(np.r_[x.real, x.imag]))) or 1.0
    scale = np.float32(peak / 32767)
    iq = np.round(np.stack([x.real, x.imag], -1) / scale).astype(np.int16)
    return iq, scale


def from_int16(iq: np.ndarray, scale) -> np.ndarray:
    return ((iq[..., 0] + 1j * iq[..., 1]) * np.asarray(scale)[..., None]).astype(np.complex64)


def quantisation_db(x: np.ndarray, scale) -> float:
    """Rounding noise of to_int16 against the signal, in dB (more negative is better; < -50 is harmless)."""
    return float(10 * np.log10(np.mean(np.asarray(scale, float) ** 2 / 12) / np.mean(np.abs(x) ** 2)))


# --- duplicates and roles --------------------------------------------------------------------------

def digest(x: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(x).tobytes()).hexdigest()


def dedupe(slices: list[np.ndarray]) -> tuple[list[int], int]:
    """Indices of the first copy of each distinct slice, and how many repeats were dropped.

    Corpora repeat files (WIDEFT held 40 byte-identical bursts). A repeat split across library
    and test scores itself.
    """
    seen, keep = set(), []
    for i, x in enumerate(slices):
        h = digest(x)
        if h not in seen:
            seen.add(h)
            keep.append(i)
    return keep, len(slices) - len(keep)


def evenly(n_have: int, n_want: int) -> np.ndarray:
    """n_want indices spread evenly over range(n_have), first and last included."""
    if n_want >= n_have:
        return np.arange(n_have)
    return np.round(np.linspace(0, n_have - 1, n_want)).astype(int)


def last_n_per_group(group: np.ndarray, order: np.ndarray, n_test: int) -> np.ndarray:
    """Role per item: 'test' for each group's last n_test items by `order` (recording order), else 'library'.

    The group is the unit no two sides may share within it out of order: a capture, a segment.
    Testing on the later part of every capture is how a deployed system would meet it.
    """
    role = np.full(len(group), "library", dtype="<U7")
    for g in np.unique(group):
        idx = np.nonzero(group == g)[0]
        role[idx[np.argsort(order[idx])][-n_test:]] = "test"
    return role


def blocks(rank: np.ndarray, size: int) -> np.ndarray:
    """Cross-validation fold per item: blocks of `size` consecutive items (rank = place in recording order)."""
    return np.asarray(rank) // size
