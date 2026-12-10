"""Suite-owned channel simulator. Frozen per suite version: changing it changes every number.

Started as a copy of research/noise.py (v1.3), with three changes for fair comparison across versions:
- Noise is set against a fixed playback level (REF_P), not the message's own loudness. Phones play at a
  fixed level, and measuring the message let some note mixes face a quieter crowd than others.
- SNR is measured inside the phone speaker band (700-7000 Hz) for every noise, so crowd and music levels compare.
- Each message gets one noise bank, built from 16 s chunks seeded from the message and cropped. Two versions
  saying the same phrase hear the same crowd, so their scores can be compared pair by pair.
- Every random choice (drift, echo, room, each noise) comes from its own stream, so a change in message
  length can't shift any other draw.
"""
import numpy as np
from scipy import signal

FS = 48000
PEAK = 0.5  # playback peak level: every target's audio is scaled to this before the channel
REF_P = 0.0344  # median power of v1.3 phrasebook messages at PEAK after the speaker band; 0 dB SNR = in-band noise at this power
BUCKET = 16.0  # seconds of noise per bank; messages longer than this use a multiple of it


def pink(n, rng):
    X = np.fft.rfft(rng.standard_normal(n))
    f = np.arange(len(X)); f[0] = 1
    return np.fft.irfft(X / np.sqrt(f), n)


def voice(n, rng, fs=FS):
    """Crude talker: glottal pulse train with wandering pitch through 3 moving formants, syllabic AM."""
    t = np.arange(n) / fs
    f0 = rng.uniform(95, 260) * (1 + 0.12 * np.sin(2 * np.pi * rng.uniform(0.3, 1.5) * t + rng.uniform(0, 6)))
    ph = np.cumsum(f0) / fs
    src = (np.mod(ph, 1.0) < 0.08).astype(float) - 0.08
    out = np.zeros(n)
    seg = int(0.12 * fs)
    for s in range(0, n, seg):
        e = min(n, s + seg)
        y = src[s:e]
        acc = np.zeros(e - s)
        for F, bw in [(rng.uniform(300, 850), 90), (rng.uniform(900, 2300), 120), (rng.uniform(2300, 3300), 180)]:
            b, a = signal.iirpeak(F, F / bw, fs)
            acc += signal.lfilter(b, a, y)
        out[s:e] = acc
    hp = signal.butter(4, 3500, "hp", fs=fs, output="sos")  # fricatives overlap the chirp band
    fric = signal.sosfilt(hp, rng.standard_normal(n))
    gate = (rng.random(n // seg + 1) < 0.25).repeat(seg)[:n]
    out = out / (np.std(out) + 1e-9) + 0.6 * fric / np.std(fric) * gate
    am = 0.5 + 0.5 * np.sin(2 * np.pi * rng.uniform(3, 6) * t + rng.uniform(0, 6))
    return out * am


def babble(n, rng, talkers=8, fs=FS):
    x = sum(voice(n, rng, fs) for _ in range(talkers))
    x += 0.5 * pink(n, rng) * np.std(x) / (np.std(pink(n, rng)) + 1e-9)
    return x / np.std(x)


def whistles(n, rng, fs=FS, per_second=1.0):
    """Interfering beeps, whistles and other phones in or near the chirp band."""
    x = np.zeros(n)
    for _ in range(max(1, int(round(per_second * n / fs)))):
        L = int(rng.uniform(0.05, 0.5) * fs)
        s = rng.integers(0, max(1, n - L))
        t = np.arange(L) / fs
        f0, f1 = rng.uniform(800, 6000, 2)
        f = f0 + (f1 - f0) * t / t[-1]
        x[s:s + L] += np.sin(2 * np.pi * np.cumsum(f) / fs) * np.hanning(L)
    return x / (np.std(x) + 1e-9)


def music(n, rng, fs=FS):
    """Festival music: kick, snare, hats, bass, chord pad and a bright lead whose harmonics cross the chirp band."""
    beat = 60 / rng.uniform(100, 130)
    root = 110 * 2 ** (rng.integers(0, 12) / 12)
    prog, scale = [0, 5, 7, 3], [0, 2, 3, 5, 7, 8, 10, 12, 14, 15]
    out = np.zeros(n)

    def add(s, w):
        L = min(len(w), n - s)
        if L > 0:
            out[s:s + L] += w[:L]

    def note(f, L, harm, amp):
        tt = np.arange(L) / fs
        env = np.minimum(1, tt / 0.01) * np.exp(-tt / (0.6 * L / fs))
        return amp * env * sum(np.sin(2 * np.pi * f * k * tt) / k ** harm for k in range(1, 12) if f * k < 9000)

    def burst(L, tau, amp):
        return amp * rng.standard_normal(L) * np.exp(-np.arange(L) / fs / tau)

    tk = np.arange(int(0.12 * fs)) / fs
    kick = 1.5 * np.sin(2 * np.pi * (50 * tk + 80 * 0.03 * (1 - np.exp(-tk / 0.03)))) * np.exp(-tk / 0.08)
    B = int(beat * fs)
    for b in range(int(n / B) + 1):
        s, chord = b * B, prog[(b // 4) % 4]
        add(s, kick)
        if b % 2:
            add(s, burst(int(0.15 * fs), 0.05, 0.5))
        for h in range(2):
            add(s + h * B // 2, burst(int(0.03 * fs), 0.01, 0.15))
        add(s, note(root / 2 * 2 ** (chord / 12), B, 1.5, 0.6))
        if b % 4 == 0:
            for iv in (0, 3, 7):
                add(s, note(root * 2 * 2 ** ((chord + iv) / 12), 4 * B, 2.0, 0.15))
        for h in range(2):
            if rng.random() < 0.8:
                f = root * 4 * 2 ** (scale[rng.integers(0, len(scale))] / 12)
                add(s + h * B // 2, note(f, B // 2, 1.0, 0.25))
    out = signal.sosfilt(signal.butter(2, 30, "hp", fs=fs, output="sos"), out)
    return out / (np.std(out) + 1e-9)


def reverb(x, rng, rt60, drr_db, fs=FS):
    """Exponential-decay diffuse tail plus the direct path at a given direct-to-reverberant ratio."""
    L = int(rt60 * fs)
    t = np.arange(L) / fs
    tail = rng.standard_normal(L) * np.exp(-6.9 * t / rt60)
    tail[: int(0.003 * fs)] = 0
    tail /= np.sqrt(np.sum(tail ** 2))
    h = tail * 10 ** (-drr_db / 20)
    h[0] = 1.0
    h /= np.sqrt(np.sum(h ** 2))
    return signal.fftconvolve(x, h)[: len(x)]


def slapback(x, delay_s, gain_db, fs=FS):
    """One discrete echo off a wall or building."""
    d = int(delay_s * fs)
    y = x.copy()
    y[d:] += 10 ** (gain_db / 20) * x[: len(x) - d]
    return y


def band(x, lo, hi, fs=FS):
    return signal.sosfilt(signal.butter(3, [lo, hi], "bp", fs=fs, output="sos"), x)


def drift(x, ppm):
    return signal.resample(x, int(len(x) * (1 + ppm * 1e-6)))


def chunked(make, seed, name, L):
    """Noise built from BUCKET-long chunks, each from its own seed, so a longer message only adds chunks."""
    C = int(BUCKET * FS)
    parts = [make(C, np.random.default_rng([seed, i, sum(map(ord, name))])) for i in range(-(-L // C))]
    return np.concatenate(parts)[:L]


def inband(x):
    """Scale to unit power inside the phone speaker band, where REF_P is measured, so every noise's SNR means the same."""
    return x / np.sqrt(np.mean(band(x, 700, 7000) ** 2))


class Bank:
    """Everything random about one message's channel, drawn once from its seed and shared by every condition."""

    def __init__(self, seed, n):
        r = {k: np.random.default_rng(s) for k, s in zip(("drift", "room", "slap"), np.random.SeedSequence(seed).spawn(3))}
        C = int(BUCKET * FS)
        self.L = C * -(-int(n * 1.01) // C)  # whole chunks; 1% headroom for drift
        self.ppm = r["drift"].uniform(-300, 300)
        self.room_seed = int(r["room"].integers(2 ** 63))
        self.slap = (r["slap"].uniform(0.08, 0.25), r["slap"].uniform(-8, -2))
        crowd = lambda m, g: (lambda b, w: (b + 0.6 * w) / np.std(b + 0.6 * w))(babble(m, g), whistles(m, g))
        self.crowd = inband(chunked(crowd, seed % 2 ** 63, "crowd", self.L))
        self.music = inband(chunked(music, seed % 2 ** 63, "music", self.L))


def apply(x, cond, bank):
    """Play x (scaled to PEAK) through one condition. cond: dict with noise, snr, and optional room/slapback."""
    y = band(PEAK * x / np.max(np.abs(x)), 700, 7000)  # phone speaker
    if "room" in cond:
        rt60, drr = cond["room"]
        y = reverb(y, np.random.default_rng(bank.room_seed), rt60, drr)
    if "slapback" in cond:
        y = slapback(y, *bank.slap)
    y = drift(y, bank.ppm)
    n = len(y)
    if n > bank.L:
        raise ValueError(f"message ({n / FS:.1f} s) longer than its noise bank ({bank.L / FS:.0f} s)")
    if cond["noise"] != "none":
        nz = (bank.crowd if cond["noise"] == "crowd" else bank.music)[:n]
        y = y + nz * np.sqrt(REF_P / 10 ** (cond["snr"] / 10))
    y = band(y, 100, 10000)  # mic
    g = 1.0 / np.percentile(np.abs(y), 99.5)
    return np.clip(y * g, -1, 1)
