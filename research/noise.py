"""Channel simulator: crowd babble, interfering whistles, reverb, phone speaker/mic, drift, clipping."""
import numpy as np
from scipy import signal

FS = 48000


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
    # fricatives (s/sh): bursts of highpassed noise -- these overlap our band
    hp = signal.butter(4, 3500, "hp", fs=fs, output="sos")
    fric = signal.sosfilt(hp, rng.standard_normal(n))
    gate = (rng.random(n // seg + 1) < 0.25).repeat(seg)[:n]
    out = out / (np.std(out) + 1e-9) + 0.6 * fric / np.std(fric) * gate
    am = 0.5 + 0.5 * np.sin(2 * np.pi * rng.uniform(3, 6) * t + rng.uniform(0, 6))
    return out * am


def babble(n, rng, talkers=8, fs=FS):
    x = sum(voice(n, rng, fs) for _ in range(talkers))
    x += 0.5 * pink(n, rng) * np.std(x) / (np.std(pink(n, rng)) + 1e-9)
    return x / np.std(x)


def whistles(n, rng, fs=FS, count=4):
    """Interfering beeps/whistles/other phones in or near our band."""
    x = np.zeros(n)
    for _ in range(count):
        L = int(rng.uniform(0.05, 0.5) * fs)
        s = rng.integers(0, max(1, n - L))
        t = np.arange(L) / fs
        f0, f1 = rng.uniform(800, 6000, 2)
        f = f0 + (f1 - f0) * t / t[-1]
        y = np.sin(2 * np.pi * np.cumsum(f) / fs) * np.hanning(L)
        x[s:s + L] += y
    return x / (np.std(x) + 1e-9)


def reverb(x, rng, fs=FS, rt60=None, drr_db=None):
    """Exponential-decay diffuse tail + direct path at a given direct-to-reverberant ratio."""
    rt60 = rt60 or rng.uniform(0.2, 0.9)
    drr_db = rng.uniform(-8, 8) if drr_db is None else drr_db
    L = int(rt60 * fs)
    t = np.arange(L) / fs
    tail = rng.standard_normal(L) * np.exp(-6.9 * t / rt60)
    tail[: int(0.003 * fs)] = 0  # first reflections arrive after a few ms
    tail /= np.sqrt(np.sum(tail ** 2))
    h = tail * 10 ** (-drr_db / 20)
    h[0] = 1.0
    h /= np.sqrt(np.sum(h ** 2))
    return signal.fftconvolve(x, h)[: len(x)]


def phone_speaker(x, fs=FS, lo=700, hi=7000):
    sos = signal.butter(3, [lo, hi], "bp", fs=fs, output="sos")
    return signal.sosfilt(sos, x)


def drift(x, ppm):
    n = len(x)
    m = int(n * (1 + ppm * 1e-6))
    return signal.resample(x, m)


def channel(x, rng, snr_db, babble_on=True, whistle_on=True, rev=True, ppm=None, clip=True, drr_db=None, fs=FS):
    y = phone_speaker(x, fs)
    if rev:
        y = reverb(y, rng, fs, drr_db=drr_db)
    ppm = rng.uniform(-300, 300) if ppm is None else ppm
    y = drift(y, ppm)
    n = len(y)
    sig_p = np.mean(y[np.abs(y) > 0.05 * np.max(np.abs(y))] ** 2)
    noise = np.zeros(n)
    if babble_on:
        noise += babble(n, rng, fs=fs)
    else:
        noise += rng.standard_normal(n)
    noise = noise / np.std(noise)
    if whistle_on:
        noise = noise + 0.6 * whistles(n, rng, fs)
        noise /= np.std(noise)
    y = y + noise * np.sqrt(sig_p / 10 ** (snr_db / 10))
    y = phone_speaker(y, fs, 100, 10000)  # mic
    if clip:
        g = 1.0 / np.percentile(np.abs(y), 99.5)
        y = np.clip(y * g, -1, 1)
    return y
