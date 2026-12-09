"""Chirp codec: syllable inventory, synthesis, and non-coherent spectrogram decoder."""
import numpy as np
from dataclasses import dataclass, field

FS = 48000


@dataclass
class Syllable:
    name: str
    f0: float          # start freq
    f1: float          # end freq
    shape: str = "lin"  # lin (glide), arc (f0->f1->f0)
    warble: float = 0.0  # vibrato depth (Hz)

    def track(self, t, T):
        """Instantaneous frequency at times t (0..T)."""
        u = t / T
        if self.shape == "arc":
            v = 1 - np.abs(2 * u - 1)  # 0->1->0
            # log-domain interpolation sounds more musical
            f = self.f0 * (self.f1 / self.f0) ** v
        else:
            f = self.f0 * (self.f1 / self.f0) ** u
        if self.warble:
            f = f + self.warble * np.sin(2 * np.pi * 28 * t)
        return f


@dataclass
class Params:
    fmin: float = 1500.0
    fmax: float = 4800.0
    levels: int = 4
    syl_ms: float = 90.0
    gap_ms: float = 30.0
    warble: bool = False
    arcs: bool = False
    pre_ms: float = 260.0

    @property
    def T(self):
        return self.syl_ms / 1000

    @property
    def slot(self):
        return (self.syl_ms + self.gap_ms) / 1000


def pitch_levels(p: Params):
    return list(np.geomspace(p.fmin, p.fmax, p.levels))


def build_inventory(p: Params):
    L = pitch_levels(p)
    inv = []
    names = "ABCDEFGH"
    for i, a in enumerate(L):
        for j, b in enumerate(L):
            if i == j:
                inv.append(Syllable(f"flat{names[i]}", a, a))
                if p.warble:
                    inv.append(Syllable(f"warb{names[i]}", a, a, warble=0.06 * a))
            else:
                inv.append(Syllable(f"glide{names[i]}{names[j]}", a, b))
                if p.arcs:
                    inv.append(Syllable(f"arc{names[i]}{names[j]}", a, b, shape="arc"))
    return inv


def envelope(n, fs=FS, ramp_ms=8):
    r = int(fs * ramp_ms / 1000)
    e = np.ones(n)
    w = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, r))
    e[:r] = w
    e[-r:] = w[::-1]
    return e


def synth_syllable(s: Syllable, T, fs=FS, harmonics=True):
    n = int(T * fs)
    t = np.arange(n) / fs
    f = s.track(t, T)
    ph = 2 * np.pi * np.cumsum(f) / fs
    x = np.sin(ph)
    if harmonics:  # a touch of 2nd harmonic: more "droid" timbre, still decodable on fundamental
        x = x + 0.25 * np.sin(2 * ph)
    return x * envelope(n, fs)


def preamble_syllables(p: Params):
    # Distinct signature: long up-sweep then down-sweep across the full band ("wheee-oo")
    return [Syllable("pre_up", p.fmin * 0.9, p.fmax * 1.05),
            Syllable("pre_dn", p.fmax * 1.05, p.fmin * 0.9)]


def synth_preamble(p: Params, fs=FS):
    T = p.pre_ms / 1000 / 2
    a, b = preamble_syllables(p)
    return np.concatenate([synth_syllable(a, T, fs), synth_syllable(b, T, fs), np.zeros(int(fs * p.gap_ms / 1000))])


def synth_message(symbols, p: Params, inv, fs=FS, lead_s=0.3, tail_s=0.3):
    parts = [np.zeros(int(lead_s * fs)), synth_preamble(p, fs)]
    gap = np.zeros(int(fs * p.gap_ms / 1000))
    for k in symbols:
        parts += [synth_syllable(inv[k], p.T, fs), gap]
    parts.append(np.zeros(int(tail_s * fs)))
    x = np.concatenate(parts)
    return 0.5 * x / np.max(np.abs(x))


# ---------------------------------------------------------------- decoding
NFFT = 1024
HOP = 192


def stft_mag(x, fs=FS):
    win = np.hanning(NFFT)
    nfr = 1 + (len(x) - NFFT) // HOP
    idx = np.arange(NFFT)[None, :] + HOP * np.arange(nfr)[:, None]
    F = np.fft.rfft(x[idx] * win, axis=1)
    return np.abs(F) ** 2  # frames x bins


HARM = 0.3  # weight of 2nd-harmonic ridge in templates (0 disables)


def band_bins(p: Params, fs=FS):
    freqs = np.fft.rfftfreq(NFFT, 1 / fs)
    lo, hi = p.fmin * 0.8, p.fmax * (2.3 if HARM else 1.15)
    return np.where((freqs >= lo) & (freqs <= hi))[0], freqs


def template_masks(syls, T, p: Params, fs=FS, width_hz=110):
    """For each syllable, a (frames x bandbins) weight mask over its expected ridge."""
    bins, freqs = band_bins(p, fs)
    nfr = max(1, int((T * fs - NFFT) // HOP) + 1)
    tc = (np.arange(nfr) * HOP + NFFT / 2) / fs
    fb = freqs[bins]
    masks = []
    for s in syls:
        ft = s.track(tc, T)
        w = max(width_hz, s.warble * 1.2) if s.warble else width_hz
        m = np.exp(-0.5 * ((fb[None, :] - ft[:, None]) / w) ** 2)
        if HARM:
            m = m + HARM * np.exp(-0.5 * ((fb[None, :] - 2 * ft[:, None]) / (2 * w)) ** 2)
        masks.append(m / m.sum(axis=1, keepdims=True))
    return np.stack(masks), bins, nfr


class Decoder:
    def __init__(self, p: Params, inv, fs=FS):
        self.p, self.inv, self.fs = p, inv, fs
        self.masks, self.bins, self.nfr = template_masks(inv, p.T, p, fs)
        pre = preamble_syllables(p)
        Tp = p.pre_ms / 1000 / 2
        self.pre_masks, _, self.pre_nfr = template_masks(pre, Tp, p, fs, width_hz=150)
        # also flat-tone 'warble' discriminator: warble masks are wider, so add a
        # spectral-spread feature via the masks themselves (handled by width)

    dereverb = (0.4, 25.0)  # (assumed rt60 s, delay ms); None disables

    def norm_spec(self, x):
        S = stft_mag(x, self.fs)[:, self.bins]
        if self.dereverb:
            rt60, dms = self.dereverb
            d = max(1, int(round(dms / 1000 * self.fs / HOP)))
            # Lebart-style late-reverb suppression: predict tail from energy d frames ago
            late = np.zeros_like(S)
            late[d:] = S[:-d] * np.exp(-2 * 6.9 * (d * HOP / self.fs) / rt60)
            # recursive smoothing so long tails accumulate
            for t in range(d, S.shape[0]):
                late[t] = np.maximum(late[t], late[t - 1] * np.exp(-2 * 6.9 * (HOP / self.fs) / rt60))
            S = np.maximum(S - 1.5 * late, 0.05 * S)
        # per-frame normalization -> distribution over band (robust to gain, AGC)
        S = np.log1p(S / (np.median(S) + 1e-12))
        S = S - np.median(S, axis=0, keepdims=True)  # whiten stationary noise per bin
        S = np.maximum(S, 0)
        return S / (S.sum(axis=1, keepdims=True) + 1e-9)

    def find_preamble(self, S):
        m0, m1 = self.pre_masks
        n = self.pre_nfr
        L = S.shape[0] - 2 * n
        if L <= 0:
            return None, 0
        sc = np.array([(S[i:i + n] * m0).sum() + (S[i + n:i + 2 * n] * m1).sum() for i in range(L)]) / (2 * n)
        i = int(np.argmax(sc))
        return i, sc[i]

    def score_slot(self, S, start):
        n = self.nfr
        seg = S[start:start + n]
        if seg.shape[0] < n:
            seg = np.pad(seg, ((0, n - seg.shape[0]), (0, 0)))
        return np.einsum("fb,kfb->k", seg, self.masks) / n

    def find_preamble_coherent(self, x):
        """Matched filter on the waveform, separately for the up-sweep and down-sweep halves.
        Score = min of the two (each energy-normalized), so a stray single whistle can't fake it."""
        from scipy import signal as sg
        full = synth_preamble(self.p, self.fs)[: int(self.p.pre_ms / 1000 * self.fs)]
        h = len(full) // 2
        rs = []
        for tpl in (full[:h], full[h:2 * h]):
            tpl = tpl / np.linalg.norm(tpl)
            c = sg.fftconvolve(x, tpl[::-1], mode="valid")
            e = np.sqrt(sg.fftconvolve(x ** 2, np.ones(len(tpl)), mode="valid").clip(1e-12))
            e = np.maximum(e, 0.3 * np.percentile(e, 90))
            r = np.abs(sg.hilbert(c)) / e
            # tolerate +-1 ms misalignment between halves (reverb, drift)
            r = sg.order_filter(r, np.ones(97), 96) if len(r) > 97 else r
            rs.append(r)
        n = min(len(rs[0]) - h, len(rs[1]))
        r = np.minimum(rs[0][:n], rs[1][h:h + n])
        i = int(np.argmax(r))
        # refine: exact peak of the up-half within the window
        return i, float(r[i])

    def decode(self, x, nsym=None, max_sym=200, search=3):
        S = self.norm_spec(x)
        i_s, pscore = self.find_preamble_coherent(x)
        fr_per_s = self.fs / HOP
        # sample index -> frame index (frame f covers samples f*HOP .. f*HOP+NFFT)
        pre_end = i_s + self.p.pre_ms / 1000 * self.fs + self.p.gap_ms / 1000 * self.fs
        pos = pre_end / HOP
        out, conf = [], []
        k = 0
        while (nsym is None and k < max_sym) or (nsym is not None and k < nsym):
            base = int(round(pos))
            if base + self.nfr > S.shape[0]:
                break
            best = None
            for d in range(-search, search + 1):
                st = base + d
                if st < 0:
                    continue
                sc = self.score_slot(S, st)
                j = int(np.argmax(sc))
                if best is None or sc[j] > best[0]:
                    best = (sc[j], j, d, sc)
            s, j, d, sc = best
            srt = np.sort(sc)
            out.append(j)
            conf.append(float(srt[-1] / (srt[-2] + 1e-9)))
            pos += self.p.slot * fr_per_s + 0.5 * d  # track drift gently
            k += 1
        return out, pscore, conf
