"""Synthetic singing-like voices for tests (glottal-ish harmonics, vowels, vibrato, breath)."""
import numpy as np

VOWELS = {"a": (800, 1150, 2900), "o": (450, 800, 2830), "e": (400, 1700, 2600), "i": (300, 2200, 3000)}


def voice(notes, rate=44100, seed=0, vowel="a", vibrato=0.25, cents=0.0, breath=0.004, scale=1.0):
    """notes: [(start, end, midi)] -> mono float32"""
    rng = np.random.default_rng(seed)
    n = int(max(e for _, e, _ in notes) * rate)
    f0, amp = np.zeros(n), np.zeros(n)
    vr, ph = rng.uniform(4.8, 6.2), rng.uniform(0, 6.28)
    for s, e, m in notes:
        a, b = int(s * rate), int(e * rate)
        t = np.arange(b - a) / rate
        vib = vibrato * np.clip((t - 0.2) / 0.3, 0, 1) * np.sin(2 * np.pi * vr * t + ph)
        drift = np.interp(t, np.linspace(0, t[-1] + 1e-6, 6), rng.normal(0, 0.05, 6))
        f0[a:b] = 440 * 2 ** ((m + cents / 100 + vib + drift - 69) / 12)
        amp[a:b] = np.clip(t / 0.04, 0, 1) * np.clip((t[-1] - t) / 0.06, 0, 1)
    phase = 2 * np.pi * np.cumsum(f0) / rate
    out = np.zeros(n)
    for h in range(1, 60):
        f = f0 * h
        env = h ** -1.1 * sum(g / (1 + ((f - c * scale) / bw) ** 2)
                              for c, bw, g in zip(VOWELS[vowel], (110, 140, 220), (1, .7, .35))) + 0.02 * h ** -1.3
        out += np.where((f > 0) & (f < rate * 0.45), env, 0) * np.sin(h * phase + rng.uniform(0, 6.28))
    out *= amp
    out += breath * amp * rng.normal(size=n)
    return (out / (np.abs(out).max() + 1e-9) * 0.25).astype(np.float32)


def progression(chords, beat=1.6, rate=44100, **kw):
    """chords: list of voicings (midi low→high). Returns list of voices."""
    k = len(chords[0])
    v = "aoeaio"
    return [voice([(i * beat, (i + 1) * beat, c[j]) for i, c in enumerate(chords)], rate, seed=j,
                  vowel=v[j % 6], **kw) for j in range(k)]
