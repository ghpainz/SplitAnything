"""Chord, key and progression analysis.

1. A harmonic-template non-negative decomposition turns audio into note
   activations. Overtones are explained by their own note instead of leaking
   into the chroma (a plain chroma hears a fifth in every single note).
2. Note streams found by the voice separator are merged in as direct evidence.
3. A Viterbi pass over chord templates yields stable chords; then key, Roman
   numerals and repeating progressions are derived.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import torch

SR = 22050
HOP = 2048            # ~93 ms
NFFT = 8192
LOW, HIGH = 28, 96    # MIDI range of the decomposition
FPS = SR / HOP

SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]

# quality: (suffix, intervals, weight of each interval, prior penalty)
QUALITIES = {
    "maj": ("", (0, 4, 7), 0.0),
    "min": ("m", (0, 3, 7), 0.0),
    "7": ("7", (0, 4, 7, 10), 0.035),
    "maj7": ("maj7", (0, 4, 7, 11), 0.035),
    "m7": ("m7", (0, 3, 7, 10), 0.035),
    "sus4": ("sus4", (0, 5, 7), 0.05),
    "sus2": ("sus2", (0, 2, 7), 0.06),
    "dim": ("dim", (0, 3, 6), 0.05),
    "aug": ("aug", (0, 4, 8), 0.07),
    "m7b5": ("m7b5", (0, 3, 6, 10), 0.06),
    "dim7": ("dim7", (0, 3, 6, 9), 0.07),
    "6": ("6", (0, 4, 7, 9), 0.06),
    "add9": ("add9", (0, 2, 4, 7), 0.06),
    "mMaj7": ("m(maj7)", (0, 3, 7, 11), 0.09),
    "5": ("5", (0, 7), 0.09),
}
_ORDER = list(QUALITIES)


def _templates():
    rows, info = [], []
    for q in _ORDER:
        _, ivs, pen = QUALITIES[q]
        base = np.zeros(12)
        for i in ivs:
            base[i] = 1.0
        base[0] = 1.15
        base /= np.linalg.norm(base)
        for root in range(12):
            rows.append(np.roll(base, root))
            info.append((root, q, pen))
    return np.array(rows), info


TEMPLATES, INFO = _templates()
PENALTY = np.array([p for _, _, p in INFO])


def note_activations(mono: np.ndarray, rate: int, device=None):
    """Return (activations [frames, notes], tuning in cents)."""
    from .audio_io import resample
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.from_numpy(resample(mono.astype(np.float32), rate, SR)).to(device)
    win = torch.hann_window(NFFT, device=device)
    spec = torch.stft(x, NFFT, HOP, window=win, center=True, return_complex=True).abs()
    freqs = torch.arange(spec.shape[0], device=device) * SR / NFFT
    keep = (freqs > 38) & (freqs < 5000)
    mag, f = spec[keep], freqs[keep]
    tuning = _tuning(mag, f)
    # mild compression and whitening so loud lows do not hide the upper voices
    smooth = torch.nn.functional.avg_pool1d(mag.T[:, None], 61, 1, 30, count_include_pad=False)[:, 0].T
    ref = mag.pow(2).mean().sqrt() * 0.05 + 1e-7
    v = mag / (smooth + ref).pow(0.6)
    notes = torch.arange(LOW, HIGH + 1, device=device)
    f0 = 440 * 2 ** ((notes - 69 + tuning / 100) / 12)
    width = SR / NFFT * 1.5
    w = torch.zeros(len(f), len(notes), device=device)
    for h in range(1, 13):
        fh = f0 * h
        sigma = torch.sqrt(width ** 2 + (fh * 0.012) ** 2)
        w += 0.78 ** (h - 1) * torch.exp(-0.5 * ((f[:, None] - fh[None]) / sigma) ** 2) * (fh < 5200)
    w /= w.sum(0, keepdim=True)
    h = torch.ones(len(notes), v.shape[1], device=device) * v.mean()
    wsum = w.sum(0)[:, None]
    for i in range(70):
        h *= (w.T @ (v / (w @ h + 1e-6))) / (wsum + 0.03)
    energy = mag.pow(2).sum(0).sqrt()
    return (h.T).cpu().numpy(), float(tuning), energy.cpu().numpy()


def _tuning(mag, f):
    """Circular mean of spectral-peak deviations from the semitone grid, in cents."""
    m = mag[1:-1]
    peak = (m > mag[:-2]) & (m > mag[2:]) & (m > mag.amax(0, keepdim=True) * 0.05)
    lo, hi, mid = mag[:-2].clamp_min(1e-9).log(), mag[2:].clamp_min(1e-9).log(), m.clamp_min(1e-9).log()
    shift = 0.5 * (lo - hi) / (lo - 2 * mid + hi - 1e-9)
    freq = f[1:-1, None] + shift.clamp(-0.5, 0.5) * (f[1] - f[0])
    sel = peak & (freq > 180) & (freq < 2500)
    if sel.sum() < 10:
        return 0.0
    midi = 69 + 12 * torch.log2(freq[sel] / 440)
    ang = 2 * np.pi * midi
    wt = m[sel]
    return float(torch.atan2((wt * ang.sin()).sum(), (wt * ang.cos()).sum()) / (2 * np.pi) * 100)


POWER, NOTE_WEIGHT, EXTRA = 1.0, 1.2, 0.01   # tuned on real quartets


def chroma_from(act: np.ndarray, notes: list | None = None):
    """Fold activations (plus optional [(start, end, midi, strength)]) to chroma and bass chroma."""
    act = act.copy()
    if notes:
        scale = np.percentile(act.max(1), 75) + 1e-9
        for start, end, midi, strength in notes:
            n = int(round(midi)) - LOW
            if 0 <= n < act.shape[1]:
                a, b = int(start * FPS), max(int(end * FPS), int(start * FPS) + 1)
                act[a:b, n] += NOTE_WEIGHT * scale * strength
    pcs = (np.arange(act.shape[1]) + LOW) % 12
    comp = act ** POWER
    chroma = np.stack([comp[:, pcs == p].sum(1) for p in range(12)], 1)
    height = np.arange(act.shape[1]) + LOW
    low_w = np.clip((62 - height) / 14, 0, 1)
    peak = act.max(1, keepdims=True) + 1e-9
    strong = act * (act > 0.18 * peak)
    bass = np.stack([(strong * low_w)[:, pcs == p].sum(1) for p in range(12)], 1)
    # the lowest clearly sounding note is the bass even in high-voiced groups
    lowest = np.argmax(act > 0.3 * peak, axis=1)
    bass += 0.7 * peak * np.eye(12)[(lowest + LOW) % 12]
    return chroma, bass


def _smooth(x, n):
    if n <= 1:
        return x
    k = np.hanning(n + 2)[1:-1]
    k /= k.sum()
    pad = n // 2
    y = np.pad(x, ((pad, n - 1 - pad), (0, 0)), mode="edge")
    return np.stack([np.convolve(y[:, i], k, "valid") for i in range(x.shape[1])], 1)


def decode(chroma: np.ndarray, bass: np.ndarray, energy: np.ndarray, stay: float = 3.2):
    """Viterbi over all chord templates plus a no-chord state. Returns state per frame, posterior."""
    c = _smooth(chroma, 5)
    b = _smooth(bass, 5)
    cn = c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-9)
    bn = b / (b.sum(1, keepdims=True) + 1e-9)
    score = cn @ TEMPLATES.T
    roots = np.array([r for r, _, _ in INFO])
    member = (TEMPLATES > 0).astype(float)
    score = score - PENALTY - EXTRA * (PENALTY > 0) + 0.10 * bn[:, roots] + 0.05 * (bn @ member.T)
    loud = energy / (np.percentile(energy, 90) + 1e-9)
    silent = np.clip((0.035 - loud) / 0.035, 0, 1)
    flat = 0.62 + 0.9 * silent
    logp = np.concatenate([score, flat[:, None]], 1) * 14.0
    n, s = logp.shape
    best = logp[0].copy()
    back = np.zeros((n, s), np.int32)
    for t in range(1, n):
        j = int(best.argmax())
        jump = best[j] - stay
        move = jump > best
        back[t] = np.where(move, j, np.arange(s))
        best = np.where(move, jump, best) + logp[t]
        best -= best.max()
    path = np.zeros(n, int)
    path[-1] = int(best.argmax())
    for t in range(n - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path, score, bn


def key_of(segments) -> tuple[int, str, float]:
    """Key from duration-weighted chord tones, with tonic/dominant evidence."""
    maj = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
    mnr = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
    hist = np.zeros(12)
    real = [s for s in segments if s["root"] is not None]
    if not real:
        return 0, "major", 0.0
    for s in real:
        for i in QUALITIES[s["quality"]][1]:
            hist[(s["root"] + i) % 12] += (s["end"] - s["start"]) * (1.3 if i == 0 else 1.0)
    total = sum(s["end"] - s["start"] for s in real)
    scores = {}
    for r in range(12):
        for name, prof in (("major", maj), ("minor", mnr)):
            val = np.corrcoef(hist, np.roll(prof, r))[0, 1]
            minor = name == "minor"
            tonic = sum(s["end"] - s["start"] for s in real if s["root"] == r
                        and QUALITIES[s["quality"]][1][1:2] == ((3,) if minor else (4,)))
            val += 0.35 * tonic / total
            for s, w in ((real[-1], 0.12), (real[0], 0.06)):
                third = QUALITIES[s["quality"]][1][1:2]
                val += w * (s["root"] == r and third == ((3,) if minor else (4,)))
            for a, b in zip(real, real[1:]):  # V -> I motion
                if b["root"] == r and a["root"] == (r + 7) % 12 and 4 in QUALITIES[a["quality"]][1]:
                    val += 0.25 / len(real)
            scores[(r, name)] = val
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    (root, mode), top = ranked[0]
    return root, mode, float(np.clip(0.5 + (top - ranked[1][1]) * 3, 0.3, 0.99))


def uses_flats(root: int, mode: str) -> bool:
    major = root if mode == "major" else (root + 3) % 12
    return major in (5, 10, 3, 8, 1)


def chord_name(root, quality, bass, flats) -> str:
    names = FLAT if flats else SHARP
    name = names[root] + QUALITIES[quality][0]
    return name + (f"/{names[bass]}" if bass is not None and bass != root else "")


_DEG = {0: "I", 1: "bII", 2: "II", 3: "bIII", 4: "III", 5: "IV", 6: "#IV", 7: "V", 8: "bVI", 9: "VI",
        10: "bVII", 11: "VII"}
_DEG_MIN = {**_DEG, 3: "III", 8: "VI", 10: "VII", 11: "#VII", 4: "#III", 9: "#VI"}
_ROMAN_SUFFIX = {"maj": "", "min": "", "7": "7", "maj7": "maj7", "m7": "7", "sus4": "sus4", "sus2": "sus2",
                 "dim": "°", "aug": "+", "m7b5": "ø7", "dim7": "°7", "6": "6", "add9": "add9",
                 "mMaj7": "maj7", "5": "5"}


def roman(root, quality, key_root, mode) -> str:
    deg = (_DEG_MIN if mode == "minor" else _DEG)[(root - key_root) % 12]
    head = deg.rstrip("IV")
    body = deg[len(head):]
    if 3 in QUALITIES[quality][1]:
        body = body.lower()
    return head + body + _ROMAN_SUFFIX[quality]


KNOWN = {
    ("I", "V", "vi", "IV"): "Pop progression",
    ("vi", "IV", "I", "V"): "Emotional pop progression",
    ("I", "vi", "IV", "V"): "'50s (doo-wop) progression",
    ("I", "vi", "ii", "V"): "Turnaround",
    ("ii", "V", "I"): "Jazz ii–V–I",
    ("ii°", "V", "i"): "Minor ii–V–i",
    ("I", "IV", "V"): "Three-chord (I–IV–V)",
    ("I", "IV", "V", "I"): "Classical cadence",
    ("I", "V", "vi", "iii", "IV", "I", "IV", "V"): "Pachelbel's Canon",
    ("i", "VII", "VI", "V"): "Andalusian cadence",
    ("i", "VI", "III", "VII"): "Minor pop progression",
    ("i", "iv", "V"): "Minor cadence",
    ("i", "iv", "v"): "Natural minor i–iv–v",
    ("I", "bVII", "IV"): "Mixolydian rock",
    ("IV", "V", "iii", "vi"): "Royal road (J-pop)",
    ("I", "IV"): "Plagal vamp",
}


def _triad(rn: str) -> str:
    for s in ("maj7", "add9", "sus4", "sus2", "ø7", "°7", "7", "6", "5"):
        if rn.endswith(s):
            return rn[:-len(s)] + ("°" if s in ("ø7", "°7") else "")
    return rn


def progressions(segments, limit: int = 6):
    """Repeating chord loops, longest and most frequent first, without rotated duplicates."""
    seq = [(i, _triad(s["roman"]), s) for i, s in enumerate(segments) if s["root"] is not None]
    merged = []
    for item in seq:  # C -> Csus4 -> C counts as one harmonic step
        if merged and merged[-1][1] == item[1] and item[0] - merged[-1][0] <= 2:
            continue
        merged.append(item)
    names = [m[1] for m in merged]
    found = {}
    for n in range(2, min(9, len(names)) + 1):
        i = 0
        last = {}
        for i in range(len(names) - n + 1):
            gram = tuple(names[i:i + n])
            if len(set(gram)) < 2 or any(n % p == 0 and gram == gram[:p] * (n // p) for p in range(1, n)):
                continue
            if i >= last.get(gram, -n) + n:
                last[gram] = i
                found.setdefault(gram, []).append(i)
    ranked = []
    for gram, where in found.items():
        count = len(where)
        known = KNOWN.get(gram)
        if count < 2 and not (known and len(gram) >= 3):
            continue
        cover = count * len(gram) / max(1, len(names))
        ranked.append((cover * (1 + 0.12 * min(len(gram), 4)) * (1.35 if known else 1.0), gram, where, known))
    ranked.sort(key=lambda r: -r[0])
    out, seen = [], []
    for score, gram, where, known in ranked:
        rots = {gram[k:] + gram[:k] for k in range(len(gram))}
        doubled = gram + gram
        inside = any(any(tuple(g2[k:k + len(gram)]) == gram for k in range(len(g2))) for g2 in seen)
        if inside or any(g in rots for g in seen):
            continue
        seen.append(doubled)
        seen.extend(rots)
        first = merged[where[0]:where[0] + len(gram)]
        out.append({
            "roman": list(gram),
            "chords": [m[2]["name"] for m in first],
            "count": len(where),
            "name": known,
            "times": [round(merged[w][2]["start"], 2) for w in where],
        })
        if len(out) >= limit:
            break
    return out


def analyse_activations(act, energy, tuning=0.0, notes=None, min_len=0.28):
    chroma, bass = chroma_from(act, notes)
    path, score, bn = decode(chroma, bass, energy)
    n = len(path)
    edges = [0] + [i for i in range(1, n) if path[i] != path[i - 1]] + [n]
    raw = []
    for a, b in zip(edges, edges[1:]):
        state = path[a]
        if state == len(INFO):
            raw.append({"a": a, "b": b, "root": None, "quality": None, "bass": None, "conf": 0.0})
            continue
        root, quality, _ = INFO[state]
        # Judge the whole chord at once: steadier than frame decisions.
        c = np.median(chroma[a:b], axis=0)
        c = c / (np.linalg.norm(c) + 1e-9)
        bb = bn[a:b].mean(0)
        tones = [(root + i) % 12 for i in QUALITIES[quality][1]]
        low = int(bb.argmax())
        slash = low if low in tones and low != root and bb[low] > 0.42 and bb[low] > 1.7 * bb[root] else None
        conf = float(np.clip((c @ TEMPLATES[state] - 0.55) / 0.4, 0.05, 0.99))
        raw.append({"a": a, "b": b, "root": root, "quality": quality, "bass": slash, "conf": conf})
    # swallow blips into the neighbour that explains them better
    changed = True
    while changed and len(raw) > 1:
        changed = False
        for i, s in enumerate(raw):
            if (s["b"] - s["a"]) / FPS >= min_len:
                continue
            nb = [j for j in (i - 1, i + 1) if 0 <= j < len(raw)]
            j = max(nb, key=lambda k: raw[k]["b"] - raw[k]["a"])
            raw[j]["a"], raw[j]["b"] = min(raw[j]["a"], s["a"]), max(raw[j]["b"], s["b"])
            raw.pop(i)
            changed = True
            break
    merged = []
    for s in raw:
        if merged and (merged[-1]["root"], merged[-1]["quality"]) == (s["root"], s["quality"]):
            p = merged[-1]
            if s["b"] - s["a"] > p["b"] - p["a"]:
                p["bass"] = s["bass"]
            p["conf"] = max(p["conf"], s["conf"])
            p["b"] = s["b"]
        else:
            merged.append(s)
    segments = [{"start": round(s["a"] / FPS, 3), "end": round(s["b"] / FPS, 3), "root": s["root"],
                 "quality": s["quality"], "bass": s["bass"], "confidence": round(s["conf"], 2)} for s in merged]
    root, mode, conf = key_of(segments)
    flats = uses_flats(root, mode)
    for s in segments:
        if s["root"] is None:
            s["name"], s["roman"], s["notes"] = "—", "", []
            continue
        s["name"] = chord_name(s["root"], s["quality"], s["bass"], flats)
        s["roman"] = roman(s["root"], s["quality"], root, mode)
        s["notes"] = [(FLAT if flats else SHARP)[(s["root"] + i) % 12] for i in QUALITIES[s["quality"]][1]]
    usage = Counter()
    for s in segments:
        if s["root"] is not None:
            usage[s["name"]] += s["end"] - s["start"]
    return {
        "key": {"root": root, "mode": mode, "name": (FLAT if flats else SHARP)[root], "confidence": round(conf, 2)},
        "flats": flats,
        "tuning_cents": round(tuning, 1),
        "segments": segments,
        "progressions": progressions(segments),
        "usage": [{"name": k, "seconds": round(v, 2)} for k, v in usage.most_common()],
    }


def analyse(mono: np.ndarray, rate: int, notes=None):
    act, tuning, energy = note_activations(mono, rate)
    if notes:
        notes = [(a, b, m - tuning / 100, s) for a, b, m, s in notes]
    result = analyse_activations(act, energy, tuning, notes)
    limit = round(len(mono) / rate, 3)
    for s in result["segments"]:
        s["start"], s["end"] = min(s["start"], limit), min(s["end"], limit)
    result["segments"] = [s for s in result["segments"] if s["end"] > s["start"]]
    return result
