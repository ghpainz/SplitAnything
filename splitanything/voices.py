"""Splits a vocal recording into up to six singers.

neural part models   -> soft votes about which singer owns which spot of the spectrum
pitch.py             -> notes per singer, verified against overtone look-alikes
harmonic.py          -> joint source-filter fit
this file            -> combines the three, decides about octaves, applies the gains
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import harmonic as H
from . import models, pitch
from .audio_io import resample

RATE = models.RATE
FPS = RATE / H.HOP

ROLES = ("bass", "baritone", "tenor", "alto", "mezzo", "soprano")
ROLE_NAMES = ("Bass", "Baritone", "Tenor", "Alto", "Mezzo", "Soprano")
ROLE_PITCH = np.array([48.0, 53.5, 57.5, 62.5, 66.5, 70.5])
ROLE_PRIOR = np.array([0.0, 1.6, 0.0, 0.0, 1.6, 0.0])      # baritone/mezzo only once the plain four are taken

PART_MODELS = ("fixed", "SK_soprano", "SK_alto", "SK_tenor", "SK_bass", "SK_baritone",
               "JC_soprano", "JC_alto", "JC_tenor", "JC_bass", "JC_lead")
PERC_MODELS = ("SK_vp", "JC_vp")


def name_voices(centres) -> list[int]:
    """Order-preserving match of voices (low to high) to the six parts."""
    import itertools
    k = len(centres)
    best = min(itertools.combinations(range(6), k),
               key=lambda c: sum(abs(centres[i] - ROLE_PITCH[r]) + (ROLE_PRIOR[r] if k <= 4 else 0) for i, r in enumerate(c)))
    return list(best)


class Verifier:
    """Small neural classifier: is this contour a singer or an overtone? Trained by tools/train_verifier.py."""
    _net = None

    @classmethod
    def load(cls):
        if cls._net is None:
            d = json.loads((Path(__file__).parent / "verifier.json").read_text())
            assert d["features"] == list(pitch.FEATURES)
            cls._net = [{k: np.array(v, np.float32) for k, v in m.items()} for m in d["members"]], \
                np.array(d["mean"], np.float32), np.array(d["std"], np.float32)
        return cls._net

    @classmethod
    def score(cls, feats: np.ndarray) -> np.ndarray:
        members, mean, std = cls.load()
        if not len(feats):
            return np.zeros(0)
        x = np.clip((feats - mean) / std, -6, 6)
        p = 0
        for m in members:
            h = np.tanh(x @ m["w1"] + m["b1"])
            h = np.tanh(h @ m["w2"] + m["b2"])
            p = p + 1 / (1 + np.exp(-(h @ m["w3"] + m["b3"])[:, 0]))
        return p / len(members)


def neural_salience(stems: torch.Tensor, reference: torch.Tensor):
    """Pitch activations of every model stem, each normalised by its own level."""
    out = []
    ref = float(reference.pow(2).mean())
    for e in stems:
        e = e.to(reference.device)
        if float(e.pow(2).mean()) < 1e-5 * ref:
            out.append(torch.zeros(pitch.BINS, len(reference) // H.HOP + 1, device=reference.device))
            continue
        s, _ = pitch.salience(e, RATE, iters=60)
        out.append(s / (s.amax(0).quantile(0.95) + 1e-9))
    return torch.stack(out)


def find_notes(x: torch.Tensor, stems: torch.Tensor, voices: int | None, threshold=0.5):
    """Verified contours with singers assigned. Returns (contours, centres, frames)."""
    frames = len(x) // H.HOP + 1
    S, level = pitch.salience(x, RATE)
    nn = neural_salience(stems, x)
    contours = pitch.link(pitch.peaks(pitch.combine(S, nn)))
    prob = np.zeros(0)
    # second pass: with the phantoms gone the shared-partial evidence is cleaner
    for cut in (threshold * 0.6, threshold):
        feats = pitch.features(x, RATE, contours, level, nn)
        prob = Verifier.score(feats)
        contours = [c for c, p in zip(contours, prob) if p >= cut]
        prob = prob[prob >= cut]
    for c, p in zip(contours, prob):
        c.prob = float(p)
    if not contours:
        return [], np.zeros(0), frames
    k = voices or pitch.estimate_voices(contours, frames)
    contours, centres = pitch.assign(contours, k, frames, sig=pitch.signatures(contours, nn))
    return contours, centres, frames


def octave_plan(contours, x: torch.Tensor, frames: int):
    """Octave pairs whose spectra are too entangled to split cleanly stay in one stem.

    Every partial of the upper voice sits on a partial of the lower one, so the only
    evidence is a mistuning between them and extra strength on the even partials.
    Returns [(upper contour, lower voice)] and the affected times."""
    X = H.stft(x[None], pitch.NFFT)[0][:3000].abs()
    L = (20 * torch.log10(X + 1e-7)).cpu().numpy()
    merged, kept = [], []
    for u in contours:
        if u.voice is None:
            continue
        for lo in contours:
            if lo.voice is None or lo.voice >= u.voice:
                continue
            a, b = max(u.start, lo.start), min(u.end, lo.end, frames)
            if b - a < 0.5 * (min(u.end, frames) - u.start) or b - a < 8:
                continue
            fu, fl = u.f0[a - u.start:b - u.start], lo.f0[a - lo.start:b - lo.start]
            r = np.median(fu / fl)
            n = round(r)
            if n not in (2, 4) or abs(1200 * np.log2(r / n)) > 45:
                continue
            t, f = np.arange(a, b), fl
            exc = []
            for m in (1, 2, 3):
                mid = pitch._sample(L, f * n * m, t, RATE)
                side = 0.5 * (pitch._sample(L, f * (n * m - 1), t, RATE) + pitch._sample(L, f * (n * m + 1), t, RATE))
                exc.append(float(np.median(mid - side)))
            wander = float(np.std(1200 * np.log2(fu / (fl * n))))
            score = np.mean(exc) / 6 + min(wander, 30) / 20 + (getattr(u, "prob", 1) - 0.8) * 2
            (kept if score >= OCTAVE_SCORE else merged).append((u, lo, a, b, score))
            break
    return merged, kept


OCTAVE_SCORE = 1.0


def votes(E_models, W0, smooth=41):
    """Log-odds per voice from the neural stems, invariant to how the models label parts."""
    total = 0
    for E in E_models:                                  # [stems, F, T] power of one model
        m = E / (E.sum(0) + 1e-20)
        b = torch.einsum("jft,kft->jkt", E, W0)
        J, K, T = b.shape
        b = F.avg_pool1d(b.reshape(-1, 1, T), smooth, 1, smooth // 2, count_include_pad=False).reshape(J, K, T)
        b = b / (b.sum(0, keepdim=True) + 1e-20)
        total = total + torch.log(torch.einsum("jft,jkt->kft", m, b) + 0.02)
    return total / len(E_models)


def spatial_filter(X, P, iters=2):
    """Multichannel Wiener filter for stereo: singers panned apart separate far better."""
    K, nf, nt = P.shape
    XX = torch.einsum("aft,bft->abft", X, X.conj())
    eye = torch.eye(2, device=X.device, dtype=X.dtype)
    R = eye[None, None].expand(K, nf, 2, 2) * 0.5
    S = None
    for i in range(iters + 1):
        mix = torch.einsum("kft,kfab->ftab", P.to(X.dtype), R)
        tr = mix.diagonal(dim1=-2, dim2=-1).sum(-1).real
        mix = mix + eye * (tr * 1e-4 + 1e-12)[..., None, None]
        det = mix[..., 0, 0] * mix[..., 1, 1] - mix[..., 0, 1] * mix[..., 1, 0]
        inv = torch.stack([torch.stack([mix[..., 1, 1], -mix[..., 0, 1]], -1),
                           torch.stack([-mix[..., 1, 0], mix[..., 0, 0]], -1)], -2) / det[..., None, None]
        y = torch.einsum("ftab,bft->aft", inv, X)
        S = torch.einsum("kft,kfab,bft->kaft", P.to(X.dtype), R, y)
        if i == iters:
            break
        # covariance per singer, pooled over neighbouring frequencies (a pan is broadband)
        w = P / (P.sum(0) + 1e-20)
        cov = torch.einsum("kft,abft->kfab", (w ** 2).to(X.dtype), XX)
        shp = cov.shape
        flat = torch.view_as_real(cov).permute(0, 2, 3, 4, 1).reshape(-1, 1, nf)
        flat = F.avg_pool1d(flat, 101, 1, 50, count_include_pad=False)
        cov = torch.view_as_complex(flat.reshape(K, 2, 2, 2, nf).permute(0, 4, 1, 2, 3).contiguous())
        cov = cov / (cov.diagonal(dim1=-2, dim2=-1).sum(-1).real[..., None, None] + 1e-20)
        R = cov * 0.96 + eye * 0.02
    return S


BLOCK = 2600            # frames (~30 s) fitted at once
EDGE = 130              # overlap that is cross-faded away


def split(audio: np.ndarray, stems: dict[str, np.ndarray], f0: np.ndarray, gamma=3.0, progress=None, cancel=None):
    """audio [ch, n] at 44.1 kHz, f0 [voices, frames] -> [voices, ch, n] adding up to audio."""
    d = H.dev()
    K, n = len(f0), audio.shape[1]
    x = torch.from_numpy(audio)
    if K == 1:
        return audio[None].copy()
    frames = n // H.HOP + 1
    freqs = torch.arange(H.NFFT // 2 + 1, device=d) * RATE / H.NFFT
    B = H.bands(freqs, 30)
    out = np.zeros((K,) + audio.shape, np.float32)
    weight = np.zeros(n, np.float32)
    ft = torch.from_numpy(f0.astype(np.float32)).to(d)
    stereo = audio.shape[0] == 2 and np.mean((audio[0] - audio[1]) ** 2) > 1e-4 * np.mean(audio ** 2)
    starts = list(range(0, max(1, frames - EDGE), BLOCK - EDGE))
    for bi, a in enumerate(starts):
        if cancel is not None and cancel.is_set():
            raise models.Cancelled()
        b = min(frames, a + BLOCK)
        s0, s1 = a * H.HOP, min(n, (b - 1) * H.HOP) if b < frames else n
        seg = x[:, s0:s1].to(d)
        X = H.stft(seg)
        T = X.shape[-1]
        V = X.abs().pow(2).mean(0)
        fb = F.pad(ft[:, a:a + T], (0, max(0, T - (min(frames, a + T) - a))))
        C = H.comb(fb, freqs, RATE)
        P, N, _ = H.fit(V, C, B, iters=25, smooth=12)
        e = P.sum(1)
        near = F.avg_pool1d(e[None], 13, 1, 6, count_include_pad=False)[0]
        wide = F.avg_pool1d(e[None], 121, 1, 60, count_include_pad=False)[0]
        share = near + 0.02 * wide + 1e-6 * e.mean() + 1e-20
        share = share / share.sum(0, keepdim=True)
        A = P + N[None] * share[:, None] + 1e-7 * V[None] * share[:, None] + 1e-20
        W = A / A.sum(0)
        if stems:
            E = []
            for key, y in stems.items():
                E.append(torch.stack([H.stft(torch.from_numpy(s[s0:s1]).to(d)[None])[0].abs().pow(2) for s in y]))
            for g in (0.5 * gamma, gamma):              # votes sharpen once their own labels sharpen
                W = A * torch.exp(g * votes(E, W))
                W = W / W.sum(0)
            del E
        if stereo:
            S = spatial_filter(X, W * V[None] + 1e-20)
        else:
            S = W[:, None] * X[None]
        y = torch.stack([H.istft(s, seg.shape[1]) for s in S]).cpu().numpy()
        fade = np.ones(seg.shape[1], np.float32)
        m = min(EDGE * H.HOP, len(fade))
        ramp = 0.5 - 0.5 * np.cos(np.pi * (np.arange(m) + 0.5) / m)
        if bi > 0:
            fade[:m] = ramp
        if bi < len(starts) - 1:
            fade[-m:] = np.minimum(fade[-m:], ramp[::-1])
        out[..., s0:s1] += y * fade
        weight[s0:s1] += fade
        if progress:
            progress((bi + 1) / len(starts))
    out /= np.maximum(weight, 1e-6)
    # rounding and STFT edges: put the last 1e-6 back so that the sum is the recording
    out += (audio - out.sum(0))[None] / K
    return out


def note_name(m: float, flats=False) -> str:
    names = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B") if flats else \
            ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
    m = int(round(m))
    return f"{names[m % 12]}{m // 12 - 1}"


def run(audio: np.ndarray, rate: int, voices: int | None, step, cancel: threading.Event | None = None) -> dict:
    """Full harmony separation of [ch, n] float audio at any rate.

    step(name, fraction) reports progress. Returns stems, notes and diagnostics."""
    x44 = resample(audio, rate, RATE)
    stereo = np.repeat(x44, 2, 0) if x44.shape[0] == 1 else x44
    est: dict[str, np.ndarray] = {}
    keys = PART_MODELS + PERC_MODELS
    for i, key in enumerate(keys):
        y = models.infer(key, stereo, overlap=4, cancel=cancel,
                         progress=lambda f, i=i: step("parts", (i + f) / len(keys)))
        est[key] = y.mean(1) if key not in PERC_MODELS else y[1]
    # beatbox: only removed from the singers if both specialists clearly hear it
    level = float(np.mean(stereo ** 2)) + 1e-12
    perc = 0.5 * (est.pop("SK_vp") + est.pop("JC_vp"))
    vp_db = 10 * np.log10(float(np.mean(perc ** 2)) / level + 1e-9)
    percussion = None
    body = x44
    if vp_db > -13:
        percussion = perc if x44.shape[0] == 2 else perc.mean(0, keepdims=True)
        body = x44 - percussion
    step("notes", 0.1)
    mono = torch.from_numpy(body.mean(0)).to(H.dev())
    cand = [s for k, y in est.items() for nm, s in zip(models.SPECS[k].sources, y) if nm not in ("rest", "vp")]
    contours, centres, frames = find_notes(mono, torch.from_numpy(np.stack(cand)), voices)
    step("notes", 0.9)
    k = max(1, len(centres))
    if len(centres):
        merged, kept = octave_plan(contours, mono, frames)
        for u, lo, *_ in merged:
            u.voice = None
        f0 = pitch.to_tracks(contours, k, frames)
        order = np.argsort(centres)
        f0, centres = f0[order], centres[order]
        remap = {int(o): i for i, o in enumerate(order)}
        for c in contours:
            c.voice = remap.get(c.voice)
    else:
        merged, kept, f0, centres = [], [], np.zeros((1, frames), np.float32), np.array([60.0])
    step("split", 0.0)
    y = split(body, est, f0, progress=lambda f: step("split", f), cancel=cancel)
    stems = [y[i] for i in range(k)] + ([percussion] if percussion is not None else [])
    if rate != RATE:
        up = [resample(s, RATE, rate, audio.shape[1]) for s in stems]
        rest = audio - sum(up)                          # everything above 22 kHz, shared by loudness
        e = np.stack([s.mean(0) ** 2 for s in up])
        win = max(1, int(rate * 0.05))
        env = np.stack([np.convolve(v, np.ones(win) / win, "same") for v in e]) + 1e-12
        stems = [s + rest * (g / env.sum(0)).astype(np.float32) for s, g in zip(up, env)]
    spans = lambda rows: sorted({round(a / FPS, 2) for _, _, a, _, _ in rows})
    return {"stems": stems[:k], "percussion": stems[k] if percussion is not None else None, "centres": centres,
            "f0": f0, "contours": contours, "roles": name_voices(centres),
            "octaves_merged": spans(merged), "octaves_split": spans(kept)}
