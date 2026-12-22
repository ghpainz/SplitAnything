"""Multi-pitch analysis: which notes are sung at every moment, and by which voice.

salience  -> sparse harmonic decomposition on a 20-cent grid (overtones are explained
             by their fundamental, so they do not show up as extra singers)
contours  -> continuous sung notes linked over time
streams   -> contours assigned to singers by a Viterbi search that keeps every singer
             in register and discourages leaps, crossings and mid-note swaps
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from .harmonic import HOP, dev

NFFT = 8192
FMIN = 65.0
FRAMES = 44100 / HOP           # contour frames per second
STEP = 20                      # cents
BINS = 270                     # 65 Hz .. ~1470 Hz
GRID = FMIN * 2 ** (np.arange(BINS) * STEP / 1200)
SHAPES = ((0.92, 1.0), (0.75, 1.0), (0.85, 0.45))   # (decay per partial, weight of the fundamental)


def midi(f):
    return 69 + 12 * np.log2(np.maximum(f, 1e-6) / 440.0)


def _dictionary(freqs, rate, device):
    f0 = torch.tensor(GRID, dtype=torch.float32, device=device)
    out = []
    lobe = rate / NFFT * 1.15
    for decay, first in SHAPES:
        w = torch.zeros(len(freqs), BINS, device=device)
        for h in range(1, 26):
            fh = f0 * h
            sig = torch.sqrt(torch.tensor(lobe ** 2, device=device) + (fh * 0.0045) ** 2)
            amp = decay ** (h - 1) * (first if h == 1 else 1.0)
            w += amp * torch.exp(-0.5 * ((freqs[:, None] - fh) / sig) ** 2) * (fh < freqs[-1])
        out.append(w / w.pow(2).sum(0, keepdim=True).sqrt())
    return torch.cat(out, 1)


def spectrum(x: torch.Tensor, rate: int):
    """Whitened magnitude for pitch analysis, [F, T]."""
    X = torch.stft(x, NFFT, HOP, window=torch.hann_window(NFFT, device=x.device), center=True,
                   pad_mode="constant", return_complex=True).abs()
    freqs = torch.arange(X.shape[0], device=x.device) * rate / NFFT
    keep = (freqs > 55) & (freqs < 5200)
    mag, f = X[keep], freqs[keep]
    level = mag.pow(2).mean(0).sqrt()
    env = F.avg_pool1d(mag.T[:, None], 75, 1, 37, count_include_pad=False)[:, 0].T
    floor = level.quantile(0.9) * 0.012 + 1e-9
    white = mag / (env + floor) ** 0.65
    # remove the noise floor between partials
    white = (white - 0.5 * F.avg_pool1d(white.T[:, None], 41, 1, 20, count_include_pad=False)[:, 0].T).clamp_min(0)
    return white, f, level


def salience(x: torch.Tensor, rate: int, iters=120, sparsity=0.12):
    """[BINS, T] pitch activations of a mono signal."""
    V, f, level = spectrum(x, rate)
    W = _dictionary(f, rate, x.device)
    scale = V.pow(2).sum(0).sqrt().quantile(0.9) + 1e-9
    V = V / scale
    H = (W.T @ V).clamp_min(1e-6)
    WtV, WtW = W.T @ V, W.T @ W
    for _ in range(iters):                                   # Euclidean NMF, activations only
        H = H * WtV / (WtW @ H + sparsity * 0.35 + 1e-8)
    H = H.reshape(len(SHAPES), BINS, -1).sum(0)
    H = F.avg_pool1d(H[:, None], 5, 1, 2, count_include_pad=False)[:, 0]      # 60 ms
    H = F.conv1d(H.T[:, None], torch.tensor([[[.25, .8, 1., .8, .25]]], device=x.device), padding=2)[:, 0].T
    return H, level


def combine(mix: torch.Tensor, neural: torch.Tensor):
    """Pitches heard in the recording plus those the part models agree on (recall 0.84 -> 0.90)."""
    return mix / (mix.amax(0).quantile(0.95) + 1e-9) + neural.topk(min(3, len(neural)), 0).values.mean(0)


@dataclass
class Contour:
    start: int
    f0: np.ndarray             # Hz per frame
    sal: np.ndarray
    voice: int | None = None

    @property
    def end(self):
        return self.start + len(self.f0)

    @property
    def pitch(self):
        return float(np.median(midi(self.f0)))

    @property
    def weight(self):
        return float(self.sal.sum())


def peaks(H: torch.Tensor, rel=0.10, floor=0.02):
    """Interpolated local maxima per frame -> list of (freqs, strengths)."""
    top = H.amax(0, keepdim=True)
    ref = top.quantile(0.95)
    pad = F.pad(H, (0, 0, 1, 1))
    isp = (H >= pad[:-2]) & (H > pad[2:]) & (H > rel * torch.maximum(top, 0.25 * ref)) & (H > floor * ref)
    a, b, c = pad[:-2], H, pad[2:]
    shift = (0.5 * (a - c) / (a - 2 * b + c - 1e-9)).clamp(-0.5, 0.5)
    pi, ti = torch.nonzero(isp, as_tuple=True)
    pos = (pi + shift[pi, ti]).cpu().numpy()
    val = (H[pi, ti] / ref).cpu().numpy()
    ti = ti.cpu().numpy()
    order = np.argsort(ti, kind="stable")
    pos, val, ti = pos[order], val[order], ti[order]
    cut = np.searchsorted(ti, np.arange(H.shape[1] + 1))
    return [(pos[a:b], val[a:b]) for a, b in zip(cut, cut[1:])]


def link(pk, max_jump=3.2, gap=7, min_len=11, min_strength=0.10):
    """Link peaks to contours. Units of position are grid bins (20 cents)."""
    active, done = [], []
    for t, (pos, val) in enumerate(pk):
        used = set()
        pairs = []
        for ci, c in enumerate(active):
            lost = t - c["t"][-1]
            for j in range(len(pos)):
                d = abs(pos[j] - c["ref"])
                if d <= max_jump + 0.4 * min(lost - 1, 3):
                    pairs.append((d - 1.5 * min(val[j], 1), ci, j))
        taken = set()
        for _, ci, j in sorted(pairs):
            if ci in taken or j in used:
                continue
            taken.add(ci)
            used.add(j)
            c = active[ci]
            c["t"].append(t); c["p"].append(pos[j]); c["v"].append(val[j])
            c["ref"] = pos[j]
        keep = []
        for c in active:
            (keep if t - c["t"][-1] <= gap else done).append(c)
        active = keep
        for j in range(len(pos)):
            if j not in used and val[j] > 0.07:
                active.append({"t": [t], "p": [pos[j]], "v": [val[j]], "ref": pos[j]})
    done += active
    out = []
    for c in done:
        t = np.array(c["t"])
        if len(t) < min_len or np.mean(c["v"]) < min_strength:
            continue
        full = np.arange(t[0], t[-1] + 1)
        p = np.interp(full, t, c["p"])
        v = np.interp(full, t, c["v"])
        out.append(Contour(int(t[0]), FMIN * 2 ** (p * STEP / 1200), v))
    return out


def active_count(contours, frames):
    n = np.zeros(frames, int)
    for c in contours:
        n[c.start:c.end] += 1
    return n


def estimate_voices(contours, frames, limit=6):
    """Number of singers: the largest count that is sustained for a meaningful share of the music."""
    n = active_count(contours, frames)
    busy = max(1, int((n > 0).sum()))
    best = 1
    for k in range(2, limit + 1):
        if (n >= k).sum() / busy >= 0.21:        # 9 of 9 choir scenes counted right
            best = k
    return best


# tuned on choir singers 1-2, checked on singers 3-4 (note-to-singer accuracy 0.75 -> 0.90)
ASSIGN = {"spread": 3.8, "power": 1.2, "inversion": 8.7, "keep": 3.0, "leap": 0.15, "cap": 16.0, "memory": 7.0,
          "sign": 30.0, "unary": 0.28}


def signatures(contours, neural):
    """How strongly each neural part model hears a contour: a fingerprint that stays with a singer."""
    nn = neural.cpu().numpy()
    out = np.zeros((len(contours), nn.shape[0]), np.float32)
    for i, c in enumerate(contours):
        e = min(c.end, nn.shape[2])
        b = np.clip(np.round(1200 * np.log2(c.f0[:e - c.start] / FMIN) / STEP).astype(int), 1, BINS - 2)
        t = np.arange(c.start, e)
        v = np.max([nn[:, b + d, t] for d in (-1, 0, 1)], axis=0).mean(1)
        out[i] = np.sqrt(v / (v.sum() + 1e-6))
    return out


def assign(contours, voices, frames, centres=None, rounds=4, sig=None, par=None):
    """Give every contour a singer (0 = lowest). Exact Viterbi over regions of constant activity."""
    q = {**ASSIGN, **(par or {})}
    if not contours:
        return contours, np.zeros(voices)
    order = sorted(range(len(contours)), key=lambda i: contours[i].start)
    contours = [contours[i] for i in order]
    sig = sig[order] if sig is not None else None
    cuts = sorted({c.start for c in contours} | {c.end for c in contours})
    regions = []
    for a, b in zip(cuts, cuts[1:]):
        ids = [i for i, c in enumerate(contours) if c.start < b and c.end > a]
        if not ids:
            continue
        if len(ids) > voices:
            ids = sorted(ids, key=lambda i: -contours[i].sal[a - contours[i].start:b - contours[i].start].mean())[:voices]
        pit = {i: float(np.median(midi(contours[i].f0[a - contours[i].start:b - contours[i].start]))) for i in ids}
        ids.sort(key=lambda i: pit[i])
        regions.append((a, b, ids, np.array([pit[i] for i in ids])))
    if centres is None:
        full = [r for r in regions if len(r[2]) == voices]
        if sum(r[1] - r[0] for r in full) > 40:
            centres = np.average(np.array([r[3] for r in full]), axis=0, weights=[r[1] - r[0] for r in full])
        else:
            allp = np.concatenate([midi(c.f0) for c in contours])
            centres = np.quantile(allp, (np.arange(voices) + 0.5) / voices)
    centres = np.array(centres, float)
    states = {m: np.array(list(itertools.permutations(range(voices), m)), int).reshape(-1, m) for m in range(1, voices + 1)}
    swaps = {m: sum((st[:, u] > st[:, v]).astype(float) for u in range(m) for v in range(u + 1, m)) + np.zeros(len(st))
             for m, st in states.items()}
    # more than three simultaneous crossings never happens in practice; dropping them keeps six voices fast
    states = {m: st[swaps[m] <= 3] for m, st in states.items()}
    swaps = {m: w[w <= 3] for m, w in swaps.items()}
    prints = None
    for _ in range(rounds):
        cost, back, sts = None, [], []
        for r, (a, b, ids, pit) in enumerate(regions):
            st = states[len(ids)]
            dur = min(1.5, (b - a) / 86)
            unary = q["unary"] * ((np.abs(pit[None] - centres[st]) / q["spread"]) ** q["power"]).sum(1)
            unary = unary + q["inversion"] * swaps[len(ids)]
            if prints is not None and q["sign"]:
                unary = unary + q["sign"] * (1 - np.einsum("ud,sud->su", sig[ids], prints[st])).sum(1)
            unary = unary * dur
            if cost is None:
                cost, back = unary, [np.zeros(len(st), int)]
                last = np.repeat(centres[None], len(st), 0)
                seen = np.full((len(st), voices), -1e9)
            else:
                pids, pst = regions[r - 1][2], sts[-1]
                trans = np.zeros((len(pst), len(st)))
                for u, i in enumerate(ids):
                    if i in pids:                          # the same sung note must keep its singer
                        trans += q["keep"] * (pst[:, pids.index(i)][:, None] != st[:, u][None])
                    else:                                   # new note: small melodic steps, sooner = stronger
                        w = np.exp(-(a - seen[:, st[:, u]]) / FRAMES / q["memory"])
                        trans += q["leap"] * w * np.minimum(np.abs(last[:, st[:, u]] - pit[u]), q["cap"])
                tot = cost[:, None] + trans
                j = tot.argmin(0)
                cost = tot[j, np.arange(len(st))] + unary
                back.append(j)
                last, seen = last[j].copy(), seen[j].copy()
            rows = np.arange(len(st))[:, None]
            last[rows, st] = pit[None]
            seen[rows, st] = b
            sts.append(st)
        path = [int(cost.argmin())]
        for r in range(len(regions) - 1, 0, -1):
            path.append(int(back[r][path[-1]]))
        path.reverse()
        votes = np.zeros((len(contours), voices))
        for (a, b, ids, pit), s, k in zip(regions, sts, path):
            votes[ids, s[k]] += b - a
        for c, v in zip(contours, votes):
            c.voice = int(v.argmax()) if v.sum() > 0.5 * len(c.f0) else None
        new = centres.copy()
        if sig is not None:
            old, prints = prints, np.ones((voices, sig.shape[1])) / np.sqrt(sig.shape[1])
        for k in range(voices):
            own = [i for i, c in enumerate(contours) if c.voice == k]
            if own:
                w = np.array([len(contours[i].f0) for i in own], float)
                new[k] = np.average([contours[i].pitch for i in own], weights=w)
                if sig is not None:
                    m = (sig[own] * w[:, None]).sum(0)
                    prints[k] = m / (np.linalg.norm(m) + 1e-9)
        if np.abs(new - centres).max() < 0.05 and (sig is None or old is not None):
            break
        centres = new
    return contours, centres


def to_tracks(contours, voices, frames):
    f0 = np.zeros((voices, frames), np.float32)
    best = np.zeros((voices, frames), np.float32)
    for c in contours:
        if c.voice is None:
            continue
        s = slice(c.start, min(c.end, frames))
        n = s.stop - s.start
        better = c.sal[:n] > best[c.voice, s]
        f0[c.voice, s] = np.where(better, c.f0[:n], f0[c.voice, s])
        best[c.voice, s] = np.maximum(best[c.voice, s], c.sal[:n])
    return f0


# ---------------------------------------------------------------- verification
def _sample(L: np.ndarray, freqs: np.ndarray, t: np.ndarray, rate: int):
    """Linear-in-frequency lookup of a [F, T] map at (freqs [..., n], frames [n])."""
    pos = np.clip(freqs * NFFT / rate, 0, L.shape[0] - 2.001)
    i = pos.astype(np.int32)
    w = pos - i
    return L[i, t] * (1 - w) + L[i + 1, t] * w


FEATURES = ("sal", "sal_max", "loglen", "rel_max", "rank", "midi", "uniq_peak", "uniq_n", "h1_peak", "odd_peak",
            "par", "par_dev", "par_std", "par_sal", "par_excess", "par_n", "sub", "sub_sal", "sub_odd",
            "near", "nn_max", "nn_mean", "nn_par", "nn_top", "level", "voices")


def features(x: torch.Tensor, rate: int, contours, level, neural=None):
    """Evidence that a contour is a singer rather than somebody else's overtone. [contours, FEATURES]"""
    X = torch.stft(x, NFFT, HOP, window=torch.hann_window(NFFT, device=x.device), center=True,
                   pad_mode="constant", return_complex=True).abs()
    L = 20 * torch.log10(X + X.pow(2).mean().sqrt() * 1e-3 + 1e-9)
    env = F.avg_pool1d(L.T[:, None], 41, 1, 20, count_include_pad=False)[:, 0].T
    top_bin = int(16000 * NFFT / rate)
    Pk = (L - env)[:top_bin].cpu().numpy()          # partial prominence in dB
    L = L[:top_bin].cpu().numpy()
    frames = L.shape[1]
    lev = level.cpu().numpy()
    lev = lev / (np.percentile(lev, 90) + 1e-9)
    track = np.zeros((len(contours), frames), np.float32)
    sal = np.zeros_like(track)
    for i, c in enumerate(contours):
        e = min(c.end, frames)
        track[i, c.start:e] = c.f0[:e - c.start]
        sal[i, c.start:e] = c.sal[:e - c.start]
    top = sal.max(0) + 1e-9
    total = (sal > 0).sum(0)
    out = np.zeros((len(contours), len(FEATURES)), np.float32)
    if neural is not None:
        nn = neural.cpu().numpy()                   # [stems, BINS, T], each stem normalised by its own peak level
        nn_top = nn.max(1) + 1e-6
    for i, c in enumerate(contours):
        e = min(c.end, frames)
        sl = slice(c.start, e)
        f = track[i, sl]
        n = len(f)
        if n < 3:
            continue
        s = sal[i, sl]
        others = np.array([j for j in range(len(contours)) if j != i and contours[j].start < e and contours[j].end > c.start], int)
        O = track[others][:, sl] if len(others) else np.zeros((0, n), np.float32)
        OS = sal[others][:, sl] if len(others) else np.zeros((0, n), np.float32)
        t = np.arange(c.start, e)
        H = 10
        hs = np.arange(1, H + 1)
        vals = _sample(Pk, f[None] * hs[:, None], t, rate)
        shared = np.zeros((H, n), bool)
        for o in O:
            v = o > 0
            r = (f[None] * hs[:, None]) / np.maximum(o[None], 1e-3)
            near = np.round(r)
            dev = np.abs(1200 * np.log2(np.maximum(r, 1e-6) / np.maximum(near, 1)))
            shared |= (dev < 45) & (near >= 1) & v
        valid = f[None] * hs[:, None] < 6000
        u = ~shared & valid
        row = dict(sal=s.mean(), sal_max=s.max(), loglen=np.log(n), rel_max=(s / top[sl]).mean(),
                   rank=(sal[:, sl] > s[None]).sum(0).mean(), midi=(c.pitch - 60) / 12, uniq_n=u.mean(),
                   uniq_peak=vals[u].mean() if u.any() else -3.0, h1_peak=vals[0].mean(), odd_peak=vals[::2].mean(),
                   level=lev[sl].mean(), voices=total[sl].mean())
        par = None
        for j, o, os_ in zip(others, O, OS):
            v = o > 0
            cover = v.mean()
            if cover < 0.4:
                continue
            r = np.median(f[v] / o[v])
            k = round(r)
            if 2 <= k <= 6 and abs(1200 * np.log2(r / k)) < 50:      # j may own c as its k-th overtone
                d = 1200 * np.log2(f[v] / (o[v] * k))
                strength = os_[v].mean() / (s.mean() + 1e-9)
                if par is None or strength > par[0]:
                    tt, of = t[v], o[v]
                    exc = []
                    for m in range(1, 4):
                        mid = _sample(L, of * k * m, tt, rate)
                        side = 0.5 * (_sample(L, of * (k * m - 1), tt, rate) + _sample(L, of * (k * m + 1), tt, rate))
                        exc.append(float((mid - side).mean()))
                    par = (strength, cover, float(np.median(d)), float(np.std(d)), float(np.mean(exc)), k)
            q = np.median(o[v] / f[v])
            k = round(q)
            if 2 <= k <= 3 and abs(1200 * np.log2(q / k)) < 50:       # c may be a phantom below j
                strength = os_[v].mean() / (s.mean() + 1e-9)
                if strength > row.get("sub_sal", 0):
                    row["sub"], row["sub_sal"] = cover, min(strength, 6)
                    mult = [h for h in range(H) if (h + 1) % k]
                    row["sub_odd"] = vals[mult][:, v].mean()
        if par:
            row.update(par=par[1], par_sal=min(par[0], 6), par_dev=min(abs(par[2]), 50) / 10, par_std=min(par[3], 60) / 10,
                       par_excess=par[4] / 10, par_n=1 / par[5])
        if len(O):
            v = O > 0
            d = np.where(v, np.abs(12 * np.log2(np.maximum(O, 1) / f[None])), 24)
            row["near"] = min(d.min(0).mean(), 24) / 12
        if neural is not None:
            b = np.clip(np.round(1200 * np.log2(f / FMIN) / STEP).astype(int), 0, BINS - 1)
            tt = np.arange(c.start, e)
            band = np.max([nn[:, np.clip(b + d, 0, BINS - 1), tt] for d in (-1, 0, 1)], axis=0)      # [stems, n]
            m = band.mean(1)
            row["nn_max"], row["nn_mean"] = m.max(), m.mean()
            dom = (band / nn_top[:, tt])
            row["nn_top"] = dom.mean(1).max()
            row["nn_par"] = (dom > 0.8).mean(1).max()
        for a, name in enumerate(FEATURES):
            out[i, a] = row.get(name, 0.0)
    return np.nan_to_num(out)
