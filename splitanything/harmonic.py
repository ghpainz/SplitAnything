"""Pitch-informed source-filter separation of simultaneous singers.

Every voice is modelled as  comb(f0) x smooth spectral envelope, plus breath and
consonant noise. All voices are fitted *jointly* to the recording, so where two
singers share a partial (octaves, parallel fifths) its energy is split using what
their free partials say about each voice's envelope. The result is only used to
build gains that sum to exactly one at every time-frequency point: nothing is
resynthesised, and adding the stems back together returns the original recording.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

HOP = 512
NFFT = 4096


def dev():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def stft(x: torch.Tensor, n=NFFT, hop=HOP):
    return torch.stft(x, n, hop, window=torch.hann_window(n, device=x.device), center=True,
                      pad_mode="constant", return_complex=True)


def istft(X, length, n=NFFT, hop=HOP):
    return torch.istft(X, n, hop, window=torch.hann_window(n, device=X.device), center=True, length=length)


def bands(freqs: torch.Tensor, count=40, top=16000.0):
    """Overlapping raised-cosine bands, ~250 Hz wide at the bottom and log-spaced above."""
    warp = lambda f: np.log1p(f / 700.0)
    centre = 700.0 * (np.exp(np.linspace(0, warp(top), count)) - 1)
    pos = torch.from_numpy(np.interp(freqs.cpu().numpy(), centre, np.arange(count)).astype(np.float32)).to(freqs.device)
    d = (pos[:, None] - torch.arange(count, device=freqs.device)[None]).abs()
    return torch.where(d < 1, 0.5 + 0.5 * torch.cos(math.pi * d.clamp(max=1)), torch.zeros_like(d))


def comb(f0: torch.Tensor, freqs: torch.Tensor, rate: int, n=NFFT, hop=HOP, slope=None):
    """[voices, F, T] energy pattern of a harmonic series with unit-height partials.

    Vibrato and glides smear high partials inside one window; the lobe widens with
    the local pitch slope so they stay inside the voice's own mask."""
    f = freqs[None, :, None]
    p = f0[:, None, :].clamp_min(1.0)
    if slope is None:
        pad = F.pad(f0[:, None], (2, 2), mode="replicate")[:, 0]
        voiced = f0 > 0
        a, b = pad[:, 4:], pad[:, :-4]
        slope = torch.where((a > 0) & (b > 0) & voiced, (a - b).abs() / 4, torch.zeros_like(f0))
    spread = slope[:, None, :] * (n / hop) * 0.30          # Hz travelled in the window core
    h = torch.round(f / p).clamp_min(1.0)
    dist = (f - h * p).abs()
    base = rate / n * 1.05
    width = torch.sqrt(base ** 2 + (h * spread) ** 2 + (h * p * 0.0022) ** 2)
    g = torch.exp(-0.5 * (dist / width) ** 2) * (base / width)
    return g * (f0[:, None, :] > 0) * (h * p < rate / 2)


def fit(V: torch.Tensor, C: torch.Tensor, B: torch.Tensor, prior=None, iters=40, smooth=3, beta_eps=1e-10):
    """Joint non-negative fit of V[F,T] ~ sum_k C_k * (B G_k) + B_n G_n. Returns voice and noise power."""
    K, nf, nt = C.shape
    M = B.shape[1]
    scale = V.mean() + 1e-20
    V = V / scale + beta_eps
    G = torch.ones(K, M, nt, device=V.device) * V.mean()
    N = torch.ones(M, nt, device=V.device) * V.mean() * 0.05
    if prior is not None:
        G = G * prior[:, None, :]
    k = torch.hann_window(smooth * 2 + 3, device=V.device)[1:-1]
    k = (k / k.sum())[None, None]

    def sm(x):
        shp = x.shape
        return F.conv1d(F.pad(x.reshape(-1, 1, nt), (smooth, smooth), mode="replicate"), k).reshape(shp)

    for i in range(iters):
        P = C * torch.einsum("fm,kmt->kft", B, G)
        Q = B @ N
        S = P.sum(0) + Q + beta_eps
        # square-rooted Itakura-Saito update: scale-invariant, so quiet high partials count too
        r2, r1 = V / S ** 2, 1 / S
        num = torch.einsum("fm,kft->kmt", B, C * r2)
        den = torch.einsum("fm,kft->kmt", B, C * r1)
        G = G * (num / (den + 1e-12)).sqrt()
        N = N * ((B.T @ r2) / (B.T @ r1 + 1e-12)).sqrt()
        if smooth and i % 4 == 3 and i < iters - 4:
            G = sm(G)
            N = sm(N)
    P = C * torch.einsum("fm,kmt->kft", B, G)
    return P * scale, (B @ N) * scale, G * scale


def separate_known(x: torch.Tensor, f0: torch.Tensor, rate: int, n=NFFT, hop=HOP, iters=40, count=40, smooth=3):
    """x: [ch, frames]; f0: [voices, T] at this hop. Returns [voices, ch, frames] summing to x."""
    X = stft(x, n, hop)
    V = X.abs().pow(2).mean(0)
    freqs = torch.arange(X.shape[1], device=x.device) * rate / n
    T = X.shape[-1]
    f0 = F.pad(f0, (0, max(0, T - f0.shape[1])))[:, :T]
    C = comb(f0, freqs, rate, n, hop)
    P, N, _ = fit(V, C, bands(freqs, count), iters=iters, smooth=smooth)
    e = P.sum(1)
    e = F.avg_pool1d(e[None], 9, 1, 4, count_include_pad=False)[0]
    share = e / (e.sum(0, keepdim=True) + 1e-20)
    share = torch.where(e.sum(0, keepdim=True) > 0, share, torch.full_like(share, 1 / len(share)))
    W = (P + N[None] * share[:, None]) / (P.sum(0) + N + 1e-20)
    W = W / W.sum(0, keepdim=True).clamp_min(1e-8)
    return torch.stack([istft(X * w[None], x.shape[1], n, hop) for w in W]), W

