"""Model registry: download with verification, load, and chunked inference.

Weights are never redistributed with the app. They are fetched once, from their
authors' own hosting, into the user's runtime folder.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from .paths import models_dir

RATE = 44100
_ACS = "https://huggingface.co/AcappellaSet/ACappellaSet-Models/resolve/main/"


class Cancelled(Exception):
    pass


class ModelError(RuntimeError):
    pass


@dataclass(frozen=True)
class Spec:
    key: str
    file: str
    url: str
    size: int
    kind: str
    sources: tuple[str, ...]
    label: str
    sha256: str | None = None


def _acs(corpus, part, epoch):
    size = 109785182
    return Spec(f"{corpus}_{part}", f"acs/{corpus}_{part}.pt",
                f"{_ACS}specialists/{corpus}/legacy/{part}/epoch_{epoch:04d}.pt",
                size, "htdemucs", ("rest", part), f"ACappellaSet {part} ({corpus})")


SPECS = {s.key: s for s in [
    Spec("bs_roformer", "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
         "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/"
         "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
         639331213, "bs_roformer", ("vocals",), "BS-Roformer (vocals)"),
    Spec("mel_roformer", "MelBandRoformer.ckpt",
         "https://huggingface.co/KimberleyJSN/melbandroformer/resolve/main/MelBandRoformer.ckpt",
         913106900, "mel_roformer", ("vocals",), "Mel-Band Roformer (vocals)"),
    Spec("fixed", "acs/fixed.pt", _ACS + "fixed/SKnJC/legacy/Fixed_6stem_htdemucs_SKnJC.pt",
         109822110, "htdemucs", ("vp", "bass", "soprano", "alto", "tenor", "other"),
         "ACappellaSet 6 parts",
         "8f87f3a1224de680085fea0c186600edc7cfbb91b8f56f8862da4772565e0cda"),
    _acs("SK", "soprano", 220), _acs("SK", "alto", 237), _acs("SK", "tenor", 214),
    _acs("SK", "bass", 182), _acs("SK", "vp", 205), _acs("SK", "baritone", 43),
    _acs("JC", "soprano", 162), _acs("JC", "alto", 223), _acs("JC", "tenor", 119),
    _acs("JC", "bass", 110), _acs("JC", "vp", 45), _acs("JC", "lead", 149),
]}


def path_of(key: str) -> Path:
    return models_dir() / SPECS[key].file


def missing(keys=None) -> list[Spec]:
    return [SPECS[k] for k in (keys or SPECS)
            if not path_of(k).exists() or path_of(k).stat().st_size != SPECS[k].size]


def download_all(progress: Callable[[int, int, str], None], cancel: threading.Event | None = None, keys=None):
    todo = missing(keys)
    total = sum(s.size for s in todo)
    done = 0
    for spec in todo:
        _download(spec, lambda n: progress(done + n, total, spec.label), cancel)
        done += spec.size
        progress(done, total, spec.label)


SEGMENT = 8 << 20
WORKERS = 6


def _download(spec: Spec, progress, cancel):
    """Resumable download over a few parallel connections (hosts throttle each one)."""
    dest = path_of(spec.key)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".download")
    state = dest.with_name(dest.name + ".download.json")
    count = -(-spec.size // SEGMENT)
    done: set[int] = set()
    if part.exists() and part.stat().st_size == spec.size and state.exists():
        try:
            done = set(json.loads(state.read_text()))
        except ValueError:
            done = set()
    else:
        with part.open("wb") as fh:
            fh.truncate(spec.size)
    lock = threading.Lock()
    partial: dict[int, int] = {}

    def report():
        progress(min(spec.size, len(done) * SEGMENT + sum(partial.values())))

    def fetch(i):
        start, end = i * SEGMENT, min(spec.size, (i + 1) * SEGMENT) - 1
        error = None
        for attempt in range(7):
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            try:
                req = urllib.request.Request(spec.url, headers={
                    "User-Agent": "SplitAnything", "Range": f"bytes={start}-{end}"})
                data = bytearray()
                with urllib.request.urlopen(req, timeout=40) as res:
                    if res.status != 206:
                        raise ModelError("the server does not support partial downloads")
                    while block := res.read(1 << 18):
                        if cancel is not None and cancel.is_set():
                            raise Cancelled()
                        data += block
                        with lock:
                            partial[i] = len(data)
                            report()
                if len(data) != end - start + 1:
                    raise OSError("incomplete data")
                with lock:
                    with part.open("r+b") as fh:
                        fh.seek(start)
                        fh.write(data)
                    partial.pop(i, None)
                    done.add(i)
                    state.write_text(json.dumps(sorted(done)))
                    report()
                return
            except Cancelled:
                raise
            except Exception as exc:
                error = exc
                with lock:
                    partial.pop(i, None)
                time.sleep(min(2 ** attempt, 20))
        raise ModelError(f"{spec.label} could not be downloaded. Check your internet connection and try again. ({error})")

    todo = [i for i in range(count) if i not in done]
    with ThreadPoolExecutor(WORKERS) as pool:
        jobs = [pool.submit(fetch, i) for i in todo]
        try:
            for job in as_completed(jobs):
                job.result()
        except BaseException:
            for job in jobs:
                job.cancel()
            raise
    if spec.sha256:
        digest = hashlib.sha256()
        with part.open("rb") as fh:
            while block := fh.read(1 << 23):
                digest.update(block)
        if digest.hexdigest() != spec.sha256:
            part.unlink()
            state.unlink(missing_ok=True)
            raise ModelError(f"{spec.label} could not be verified (checksum mismatch).")
    part.replace(dest)
    state.unlink(missing_ok=True)


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _build(spec: Spec) -> torch.nn.Module:
    if spec.kind == "bs_roformer":
        from .nets.bs_roformer import BSRoformer
        return BSRoformer(dim=512, depth=12, stereo=True, num_stems=1, time_transformer_depth=1,
                          freq_transformer_depth=1, dim_head=64, heads=8, stft_n_fft=2048,
                          stft_hop_length=441, stft_win_length=2048, mask_estimator_depth=2)
    if spec.kind == "mel_roformer":
        from .nets.mel_band_roformer import MelBandRoformer
        return MelBandRoformer(dim=384, depth=6, stereo=True, num_stems=1, time_transformer_depth=1,
                               freq_transformer_depth=1, num_bands=60, dim_head=64, heads=8,
                               dim_freqs_in=1025, sample_rate=RATE, stft_n_fft=2048,
                               stft_hop_length=441, stft_win_length=2048, mask_estimator_depth=2)
    from .nets.demucs4ht import HTDemucs
    return HTDemucs(sources=list(spec.sources), audio_channels=2, samplerate=RATE, segment=10,
                    channels=48, growth=2, nfft=4096, cac=True, depth=4, rewrite=True,
                    multi_freqs=[], multi_freqs_depth=3, freq_emb=0.2, emb_scale=10, emb_smooth=True,
                    kernel_size=8, stride=4, time_stride=2, context=1, context_enc=0, norm_starts=4,
                    norm_groups=4, dconv_mode=3, dconv_depth=2, dconv_comp=8, dconv_init=1e-3,
                    bottom_channels=0, t_layers=5, t_hidden_scale=4.0, t_heads=8, t_dropout=0.0,
                    t_layer_scale=True, t_gelu=True, t_emb="sin", t_max_positions=10000,
                    t_max_period=10000.0, t_weight_pos_embed=1.0, t_cape_mean_normalize=True,
                    t_cape_augment=True, t_cape_glob_loc_scale=[5000.0, 1.0, 1.4], t_norm_in=True,
                    t_norm_first=True, t_norm_out=True)


_CHUNK = {"bs_roformer": 352800, "mel_roformer": 352800, "htdemucs": 441000}
_BATCH = {"bs_roformer": 1, "mel_roformer": 1, "htdemucs": 2}


def load_model(key: str) -> torch.nn.Module:
    spec = SPECS[key]
    # weights_only refuses to run code hidden in a checkpoint.
    state = torch.load(path_of(key), map_location="cpu", weights_only=True)
    for wrap in ("state_dict", "state", "model_state_dict"):
        if isinstance(state, dict) and wrap in state and isinstance(state[wrap], dict):
            state = state[wrap]
    model = _build(spec)
    model.load_state_dict(state, strict=True)
    return model.to(device()).eval()


def infer(key: str, mix: np.ndarray, overlap: int = 4, progress=None,
          cancel: threading.Event | None = None) -> np.ndarray:
    """Run one model over [2, frames] at 44.1 kHz. Returns [sources, 2, frames]."""
    spec = SPECS[key]
    dev = device()
    model = load_model(key)
    chunk, batch = _CHUNK[spec.kind], _BATCH[spec.kind]
    hop = chunk // overlap
    frames = mix.shape[1]
    pad = chunk - hop  # every sample sees `overlap` windows, song edges included
    x = torch.from_numpy(np.ascontiguousarray(mix, dtype=np.float32))
    x = torch.nn.functional.pad(x, (pad, pad + (-(frames + pad)) % hop))
    window = torch.hann_window(chunk + 2, periodic=False)[1:-1].clamp_min(1e-4)
    n_src = len(spec.sources)
    out = torch.zeros(n_src, 2, x.shape[1])
    norm = torch.zeros(x.shape[1])
    starts = list(range(0, x.shape[1] - chunk + 1, hop))
    try:
        with torch.inference_mode():
            i = 0
            while i < len(starts):
                if cancel is not None and cancel.is_set():
                    raise Cancelled()
                group = starts[i:i + batch]
                inp = torch.stack([x[:, s:s + chunk] for s in group]).to(dev)
                try:
                    with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                        pred = model(inp)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if batch == 1:
                        raise ModelError("The graphics card ran out of memory. Close games, browsers "
                                         "and similar apps, then try again.")
                    batch = 1
                    continue
                pred = torch.nan_to_num(pred.float()).reshape(len(group), n_src, 2, -1).cpu()
                for j, s in enumerate(group):
                    out[..., s:s + chunk] += pred[j, ..., :chunk] * window
                    norm[s:s + chunk] += window
                i += len(group)
                if progress:
                    progress(i / len(starts))
        out /= norm.clamp_min(1e-6)
    finally:
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    return out[..., pad:pad + frames].numpy()
