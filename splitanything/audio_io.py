"""Reading and writing audio without avoidable quality loss.

Everything inside the engine is 32/64-bit float at the file's own sample rate.
WAV is written as 32-bit float and FLAC as 24-bit, so neither adds audible loss.
MP3 is lossy by definition; when the user picks it we use LAME's best setting.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

MPEG_EXTENSIONS = {".mpeg", ".mpg", ".mpga", ".mp2"}
INPUT_EXTENSIONS = {".wav", ".mp3", ".flac"} | MPEG_EXTENSIONS
UNSUPPORTED = "Only WAV, MP3, FLAC and MPEG files are supported."
UNREADABLE = "This file can't be read. It may be damaged or use an unsupported format."
FORMATS = {
    "wav": {"ext": ".wav", "mime": "audio/wav", "label": "WAV 32-bit float"},
    "flac": {"ext": ".flac", "mime": "audio/flac", "label": "FLAC 24-bit"},
    "mp3": {"ext": ".mp3", "mime": "audio/mpeg", "label": "MP3 320 kbps"},
}


class AudioError(ValueError):
    pass


@dataclass
class Audio:
    samples: np.ndarray  # float32 [channels, frames]
    rate: int
    mono: bool

    @property
    def duration(self) -> float:
        return self.samples.shape[1] / self.rate


def load(path: str | Path) -> Audio:
    path = Path(path)
    if path.suffix.lower() not in INPUT_EXTENSIONS:
        raise AudioError(UNSUPPORTED)
    try:
        data, rate = sf.read(str(path), dtype="float32", always_2d=True)
    except Exception as exc:
        if path.suffix.lower() not in MPEG_EXTENSIONS:
            raise AudioError(UNREADABLE) from exc
        data, rate = _decode_mpeg(path)
    if len(data) < rate // 4:
        raise AudioError("This recording is too short. It must be at least 0.25 seconds.")
    data = np.nan_to_num(data).T
    if data.shape[0] > 2:  # surround: fold to stereo, odd channels left / even right
        data = np.stack([data[0::2].mean(0), data[1::2].mean(0)])
    if float(np.abs(data).max()) < 1e-5:
        raise AudioError("There is no audible sound in this file.")
    return Audio(np.ascontiguousarray(data), int(rate), data.shape[0] == 1)


def _decode_mpeg(path: Path):
    """MPEG program streams (video included): decode the first audio track to float."""
    import av

    try:
        with av.open(str(path)) as box:
            if not box.streams.audio:
                raise AudioError("This MPEG file has no audio track.")
            stream = box.streams.audio[0]
            rate = stream.codec_context.sample_rate
            conv = av.AudioResampler(format="fltp", layout=stream.codec_context.layout, rate=rate)
            parts = [f.to_ndarray() for frame in box.decode(stream) for f in conv.resample(frame)]
            parts += [f.to_ndarray() for f in conv.resample(None)]
        return np.concatenate(parts, axis=1).T.astype(np.float32), rate
    except AudioError:
        raise
    except Exception as exc:
        raise AudioError(UNREADABLE) from exc


def probe(path: str | Path) -> dict:
    """Duration, rate and channel count without decoding everything when possible."""
    try:
        i = sf.info(str(path))
        return {"duration": i.duration, "rate": i.samplerate, "mono": i.channels == 1}
    except Exception:
        a = load(path)
        return {"duration": a.duration, "rate": a.rate, "mono": a.mono}


def resample(x: np.ndarray, src: int, dst: int, length: int | None = None) -> np.ndarray:
    """Very-high-quality resampling of [..., frames]."""
    if src != dst:
        shape = x.shape
        flat = x.reshape(-1, shape[-1]).T
        out = soxr.resample(flat, src, dst, quality="VHQ")
        x = np.ascontiguousarray(out.T).reshape(*shape[:-1], -1).astype(np.float32)
    if length is not None and x.shape[-1] != length:
        if x.shape[-1] > length:
            x = x[..., :length]
        else:
            x = np.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, length - x.shape[-1])])
    return x


def safe_gain(stems: list[np.ndarray], fmt: str) -> float:
    """One common gain for a whole set so integer formats never clip and balance is kept."""
    if fmt == "wav":
        return 1.0
    peak = max((float(np.abs(s).max()) for s in stems if s.size), default=0.0)
    ceiling = 0.999 if fmt == "flac" else 0.97  # MP3 decoding overshoots slightly
    return min(1.0, ceiling / peak) if peak > 0 else 1.0


def write(path: str | Path, samples: np.ndarray, rate: int, fmt: str, gain: float = 1.0) -> Path:
    path = Path(path)
    x = np.atleast_2d(samples) * np.float32(gain)
    if fmt == "wav":
        sf.write(str(path), x.T, rate, format="WAV", subtype="FLOAT")
    elif fmt == "flac":
        if rate > 655350:
            raise AudioError("This sample rate is too high for FLAC.")
        sf.write(str(path), np.clip(x, -1, 1 - 2 ** -23).T, rate, format="FLAC", subtype="PCM_24")
    elif fmt == "mp3":
        path.write_bytes(_encode_mp3(x, rate))
    else:
        raise AudioError(f"Unknown format: {fmt}")
    return path


def _encode_mp3(x: np.ndarray, rate: int) -> bytes:
    import lameenc

    target = rate if rate in (32000, 44100, 48000) else (44100 if rate % 11025 == 0 else 48000)
    x = resample(x.astype(np.float32), rate, target)
    enc = lameenc.Encoder()
    enc.silence()
    enc.set_bit_rate(320)
    enc.set_in_sample_rate(target)
    enc.set_channels(x.shape[0])
    enc.set_quality(0)
    # TPDF dither keeps quiet reverb tails clean at the encoder's 16-bit input.
    rng = np.random.default_rng(0)
    out = bytearray()
    block = target * 20
    for i in range(0, x.shape[1], block):
        seg = x[:, i:i + block]
        noise = rng.random(seg.shape) - rng.random(seg.shape)
        pcm = np.clip(np.round(seg * 32767.0 + noise * (seg != 0)), -32768, 32767).astype("<i2")
        out += enc.encode(np.ascontiguousarray(pcm.T).tobytes())
    out += enc.flush()
    return bytes(out)


def peaks(x: np.ndarray, buckets: int = 900) -> list[float]:
    mono = np.abs(x).max(0)
    size = max(1, math.ceil(len(mono) / buckets))
    pad = np.pad(mono, (0, size * math.ceil(len(mono) / size) - len(mono)))
    return [round(float(v), 4) for v in pad.reshape(-1, size).max(1)]
