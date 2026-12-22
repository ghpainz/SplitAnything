"""File in, project folder out."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import __version__, audio_io, chords, models
from . import voices as harmony_split
from .audio_io import resample

STEPS = {"vocals": ("Separating instrumental", 34), "parts": ("Listening to the parts", 40), "notes": ("Finding the notes", 7),
         "split": ("Splitting harmonies", 12), "chords": ("Working out the chords", 7)}
ACAPELLA_DB = -20.0         # accompaniment quieter than this is just model residue


class Progress:
    def __init__(self, report, names):
        self.report, self.names, self.at = report, names, {n: 0.0 for n in names}

    def __call__(self, name, fraction, detail=""):
        self.at[name] = max(self.at[name], min(1.0, fraction))
        i = self.names.index(name)
        for n in self.names[:i]:
            self.at[n] = 1.0
        total = sum(STEPS[n][1] for n in self.names)
        done = sum(STEPS[n][1] * self.at[n] for n in self.names)
        self.report(done / total, STEPS[name][0], detail, [{"name": STEPS[n][0], "done": round(self.at[n], 3)} for n in self.names])


def separate_vocals(x: np.ndarray, rate: int, mode: str, step, cancel):
    """[ch, n] -> (vocals, instrumental or None). The two always add up to the input."""
    x44 = resample(x, rate, models.RATE)
    stereo = np.repeat(x44, 2, 0) if x44.shape[0] == 1 else x44
    first = models.infer("bs_roformer", stereo, 4, lambda f: step("vocals", f * 0.55), cancel)[0]
    power = float(np.mean(stereo ** 2)) + 1e-12
    if mode == "auto":
        rest_db = 10 * np.log10(float(np.mean((stereo - first) ** 2)) / power + 1e-9)
        if rest_db < ACAPELLA_DB:
            return x, None
    second = models.infer("mel_roformer", stereo, 4, lambda f: step("vocals", 0.55 + f * 0.45), cancel)[0]
    v = 0.5 * (first + second)
    if x.shape[0] == 1:
        v = v.mean(0, keepdims=True)
    v = resample(v, models.RATE, rate, x.shape[1])
    return v, x - v


def run(path, out: Path, *, name: str, project_id: str, mode="auto", voices: int | None = None, report=None, cancel=None):
    count = voices
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    audio = audio_io.load(path)
    x, rate = audio.samples, audio.rate
    names = [n for n in STEPS if not (n == "vocals" and mode == "acapella")]
    step = Progress(report or (lambda *a: None), names)
    step(names[0], 0.0)
    vocal, inst = (x, None) if mode == "acapella" else separate_vocals(x, rate, mode, step, cancel)
    silent = inst is not None and float(np.mean(vocal ** 2)) < 1e-4 * float(np.mean(x ** 2))
    stems, notes, tracks, info = [], [], [], None
    if not silent:
        info = harmony_split.run(vocal, rate, count, step, cancel)
        for i, role in enumerate(info["roles"]):
            f = info["f0"][i]
            f = f[f > 0]
            m = 69 + 12 * np.log2(f / 440) if len(f) else None
            stems.append({"id": harmony_split.ROLES[role], "name": harmony_split.ROLE_NAMES[role], "voice": role, "kind": "voice",
                          "audio": info["stems"][i], "midi": None if m is None else [float(np.quantile(m, q)) for q in (0.04, 0.96)]})
        stems.reverse()                                     # soprano on top, as in a score
        if info["percussion"] is not None:
            stems.append({"id": "percussion", "name": "Vocal percussion", "voice": None, "kind": "percussion",
                          "audio": info["percussion"], "midi": None, "note": "Beatbox and percussion"})
        for c in info["contours"]:
            tracks.append((c.start / harmony_split.FPS, c.end / harmony_split.FPS, c.pitch, min(1.0, float(c.sal.mean()) / 0.3)))
    if inst is not None:
        stems.append({"id": "instrumental", "name": "Instrumental", "voice": None, "kind": "instrumental",
                      "audio": inst if not silent else x, "midi": None, "note": "Music without vocals"})
    step("chords", 0.1)
    if cancel is not None and cancel.is_set():
        raise models.Cancelled()
    harmony = chords.analyse(x.mean(0), rate, tracks)
    step("chords", 0.7)
    messages = []
    if silent:
        messages.append({"text": "No vocals were found in this recording, so you get only the instrumental and the chords."})
    if info and info["octaves_merged"]:
        messages.append({"text": "At these moments the octave voices were too blended to split. Both stay in the lower voice, with no loss of quality:",
                         "times": info["octaves_merged"]})
    saved = []
    for s in stems:
        file = f"{s['id']}.wav"
        audio_io.write(out / file, s["audio"], rate, "wav")
        rng = None
        if s["midi"]:
            a, b = (harmony_split.note_name(v - harmony["tuning_cents"] / 100, harmony["flats"]) for v in s["midi"])
            rng = f"{a}–{b}" if a != b else a
        saved.append({"id": s["id"], "name": s["name"], "voice": s["voice"], "kind": s["kind"], "file": file,
                      "range": rng, "note": s.get("note"), "peaks": audio_io.peaks(s["audio"])})
    project = {"id": project_id, "name": name, "created": time.time(), "app": __version__, "duration": audio.duration,
               "frames": int(x.shape[1]), "rate": rate, "mono": audio.mono, "instrumental": inst is not None,
               "voice_count": sum(s["voice"] is not None for s in saved), "stems": saved, "chords": harmony, "notes": messages}
    tmp = out / "project.tmp"
    tmp.write_text(json.dumps(project, ensure_ascii=False), encoding="utf-8")
    tmp.replace(out / "project.json")
    step("chords", 1.0)
    return project
