"""Local web server: UI, uploads, job queue, PCM streaming and export.

Bound to 127.0.0.1 only. Requests must carry the session cookie that is set when the
UI is opened with its one-time key, so other web pages cannot reach the engine.
"""
from __future__ import annotations

import json
import re
import secrets
import shutil
import threading
import time
import traceback
import uuid
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.background import BackgroundTask

from . import __version__, audio_io
from .paths import jobs_dir, web_dir

KEY = secrets.token_urlsafe(24)
app = FastAPI(title="SplitAnything", version=__version__, docs_url=None, redoc_url=None, openapi_url=None)
_uploads: dict[str, dict] = {}
_ID = re.compile(r"^[0-9a-f]{32}$")


@app.middleware("http")
async def protect(request: Request, call_next):
    host = (request.headers.get("host") or "").rsplit(":", 1)[0]
    if host not in ("127.0.0.1", "localhost"):
        return JSONResponse({"detail": "Access denied."}, 403)
    if request.url.path == "/" and secrets.compare_digest(request.query_params.get("key", ""), KEY):
        res = RedirectResponse("/", 303)
        res.set_cookie("sa_key", KEY, httponly=True, samesite="strict")
        return res
    if not secrets.compare_digest(request.cookies.get("sa_key", ""), KEY):
        return JSONResponse({"detail": "This session has expired. Reopen the app."}, 403)
    res = await call_next(request)
    res.headers["Cache-Control"] = "no-store"
    res.headers["X-Content-Type-Options"] = "nosniff"
    return res


@app.exception_handler(audio_io.AudioError)
async def audio_error(_, exc):
    return JSONResponse({"detail": str(exc)}, 400)


# ------------------------------------------------------------------ jobs
class Job:
    def __init__(self, upload, options):
        self.id = uuid.uuid4().hex
        self.name = upload["name"]
        self.upload, self.options = upload, options
        self.state, self.stage, self.detail = "running", "Getting ready", ""
        self.progress, self.steps, self.error, self.project = 0.0, [], None, None
        self.cancel = threading.Event()
        self.started = time.time()

    def report(self, progress, stage, detail, steps):
        self.progress, self.stage, self.detail, self.steps = float(progress), stage, detail, steps

    def view(self):
        eta = None
        spent = time.time() - self.started
        if self.state == "running" and self.progress > 0.06 and spent > 6:
            eta = spent * (1 - self.progress) / self.progress
        return {"id": self.id, "name": self.name, "state": self.state, "stage": self.stage, "detail": self.detail,
                "progress": self.progress, "steps": self.steps, "error": self.error, "project": self.project, "eta": eta}


class Worker:
    job: Job | None = None
    lock = threading.Lock()
    models = {"active": False, "done": 0, "total": 0, "label": "", "error": None}
    models_cancel = threading.Event()


def _run(job: Job):
    from . import pipeline
    from .models import Cancelled, ModelError
    out = jobs_dir() / job.id
    try:
        pipeline.run(job.upload["path"], out, name=job.name, project_id=job.id, mode=job.options["mode"],
                     voices=job.options["voices"], report=job.report, cancel=job.cancel)
        job.project, job.progress, job.state = job.id, 1.0, "done"
    except Cancelled:
        shutil.rmtree(out, ignore_errors=True)
        job.state = "cancelled"
    except (audio_io.AudioError, ModelError) as exc:
        shutil.rmtree(out, ignore_errors=True)
        job.error, job.state = str(exc), "error"
    except Exception as exc:
        traceback.print_exc()
        shutil.rmtree(out, ignore_errors=True)
        job.error, job.state = f"The split could not be completed: {type(exc).__name__}. Try the file again.", "error"
    finally:
        Path(job.upload["path"]).unlink(missing_ok=True)


def _models_state():
    from . import models
    gone = models.missing()
    m = Worker.models
    return {"ready": not gone, "missing_bytes": sum(s.size for s in gone), "done": m["done"], "total": m["total"],
            "label": m["label"], "error": m["error"], "active": m["active"]}


_gpu: list = []


def _gpu_name():
    if not _gpu:
        import torch
        _gpu.append(torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    return _gpu[0]


@app.get("/api/status")
def status():
    return {"version": __version__, "gpu": _gpu_name(), "models": _models_state(),
            "job": Worker.job.view() if Worker.job else None}


@app.post("/api/models/download")
def download_models():
    with Worker.lock:
        if Worker.models["active"]:
            return {"ok": True}
        Worker.models.update(active=True, error=None, done=0, total=0, label="")
        Worker.models_cancel.clear()

    def go():
        from . import models
        try:
            models.download_all(lambda d, t, label: Worker.models.update(done=d, total=t, label=label), Worker.models_cancel)
        except models.Cancelled:
            pass
        except Exception as exc:
            Worker.models["error"] = str(exc)
        finally:
            Worker.models["active"] = False
    threading.Thread(target=go, daemon=True).start()
    return {"ok": True}


@app.post("/api/models/cancel")
def cancel_models():
    Worker.models_cancel.set()
    return {"ok": True}


@app.post("/api/upload")
def upload(file: UploadFile):
    name = Path((file.filename or "").replace("\\", "/")).name
    ext = Path(name).suffix.lower()
    if ext not in audio_io.INPUT_EXTENSIONS:
        raise audio_io.AudioError(audio_io.UNSUPPORTED)
    uid = uuid.uuid4().hex
    folder = jobs_dir() / "_uploads"
    folder.mkdir(exist_ok=True)
    path = folder / (uid + ext)
    with path.open("wb") as out:
        shutil.copyfileobj(file.file, out, 1 << 20)
    try:
        info = audio_io.probe(path)
    except audio_io.AudioError:
        path.unlink(missing_ok=True)
        raise
    _uploads[uid] = {"id": uid, "path": str(path), "name": Path(name).stem or "Untitled"}
    return {"id": uid, "name": Path(name).stem or "Untitled", **info, "format": ext[1:].upper()}


class JobIn(BaseModel):
    upload_id: str
    mode: str = "auto"
    voices: int | None = None


@app.post("/api/jobs")
def start(body: JobIn):
    if body.mode not in ("auto", "acapella", "song") or (body.voices is not None and not 1 <= body.voices <= 6):
        raise HTTPException(400, "Invalid option.")
    with Worker.lock:
        if Worker.job and Worker.job.state == "running":
            raise HTTPException(409, "Another file is being split right now.")
        up = _uploads.pop(body.upload_id, None)
        if not up:
            raise HTTPException(404, "File not found. Choose it again.")
        job = Worker.job = Job(up, {"mode": body.mode, "voices": body.voices})
    threading.Thread(target=_run, args=(job,), daemon=True).start()
    return {"id": job.id}


@app.post("/api/jobs/cancel")
def cancel():
    if Worker.job:
        Worker.job.cancel.set()
    return {"ok": True}


# ------------------------------------------------------------------ projects
def _folder(pid: str) -> Path:
    if not _ID.match(pid) or not (jobs_dir() / pid / "project.json").exists():
        raise HTTPException(404, "Project not found.")
    return jobs_dir() / pid


def _load(pid: str) -> dict:
    return json.loads((_folder(pid) / "project.json").read_text(encoding="utf-8"))


@app.get("/api/projects")
def projects():
    out = []
    for f in jobs_dir().glob("*/project.json"):
        try:
            p = json.loads(f.read_text(encoding="utf-8"))
        except ValueError:
            continue
        key = p["chords"]["key"]
        has = any(s["root"] is not None for s in p["chords"]["segments"])
        out.append({"id": p["id"], "name": p["name"], "created": p["created"], "duration": p["duration"],
                    "voices": [s["voice"] for s in p["stems"] if s["voice"] is not None][::-1],
                    "key": f"{key['name']} {'major' if key['mode'] == 'major' else 'minor'}" if has else None})
    return sorted(out, key=lambda p: -p["created"])


@app.get("/api/projects/{pid}")
def project(pid: str):
    return _load(pid)


@app.delete("/api/projects/{pid}")
def remove(pid: str):
    shutil.rmtree(_folder(pid))
    return {"ok": True}


@app.get("/api/projects/{pid}/pcm")
def pcm(pid: str, start: int = 0, frames: int = 44100):
    p, folder = _load(pid), _folder(pid)
    frames = max(0, min(frames, p["frames"] - start, p["rate"] * 10))
    if start < 0 or frames <= 0:
        raise HTTPException(416, "Out of range.")
    ch = 1 if p["mono"] else 2
    blocks = []
    for s in p["stems"]:
        x, _ = sf.read(str(folder / s["file"]), start=start, frames=frames, dtype="float32", always_2d=True)
        blocks.append(np.ascontiguousarray(x.T))
    return Response(np.concatenate(blocks).tobytes(), media_type="application/octet-stream",
                    headers={"X-Channels": str(ch), "X-Frames": str(frames)})


class ExportIn(BaseModel):
    format: str
    stems: list[str]
    folder: str | None = None


_downloads: dict[str, tuple[Path, str]] = {}


def _safe(name: str) -> str:
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .")[:120] or "SplitAnything"


def chord_text(p: dict) -> str:
    c = p["chords"]
    mode = "major" if c["key"]["mode"] == "major" else "minor"
    lines = [p["name"], f"Key: {c['key']['name']} {mode}", ""]
    for s in c["segments"]:
        if s["root"] is not None:
            lines.append(f"{int(s['start'] // 60)}:{s['start'] % 60:05.2f}\t{s['name']}\t{s['roman']}\t{' '.join(s['notes'])}")
    if c["progressions"]:
        lines += ["", "Progressions"]
        lines += [f"{' - '.join(g['chords'])}  ({' - '.join(g['roman'])})  x{g['count']}"
                  + (f"  {g['name']}" if g["name"] else "") for g in c["progressions"]]
    return "\n".join(lines) + "\n"


@app.post("/api/projects/{pid}/export")
def export(pid: str, body: ExportIn):
    if body.format not in audio_io.FORMATS:
        raise HTTPException(400, "Invalid format.")
    p, src = _load(pid), _folder(pid)
    stems = [s for s in p["stems"] if s["id"] in set(body.stems)]
    if not stems:
        raise HTTPException(400, "Choose at least one voice.")
    base = _safe(p["name"])
    if body.folder:
        parent = Path(body.folder)
        if not parent.is_dir():
            raise HTTPException(400, "Folder not found.")
        target, n = parent / f"{base} - stems", 2
        while target.exists():               # never overwrite an earlier export
            target, n = parent / f"{base} - stems ({n})", n + 1
    else:
        target = jobs_dir() / "_exports" / uuid.uuid4().hex / base
    target.mkdir(parents=True)
    data = {s["id"]: sf.read(str(src / s["file"]), dtype="float32", always_2d=True)[0].T for s in stems}
    gain = audio_io.safe_gain(list(data.values()), body.format)
    ext = audio_io.FORMATS[body.format]["ext"]
    for s in stems:
        audio_io.write(target / f"{base} - {_safe(s['name'])}{ext}", data[s["id"]], p["rate"], body.format, gain)
    (target / f"{base} - chords.txt").write_text(chord_text(p), encoding="utf-8")
    if body.folder:
        return {"count": len(stems) + 1, "folder": str(target)}
    zpath = target.parent / "out.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as z:
        for f in sorted(target.iterdir()):
            z.write(f, f.name)
    shutil.rmtree(target)
    token = uuid.uuid4().hex
    _downloads[token] = (zpath, f"{base} - stems.zip")
    return {"count": len(stems) + 1, "download": f"/api/download/{token}"}


@app.get("/api/download/{token}")
def download(token: str):
    item = _downloads.pop(token, None)
    if not item:
        raise HTTPException(404, "This download has expired. Export again.")
    return FileResponse(item[0], filename=item[1], media_type="application/zip",
                        background=BackgroundTask(shutil.rmtree, item[0].parent, ignore_errors=True))


def clean_temp():
    for d in ("_uploads", "_exports"):
        shutil.rmtree(jobs_dir() / d, ignore_errors=True)
    for d in jobs_dir().iterdir():           # leftovers of an interrupted run
        if d.is_dir() and _ID.match(d.name) and not (d / "project.json").exists():
            shutil.rmtree(d, ignore_errors=True)


app.mount("/", StaticFiles(directory=web_dir(), html=True))
