"""HTTP layer with a small stand-in for the separation pipeline (no models needed)."""
import io
import json
import time
import zipfile

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from splitanything import audio_io, chords, models, pipeline, server

RATE = 44100


def fake_run(path, out, *, name, project_id, mode, voices, report, cancel):
    if name == "wait":
        while not cancel.wait(0.02):
            report(0.1, "x", "", [])
        out.mkdir(parents=True)
        raise models.Cancelled()
    if name == "crash":
        raise RuntimeError("boom")
    a = audio_io.load(path)
    out.mkdir(parents=True)
    stems = []
    for i, sid in enumerate(("soprano", "bass")):
        audio_io.write(out / f"{sid}.wav", a.samples * (0.25 + 0.5 * i), a.rate, "wav")
        stems.append({"id": sid, "name": sid, "voice": i, "kind": "voice", "file": f"{sid}.wav", "range": None, "note": None, "peaks": []})
    p = {"id": project_id, "name": name, "created": time.time(), "duration": a.duration, "frames": a.samples.shape[1], "rate": a.rate,
         "mono": a.mono, "stems": stems, "chords": chords.analyse(a.samples.mean(0), a.rate, []), "notes": []}
    (out / "project.json").write_text(json.dumps(p), encoding="utf-8")


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "jobs_dir", lambda: tmp_path)
    monkeypatch.setattr(pipeline, "run", fake_run)
    server.Worker.job = None
    c = TestClient(server.app, base_url="http://127.0.0.1", follow_redirects=True)
    assert c.get("/", params={"key": server.KEY}).status_code == 200
    return c


def tone(seconds=1.5, ch=2):
    t = np.arange(int(RATE * seconds)) / RATE
    x = sum(0.1 * np.sin(2 * np.pi * f * t) for f in (220, 277.18, 329.63))
    b = io.BytesIO()
    sf.write(b, np.repeat(x[:, None], ch, 1), RATE, format="WAV", subtype="FLOAT")
    return b.getvalue()


def go(c, name="canción"):
    up = c.post("/api/upload", files={"file": (name + ".wav", tone())}).json()
    r = c.post("/api/jobs", json={"upload_id": up["id"], "voices": 2})
    assert r.status_code == 200
    return r.json()["id"]


def wait(c, state):
    for _ in range(300):
        j = c.get("/api/status").json()["job"]
        if j["state"] != "running":
            break
        time.sleep(0.05)
    assert j["state"] == state, j
    return j


def test_other_origins_are_refused(client):
    assert TestClient(server.app, base_url="http://127.0.0.1").get("/api/status").status_code == 403
    assert client.get("/api/status", headers={"host": "evil.example"}).status_code == 403
    assert client.get("/", params={"key": "wrong"}, headers={"cookie": ""}).status_code in (200, 403)


def test_split_stream_and_export(client, tmp_path):
    pid = go(client)
    wait(client, "done")
    assert client.get("/api/projects").json()[0]["id"] == pid
    r = client.get(f"/api/projects/{pid}/pcm", params={"start": 10, "frames": 1000})
    assert len(r.content) == 1000 * 2 * 4 * int(r.headers["X-Channels"])
    assert client.get(f"/api/projects/{pid}/pcm", params={"start": 10 ** 9}).status_code == 416
    for fmt, ext in (("wav", ".wav"), ("flac", ".flac"), ("mp3", ".mp3")):
        r = client.post(f"/api/projects/{pid}/export", json={"format": fmt, "stems": ["soprano", "bass"]}).json()
        z = zipfile.ZipFile(io.BytesIO(client.get(r["download"]).content))
        assert sum(n.endswith(ext) for n in z.namelist()) == 2 and any(n.endswith(".txt") for n in z.namelist())
        assert client.get(r["download"]).status_code == 404
    target = tmp_path / "target"
    target.mkdir()
    body = {"format": "wav", "stems": ["bass"], "folder": str(target)}
    a, b = (client.post(f"/api/projects/{pid}/export", json=body).json()["folder"] for _ in range(2))
    assert a != b                                   # an earlier export is never overwritten
    assert client.delete(f"/api/projects/{pid}").status_code == 200
    assert client.get(f"/api/projects/{pid}").status_code == 404


def test_cancel_and_failure_leave_nothing_behind(client, tmp_path):
    for name, state in (("wait", "cancelled"), ("crash", "error")):
        pid = go(client, name)
        if state == "cancelled":
            client.post("/api/jobs/cancel")
        j = wait(client, state)
        assert not (tmp_path / pid).exists()
        assert state != "error" or "boom" not in j["error"]
    assert not list((tmp_path / "_uploads").iterdir())


def test_bad_requests(client):
    assert client.post("/api/upload", files={"file": ("a.txt", b"x")}).status_code == 400
    assert client.post("/api/upload", files={"file": ("a.wav", b"not audio")}).status_code == 400
    assert client.post("/api/jobs", json={"upload_id": "none"}).status_code == 404
    assert client.get("/api/projects/..%2f..%2fx").status_code == 404
