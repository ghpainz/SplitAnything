import numpy as np
import pytest
import soundfile as sf

from splitanything import audio_io


def tone(rate, ch, sec=1.0):
    t = np.arange(int(rate * sec)) / rate
    return np.stack([0.4 * np.sin(2 * np.pi * (330 + 110 * c) * t) for c in range(ch)]).astype(np.float32)


@pytest.mark.parametrize("fmt", ["wav", "flac", "mp3"])
@pytest.mark.parametrize("rate,ch", [(44100, 2), (48000, 1), (96000, 2)])
def test_roundtrip(tmp_path, fmt, rate, ch):
    x = tone(rate, ch)
    f = audio_io.write(tmp_path / f"a.{fmt}", x, rate, fmt)
    back = audio_io.load(f)
    assert back.samples.shape[0] == ch and back.mono == (ch == 1)
    if fmt == "wav":
        assert back.rate == rate and np.array_equal(back.samples, x)
    elif fmt == "flac":
        assert back.rate == rate and np.abs(back.samples - x).max() < 2e-7
    else:
        assert back.duration == pytest.approx(1.0, abs=0.08)
        y = audio_io.resample(x, rate, back.rate)
        a, b = y[0, 8000:30000], back.samples[0]
        lag = np.argmax(np.correlate(b, a, "valid"))
        assert np.abs(b[lag:lag + len(a)] - a).std() < 0.004
        assert sf.info(str(f)).format == "MP3"


def test_loud_stems_never_clip_and_keep_balance(tmp_path):
    a, b = tone(44100, 1) * 4, tone(44100, 1)
    g = audio_io.safe_gain([a, b], "flac")
    A = audio_io.load(audio_io.write(tmp_path / "a.flac", a, 44100, "flac", g)).samples
    B = audio_io.load(audio_io.write(tmp_path / "b.flac", b, 44100, "flac", g)).samples
    assert np.abs(A).max() < 1 and np.abs(A - 4 * B).max() < 1e-6
    assert audio_io.safe_gain([a], "wav") == 1.0


def test_bad_files(tmp_path):
    (tmp_path / "x.mp3").write_bytes(b"not audio" * 50)
    with pytest.raises(audio_io.AudioError):
        audio_io.load(tmp_path / "x.mp3")
    with pytest.raises(audio_io.AudioError):
        audio_io.load(tmp_path / "x.ogg")
    sf.write(tmp_path / "s.wav", np.zeros(44100), 44100)
    with pytest.raises(audio_io.AudioError):
        audio_io.load(tmp_path / "s.wav")


def test_mpeg_audio_and_video(tmp_path):
    av = pytest.importorskip("av")
    x = tone(44100, 2, 2.0)
    mp3 = audio_io.write(tmp_path / "a.mp3", x, 44100, "mp3")
    whatsapp = tmp_path / "ses.mpeg"                       # an MP3 stream under an .mpeg name
    whatsapp.write_bytes(mp3.read_bytes())
    assert audio_io.load(whatsapp).duration == pytest.approx(2.0, abs=0.1)
    video = tmp_path / "klip.mpg"                          # a real MPEG program stream with a picture
    with av.open(str(video), "w", format="mpeg") as box:
        v = box.add_stream("mpeg1video", rate=25)
        v.width, v.height, v.pix_fmt = 64, 64, "yuv420p"
        a = box.add_stream("mp2", rate=44100, layout="stereo")
        for i in range(50):
            f = av.VideoFrame.from_ndarray(np.full((64, 64, 3), i * 4, np.uint8), "rgb24")
            box.mux(v.encode(f))
        pcm = (x * 32767).astype(np.int16)
        for i in range(0, pcm.shape[1] - 1151, 1152):
            f = av.AudioFrame.from_ndarray(np.ascontiguousarray(pcm[:, i:i + 1152].T.reshape(1, -1)), "s16", "stereo")
            f.sample_rate, f.pts = 44100, i
            box.mux(a.encode(f))
        box.mux(v.encode(None))
        box.mux(a.encode(None))
    got = audio_io.load(video)
    assert got.rate == 44100 and not got.mono and got.duration == pytest.approx(2.0, abs=0.15)
    assert got.samples.std() == pytest.approx(x.std(), rel=0.05)
    assert audio_io.probe(video)["rate"] == 44100
