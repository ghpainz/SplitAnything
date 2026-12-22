import numpy as np
import pytest

from splitanything import chords
from synth import progression

CASES = [
    ("pop C", [(48, 55, 64, 72), (43, 55, 62, 71), (45, 57, 64, 72), (41, 57, 65, 72)] * 2,
     ["C", "G", "Am", "F"] * 2, ("C", "major")),
    ("minor", [(45, 57, 60, 64), (50, 57, 62, 65), (52, 56, 62, 71), (45, 57, 60, 64)],
     ["Am", "Dm", "E7", "Am"], ("A", "minor")),
    ("jazz", [(50, 60, 65, 69), (43, 59, 65, 74), (48, 59, 64, 67)], ["Dm7", "G7", "Cmaj7"], ("C", "major")),
    ("flat", [(46, 58, 62, 65), (51, 58, 63, 67), (53, 57, 60, 65), (46, 58, 62, 65)],
     ["Bb", "Eb", "F", "Bb"], ("Bb", "major")),
]


@pytest.mark.parametrize("name,voicing,expected,key", CASES, ids=[c[0] for c in CASES])
def test_progressions(name, voicing, expected, key):
    mix = sum(progression(voicing))
    res = chords.analyse(mix, 44100)
    got = [s["name"] for s in res["segments"] if s["root"] is not None]
    assert [g.split("/")[0] for g in got] == expected
    assert (res["key"]["name"], res["key"]["mode"]) == key


def test_detuned_choir():
    mix = sum(progression([(48, 55, 64, 72), (41, 57, 65, 72), (43, 55, 62, 71), (48, 55, 64, 72)], cents=-38))
    res = chords.analyse(mix, 44100)
    assert [s["name"].split("/")[0] for s in res["segments"] if s["root"] is not None] == ["C", "F", "G", "C"]
    assert res["tuning_cents"] == pytest.approx(-38, abs=12)


def test_named_loop():
    mix = sum(progression([(48, 55, 64, 72), (43, 55, 62, 71), (45, 57, 64, 72), (41, 57, 65, 72)] * 3, beat=1.2))
    top = chords.analyse(mix, 44100)["progressions"][0]
    assert top["roman"] == ["I", "V", "vi", "IV"] and top["count"] == 3 and top["name"]


def test_silence_is_no_chord():
    res = chords.analyse(np.zeros(44100 * 2, np.float32) + 1e-7, 44100)
    assert all(s["root"] is None for s in res["segments"])
