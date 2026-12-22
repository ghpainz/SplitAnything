"""Signal-level guarantees that do not need the neural models."""
import numpy as np
import pytest

from splitanything import harmonic, voices
from synth import voice


def sisdr(ref, est):
    a = ref @ est / (ref @ ref)
    return 10 * np.log10(((a * ref) ** 2).sum() / ((est - a * ref) ** 2).sum())


def track(midi, n):
    return np.full(n // harmonic.HOP + 1, 440 * 2 ** ((midi - 69) / 12), np.float32)


@pytest.mark.parametrize("ch", [1, 2])
def test_parallel_fifth_is_split_and_nothing_is_lost(ch):
    a = voice([(0, 4, 50)], seed=1, vibrato=0, vowel="a")
    b = voice([(0, 4, 57)], seed=2, vibrato=0, vowel="i")
    x = np.repeat((a + b)[None], ch, 0)
    y = voices.split(x, {}, np.stack([track(50, len(a)), track(57, len(a))]))
    assert np.abs(y.sum(0) - x).max() < 1e-6
    assert sisdr(a, y[0, 0]) > 6 and sisdr(b, y[1, 0]) > 6


def test_panned_singers_use_stereo():
    a, b = voice([(0, 4, 50)], seed=1), voice([(0, 4, 57)], seed=2)
    x = np.stack([0.9 * a + 0.3 * b, 0.3 * a + 0.9 * b])
    f = np.stack([track(50, len(a)), track(57, len(a))])
    wide = voices.split(x, {}, f)
    mono = voices.split(np.repeat((a + b)[None], 2, 0), {}, f)
    assert sisdr(a, wide[0, 0]) > sisdr(a, mono[0, 0]) + 2
    assert np.abs(wide.sum(0) - x).max() < 1e-6


def test_single_voice_is_untouched():
    a = voice([(0, 2, 60)])[None]
    assert np.array_equal(voices.split(a, {}, np.ones((1, 10), np.float32))[0], a)


def test_part_names_follow_register():
    n = lambda c: [voices.ROLES[i] for i in voices.name_voices(c)]
    assert n([49.5, 56.8, 62.8, 69.1]) == ["bass", "tenor", "alto", "soprano"]
    assert n([45, 52, 57, 62, 66, 72]) == list(voices.ROLES)
    assert n([50]) == ["bass"] and n([72]) == ["soprano"]
