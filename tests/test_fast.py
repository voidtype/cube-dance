"""The quicker stand-ins in cube_dance.fast must give exactly what numpy would."""
import itertools
import random
import traceback
from pathlib import Path

import numpy as np
import pytest

from cube_dance import fast, program
from cube_dance.hardware.model import build_hardware_model
from cube_dance.visuals.base import Features
from cube_dance.visuals.engine.mixer import DeckMixer

RNG = np.random.default_rng(5)
SHAPES = [(3,), (1,), (200,), (200, 1), (200, 3), (3, 3), (3, 1), (20, 3), (20, 1), (200, 1, 3), (1, 7, 3), (1, 3)]
KINDS = ["f4", "f8", "i8", "?"]


def numbers(shape, kind):
    values = RNG.normal(0, 3, shape)
    return values > 0 if kind == "?" else values.astype(kind)


def outcome(work, *args):
    try:
        return work(*args)
    except (ValueError, TypeError) as exc:
        return type(exc)


def check(new, old, *args):
    a, b = outcome(new, *args), outcome(old, *args)
    if isinstance(b, type):
        assert a is b
    else:
        assert type(a) is type(b) and np.shape(a) == np.shape(b) and np.asarray(a).dtype == np.asarray(b).dtype
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()  # the sign of a zero too


@pytest.mark.parametrize("kinds", itertools.product(KINDS, KINDS), ids="-".join)
def test_two_at_a_time(kinds):
    for one, two in itertools.product(SHAPES, SHAPES):
        a, b = numbers(one, kinds[0]), numbers(two, kinds[1])
        check(fast.times, lambda a, b: a * b, a, b)
        check(fast.minus, lambda a, b: a - b, a, b)
        check(fast.outer, np.multiply.outer, a, b)
        check(fast.either, np.where, numbers((200, 1), "?"), a, b)

        def dimmed(a, b):
            a *= b
            return a

        check(fast.dim, dimmed, a.copy(), b)  # the stand-in changes its copy
        kept = a.copy()
        if not isinstance(outcome(fast.dim, kept, b), type):
            assert kept.tobytes() == dimmed(a.copy(), b).tobytes()  # in place


@pytest.mark.parametrize("kind", KINDS[:3])
def test_one_at_a_time(kind):
    for shape in SHAPES:
        a = numbers(shape, kind)
        check(fast.past_whole, lambda a: a % 1, a)
        check(fast.norm, lambda a: np.linalg.norm(a, axis=1), a) if len(shape) > 1 else None
        for new, old in ((fast.total, "sum"), (fast.most, "max"), (fast.least, "min")):
            if len(shape) > 1:
                check(new, lambda a: getattr(a, old)(axis=1), a)
    odd = np.array([0., -0., 1., -1., 1e-20, -1e-20, 1e20, -2.5, .1] * 20, "f4" if kind == "f4" else "f8")
    check(fast.past_whole, lambda a: a % 1, odd)


def test_an_error_still_names_its_line():
    source = "import numpy as np\n\ndef go(a):\n    a *= 2.0 * a[:, None] * np.ones(4)\n"
    names = dict(fast.HELPERS)
    exec(fast.quicker(source, "wrong"), names)
    with pytest.raises(ValueError) as caught:
        names["go"](np.ones(200))
    assert any(step.filename == "wrong" and step.lineno == 4 for step in traceback.extract_tb(caught.tb))


def test_a_spread_of_songs_draws_the_same_either_way(monkeypatch):
    songs = sorted((Path(__file__).parents[1] / "songs").glob("*.py"))
    model = build_hardware_model()

    def as_written(source, name):
        names = {"__name__": "cube_dance.presets.user_program", "__package__": "cube_dance.presets"}
        exec(compile(source, name, "exec"), names)
        return names

    def draw(path):
        mixer, pictures = DeckMixer(model), []
        mixer.volumes = [1, 0, 0, 0]
        np.random.seed(0)
        mixer.load_code(0, path.read_text(encoding="utf-8"), path.stem, trial=False)
        for i in range(12):
            beat = np.exp(-(i % 6) / 2)
            bands = np.full(8, .3 + .6 * beat, np.float32)
            mixer.update(model, i / 20, Features(level=.5 + .4 * beat, bass=beat, mid=.5, treble=.4, buckets_l=bands,
                                                 buckets_r=bands, wave=np.zeros((96, 2), np.float32)))
            pictures.append(model.colors.copy())
        assert not mixer.errors[0]
        return pictures

    for path in random.Random(1).sample(songs, 25):
        quick = draw(path)
        with monkeypatch.context() as patch:
            patch.setattr(program, "program_namespace", as_written)
            assert all(np.array_equal(a, b) for a, b in zip(quick, draw(path))), path.name
