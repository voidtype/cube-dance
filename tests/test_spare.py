"""Every program has four knobs and four pads, and the borrowed ones change nothing until they're used."""

import numpy as np
import pytest

from cube_dance import spare
from cube_dance.hardware.model import build_hardware_model
from cube_dance.program import Knob, Pad, install
from cube_dance.visuals.base import Features
from cube_dance.visuals.engine.engine import VisualEngine as Engine


@pytest.fixture(scope="module")
def model():
    return build_hardware_model()


def paint(f, rgb):
    rgb[:, 0] = 0.6 * f.cube.xyz01[:, 1]
    rgb[:, 2] = 0.2


def deck(model, **more):
    engine = Engine(model)
    install(engine, {"API": 1, "render": paint, **more})
    return engine


def play(engine, model, frames=1, start=0.0, beat=0.0):
    out = np.zeros((len(model.positions), 3), np.float32)
    bands = np.zeros(24, np.float32)
    seen = []
    for k in range(frames):
        audio = Features(buckets_l=bands, buckets_r=bands.copy(), wave=np.zeros((96, 2), np.float32))
        audio.beat = beat
        engine.render(model, start + k / 60, audio, out.view())
        seen.append(out.copy())
    return seen


def turn(engine, name, value):
    engine.knob_vals[[k.label for k in engine.knob_spec].index(name)] = value


@pytest.mark.parametrize("knobs", range(5))
@pytest.mark.parametrize("pads", range(5))
def test_always_four_of_each(model, knobs, pads):
    engine = deck(model, KNOBS={f"k{i}": Knob() for i in range(knobs)}, PADS={f"p{i}": Pad() for i in range(pads)})
    assert len(engine.knob_spec) == len(engine.knob_vals) == 4
    assert len(engine.trigger_order) == len(engine.triggers) == 4
    assert [k.label for k in engine.knob_spec][:knobs] == [f"k{i}" for i in range(knobs)]
    assert engine.trigger_order[:pads] == [f"p{i}" for i in range(pads)]


def test_a_program_keeps_its_own_with_the_same_name(model):
    engine = deck(model, KNOBS={"hue": Knob(0.2), "power": Knob(0.3)}, PADS={"flash": Pad("hold")})
    names = [k.label for k in engine.knob_spec]
    assert names == ["hue", "power", "trails", "pump"] and engine.knob_vals[1] == pytest.approx(0.3)
    assert engine.trigger_order == ["flash", "ring", "spin", "sparks"] and engine.triggers["flash"].hold
    engine = deck(model, KNOBS={"color": Knob(), "Trails": Knob()}, PADS={"Spin": Pad(), "ring": Pad()})
    assert len(engine.knob_spec) == 4
    assert len(engine.trigger_order) == 4


def test_untouched_it_is_the_very_same_picture(model):
    plain = np.zeros((len(model.positions), 3), np.float32)
    plain[:, 0], plain[:, 2] = 0.6 * np.clip(0.5 + model.positions[:, 1] / model.cfg.side_m, 0, 1), 0.2
    for out in play(deck(model), model, 30, beat=0.7):
        assert np.array_equal(out, plain)


@pytest.mark.parametrize("name,value", [("colour", 0.9), ("power", 0.1), ("power", 1.0), ("pump", 1.0)])
def test_each_knob_changes_it_and_goes_back(model, name, value):
    engine = deck(model)
    rest = play(engine, model, beat=0.8)[-1]
    before = engine.knob_vals[[k.label for k in engine.knob_spec].index(name)]
    turn(engine, name, value)
    moved = play(engine, model, start=0.1, beat=0.8)[-1]
    assert np.abs(moved - rest).max() > 0.05 and np.isfinite(moved).all() and moved.min() >= 0
    turn(engine, name, before)
    assert np.array_equal(play(engine, model, start=0.2, beat=0.8)[-1], rest)


def test_trails_linger_then_go(model):
    engine = deck(model, render=lambda f, rgb: rgb.fill(1.0 if f.t < 0.05 else 0.0))
    turn(engine, "trails", 0.6)
    seen = play(engine, model, 400)
    assert 0.5 < seen[10].max() < 1 and seen[60].max() < seen[10].max() and seen[-1].max() < 0.01


@pytest.mark.parametrize("name", list(spare.PADS))
def test_each_pad_shows_and_stops(model, name):
    engine = deck(model)
    rest = play(engine, model, 5)[-1]
    held = engine.fire(name)
    assert (held is not None) == (spare.PADS[name] == "hold")
    during = play(engine, model, 30, start=0.1)
    assert max(np.abs(frame - rest).max() for frame in during) > 0.3
    if held:
        held.release()
    assert np.allclose(play(engine, model, 200, start=0.7)[-1], rest, atol=0.01)


def test_hammering_the_flash_is_no_strobe(model):
    engine = deck(model)
    play(engine, model, 5)
    light = []
    for k in range(180):  # three seconds, pressed on every frame
        engine.fire("flash")
        light.append(play(engine, model, start=0.1 + k / 60)[-1].mean())
    rises = np.flatnonzero(np.diff(light) > 0.1)
    assert 1 <= len(rises) <= 9  # three a second at most


def test_the_show_never_hears_about_borrowed_pads(model):
    heard = []

    def nosy(f, rgb):
        heard.extend(f.events)
        assert set(f.pad) == {"mine"} and set(f.knob) == {"own"}

    engine = deck(model, render=nosy, KNOBS={"own": Knob()}, PADS={"mine": Pad()})
    engine.fire("ring")
    engine.fire("mine")
    play(engine, model, 2)
    assert [e[0] for e in heard] == ["mine"]
