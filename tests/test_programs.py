from pathlib import Path

import mido
import numpy as np
import pytest

from cube_dance import presets, spare
from cube_dance.check_program import trace
from cube_dance.control.midi import MidiInput, feedback
from cube_dance.control.state import ControlState
from cube_dance.hardware.model import build_hardware_model
from cube_dance.program import Cube
from cube_dance.visuals.base import Features
from cube_dance.visuals.engine.mixer import DeckMixer
from web.bridge import Bridge

ROOT = Path(__file__).resolve().parents[1]
MODEL = build_hardware_model()


def test_geometry_helpers_cover_real_map_without_using_wire_order():
    cube = Cube(MODEL)
    assert cube.n == 11236
    assert (cube.posts | cube.rails | cube.corners).all()
    assert not cube.xyz.flags.writeable
    assert cube.diagonals.any() and not (cube.diagonals & cube.edges).any()
    assert sum(len(p) for p in cube.panels) == len(cube.runs)
    for a in range(8):
        for bit in (1, 2, 4):
            idx, u = cube.route(a, a ^ bit)
            assert len(idx) > 0 and np.all(np.diff(u) >= 0.0)
            assert u[0] < 0.1 and u[-1] > 0.9
            assert np.isin(cube.corner[a], idx).all()
    with pytest.raises(ValueError):
        cube.route(0, 7)


def test_rgb_is_not_evolved_or_scaled_by_engine():
    bridge = Bridge()
    sc = bridge.load_code((ROOT / "examples/bands.py").read_text(encoding="utf-8"))
    # It has no controls of its own, so all of them are the ones that do nothing until they're used
    assert sc["ok"] and [k["label"] for k in sc["knobs"]] == list(spare.KNOBS)
    assert [t["label"] for t in sc["triggers"]] == list(spare.PADS)
    bridge.feat[1:4] = [0.13, 0.81, 0.0]
    bridge.step(11)
    assert np.all(bridge.out == bridge.feat[1:4])
    bridge.set_flag("blackout", True)
    bridge.step(11.01)
    assert not bridge.out.any()


def test_knobs_pad_events_and_independent_state():
    source = (ROOT / "examples/tide.py").read_text(encoding="utf-8")
    bridge = Bridge()
    for i in range(2):
        bridge.select(i)
        assert bridge.load_code(source)["ok"]
    a, b = (e.program for e in bridge.mixer.decks[:2])
    assert a.state is not b.state
    bridge.volume(1, 1)
    bridge.set_knob(0, 1.0)
    bridge.step(0.0)
    bridge.press(1, 0)
    bridge.step(0.1)
    assert b.buttons["dawn"].held and not a.buttons["dawn"].held
    assert b.state["phase"] == pytest.approx(0.3)
    assert a.state["phase"] == pytest.approx(0.06)
    bridge.page(True)
    assert not b.buttons["dawn"].held
    bridge.press(1, 0)
    bridge.press(0, 1)
    assert not np.allclose(a.swatches["foam"], b.swatches["foam"])
    bridge.page(False)
    bridge.press(1, 1)
    assert b.buttons["reverse"].active
    bridge.cancel()
    bridge.step(-10)
    assert b.state["phase"] == pytest.approx(0.3)


def test_broken_program_never_displaces_good_deck():
    bridge = Bridge("snake")
    for src in (
        "API=2",
        "x=1",
        "API=1\ndef render(f,rgb): rgb[:]=float('nan')",
        "API=1\ndef render(f,rgb): rgb.shape=(-1,)",
    ):
        original = bridge.eng
        assert not bridge.load_code(src)["ok"]
        assert bridge.eng is original
    assert bridge.load_code("API=1\ndef render(f,rgb):\n if f.t>2: raise ValueError('late')")["ok"]
    bridge.step(3.0)
    assert bridge.eng is original and "late" in bridge.mixer.errors[0]
    assert np.isfinite(bridge.out).all()


def test_quantise_release_and_replacement():
    mx = DeckMixer(MODEL)
    s = mx.surface
    s.quant = True
    s.press(0, 1)
    mx.update(MODEL, 0.0, Features(beat=0.9, beat_confidence=0.8))
    assert not mx.decks[0].transients
    mx.update(MODEL, 0.05, Features(beat=0.01, beat_confidence=0.8))
    assert mx.decks[0].transients
    s.press(0, 0)
    assert s.held
    s.release(0, 0)
    assert not s.held
    s.press(0, 1)
    mx.set_deck_preset(0, "snake")
    assert not s.pending


def test_legacy_swatches_do_not_change_another_deck_or_module():
    mx = DeckMixer(MODEL, deck_presets=["deep", "deep"])
    old = mx.decks[1].triggers["swell"].color
    mx.surface.assign(0, 0, "#010203")
    assert mx.decks[1].triggers["swell"].color == old
    assert mx.decks[0].triggers["swell"].color == (1, 2, 3)


def test_hsb_feedback_only_sends_changed_values_and_midi_ignores_unknown_notes():
    cells = [("test", (255, 0, 0), False)] * 16
    cache = {}
    msgs = list(feedback(cells, cache))
    assert len(msgs) == 48
    assert [(m.channel, m.velocity) for m in msgs[:3]] == [(0, 0), (1, 127), (2, 127)]
    assert not list(feedback(cells, cache))
    cells[0] = ("test", (0, 255, 0), False)
    assert len(list(feedback(cells, cache))) == 1
    assert list(feedback(cells, {}, True))[0].control == 16
    state = ControlState()
    midi = MidiInput(state)
    midi._handle(mido.Message("note_on", note=99))
    assert not any(state.buttons.values())
    midi._handle(mido.Message("note_on", note=17))
    assert state.focus_deck == 1
    midi._handle(mido.Message("note_on", note=0))
    midi._handle(mido.Message("note_off", note=0))
    assert [x[2] is None for x in state.gestures] == [False, True]


def test_midi_type_chord_survives_between_frames():
    mx = DeckMixer(MODEL, deck_presets=["snake"])
    s = ControlState()
    midi = MidiInput(s)
    for n, v in [(25, 127), (1, 127), (1, 0), (6, 127), (6, 0), (25, 0)]:
        midi._handle(mido.Message("note_on", note=n, velocity=v))
    s.dispatch(mx.surface)
    assert not s.buttons["TYPE"] and not mx.surface.page
    assert mx.surface.swatches(0)[1] == ("tail", (255, 210, 59))


@pytest.mark.parametrize("name", ["snake", "impulse", "cymatics", "countdown"])
def test_migrated_file_matches_builtin_and_browser_buffers(name):
    mx = DeckMixer(MODEL, deck_presets=[name])
    mx.volumes[0] = 1.0
    bridge = Bridge()
    assert bridge.load_code(bridge.preset_source(name), name)["ok"]
    before = mx.surface.cells()
    for i, (t, audio) in enumerate(trace()):
        if i in (2, 30, 60):
            mx.surface.press(0, i // 30)
            bridge.press(0, i // 30)
        if i in (10, 40, 70):
            mx.surface.release(0, i // 30)
            bridge.release(0, i // 30)
        b = bridge.feat
        b[:9] = [
            audio.level,
            audio.bass,
            audio.mid,
            audio.treble,
            audio.bass_l,
            audio.bass_r,
            audio.beat,
            bool(audio.events),
            1.0,
        ]
        b[9:17], b[17:25] = audio.buckets_l, audio.buckets_r
        b[25:121], b[121:] = audio.wave.T
        bridge.step(t, 1.0)
        mx.update(MODEL, t, audio)
        np.testing.assert_allclose(bridge.out, MODEL.colors, atol=1e-5)
    assert before != mx.surface.cells()
    assert not any(bridge.mixer.errors)


def test_all_builtins_still_load_in_bridge():
    bridge = Bridge()
    for name in presets.PRESET_ORDER:
        assert bridge.load(name)["ok"], name
        bridge.step(0.0)
        assert np.isfinite(bridge.out).all()


def test_consecutive_edits_restore_a_playable_deck():
    bridge = Bridge("snake")
    source = "API=1\ndef render(f, rgb):\n if f.t>2: raise ValueError('late')"
    for name in ("draft", "edit"):
        assert bridge.load_code(source, name)["ok"]
    bridge.step(3.0)
    assert bridge.preset == "snake"
    for name in ("draft", "edit"):
        assert bridge.load_code(source, name)["ok"]
        bridge.step(1.0)
    bridge.step(3.0)
    bridge.step(4.0)
    assert bridge.preset == "deep"
    assert np.isfinite(bridge.out).all()


@pytest.mark.parametrize("quarters, side", [(0, (0, 0, -1)), (1, (1, 0, 0)), (2, (0, 0, 1)), (3, (-1, 0, 0))])
def test_a_program_can_turn_its_best_side_to_the_crowd(quarters, side):
    from cube_dance.hardware.model import build_hardware_model
    from cube_dance.visuals.engine.mixer import DeckMixer

    model = build_hardware_model()
    code = f"API = 1\nCROWD_TURN = {quarters}\ndef render(f, rgb):\n    rgb[(f.cube.normals[:, 2] < -.5) & (f.cube.xyz[:, 2] < -1.2)] = 1\n"
    mixer = DeckMixer(model)
    mixer.load_code(0, code, "back")
    mixer.volumes = [1, 0, 0, 0]
    quiet = Features(buckets_l=np.zeros(8), buckets_r=np.zeros(8), events=[], wave=np.zeros((96, 2), np.float32))
    for i in range(3):
        mixer.update(model, i / 60, quiet)
    lit = model.colors.max(axis=1) > 0.3
    outside = (np.asarray(model.normal) @ side > 0.5) & (model.positions @ side > 1.2)
    assert outside.sum() > 1000 and lit[outside].mean() > 0.97
    assert lit[~outside].mean() < 0.05
