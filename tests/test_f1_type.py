"""The virtual controller uses the same momentary TYPE gesture as MIDI."""
from cube_dance.control.state import ControlState
from cube_dance.render.virtual_f1 import VirtualF1


def test_type_tap_hold_and_drag(monkeypatch):
    # Exercise input coordinates without requiring a GPU or opening a window.
    f1 = VirtualF1.__new__(VirtualF1)
    f1._layout()
    f1._rect = (0, 0, 360, 880)
    f1._scale = 1
    f1._drag = f1._pad_down = None
    state = ControlState()
    now = 0
    monkeypatch.setattr("cube_dance.render.virtual_f1.time.monotonic", lambda: now)
    f1.on_press(275, 33, state)
    assert not state.colour_page
    f1.on_press(175, 438, state)
    assert state.colour_page
    f1.on_release(state)
    assert state.buttons["TYPE"] and not state.colour_page
    f1.on_press(175, 438, state)
    now += 1
    f1.on_release(state)
    assert state.buttons["TYPE"] and not state.colour_page
    f1.on_press(175, 438, state)
    f1.on_drag(230, 680, state)
    f1.on_release(state)
    assert state.buttons["TYPE"] and not state.colour_page
    assert list(state.gestures) == [(2, 2, 1.0, True, 0), (2, 2, None, True, 0)]
