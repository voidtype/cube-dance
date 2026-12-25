"""The real F1 over USB: what it sends, what it shows, and being unplugged."""

import sys
import time
import types

import numpy as np

from cube_dance.control.f1_usb import F1Usb, lights
from cube_dance.control.state import BUTTONS, ControlState
from cube_dance.render.virtual_f1 import VirtualF1, _font


def report(pads=0, buttons=0, encoder=0, analog=(2048,) * 4 + (0,) * 4):
    """``pads`` and ``buttons`` as the F1 sends them, first pad and SHIFT in the top bit."""
    return (bytes([1]) + pads.to_bytes(2, "big") + buttons.to_bytes(2, "big") + bytes([encoder])
            + b"".join(v.to_bytes(2, "little") for v in analog))


def make():
    state = ControlState()
    f1 = F1Usb(state)
    f1._report(report())
    return state, f1


def test_plugging_it_in_moves_nothing():
    state = ControlState()
    F1Usb(state)._report(report(encoder=200, analog=(4095, 0, 100, 2048, 0, 4095, 4095, 4095)))
    assert state.faders == [0.85, 0.0, 0.0, 0.0] and state.focus_deck == 0 and state.p == 0
    assert state.knobs[0] == 1.0 and state.knobs[1] == 0.0 and state.knobs_found


def test_pads_run_left_to_right_from_the_top():
    state, f1 = make()
    for n in range(16):
        f1._report(report(pads=0x8000 >> n))
        f1._report(report())
    pressed = [(c, r) for c, r, value, *_ in state.gestures if value is not None]
    assert pressed == [(n % 4, n // 4) for n in range(16)]
    assert len(state.gestures) == 32  # each was let go as well


def test_a_button_held_from_before_we_connected_counts_as_pressed():
    state = ControlState()
    F1Usb(state)._report(report(buttons=0x0004))
    assert state.buttons["QUANT"]


def test_each_button_does_only_its_own_job():
    bits = dict(zip(BUTTONS, (0x0008, 0x0004, 0x0002, 0x8000, 0x4000, 0x2000, 0x1000, 0x0800)))
    for name, bit in bits.items():
        state, f1 = make()
        f1._report(report(buttons=bit))
        f1._report(report(buttons=bit, encoder=0))
        f1._report(report())
        assert [b for b in BUTTONS if state.buttons[b]] == [name]
    for deck in range(4):
        state, f1 = make()
        state.focus_deck = 3 - deck
        f1._report(report(buttons=0x80 >> deck))
        assert state.focus_deck == deck and not any(state.buttons.values())


def test_encoder_counts_past_its_end_both_ways():
    state, f1 = make()
    f1._report(report(encoder=255))
    assert state.p == 99
    f1._report(report(encoder=2))
    assert state.p == 2


def test_faders_reach_both_ends_and_ignore_a_wobble():
    state, f1 = make()
    rest = (2048,) * 4
    f1._report(report(analog=rest + (0, 0, 4090, 0)))
    assert state.faders[2] == 1.0 and state.focus_deck == 2
    f1._report(report(analog=rest + (0, 0, 2000, 0)))
    held = state.faders[2]
    f1._report(report(analog=rest + (6, 0, 2009, 0)))  # both just trembling
    assert state.faders[2] == held and state.focus_deck == 2
    f1._report(report(analog=rest + (0, 0, 3, 0)))
    assert state.faders[2] == 0.0


def test_slow_moves_still_arrive():
    state, f1 = make()
    for v in range(2048, 2448, 5):
        f1._report(report(analog=(v, 2048, 2048, 2048, 0, 0, 0, 0)))
    assert abs(state.knobs[0] - 2443 / 4095) < 0.005


def test_nonsense_reports_are_ignored():
    state, f1 = make()
    for bad in (b"", b"\x01\x02", bytes([0xF0]) + bytes(21)):
        f1._report(bad)
    assert not state.gestures


def test_lights():
    state = ControlState(p=47, focus_deck=1)
    state.buttons["SYNC"] = True
    cells = [("", (0, 0, 0), False)] * 16
    cells[1] = ("fire", (255, 100, 10), True)
    out = lights(cells, state)
    assert len(out) == 81 and out[0] == 0x80 and max(out[1:]) <= 127
    assert out[28:31] == bytes([5, 127, 50])  # blue, red, green
    assert out[24] == 127 and out[23] == 12
    assert out[77] == out[78] == 127 and out[79] == out[73] == 12
    # 4 on the left (b c f g) and 7 on the right (a b c)
    assert {i for i in range(1, 17) if out[i]} == {12, 11, 14, 10, 5, 4, 3}
    assert len(lights(None, state)) == 81  # before the first frame


class Device:
    plugged = True
    written = []

    def open(self, vendor, product):
        self.queue = [report(), report(pads=0x8000)]

    def read(self, size, timeout=0):
        if not Device.plugged:
            raise OSError("read error")
        if self.queue:
            return list(self.queue.pop(0))
        if timeout <= 0:  # the real one waits here until somebody touches it
            while Device.plugged:
                time.sleep(0.01)
            raise OSError("read error")
        time.sleep(timeout / 1000)
        return []

    def write(self, data):
        Device.written.append(data)
        return len(data)

    def close(self):
        pass


def until(check, seconds=6):
    end = time.monotonic() + seconds
    while not check() and time.monotonic() < end:
        time.sleep(0.02)
    return check()


def test_lights_keep_following_after_a_touch(monkeypatch):
    monkeypatch.setitem(sys.modules, "hid", types.SimpleNamespace(device=Device, enumerate=lambda v, p: [{}]))
    monkeypatch.setattr(Device, "plugged", True)
    monkeypatch.setattr(Device, "written", [])
    state = ControlState()
    f1 = F1Usb(state)
    f1.start()
    try:
        assert until(lambda: len(state.gestures) == 1)
        for number, deck in ((11, 2), (88, 3)):
            state.p, state.focus_deck = number, deck
            f1.display([("", (number, 0, 0), False)] * 16)
            want = lights(f1._cells, state)
            assert until(lambda: Device.written[-1:] == [want], 1)
    finally:
        f1.close()


def test_a_held_button_lights():
    assert lights(None, ControlState(), ["BROWSE"])[17] == 127
    assert lights(None, ControlState())[17] == 12


def test_unplug_lets_go_and_it_comes_back(monkeypatch):
    fake = types.SimpleNamespace(device=Device, enumerate=lambda v, p: [{}] if Device.plugged else [])
    monkeypatch.setitem(sys.modules, "hid", fake)
    monkeypatch.setattr(Device, "plugged", True)
    monkeypatch.setattr(Device, "written", [])
    state = ControlState()
    f1 = F1Usb(state)
    f1.start()
    try:
        assert until(lambda: len(state.gestures) == 1 and Device.written) and f1.active
        Device.plugged = False
        assert until(lambda: len(state.gestures) == 2) and state.gestures[1][2] is None
        assert until(lambda: not f1.active)
        Device.plugged = True
        assert until(lambda: f1.active and len(state.gestures) == 3)
    finally:
        f1.close()
    assert until(lambda: not any(Device.written[-1][1:]), 1)  # dark when the app closes


def test_browse_moves_the_needles_on_screen():
    panel = VirtualF1.__new__(VirtualF1)
    panel.cells, panel._font, panel._small = None, _font(15), _font(11)
    panel._layout()
    state = ControlState(knobs=[0.0] * 4)  # where the real knobs were left

    def draw(settings, engaged):
        return panel._image(state, knob_labels=["a"] * 4, knob_targets=settings, knob_engaged=[engaged] * 4)

    turned, reset = draw([0.0] * 4, True), draw([0.7] * 4, False)
    x, y, r = panel.knobs[0]
    angle = 0.4 * 2.3  # a needle at 0.7
    tip = (round(x + 0.6 * r * np.sin(angle)), round(y - 0.6 * r * np.cos(angle)))
    assert turned.getpixel(tip) != reset.getpixel(tip)
