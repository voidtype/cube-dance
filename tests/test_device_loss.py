"""Unplugging the controller or minimising the window must not break a running show."""

import threading
import time

import mido
import numpy as np
import sounddevice as sd

from cube_dance.audio.mix import DeckMix, MixSource, Player
from cube_dance.audio.file import AudioFile
from cube_dance.control.midi import MidiInput
from cube_dance.control.state import ControlState
from cube_dance.render.virtual_f1 import VirtualF1


class Unplugged:
    def iter_pending(self):
        raise OSError("device gone")

    def close(self):
        raise OSError("device gone")


class Working:
    def iter_pending(self):
        return [mido.Message("control_change", control=0, value=127)]

    def close(self):
        pass


def test_controller_comes_back_after_being_unplugged(monkeypatch):
    ports = [Unplugged(), Working()]
    monkeypatch.setattr(mido, "get_input_names", lambda: ["Traktor Kontrol F1 0"])
    monkeypatch.setattr(mido, "get_output_names", lambda: [])
    monkeypatch.setattr(mido, "open_input", lambda name: ports.pop(0) if len(ports) > 1 else ports[0])
    state = ControlState()
    state.knobs[0] = 0.0
    midi = MidiInput(state)
    midi.start()
    try:
        end = time.monotonic() + 5
        while state.knobs[0] != 1.0 and time.monotonic() < end:
            time.sleep(0.02)
        assert state.knobs[0] == 1.0
        assert midi.active
    finally:
        midi.close()


def test_panel_skips_drawing_while_minimised():
    # No GL objects exist here, so any attempt to draw would raise.
    panel = VirtualF1.__new__(VirtualF1)
    panel.render(0, 0, ControlState())
    panel.render(160, 0, ControlState())


class FakeOutput:
    """Calls back like a device until it is unplugged, then goes quiet without an error."""

    opened = []

    def __init__(self, callback, **kwargs):
        self.callback, self.active, self.plugged = callback, True, True
        self.closed = False
        self.opened.append(self)

    def start(self):
        def pump():
            while self.plugged and self.active:
                self.callback(np.zeros((512, 2), "f4"), 512, None, sd.CallbackFlags())
                time.sleep(0.005)

        threading.Thread(target=pump, daemon=True).start()

    def abort(self):
        self.active = False
        raise sd.PortAudioError("unplugged")

    def stop(self):
        self.active = False

    def close(self):
        self.active = False
        self.closed = True


def wait_for(check, seconds=6):
    end = time.monotonic() + seconds
    while not check() and time.monotonic() < end:
        time.sleep(0.02)
    return check()


def test_mix_keeps_time_and_reopens_after_the_output_is_unplugged(monkeypatch):
    FakeOutput.opened = []
    monkeypatch.setattr(sd, "OutputStream", FakeOutput)
    monkeypatch.setattr(sd, "_terminate", lambda: None)
    monkeypatch.setattr(sd, "_initialize", lambda: None)
    tone = AudioFile(np.zeros((48000, 2), "f4"), 48000)
    mix = DeckMix(Player(tone, "a", True), Player(tone, "b"))
    source = MixSource(mix)
    source.start()
    try:
        assert wait_for(lambda: mix.active and mix.frames > 0)
        FakeOutput.opened[0].plugged = False
        assert wait_for(lambda: mix.error)
        source.update(0.0)
        before = source.position
        source.update(0.5)
        assert abs(source.position - before - 0.5) < 0.01
        assert wait_for(lambda: mix.active and mix.error is None)
        assert len(FakeOutput.opened) == 2
        assert FakeOutput.opened[0].closed  # even though abort() failed
        frames = mix.frames
        assert wait_for(lambda: mix.frames > frames)
    finally:
        mix.close()


def test_closing_while_the_output_opens_frees_it(monkeypatch):
    opening, carry_on = threading.Event(), threading.Event()

    class SlowOutput(FakeOutput):
        def start(self):
            opening.set()
            carry_on.wait(5)

    FakeOutput.opened = []
    monkeypatch.setattr(sd, "OutputStream", SlowOutput)
    tone = AudioFile(np.zeros((48000, 2), "f4"), 48000)
    mix = DeckMix(Player(tone, "a", True), Player(tone, "b"))
    mix.start()
    assert opening.wait(5)
    mix.close()
    carry_on.set()
    assert wait_for(lambda: FakeOutput.opened[0].closed)
    assert not mix.active and len(FakeOutput.opened) == 1
