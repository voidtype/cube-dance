"""Exercise device loss without access to a microphone or speakers."""
import threading
import time

import numpy as np
import pytest
import sounddevice as sd

from cube_dance.audio import AudioFile, AudioSource, LiveAudioInput, device


def until(check):
    end = time.monotonic() + 3
    while not check():
        assert time.monotonic() < end, "device transition timed out"
        time.sleep(.002)


class Handle:
    def __init__(self, callback, **options):
        self.callback = callback
        self.options = options
        self.active = False
        self.closed = False

    def start(self):
        self.active = True

    def block(self, n=48, value=0.):
        block = np.full((n, self.options["channels"]), value, np.float32)
        self.callback(block, n, None, sd.CallbackFlags())
        return block

    def abort(self):
        self.active = False
        raise OSError("USB was removed")

    def close(self):
        self.closed = True


@pytest.fixture
def opened(monkeypatch):
    handles = []

    def factory(**options):
        stream = Handle(**options)
        handles.append(stream)
        return stream

    monkeypatch.setattr(sd, "InputStream", factory)
    monkeypatch.setattr(sd, "OutputStream", factory)
    monkeypatch.setattr(sd, "_initialize", lambda: None)
    monkeypatch.setattr(sd, "_terminate", lambda: None)
    monkeypatch.setattr(device, "POLL", .005)
    monkeypatch.setattr(device, "RETRY", .06)
    monkeypatch.setattr(device, "TIMEOUT", .12)
    return handles


def test_file_clock_changes_hands_at_callback_and_rejects_late_audio(opened):
    raw = np.arange(48000, dtype=np.float32)[:, None] / 48000
    source = AudioSource(AudioFile(raw, 48000), loop=True)
    source.start()
    try:
        until(lambda: opened and opened[0].active)
        source.update(.25)
        first = opened[0]
        np.testing.assert_array_equal(first.block(), raw[12000:12048])
        source.update(.4)
        assert source.position == .251
        # Simulate a dead callback with stream.active still true.
        until(lambda: first.closed)
        assert source.error
        source.update(.5)
        assert source.position == .751
        until(lambda: len(opened) == 2 and opened[1].active)
        assert not first.block(value=1).any()
        np.testing.assert_array_equal(opened[1].block(), raw[36048:36096])
        assert source.position == .752 and not source.error
        source.pause()
        assert not opened[1].block(value=1).any()
        assert source.position == .752
        source.seek(.9995)
        source.play()
        np.testing.assert_array_equal(opened[1].block(), np.concatenate((raw[-24:], raw[:24])))
    finally:
        source.close()
    assert all(s.closed for s in opened)


def test_input_disconnect_clears_stale_beat_and_recovers_by_name_after_renumber(opened, monkeypatch):
    devices = [dict(name=name, hostapi=0, max_input_channels=1) for name in ("desk", "other")]
    monkeypatch.setattr(sd, "query_devices", lambda index=None, kind=None: devices if index is None else devices[index])
    live = LiveAudioInput(sr=48000, device=0, request_channels=1)
    source = AudioSource(live)
    live.start_record()
    source.start()
    try:
        until(lambda: opened and opened[0].active)
        first = opened[0]
        first.block(480, .5)
        assert live.active and source.features(.01).level > 0
        old = source.events
        devices.reverse()
        first.active = False
        until(lambda: first.closed)
        assert not live.active and live.error
        source.update(.1)
        feats = source.features(.1)
        assert feats.level == feats.beat_confidence == 0 and not feats.events
        assert source.events is not old
        until(lambda: len(opened) == 2 and opened[1].active)
        assert opened[1].options["device"] == 1
        first.block(480, 1)
        assert not live.window_at(0, 480).any()
        opened[1].block(480, .2)
        assert live.active and live.error is None
        assert source.features(.1).level > 0
        assert source.events.t == pytest.approx(.01)
        assert live.capture_time == pytest.approx(.12)
        recorded = live.stop_record()
        assert recorded.shape == (5760, 2)
        assert not recorded[480:-480].any()
    finally:
        source.close()


def test_missing_input_then_stereo_failure_falls_back_to_mono(opened, monkeypatch):
    original = sd.InputStream
    available = threading.Event()
    def create(**options):
        if not available.is_set() or options["channels"] == 2:
            raise OSError("input unavailable")
        return original(**options)

    monkeypatch.setattr(sd, "InputStream", create)
    live = LiveAudioInput(sr=48000, device="USB")
    live.start()
    live.start()
    try:
        until(lambda: live.error)
        available.set()
        until(lambda: opened and opened[0].active)
        opened[0].block(value=.25)
        assert live.active and live.input_channels == 1
        assert opened[0].options["device"] == "USB"
        assert not live.error
        np.testing.assert_array_equal(live.window_at(0, 48), np.full((48, 2), .25))
    finally:
        live.close()
    assert len(opened) == 1 and opened[0].closed


def test_close_during_pending_start_releases_handle_without_retry(opened, monkeypatch):
    entered, resume = threading.Event(), threading.Event()
    def slow_start(self):
        entered.set()
        resume.wait(2)
        self.block(value=1)
    monkeypatch.setattr(Handle, "start", slow_start)
    live = LiveAudioInput(sr=48000)
    live.start()
    assert entered.wait(2)
    threading.Timer(.05, resume.set).start()
    live.close()
    assert not live.active and not live.window_at(0, 48).any()
    assert len(opened) == 1 and opened[0].closed
    assert not live._device._thread.is_alive()


def test_output_retry_after_failed_start_and_end_of_track(opened, monkeypatch):
    first_attempt = threading.Event()
    def start(self):
        if not first_attempt.is_set():
            first_attempt.set()
            raise OSError("output unavailable")
        self.active = True
    monkeypatch.setattr(Handle, "start", start)
    source = AudioSource(AudioFile(np.full((96, 1), .25, np.float32), 48000))
    source.start()
    try:
        until(lambda: source.error)
        assert opened[0].closed
        until(lambda: len(opened) == 2 and opened[1].active)
        block = opened[1].block(128)
        assert np.all(block[:96] == .25) and not block[96:].any()
        assert source.finished and not source.playing and not source.error
        assert not opened[1].block().any()
        source.play()
        assert np.all(opened[1].block() == .25)
    finally:
        source.close()
