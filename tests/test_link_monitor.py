"""The simulator sends the audible mix through the regular live audio path."""

from dataclasses import replace
from threading import Event
from queue import Queue

import numpy as np

from cube_dance.audio.live import LiveAudioInput
from cube_dance.audio.source import AudioSource
from tools.prolink_lab import monitor
from tools.prolink_lab.playback import BLOCK, GAIN, Mixer, Transport, decode

SR = 48000
DECK = Transport(1, 101, True, True, True, 1, 0, 0, 1)


def samples():
    data = np.arange(SR * 3, dtype=np.float32) / (SR * 3)
    return np.column_stack((data, -data))


def test_transport_reports_player_time_and_age():
    deck = {"name": "LUMI-SIM-1", "is-playing": True, "is-on-air": True,
            "time-played": {"raw-milliseconds": 123}, "pitch-multiplier": 1.02, "track": {"id": 101},
            "position-age-ms": 10, "position-packets": 42, "is-tempo-master": True}
    players = {"1": deck, "2": {**deck, "is-on-air": False}, "3": {**deck, "is-playing": False},
               "4": {**deck, "name": "CDJ"}, "5": {**deck, "track": {"id": 88}}}
    result = decode(players, {101}, 1)
    assert list(result) == [1, 2, 3]
    assert result[1] == replace(DECK, speed=1.02, position=.123, stamp=.99, sequence=42)


def test_stale_burst_and_polling_gap_do_not_repeat_or_skip_a_sample():
    data = samples()
    mixer = Mixer({101: data}, SR)
    out = np.empty((BLOCK, 2), np.float32)
    for i in range(180):
        t = i * BLOCK / SR
        # Positions are jittery, a burst reports an old beat, then a network gap.
        if not 110 <= i < 155 and i % 2 == 0:
            pos = 0 if i == 94 else t + np.sin(i) * .014
            mixer.targets = {1: replace(DECK, position=pos, stamp=t, sequence=i)}
        mixer.mix(out, t)
        if i:
            np.testing.assert_array_equal(out, data[i*BLOCK:(i+1)*BLOCK] * GAIN)
    assert mixer.seeks == 0
    # A prolonged network outage must not gate a live mix or rewind it.
    for i in range(180, 285):
        t = i * BLOCK / SR
        mixer.update({}, t)
        mixer.mix(out, t)
        expected = data[i*BLOCK:(i+1)*BLOCK] * GAIN
        np.testing.assert_array_equal(out[:len(expected)], expected)
        assert not out[len(expected):].any()  # silence only after the last sample
    assert mixer.seeks == 0


def test_seek_requires_two_consistent_packets_and_pitch_is_continuous():
    mixer = Mixer({101: samples()}, SR)
    out = np.empty((BLOCK, 2), np.float32)
    mixer.targets = {1: DECK}
    mixer.mix(out, 0)
    for i in (1, 2):
        mixer.targets = {1: replace(DECK, position=1, stamp=.01, sequence=2)}
        mixer.mix(out, .01 * i)
    assert mixer.seeks == 0
    mixer.targets = {1: replace(DECK, position=1.02, stamp=.03, sequence=3, speed=1.25)}
    mixer.mix(out, .03)
    assert mixer.seeks == 1
    assert mixer.cursors[1][1] == round(SR * 1.02) + BLOCK * 1.25


def test_playing_off_air_and_paused_are_silent():
    mixer = Mixer({101: samples()}, SR)
    out = np.empty((BLOCK, 2), np.float32)
    for deck in [replace(DECK, on_air=False), replace(DECK, playing=False)]:
        mixer.targets = {1: deck}
        mixer.mix(out, .05)
        assert not out.any()


def test_stream_is_identical_at_live_input_without_track_data(monkeypatch):
    audio = monitor.DeckMonitor.__new__(monitor.DeckMonitor)
    LiveAudioInput.__init__(audio, sr=SR)
    audio._stop, audio._blocks = Event(), Queue()
    out = np.empty((BLOCK, 2), np.float32)
    mixer = Mixer({101: samples()}, SR)
    mixer.targets = {1: DECK}
    audio.start_record()
    pcm = []
    for i in range(8):
        when = .4 + i * BLOCK / SR
        mixer.mix(out, when)
        pcm.append(out.copy())
        audio._blocks.put((when, out.tobytes(), (0, 0, 0)))
    original = audio._write
    def write(block):
        original(block)
        if audio._blocks.empty():
            audio._stop.set()
    audio._write = write
    monkeypatch.setattr(monitor.time, "monotonic", lambda: .5)
    audio._receive()
    expected = np.concatenate(pcm)
    np.testing.assert_array_equal(audio.window_at(0, len(expected)), expected)
    np.testing.assert_array_equal(audio.stop_record(), expected)
    source = AudioSource(audio)
    features = source.features(1/60)
    assert features.level > 0
    assert abs(source.events.t - len(expected) / SR) < 1e-6
    assert not audio.stats[0]


def test_empty_poll_holds_audio_but_explicit_stop_is_immediate():
    mixer = Mixer({101: samples()}, SR)
    mixer.targets = {1: DECK}
    mixer.update({}, .2)
    assert mixer.targets == {1: DECK}
    mixer.update({"1": {"name": "LUMI-SIM-1", "is-track-loaded": False}}, .21)
    assert not mixer.targets


def test_dual_deck_mix_and_master_switch():
    data = samples()
    mixer = Mixer({101: data, 102: -data}, SR)
    two = replace(DECK, number=2, key=102, master=False)
    mixer.targets = {1: DECK, 2: two}
    out = np.empty((BLOCK, 2), np.float32)
    mixer.mix(out, 0)
    assert not out.any()
    mixer.targets = {1: replace(DECK, on_air=False), 2: replace(two, master=True)}
    mixer.mix(out, BLOCK / SR)
    np.testing.assert_array_equal(out, -data[BLOCK:2*BLOCK] * GAIN)


def test_rehearsal_effects_only_see_the_external_input():
    feed = LiveAudioInput(sr=SR, device="Yeti", request_channels=1)
    source = AudioSource(feed)
    assert source.features(.1).level == 0
    feed._write(np.full((2048, 1), .1, np.float32))
    features = source.features(.1)
    assert features.level > 0


def test_rehearsal_metadata_is_only_enabled_with_a_guest(monkeypatch):
    import pytest
    import sys
    from tools.prolink_lab import run

    monkeypatch.setattr(run, "launch", lambda stack, command, log: command)
    assert "--rekordbox" in run.start_receiver(None, "192.0.2.2", rekordbox=True)
    assert "--rekordbox" not in run.start_receiver(None, "192.0.2.2")
    assert "--rekordbox" not in run.start_receiver(None, rekordbox=True)
    monkeypatch.setattr(sys, "argv", ["run", "--live", "--rekordbox"])
    with pytest.raises(SystemExit) as exc:
        run.main()
    assert exc.value.code == 2
