"""LINK timing is advisory. The audio block defines each visual frame."""
import numpy as np
import pytest

from cube_dance.audio import AudioFile, AudioSource, LiveAudioInput


def test_capture_advancing_during_analysis_cannot_move_visual_timestamp(monkeypatch):
    feed = LiveAudioInput(sr=48000)
    source = AudioSource(feed)
    feed._write(np.full((960, 1), .1, np.float32), captured=True)
    original = source.processor.process

    def process(block, dt):
        # Reproduce the callback racing the render thread inside the FFT.
        feed._write(np.full((480, 1), .8, np.float32), captured=True)
        return original(block, dt)

    monkeypatch.setattr(source.processor, "process", process)
    stamp, features = source.visual_frame(.2)
    assert feed.capture_time == pytest.approx(.03)
    assert stamp == pytest.approx(.02)
    assert source.events.t == pytest.approx(stamp)
    assert features.wave.max() == pytest.approx(.1)
    assert source.visual_frame(.001)[0] == pytest.approx(.03)


def test_link_bursts_silence_and_device_loss_never_drive_a_hit():
    feed = LiveAudioInput(sr=48000)
    source = AudioSource(feed)
    source.playing = True  # inject buffers without opening a device
    calls = []

    def forecast():
        calls.append(object())
        return calls[-1]

    def frame():
        return source.visual_frame(.1, forecast=forecast)

    assert frame()[1].lookahead is None
    feed._write(np.full((1024, 1), .5, np.float32), captured=True)
    stamp, first = frame()
    assert first.lookahead is calls[0] and source.accept_deck_updates
    for _ in range(5):
        t, same = frame()
        assert t == stamp and same.beat == first.beat
        assert not source.accept_deck_updates
        assert not same.events and same.lookahead is first.lookahead
    feed._write(np.zeros((source.analyzer.win, 1), np.float32), captured=True)
    silent, quiet = frame()
    assert quiet.level == 0 and quiet.lookahead is None and not quiet.events
    assert not source.accept_deck_updates
    feed._lost("unplugged")
    source.update(.1)
    gap, lost = frame()
    assert gap == pytest.approx(silent + .1)
    assert lost.lookahead is None and not lost.events and not lost.beat_confidence
    assert not source.sound_live and not source.accept_deck_updates
    assert len(calls) == 1
    feed._write(np.full((480, 1), .1, np.float32), captured=True)
    resumed, fresh = frame()
    assert resumed == pytest.approx(gap + .01)
    assert fresh.lookahead is calls[1] and source.accept_deck_updates
    for _ in range(21):
        _, stalled = frame()
    assert stalled.lookahead is None and len(calls) == 2
    assert source.events.t == pytest.approx(.01)


def test_forecast_jumps_and_loss_leave_audio_identical():
    feeds = [LiveAudioInput(sr=48000) for _ in range(2)]
    plain, linked = (AudioSource(feed) for feed in feeds)
    plain.playing = linked.playing = True
    hits = 0
    for prediction in [None, 0., 90., .01, None, 1., 0., 0.] * 3:
        block = np.zeros((1024, 1), np.float32)
        block[512] = .7
        for feed in feeds:
            feed._write(block, captured=True)
        t, a = plain.visual_frame(.035)
        other_t, b = linked.visual_frame(.002, forecast=lambda: prediction)
        assert other_t == t
        assert (a.events, a.beat, a.beat_confidence) == (b.events, b.beat, b.beat_confidence)
        assert (a.level, a.bass, a.mid, a.treble) == (b.level, b.bass, b.mid, b.treble)
        np.testing.assert_array_equal(a.wave, b.wave)
        hits += len(a.events)
    assert hits


def test_file_pause_does_not_follow_a_moving_deck():
    source = AudioSource(AudioFile(np.full((4800, 2), .1, np.float32), 48000), mute=True)
    source.start()
    source.update(.05)
    assert source.visual_frame(.05, forecast=lambda: "hint")[1].lookahead == "hint"
    source.pause()
    source.update(.2)
    t, paused = source.visual_frame(.2, forecast=lambda: pytest.fail("polled during pause"))
    assert t == pytest.approx(.05) and paused.lookahead is None
