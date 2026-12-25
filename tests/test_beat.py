"""The beat clock: the deck leads, the sound confirms, and either can go missing."""
import numpy as np
import pytest

from cube_dance.audio import AudioFile, AudioSource
from cube_dance.audio.beat import BeatClock

SR = 44100


def track(bpm, seconds, offbeat=0.0):
    """Kicks on the beat, hats between, and optionally a loud bass on the offbeat."""
    x = np.zeros(int(seconds * SR), np.float32)
    t = np.arange(int(0.12 * SR)) / SR
    kick = 0.8 * np.sin(2 * np.pi * (48 * t + 6 * (1 - np.exp(-t / 0.02)))) * np.exp(-t / 0.05)
    hat = 0.15 * np.random.default_rng(1).standard_normal(len(t)) * np.exp(-t / 0.01)
    bass = np.sin(2 * np.pi * 55 * t) * np.exp(-t / 0.08) + 0.3 * np.sign(np.sin(2 * np.pi * 220 * t)) * np.exp(-t / 0.03)
    for beat in np.arange(0, seconds - 1, 60 / bpm):
        for at, sound in ((beat, kick), (beat + 30 / bpm, hat + offbeat * bass)):
            i = int(at * SR)
            x[i:i + len(sound)] += sound
    return x


def follow(x, deck=None, frames=1 / 60):
    """Return (time, phase, bpm, hit) for each frame. ``deck(t)`` is what LINK says then."""
    clock, out, end = BeatClock(SR), [], 0
    while end + frames * SR < len(x):
        new = int(frames * SR)
        end += new
        window = x[max(0, end - 2048):end]
        window = np.pad(window, (2048 - len(window), 0))[:, None]
        clock.process(window, new, deck(end / SR) if deck else None)
        out.append((end / SR, clock.phase, clock.bpm, clock.hit))
    return clock, np.array(out, float)


def off(out, bpm, after):
    """How far from the true beat, in beats, for each frame after a while."""
    out = out[out[:, 0] > after]
    return np.abs((out[:, 1] - out[:, 0] * bpm / 60 + 0.5) % 1 - 0.5)


def says(bpm, times=1.0, ahead=0.03):
    return lambda t: (bpm * times, (t + ahead) * bpm * times / 60 % 1)


@pytest.mark.parametrize("bpm", [100, 128, 150])
def test_follows_a_beat_in_the_sound_alone(bpm):
    clock, out = follow(track(bpm, 16))
    assert clock.bpm == pytest.approx(bpm, rel=0.01)
    assert off(out, bpm, 8).max() < 0.12
    beats = out[(out[:, 3] > 0) & (out[:, 0] > 8)][:, 0]
    assert np.abs(np.diff(beats) * bpm / 60 - 1).max() < 0.15  # none missed, none twice


@pytest.mark.parametrize("times, used", [(1, 1), (0.5, 2), (2, 0.5)])
def test_puts_half_and_double_deck_tempos_right(times, used):
    clock, out = follow(track(128, 14), says(128, times))
    assert clock.bpm == pytest.approx(128, rel=0.005) and clock.multiple == used
    assert off(out, 128, 6).max() < 0.12


def test_deck_settles_a_loud_offbeat():
    x = track(138, 16, offbeat=1.5)
    assert off(follow(x, says(138))[1], 138, 4).max() < 0.12


def test_deck_carries_the_beat_through_a_breakdown_and_sound_through_a_lost_deck():
    x = track(128, 30)
    x[10 * SR:20 * SR] = 0.01 * np.sin(2 * np.pi * 330 * np.arange(10 * SR) / SR)
    _, out = follow(x, says(128))
    assert off(out, 128, 5).max() < 0.12
    assert out[(out[:, 0] > 10) & (out[:, 0] < 20)][:, 3].sum() == pytest.approx(21, abs=1)
    link = says(128)
    assert off(follow(track(128, 24, 1.5), lambda t: link(t) if t < 10 else None)[1], 128, 5).max() < 0.15


def test_pitch_fader_is_followed_at_once():
    """The deck slides from 125 to 131 BPM. The clock keeps up all the way."""
    seconds = 24
    t = np.arange(seconds * SR) / SR
    bpm = 125 + 6 * np.clip((t - 8) / 6, 0, 1)
    beats = np.cumsum(bpm) / 60 / SR
    source = track(120, seconds * 1.2)
    x = np.interp(beats * 60 / 120 * SR, np.arange(len(source)), source).astype(np.float32)
    at = lambda s: min(len(t) - 1, int(s * SR))
    _, out = follow(x, lambda s: (bpm[at(s)], beats[at(s + 0.03)] % 1))
    out = out[out[:, 0] > 5]
    truth = np.array([beats[at(s)] for s in out[:, 0]])
    assert np.abs((out[:, 1] - truth + 0.5) % 1 - 0.5).max() < 0.12
    assert out[-1, 2] == pytest.approx(131, rel=0.005)


def test_ignores_a_deck_that_is_not_what_we_hear():
    clock, out = follow(track(128, 22), says(150))
    assert clock.multiple is None and clock.bpm == pytest.approx(128, rel=0.01)
    assert off(out, 128, 16).max() < 0.12


def test_measures_how_late_the_sound_is():
    clock, out = follow(track(128, 40), says(128, ahead=0.09))  # it takes its time, once a night
    assert clock.lag == pytest.approx(0.09, abs=0.015)
    assert off(out, 128, 32).max() < 0.08


def test_slow_and_uneven_frames_do_not_lose_the_beat():
    for frames in (1 / 30, 1 / 120):
        assert off(follow(track(128, 14), says(128), frames)[1], 128, 6).max() < 0.15


def test_deck_cannot_run_the_lights_in_silence():
    source = AudioSource(AudioFile(np.zeros((SR * 6, 2), np.float32), SR), mute=True)
    source.start()
    asked = []
    for _ in range(300):
        source.update(1 / 60)
        frame = source.visual_frame(1 / 60, tempo=lambda: asked.append(1) or (128.0, 0.0))[1]
        assert not frame.beat_hit and frame.beat_confidence == 0
    assert not asked


def test_source_reports_the_beat():
    x = track(126, 14)
    source = AudioSource(AudioFile(np.column_stack((x, x)), SR), mute=True)
    source.start()
    hits = 0
    for _ in range(12 * 60):
        source.update(1 / 60)
        t, frame = source.visual_frame(1 / 60, tempo=lambda: says(126)(source.position))
        hits += frame.beat_hit and t > 4
    assert frame.bpm == pytest.approx(126, rel=0.005) and frame.beat_confidence > 0.6
    assert hits == pytest.approx(8 * 126 / 60, abs=1)


def test_deck_settles_a_fast_plain_beat():
    """By ear alone 174 can pass for 116. With the deck, or its half-time tag, it can't."""
    for times in (1, 0.5):
        clock, out = follow(track(174, 14), says(174, times))
        assert clock.bpm == pytest.approx(174, rel=0.005) and off(out, 174, 6).max() < 0.15


def test_beat_stops_soon_after_the_sound_does_and_keeps_its_place():
    x = track(120, 16)
    x[int(9.98 * SR):int(11.2 * SR)] = 0  # shorter than the two seconds a pause may last
    source = AudioSource(AudioFile(np.column_stack((x, x)), SR), mute=True)
    source.start()
    asked, hits = [], []
    for _ in range(15 * 60):
        source.update(1 / 60)
        frame = source.visual_frame(1 / 60, tempo=lambda: asked.append(source.position) or says(120)(source.position))[1]
        if 10.4 < source.position < 11.2:
            assert not frame.beat_hit and frame.beat_confidence == 0
        elif frame.beat_hit:
            hits.append(source.position)
    assert not [t for t in asked if 10.4 < t < 11.2]
    back = [t for t in hits if t > 11.2]
    assert back[0] < 11.6 and all(abs((t * 2 + 0.5) % 1 - 0.5) < 0.12 for t in back)


@pytest.mark.parametrize("tag, pitch", [(174, 1.1), (174, 0.84), (110, 0.8), (87, 1.12), (128, 1.16)])
def test_pitching_a_track_never_changes_between_normal_half_and_double(tag, pitch):
    """174 pushed past 190 used to fall to half speed, and 110 slowed to 88 used to double."""
    tempo, seconds = tag * pitch, 14
    clock, out = follow(track(tempo, seconds), lambda t: (tempo, (t + 0.03) * tempo / 60 % 1, tag))
    expected = tempo * (2 if tag == 87 else 1)
    assert clock.bpm == pytest.approx(expected, rel=0.005)
    assert off(out, expected, 6).max() < 0.14


def test_a_big_fader_ride_stays_on_the_beat():
    seconds = 30
    t = np.arange(seconds * SR) / SR
    bpm = 174 * (1 + 0.12 * np.sin(2 * np.pi * t / 25))
    beats = np.cumsum(bpm) / 60 / SR
    source = track(120, seconds * 1.8)
    x = np.interp(beats / 2 * SR, np.arange(len(source)), source).astype(np.float32)
    at = lambda s: min(len(t) - 1, int(s * SR))
    for tag in ((174.0,), ()):  # Beat Link Trigger can't tell us the track's own BPM
        _, out = follow(x, lambda s: (bpm[at(s)], beats[at(s + 0.03)] % 1, *tag))
        out = out[out[:, 0] > 5]
        truth = np.array([beats[at(s)] for s in out[:, 0]])
        assert np.abs((out[:, 1] - truth + 0.5) % 1 - 0.5).max() < 0.14
