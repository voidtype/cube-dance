import numpy as np
import pytest

from cube_dance.audio.file import AudioFile
from cube_dance.audio.mix import DeckMix, MixSource, Player
from cube_dance.render.mixer import MixPanel


def make_mix():
    left = np.tile([.5, 0], (48000, 1))
    right = np.tile([0, .25], (44100, 1))
    return DeckMix(Player(AudioFile(left, 48000), "A", True), Player(AudioFile(right, 44100), "B"))


def render(mix, frames=512):
    block = np.empty((frames, 2), "f4")
    mix.render(block)
    return block


def test_devices_and_visuals_get_same_post_fader_mix():
    mix = make_mix()
    mix.start_record()
    a = render(mix)
    np.testing.assert_allclose(a[-1], [.5, 0])
    mix.control(1, "play")
    mix.control(0, "crossfade", .5)
    both = render(mix)
    np.testing.assert_allclose(both[-1], [.5, .25], rtol=1e-6)  # both full in the middle
    mix.control(0, "crossfade", 1.)
    mix.control(1, "level", .5)
    b = render(mix)
    np.testing.assert_allclose(b[-1], [0, .125])
    frame, window = mix.latest_window(1536)
    assert frame == 1536
    np.testing.assert_array_equal(window, np.vstack((a, both, b)))
    np.testing.assert_array_equal(mix.stop_record(), window)


def test_two_loud_songs_fit_without_distortion_and_come_back_up():
    sine = .9 * np.sin(np.arange(96000) * 2 * np.pi * 100 / 48000)[:, None]
    mix = DeckMix(*(Player(AudioFile(np.repeat(sine, 2, 1), 48000), n, True) for n in "AB"))
    alone = np.concatenate([render(mix) for _ in range(20)])
    assert np.abs(alone).max() == pytest.approx(.9, abs=.001)  # one song is left alone
    mix.control(0, "crossfade", .5)
    both = np.concatenate([render(mix) for _ in range(40)])[5120:]
    assert .85 < np.abs(both).max() <= 1.
    assert (np.abs(both) > .9999).mean() < .02  # turned down, not cut off flat
    assert np.sqrt((both ** 2).mean()) > .95 * np.sqrt((alone ** 2).mean())
    mix.control(0, "crossfade", 1.)
    for _ in range(100):
        last = render(mix)
    assert mix.limit == 1. and np.abs(last).max() == pytest.approx(.9, abs=.001)


def test_transport_preserves_time_across_rates_loops_and_cue():
    mix = make_mix()
    mix.control(1, "play")
    mix.control(1, "tempo", 1.)
    render(mix, 4800)
    a, b = mix.decks
    assert a.fraction == pytest.approx(.1)
    assert b.fraction == pytest.approx(.112)
    mix.control(0, "play")
    mix.control(1, "seek", .95)
    render(mix, 4800)
    assert a.fraction == pytest.approx(.1)
    assert b.fraction == pytest.approx(.062)
    mix.control(1, "cue")
    assert b.fraction == 0 and not b.playing
    assert not render(mix).any()


def test_silent_transport_runs_stereo_analysis_without_a_device():
    mix = make_mix()
    mix.decks[0] = Player(AudioFile(np.ones(48000)*.15, 48000), "Mono", True)
    source = MixSource(mix, mute=True)
    source.start()
    source.update(.1)
    assert source.position == pytest.approx(.1)
    features = source.features(.1)
    np.testing.assert_allclose(features.wave, .15, atol=1e-6)
    source.toggle()
    source.update(.1)
    assert mix.decks[0].fraction == pytest.approx(.1)
    source.toggle()
    source.restart()
    assert mix.decks[0].fraction == 0
    mix.control(0, "cut")
    assert np.max(abs(render(mix, 4096)[-10:])) < 1.e-5
    source.close()


def test_panel_drives_players_and_fader():
    mix = make_mix()
    panel = MixPanel(None, mix)
    panel.press(957, 150)
    panel.press(634, 90)
    panel.move(751)
    assert mix.crossfade == pytest.approx(.5, abs=.01)
    assert all(d.playing for d in mix.decks)
    panel.press(1200, 85)
    assert mix.decks[1].fraction == pytest.approx(.5)
    assert panel.image().getbbox()
    panel.press(1050, 150)
    assert not mix.decks[1].playing
    assert mix.decks[1].fraction == 0


def test_scratch_reads_samples_backward_through_zero_and_holds_silently():
    mix = make_mix()
    d = mix.decks[0]
    d.track.samples[:, 0] = np.linspace(.1, .9, len(d.track.samples))
    mix.control(0, "play")  # pause before grabbing
    mix.control(0, "grab")
    mix.control(0, "scratch", -.05)
    back = render(mix)
    assert np.all(np.diff(back[390:, 0]) < 0)
    for _ in range(30):
        held = render(mix)
    assert np.max(np.abs(held)) < .0001
    mix.control(0, "scratch", .025)
    forward = render(mix)
    assert np.all(np.diff(forward[390:, 0]) > 0)
    mix.control(0, "release")
    assert not d.playing and d.fraction == pytest.approx(.975)
    assert not render(mix).any()


def test_panel_scratch_restores_play_and_hot_cues_are_per_deck():
    mix = make_mix()
    panel = MixPanel(None, mix)
    panel.press(52, 256)
    panel.move(102)
    panel.release()
    assert mix.decks[0].playing
    assert mix.decks[0].fraction == pytest.approx(.38*50/252)
    panel.press(280, 252)
    saved = mix.decks[0].frame
    assert mix.decks[1].cues[0] is None
    panel.press(155, 148)
    assert not mix.decks[0].playing
    panel.press(280, 252)
    assert mix.decks[0].frame == saved and mix.decks[0].playing
    panel.press(280, 252, shift=True)
    assert mix.decks[0].cues[0] is None

def test_eight_hot_cues_match_the_panel_and_stay_on_their_own_deck():
    mix = make_mix()
    panel = MixPanel(None, mix)
    for slot in range(8):
        mix.control(0, "seek", (slot+1)/10)
        panel.press(280+slot*40, 252)
    a, b = mix.decks
    assert len(set(a.cues)) == 8 and b.cues == [None]*8
    panel.press(560, 252)
    assert a.frame == a.cues[7]
    panel.press(560, 252, shift=True)
    assert a.cues[7] is None


@pytest.mark.parametrize("song_rate", (44100, 48000))
@pytest.mark.parametrize("tempo", (.9, 1.08))
def test_key_lock_changes_the_tempo_and_not_the_pitch(song_rate, tempo):
    from cube_dance.audio.mix import Player

    t = np.arange(song_rate * 4) / song_rate
    tone = np.column_stack((.4 * np.sin(2 * np.pi * 440 * t), .4 * np.sin(2 * np.pi * 55 * t))).astype("f4")

    def pitch(key_lock):
        deck = Player(AudioFile(tone, song_rate), "tone", True, rate=tempo, key_lock=key_lock)
        heard = np.concatenate([deck.read(500, 48000, 1.) for _ in range(192)])[2400:]
        assert deck.frame / song_rate == pytest.approx(2 * tempo, abs=1e-3)  # two seconds at that tempo
        assert np.abs(np.diff(heard, axis=0)).max() < .03  # no clicks at the joins
        wave = np.abs(np.fft.rfft(heard * np.hanning(len(heard))[:, None], axis=0))
        return wave.argmax(axis=0) * 48000 / len(heard)

    assert pitch(True) == pytest.approx([440, 55], abs=1)
    assert pitch(False) == pytest.approx([440 * tempo, 55 * tempo], abs=1)
