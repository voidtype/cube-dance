"""Programs made for a genre: the ear they share, how they're picked, and that they behave."""
from types import SimpleNamespace

import numpy as np
import pytest

from cube_dance import presets
from cube_dance.app import CubeWindow
from cube_dance.audio.events import Event
from cube_dance.control.state import ControlState
from cube_dance.hardware.model import build_hardware_model
from cube_dance.listen import Listener
from cube_dance.song import Phrase, Track
from cube_dance.profiles import Profiles
from cube_dance.songmatch import SongPrograms
from cube_dance.track_controls import TrackControlStore, built_in_look
from cube_dance.visuals.base import Features
from cube_dance.visuals.engine.mixer import DeckMixer

MODEL = build_hardware_model()
NAMES = [*dict.fromkeys(presets.GENRE_LOOKS.values()), "circuit", "sandstorm"]
BEAT = 28  # frames, about 128 BPM


def song(t, chorus_at):
    phrases = (Phrase(0.0, "Up 1", chorus_at), Phrase(chorus_at, "Chorus 1", 999.0))
    return Track(id="1", title="Test", bpm=128.0, duration=999.0, elapsed=t, phrases=phrases)


def music(i, loud=True, chorus_at=None, boom=False):
    """One frame at 60 FPS: a kick on every beat and a tone, or a quiet pad."""
    since = i % BEAT / BEAT
    low = float(np.exp(-4 * since)) * loud or float(boom)
    n = np.arange(192) / 4410
    wave = low * 0.5 * np.sin(2 * np.pi * 55 * n) + (0.25 if loud else 0.04) * np.sin(2 * np.pi * 500 * n)
    bands = np.array([low, low, .4, .4, .4, .3, .3, .3], np.float32)
    return Features(level=.8 if loud else .3, bass=low, mid=.4, treble=.3, bass_l=low, bass_r=low,
                    buckets_l=bands, buckets_r=bands, wave=np.column_stack((wave, wave)).astype(np.float32),
                    events=[Event("kick", 1.0)] if loud and i % BEAT == 0 else [],
                    beat=since, beat_hit=i % BEAT == 0, beats=i // BEAT, bpm=128.0, beat_confidence=.9,
                    track=song(i / 60, chorus_at) if chorus_at else None)


def hear(frames):
    ear, drops = Listener(), []
    for i, audio in enumerate(frames):
        ear.hear(SimpleNamespace(audio=audio, dt=1 / 60, t=i / 60, discontinuity=False, track=audio.track))
        if ear.drop:
            drops.append(i / 60)
    return ear, drops


def test_listener_finds_the_drop_and_not_a_boom():
    plan = [True] * 600 + [False] * 600 + [True] * 300
    ear, drops = hear(music(i, loud) for i, loud in enumerate(plan))
    assert len(drops) == 1 and 20 <= drops[0] < 20.6 and ear.drive > .9
    # With a deck saying the chorus is far off, one big hit in the breakdown isn't it
    _, drops = hear(music(i, loud, chorus_at=40.0, boom=900 <= i < 920) for i, loud in enumerate(plan[:1200]))
    assert not drops


def test_lift_needs_a_deck_and_climbs_to_the_chorus():
    lift = [hear(music(i, False, chorus_at=20.0) for i in range(n))[0].lift for n in (120, 600, 1150)]
    assert lift[0] == 0 and 0 < lift[1] < lift[2]
    assert hear(music(i, False) for i in range(600))[0].lift == 0


@pytest.mark.parametrize("name", NAMES)
def test_program_plays_with_and_without_a_deck(name):
    for chorus_at in (None, 10.0):
        mixer = DeckMixer(MODEL, deck_presets=[name, "deep", "punchy", "minimal"])
        mixer.volumes = [1, 0, 0, 0]
        light = []
        for i in range(0, 900):
            mixer.update(MODEL, i / 60, music(i, not 200 <= i < 600, chorus_at))
            assert not mixer.errors[0]
            light.append(float(MODEL.colors.mean()))
        assert np.isfinite(MODEL.colors).all()
        assert np.mean(light[60:200]) > .01 and np.mean(light[300:590]) > .003  # never simply off
        assert np.std(light) > .002
        for pad in range(4):
            mixer.surface.press(0, pad)
            mixer.update(MODEL, 15 + pad / 10, music(900 + pad))
            mixer.surface.release(0, pad)
            assert not mixer.errors[0]
        # The spectrum and waveform may be missing
        mixer.update(MODEL, 16, Features(level=.5, bass=.5, mid=.5, treble=.5))
        assert not mixer.errors[0]


@pytest.mark.parametrize("genre, look", [
    ("Drum & Bass", "neuro"), ("Drum and Bass", "neuro"), ("Liquid DnB", "neuro"),
    ("House", "mirrorball"), ("Deep House", "mirrorball"), ("Electro House", "cabinet"),
    ("Dubstep/Grime", "cabinet"), ("Glitch Hop", "cabinet"), ("Psychedelic", "mandala"),
    ("Psytrance", "mandala"), ("Techno", "piston"), ("Minimal Techno, Tech House", "piston"),
    ("Hip Hop/Rap", "boombox"), ("Trap", "cabinet"), ("R&B, Funk, Soul", "boombox"), ("Pop Rock", "amps"),
    ("Pop", "streamers"), ("Dance", "streamers"), ("Indie Rock", "amps"), ("A Capella", "lantern"),
    ("Electronic", None), ("", None),
])
def test_genre_tags_find_their_look(genre, look):
    assert built_in_look(title="Anything", artist="Anyone", genre=genre) == look


def test_song_look_needs_the_right_artist():
    assert built_in_look("Sandstorm (Original Mix)", "Darude", "Trance") == "sandstorm"
    assert built_in_look("Sandstorm", "Somebody Else", "Techno") == "piston"
    assert set(presets.GENRE_LOOKS.values()) | set(presets.SONG_LOOKS.values()) <= set(presets.PRESET_ORDER)


def test_app_changes_program_with_the_genre_and_saved_looks_win():
    info = SimpleNamespace(genre="Techno")
    deck = SimpleNamespace(number=3, source="USB", title="One", artist="A", bpm=128., elapsed=1., remaining=9., info=info)
    app = SimpleNamespace(visual=DeckMixer(MODEL), controls=ControlState(), track_controls=TrackControlStore(),
                          profiles=Profiles("/nonexistent"), _use_profile_controls=lambda: None, autopilot=True, _fading={}, _take_channels=lambda deck: None,
                          _nameless_at=None, _auto_pick=None,
                          _last_recalled_track=None, _auto_track=None, _song_look=None, _auto_look=None, _say=print, _reset_pickup=lambda: None,
                          genre_looks=False, songs=None,
                          f1=SimpleNamespace(mark_dirty=lambda: None), audio=SimpleNamespace(sound_live=True),
                          link=SimpleNamespace(on_air_deck=lambda prefer=None: (deck, None)))
    app._on_air_track = lambda: CubeWindow._on_air_track(app)
    app._load_song_program = lambda *a: CubeWindow._load_song_program(app, *a)
    app._after_auto_load = lambda deck: CubeWindow._after_auto_load(app, deck)
    for name in ("_look_file", "_show_look", "_show_song_program", "_song_library"):
        setattr(app, name, lambda *a, _n=name: getattr(CubeWindow, _n)(app, *a))
    app._library = SongPrograms()
    before = app.visual.preset_name[0]

    def play(title, genre):
        deck.title, info.genre = title, genre
        CubeWindow._maybe_recall_track_controls(app)
        return app.visual.preset_name[0]

    assert play("One", "Techno") == before  # off unless asked for
    app.genre_looks = True
    assert play("Two", "Techno") == "piston"
    assert play("Three", "Electronic") == "circuit"  # a new song always changes the look
    assert play("Again", "Techno") == "tunnel"  # the next in techno's order
    assert play("Again", "Techno") == "tunnel"  # but only once a song
    assert play("Four", "House") == "mirrorball"
    assert app.controls.p == app.visual.preset_index[0]  # so the next frame doesn't switch it back
    app.visual.set_deck_preset(0, "snake")
    CubeWindow._bind_active_track_controls(app, as_genre=True)
    assert play("Five", "Techno") == "barberpole"
    assert play("Six", "House") == "snake"


def _sandstorm(bpm, rate, seconds, looped=False):
    """Kicks, a breakdown with a riff in it, then a chorus. Returns light, notes and walls by beat."""
    mixer = DeckMixer(MODEL, deck_presets=["sandstorm", "deep", "punchy", "minimal"])
    mixer.volumes = [1, 0, 0, 0]
    seen, tempo = [], bpm * rate
    n = np.arange(192) / 4410
    for i in range(int(seconds * 60)):
        beat = i / 60 * tempo / 60
        since, sixteenth = beat % 1, int(beat * 4)
        loud = beat < 32 or beat >= 96
        riff = beat >= 64 and sixteenth % 8 != 7 and (beat * 4) % 1 < 0.7
        low = float(np.exp(-4 * since)) * loud
        wave = 0.5 * low * np.sin(2 * np.pi * 55 * n) + 0.02 * np.sin(2 * np.pi * 300 * n)
        wave = wave + 0.25 * riff * np.sin(2 * np.pi * 494 * n)
        bands = np.array([low, low, .4, .4, .4, .3, .3, .3], np.float32)
        hit = int(beat) != int((i - 1) / 60 * tempo / 60) or i == 0
        place = min(beat, 90 + beat % 4) if looped and beat > 90 else beat
        spb = 60 / bpm
        song = Track(id="1", bpm=tempo, rate=rate, duration=999.0, elapsed=place * spb,
                     phrases=(Phrase(0.0, "Up 1", 96 * spb), Phrase(96 * spb, "Chorus 1", 999.0)))
        audio = Features(level=.8, bass=low, mid=.4, treble=.3, bass_l=low, bass_r=low, buckets_l=bands,
                         buckets_r=bands, wave=np.column_stack((wave, wave)).astype(np.float32),
                         events=[], beat=since, beat_hit=hit, beats=int(beat), bpm=tempo, beat_confidence=.9, track=song)
        mixer.update(MODEL, i / 60, audio)
        assert not mixer.errors[0], mixer.errors[0]
        seen.append((beat, float(MODEL.colors.mean()), float(MODEL.colors.max())))
    return np.array(seen)


@pytest.mark.parametrize("rate", [0.84, 1.0, 1.16])
def test_sandstorm_goes_black_then_drops_on_the_beat_at_any_pitch(rate):
    out = _sandstorm(136, rate, 104 * 60 / 136 / rate)
    light = lambda a, b: out[(out[:, 0] >= a) & (out[:, 0] < b)]
    assert light(80, 86)[:, 1].mean() > 0.02  # the riff is going round
    assert light(95.4, 95.95)[:, 2].max() < 0.02  # black
    assert light(96.05, 97)[:, 1].max() > 0.15  # and it hits on the chorus, not a beat later


def test_sandstorm_lights_return_when_the_dj_loops_before_the_drop():
    out = _sandstorm(136, 1.0, 130 * 60 / 136, looped=True)
    # The loop never gets nearer than two beats, so it dips but never goes out and stays out
    looping = out[(out[:, 0] > 100) & (out[:, 0] < 128)]
    assert np.median(looping[:, 2]) > 0.1


@pytest.mark.parametrize("level,quiet", [(0.1, 0), (0.3, 16)])
def test_another_track_is_weighed_afresh_but_its_quiet_intro_stays_quiet(level, quiet):
    ear, wave = Listener(), np.sin(np.arange(1024) * 0.05)[:, None] * np.ones((1, 2))

    def play(seconds, loud, name):
        for _ in range(int(seconds * 60)):
            audio = SimpleNamespace(buckets_l=None, bass=0.5, mid=0.2, treble=0.2, wave=wave * loud)
            ear.hear(SimpleNamespace(audio=audio, dt=1 / 60, t=0.0, discontinuity=False,
                                     track=SimpleNamespace(id=name, rate=1.0, bpm=120, phrase=None, next_phrase=None, next_phrase_in=None)))
        return ear.drive

    assert play(30, 0.3, "a") > 0.95
    if quiet:  # it comes in with a breakdown
        assert play(quiet, 0.06, "b") < 0.1
    assert play(35, level, "b") > 0.95  # and is at full weight soon, even if mastered much quieter
