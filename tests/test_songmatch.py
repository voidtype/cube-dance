from types import SimpleNamespace

import numpy as np
import pytest

from cube_dance.app import CubeWindow
from cube_dance.control.state import ControlState
from cube_dance.hardware.model import build_hardware_model
from cube_dance.songkit import Hero, Place, Score
from cube_dance.profiles import Profiles
from cube_dance.songmatch import SongPrograms, plain, read_song
from cube_dance.track_controls import TrackControlStore
from cube_dance.visuals.base import Features
from cube_dance.visuals.engine.mixer import DeckMixer

MODEL = build_hardware_model()
CODE = '''"""Test."""
from cube_dance.songkit import Hero, Place, Score
API = 1
SONG = {song!r}
def setup(cube): return {{"hero": Hero("lead"), "score": Score(), "at": Place(cube)}}
def render(f, rgb):
    s = f.state["score"].follow(f, f.state["hero"])
    rgb += 0.5 * s.ear.thump * s.light
'''
SONGS = {
    "swim": dict(title="Night Swim", artist="Luke", bpm=124, seconds=300),
    "swim_remix": dict(title="Night Swim (Mina Remix)", artist="Luke, Mina", bpm=174, seconds=220),
    "harbour": dict(title="Harbour Lights", artist="Luke", bpm=126, seconds=340),
    "power": dict(title="Power", artist="Oskar Fane", bpm=174, seconds=226),
    "dashed": dict(title="04 - Tessa Vale - Paper Moon", bpm=128, seconds=250),
}


@pytest.fixture
def folder(tmp_path):
    for name, song in SONGS.items():
        (tmp_path / f"{name}.py").write_text(CODE.format(song=song), encoding="utf-8")
    (tmp_path / "helper.py").write_text("x = 1\n")
    return tmp_path


def best(folder, tolerance=0.5, **song):
    found = SongPrograms(folder, tolerance=tolerance).best(**song)
    return found and found[0].name


@pytest.mark.parametrize("title, artist, program", [
    ("Night Swim", "Luke", "swim"),
    ("01. Night Swim (Extended Mix).flac", "LUKE", "swim"),
    ("Luke - Night Swim", "", "swim"),
    ("night_swim", "Luke feat. Somebody", "swim"),
    ("Harbour Light", "Luke", "harbour"),
    ("Harbour Lights - Mina Remix", "Luke", "harbour"),
    ("Tessa Vale - Blue Door (Mina Remix)", "", None),
    ("Night Swim (Mina Remix)", "Luke", "swim_remix"),
    ("Harbour Lights", "Luke", "harbour"),
    ("Paper Moon", "Tessa Vale", "dashed"),
    ("Sandstorm (Original Mix)", "Darude", "sandstorm"),
    ("Something Else", "Luke", None),
    ("Night Swim", "Another Band", None),
    ("Night Shift", "Luke", None),
    ("", "", None),
])
def test_finds_the_closest_song_or_nothing(folder, title, artist, program):
    assert best(folder, title=title, artist=artist) == program


def test_a_bare_title_needs_the_right_length(folder):
    assert best(folder, title="Power", duration_s=226.5) == "power"
    assert best(folder, title="Power", duration_s=100) is None
    assert best(folder, title="More Power", duration_s=100) is None


def test_tolerance_decides_about_other_remixes(folder):
    remix = dict(title="Harbour Lights (Tessa Vale Remix)", artist="Luke", duration_s=200)
    assert best(folder, **remix) == "harbour"
    assert best(folder, 0.0, **remix) is None
    assert best(folder, 0.0, title="Harbour Lights", artist="Luke") == "harbour"
    with pytest.raises(ValueError, match="tolerance"):
        SongPrograms(folder, tolerance=2)


def test_song_is_read_without_running_the_file(folder):
    trap = folder / "trap.py"
    trap.write_text('SONG = {"title": "Trap"}\nraise SystemExit("ran")\n')
    assert read_song(trap).title == "Trap"
    trap.write_text('SONG = {"title": open("x").read()}\n')
    (folder / "broken.py").write_text("def (")
    songs = SongPrograms(folder)
    assert len(songs.problems) == 2 and len(songs.programs) == len(SONGS) + 1  # Sandstorm is built in


def test_app_loads_the_songs_own_program_and_survives_a_broken_one(folder):
    (folder / "bad.py").write_text(CODE.format(song={"title": "Bad One", "artist": "Luke"}) + "\n1 / 0\n")
    info = SimpleNamespace(genre="Techno")
    deck = SimpleNamespace(number=1, source="USB", title="", artist="Luke", bpm=124., elapsed=1., remaining=299., info=info)
    app = SimpleNamespace(visual=DeckMixer(MODEL), controls=ControlState(), track_controls=TrackControlStore(),
                          profiles=Profiles("/nonexistent"), _use_profile_controls=lambda: None, autopilot=True, _fading={}, _take_channels=lambda deck: None,
                          _nameless_at=None, _auto_pick=None,
                          _last_recalled_track=None, _auto_track=None, _song_look=None, _auto_look=None, _say=print, _reset_pickup=lambda: None, genre_looks=True,
                          songs=SongPrograms(folder), f1=SimpleNamespace(mark_dirty=lambda: None),
                          audio=SimpleNamespace(sound_live=True),
                          link=SimpleNamespace(on_air_deck=lambda prefer=None: (deck, None)))
    app._on_air_track = lambda: CubeWindow._on_air_track(app)
    app._after_auto_load = lambda deck: CubeWindow._after_auto_load(app, deck)
    app._load_song_program = lambda *a: CubeWindow._load_song_program(app, *a)

    for name in ("_look_file", "_show_look", "_show_song_program", "_song_library"):
        setattr(app, name, lambda *a, _n=name: getattr(CubeWindow, _n)(app, *a))
    app._library = app.songs

    def play(title):
        deck.title = title
        CubeWindow._maybe_recall_track_controls(app)
        return app.visual.preset_name[0]

    assert play("Night Swim") == "swim"
    assert play("Harbour Lights") == "harbour"
    assert play("Bad One") == "piston"  # falls back to its genre
    assert play("Unknown Song") == "tunnel"  # and the next song changes it
    app.audio.sound_live = False
    assert play("Night Swim") == "tunnel"  # nothing until it's heard


def test_score_lands_drops_on_the_beat_and_fades_before_them():
    """Kicks for 32 beats, a breakdown for 32, then kicks again, with no deck to ask."""
    from cube_dance.program import Cube

    score, hero = Score(), Hero("lead")
    drops, n = [], np.arange(192) / 4410
    for i in range(int(110 * 60 * 60 / 128)):
        beat = i / 60 * 128 / 60
        loud = beat < 32 or beat >= 64
        low = float(np.exp(-4 * (beat % 1))) * loud
        wave = 0.5 * low * np.sin(2 * np.pi * 55 * n) + 0.02 * np.sin(2 * np.pi * 300 * n)
        bands = np.array([low, low, .4, .4, .4, .3, .3, .3], np.float32)
        audio = Features(level=.8, bass=low, mid=.4, treble=.3, bass_l=low, bass_r=low, buckets_l=bands, buckets_r=bands,
                         wave=np.column_stack((wave, wave)).astype(np.float32), events=[], beat=beat % 1,
                         beat_hit=int(beat) != int(beat - 128 / 3600) or i == 0, beats=int(beat), bpm=128.0, beat_confidence=.9)
        frame = SimpleNamespace(audio=audio, dt=1 / 60, discontinuity=i == 0, energy=.8, track=None, t=i / 60)
        score.follow(frame, hero)
        if score.drop:
            drops.append(beat)
        if 50 < beat < 63:
            assert score.drive < 0.5
    assert len(drops) == 1 and 64 <= drops[0] < 69 and drops[0] % 1 < 0.05
    place = Place(Cube(MODEL))
    assert set(place.edge) == set(range(12)) and place.post.any() and place.corner.any()


def test_a_guest_in_the_artist_part_does_not_hide_the_song(folder):
    assert plain("BCee Feat. Ad-Apt - Heartache") != plain("BCee Feat. Someone - Lost & Found")


def test_one_song_listed_under_two_names_gives_each_name_its_own_show(tmp_path):
    long = dict(title="03. Oskar Fane & Mina - Low Tide", artist="", bpm=172, seconds=234)
    short = dict(title="Low Tide", artist="Oskar Fane/Mina", bpm=172, seconds=234)
    for name, song in (("a_short", short), ("b_long", long)):
        (tmp_path / f"{name}.py").write_text(CODE.format(song=song), encoding="utf-8")
    for want, song in (("a_short", short), ("b_long", long)):
        assert best(tmp_path, title=song["title"], artist=song["artist"], bpm=172, duration_s=234) == want
