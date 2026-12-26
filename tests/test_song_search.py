"""Finding a song's look by hand, and going back to the one for the song that's playing."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from cube_dance.app import CubeWindow
from cube_dance.control.state import ControlState
from cube_dance.hardware.model import build_hardware_model
from cube_dance.profiles import Profiles
from cube_dance.render.profiles import ProfilePanel
from cube_dance.songmatch import SongPrograms
from cube_dance.track_controls import TrackControlStore
from cube_dance.visuals.engine.mixer import DeckMixer

ALL = SongPrograms(Path(__file__).parents[1] / "songs")
KEYS = SimpleNamespace(ACTION_PRESS=1, ACTION_RELEASE=0, **{k: k for k in (
    "ESCAPE", "BACKSPACE", "UP", "DOWN", "ENTER", "TAB", "NUMBER_0", *"ABCDEFGHIJKLMNOPQRSTUVWXYZ")})
CODE = 'SONG = {{"title": "{}", "artist": "Luke", "bpm": 124}}\nAPI = 1\ndef render(f, rgb):\n    rgb[:] = .5\n'


def test_every_song_can_be_found_by_its_title():
    for song in ALL.programs:
        assert song.title in [s.title for s in ALL.search(song.title)], song.title
    assert "Sandstorm" in ALL.search("sand")[0].title
    assert "Sandstorm" in ALL.search("darude sto")[0].title
    assert "Sandstorm" in [s.title.split(" (")[0] for s in ALL.search("sandstrom")]  # a typo
    assert not ALL.search("qqqzzz")
    assert len(ALL.search("")) == 8


@pytest.fixture
def app(tmp_path):
    for name, title in [("swim", "Night Swim"), ("harbour", "Harbour Lights")]:
        (tmp_path / f"{name}.py").write_text(CODE.format(title), encoding="utf-8")
    info = SimpleNamespace(genre="")
    deck = SimpleNamespace(number=1, source="USB", title="Night Swim", artist="Luke", bpm=124., elapsed=1., remaining=299., info=info)
    app = object.__new__(CubeWindow)
    closed = []
    vars(app).update(
        visual=DeckMixer(build_hardware_model()), controls=ControlState(), track_controls=TrackControlStore(),
        _last_recalled_track=None, _auto_track=None, _song_look=None, _auto_look=None, genre_looks=False, songs=None,
        _library=SongPrograms(tmp_path), profiles=Profiles(tmp_path / "people"), track_controls_path=None, _controls_from=None,
        _nameless_at=None, _auto_pick=None, _joined=None, _mapped={}, f1=SimpleNamespace(mark_dirty=lambda: None), audio=SimpleNamespace(sound_live=True),
        link=SimpleNamespace(on_air_deck=lambda prefer=None: (deck, None) if deck.title else None), deck=deck,
        _search=None, _search_at=0, _search_skip=False, _notice=("", 0.), _browse_at=float("-inf"), _last_focus=0,
        _knob_engaged=[False] * 4, _knob_ref=[.5] * 4, _keys_down=set(), leds=None, _esc_at=float("-inf"),
        _refresh_hud=lambda: None, closed=closed)
    app.wnd = SimpleNamespace(keys=KEYS, close=lambda: closed.append(1), size=(1280, 800), buffer_size=(1280, 800), mouse_exclusivity=False)
    app.profile_panel = ProfilePanel(None, app.profiles, app._song_library, app._playing, app._try_look)
    return app


def press(app, *keys):
    for key in keys:
        app.on_key_event(key, KEYS.ACTION_PRESS, None)
        app.on_key_event(key, KEYS.ACTION_RELEASE, None)


def type_in(app, text):
    app.on_key_event("F", KEYS.ACTION_PRESS, None)
    app.on_unicode_char_entered("f")  # the window sends the opening key as text too
    app.on_key_event("F", KEYS.ACTION_RELEASE, None)
    for ch in text:
        press(app, ch.upper())
        app.on_unicode_char_entered(ch)


def test_type_a_song_and_load_it(app):
    app.controls.focus_deck = 1
    type_in(app, "harb")
    assert app._search == "harb" and "Harbour Lights" in app._search_lines()[1]
    assert "fader is down" in app._search_lines()[-1]
    press(app, "ENTER")
    assert app.visual.preset_name[1] == "harbour" and app._search is None
    app._apply_perf_controls(None)
    assert app.visual.preset_name[1] == "harbour"  # the dial doesn't undo it


def test_letters_only_type_while_searching(app):
    before = list(app.visual.preset_name)
    type_in(app, "ngbcv0")  # all of these do something when the search is closed
    assert app._search == "ngbcv0" and app.visual.preset_name == before
    assert not app.controls.buttons["CAPTURE"] and not app._keys_down
    press(app, "ENTER", "DOWN")
    assert app._search == "ngbcv0"  # nothing found, nothing happens
    press(app, *["BACKSPACE"] * 7, "DOWN", "DOWN", "UP")
    assert app._search == "" and app._search_at == 1
    press(app, "ESCAPE")
    assert app._search is None and not app.closed
    press(app, "ESCAPE")
    assert not app.closed and "Esc again" in app._notice[0]  # one slip doesn't end the show
    press(app, "ESCAPE")
    assert app.closed


def test_escape_leaves_full_screen_before_it_quits(app):
    app.wnd.fullscreen = True
    press(app, "ESCAPE")
    assert not app.wnd.fullscreen and not app.closed and not app._notice[0]
    mask, app.wnd._window = [1 << 14], SimpleNamespace(_nswindow=SimpleNamespace(
        styleMask=lambda: mask[0], toggleFullScreen_=lambda _: mask.__setitem__(0, 0)))
    press(app, "ESCAPE")  # the green button on a Mac
    assert not mask[0] and not app.closed
    press(app, "ESCAPE", "ESCAPE")
    assert app.closed


def test_hide_everything_but_the_cube(app):
    app.show_help, app.show_controls = True, False
    press(app, "U")
    assert app.clean and app.show_help
    press(app, "U")
    assert not app.clean and app.show_help
    press(app, "U", "H")  # asking for help brings it back
    assert not app.clean and app.show_help
    press(app, "H")
    assert not app.show_help


def test_go_back_to_the_song_that_is_playing(app):
    app.visual.set_deck_preset(0, "strobe")
    app.controls.p = app.visual.preset_index[0]
    app._maybe_recall_track_controls()
    assert app.visual.preset_name[0] == "strobe"  # songs don't load by themselves unless asked for
    press(app, "G")
    assert app.visual.preset_name[0] == "swim" and "Back to" in app._notice[0]
    app.visual.set_deck_preset(0, "strobe")
    app.controls.p = app.visual.preset_index[0]
    app.controls.buttons["BROWSE"] = True
    app._apply_perf_controls(None)
    assert app.visual.preset_name[0] == "strobe"  # once only resets the knobs
    app.controls.buttons["BROWSE"] = True
    app._apply_perf_controls(None)
    assert app.visual.preset_name[0] == "swim"
    app.deck.title = "Unknown Song"
    app.visual.set_deck_preset(0, "strobe")
    press(app, "G")
    assert "No look for Unknown Song" in app._notice[0]
    app.deck.title = ""
    press(app, "G")
    assert "No song information" in app._notice[0]


def test_hand_pick_stays_until_the_next_song(app):
    app.songs = app._library
    app._maybe_recall_track_controls()
    assert app.visual.preset_name[0] == "swim"
    type_in(app, "harbour")
    press(app, "ENTER")
    app._maybe_recall_track_controls()
    assert app.visual.preset_name[0] == "harbour"
    app.deck.title = "Night Swim (Late Remix)"
    app._maybe_recall_track_controls()
    assert app.visual.preset_name[0] == "swim"


def test_a_deck_says_when_its_song_has_its_own_look(app):
    def loaded(title, artist="Luke"):
        app.deck.title, app.deck.artist = title, artist
        return app._is_mapped(app.deck)

    assert not loaded("Night Swim")  # nothing would load it by itself without a songs folder
    app.songs = app._library
    assert loaded("Night Swim") and not loaded("Something Else") and not loaded("Unknown track") and not loaded("")
    evan = app.profiles.create("evan")
    assert not loaded("Something Else")
    evan.set_song("Something Else", "Luke", ["removed"])
    assert not loaded("Something Else")
    evan.set_song("Something Else", "Luke", ["snake"])  # straight away, with the song already on the deck
    assert loaded("Something Else")
    evan.set_song("Something Else", "Luke", [])
    evan.set_genre("House", ["snake"])
    app.deck.info.genre = "House"
    assert not loaded("Something Else")  # a genre's look isn't this song's own
