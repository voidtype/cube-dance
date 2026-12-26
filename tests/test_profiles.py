"""Profiles: whose looks play, in what order, and the pop-up that sets them."""
import json

import pytest

from cube_dance import presets
from cube_dance.profiles import Profile, Profiles, usual_order
from cube_dance.render.profiles import ProfilePanel
from tests.test_song_search import CODE, KEYS, app, press  # noqa: F401  (app is a fixture)

ANY = lambda name: True


def test_a_profile_is_a_folder_and_the_last_one_comes_back(tmp_path):
    people = Profiles(tmp_path)
    assert people.names() == ["default"] and not people.current.editable
    evan = people.create("  evan ")
    evan.set_genre("Drum & Bass", ["vortex", "neuro"])
    evan.set_song("Night Swim", "Luke", ["snake"])
    again = Profiles(tmp_path)
    assert again.current.name == "evan" and again.names() == ["default", "evan"]
    assert again.current.genre_looks("Liquid DnB") == ["vortex", "neuro"]
    assert again.current.song_looks("Night Swim (Extended Mix)", "Luke") == ["snake"]
    for bad in ("Evan", "", "../up", "default", "x" * 25):
        with pytest.raises(ValueError):
            people.create(bad)
    assert Profiles(tmp_path, "EVAN").current.name == "evan"
    assert Profiles(tmp_path, "luke").current.name == "luke"
    assert Profiles(tmp_path / "gone").current.name == "default"


def test_a_damaged_profile_is_kept_and_does_not_stop_the_show(tmp_path):
    (tmp_path / "evan").mkdir()
    (tmp_path / "evan" / "profile.json").write_text('{"looks": {"House": ["sph')
    evan = Profiles(tmp_path, "evan").current
    assert evan.looks == {} and "profile.broken.json" in evan.problems[0]
    evan.set_genre("House", ["sphere"])
    assert (tmp_path / "evan" / "profile.broken.json").is_file()
    assert json.loads((tmp_path / "evan" / "profile.json").read_text())["looks"] == {"House": ["sphere"]}


def test_every_new_song_gets_a_different_look(tmp_path):
    for order in presets.LOOK_ORDERS.values():
        assert len(set(order)) == len(order) >= 6 and set(order) <= set(presets.PRESET_ORDER)
    evan = Profiles(tmp_path, "evan").current
    evan.set_genre("House", ["sphere", "plasma"])
    evan.set_genre("Techno", ["arc"])
    showing, seen = "deep", []
    for genre in ["House", "Deep House", "House", "Techno", "Techno", "Techno", "", "Electronic", "", "Drum & Bass"] * 5:
        look = evan.for_genre(genre, showing, ANY)
        assert look and look != showing
        showing = look
        seen.append(look)
    assert seen[:4] == ["sphere", "plasma", "sphere", "arc"]  # its own order first
    assert seen[4] == "piston"  # one look can't change, so the usual ones help out
    assert seen[5] == "arc"
    evan.set_genre("Trance", ["gone", "sun"])
    assert evan.for_genre("Trance", "deep", lambda n: n != "gone") == "sun"  # a program that was removed


def test_which_order_a_genre_gets(tmp_path):
    evan = Profiles(tmp_path, "evan").current
    evan.set_genre(presets.ELSE, ["knot"])
    assert evan.genre_looks("") == evan.genre_looks("Polka") == ["knot"]
    assert evan.genre_looks("Techno") == []  # techno still has its usual ones
    assert usual_order("Techno")[0] == "piston"
    evan.set_genre(presets.ELSE, [])
    assert evan.genre_looks("Polka") == [] and Profile().genre_looks("House") == []


def test_songs_without_a_genre_go_by_their_speed(tmp_path):
    evan = Profiles(tmp_path, "evan").current
    first = lambda genre, bpm: Profile().for_genre(genre, "", ANY, bpm)
    assert first("", 174) == first("Electronic", 174) == "neuro"
    assert first("", 126) == "mirrorball" and first("Other", 92) == "boombox"
    assert first("", 150) == first("", None) == first("", 0) == first("Electronic", 126) == "circuit"
    assert first("Rock", 174) == "amps"  # a real genre is never second-guessed
    evan.set_genre(presets.ELSE, ["knot"])
    assert evan.for_genre("", "", ANY, 174) == "knot"
    evan.set_genre("Drum & Bass", ["snake"])
    assert evan.for_genre("", "", ANY, 174) == "snake"


def test_own_programs_win_and_keep_out_of_built_in_names(tmp_path):
    own = tmp_path / "evan" / "programs"
    own.mkdir(parents=True)
    (own / "mine.py").write_text(CODE.format("Night Swim"))
    (own / "deep.py").write_text(CODE.format("Another"))
    evan = Profiles(tmp_path, "evan").current
    assert list(evan.files) == ["mine"] and "deep.py" in evan.problems[0]
    assert [p.name for p in evan.programs.programs] == ["mine"]


def play(app, title, genre="", artist="Luke"):
    app.deck.title, app.deck.artist, app.deck.info.genre = title, artist, genre
    app._maybe_recall_track_controls()
    app._apply_perf_controls(None)
    return app.visual.preset_name[0]


def test_the_app_follows_the_profile(app, tmp_path, monkeypatch):
    app.songs = app._library
    assert play(app, "Something New", "House") == "deep"  # default leaves unknown songs alone unless asked
    evan = app.profiles.create("evan")
    (evan.folder / "programs" / "late.py").write_text(CODE.format("Late One"))
    evan = app.profiles.use("evan")
    evan.set_genre("House", ["late", "sphere"])
    evan.set_song("Harbour Lights", "Luke", ["snake"])
    assert play(app, "First", "House") == "late"  # an own program in a genre's order
    assert play(app, "Second", "House") == "sphere"
    assert play(app, "Second", "House") == "sphere"
    assert play(app, "Night Swim", "House") == "swim"  # the song's own show
    assert play(app, "Harbour Lights", "House") == "snake"  # chosen in the profile over its show
    app.visual.set_deck_preset(0, "strobe")
    app.controls.p = app.visual.preset_index[0]
    press(app, "G")
    assert app.visual.preset_name[0] == "snake"
    third = play(app, "Third", "House")
    app.visual.set_deck_preset(0, "strobe")
    app.controls.p = app.visual.preset_index[0]
    press(app, "G")
    assert app.visual.preset_name[0] == third  # the same one comes back
    press(app, "B")
    assert (evan.folder / "saved.json").is_file()
    # A song without any details: wait for them, then change anyway
    now = [100.]
    monkeypatch.setattr("cube_dance.app.time.monotonic", lambda: now[0])
    assert play(app, "") == third
    now[0] += 7
    app.link.on_air_deck = lambda prefer=None: (app.deck, None)
    app.deck.title = "Unknown track"
    app._maybe_recall_track_controls()
    before = app.visual.preset_name[0]
    now[0] += 7
    app._maybe_recall_track_controls()
    after = app.visual.preset_name[0]
    assert before == third and after != third
    now[0] += 7
    app._maybe_recall_track_controls()
    assert app.visual.preset_name[0] == after


def click(app, action):
    panel = app.profile_panel
    panel.image(1.)
    box = next(b for b, a in panel.spots if a == action)
    app.on_mouse_press_event(12 + (box[0] + box[2]) / 2, 12 + (box[1] + box[3]) / 2, 1)


def test_the_pop_up(app):
    panel = app.profile_panel
    app.deck.info.genre = "Deep House"
    app.on_key_event("L", 1, None)
    app.on_unicode_char_entered("l")
    app.on_key_event("L", 0, None)
    assert panel.open and panel.query == ""
    assert [s for s, _ in panel.settings()][:3] == [("song", "Night Swim", "Luke"), ("genre", "Deep House"), ("genre", "Drum & Bass")]
    click(app, ("setting", ("genre", "House")))
    for ch in "sph":
        press(app, ch.upper())
        app.on_unicode_char_entered(ch)
    press(app, "ENTER")
    assert "Default stays" in panel.note and app.visual.preset_name[0] == "deep"
    click(app, ("new",))
    for ch in "evan":
        app.on_unicode_char_entered(ch)
    press(app, "ENTER")
    evan = app.profiles.current
    assert evan.name == "evan" and panel.naming is None
    assert [n for n, _, _ in panel.looks()] == ["sphere"]
    click(app, ("add", "sphere"))
    click(app, ("clear",))
    click(app, ("add", "deep"))
    assert evan.looks == {"House": ["sphere", "deep"]}
    click(app, ("up", 1))
    assert evan.looks == {"House": ["deep", "sphere"]}
    click(app, ("remove", 0))
    click(app, ("show", "sphere"))
    assert evan.looks == {"House": ["sphere"]} and app.visual.preset_name[0] == "sphere"
    click(app, ("setting", ("song", "Night Swim", "Luke")))
    for ch in "harb":
        app.on_unicode_char_entered(ch)
    press(app, "ENTER")
    assert evan.song_looks("Night Swim", "Luke") == ["harbour"]
    click(app, ("reset",))
    assert evan.songs == []
    click(app, ("profile", "default"))
    assert app.profiles.current.name == "default"
    press(app, "ESCAPE", "ESCAPE")
    assert not panel.open and not app.closed


def test_every_control_in_the_pop_up_is_on_it_at_any_size(app):
    panel = app.profile_panel
    evan = app.profiles.create("evan")
    evan.set_genre("House", list(presets.PRESET_ORDER[:9]))
    panel.toggle()
    panel.setting = ("genre", "House")
    for scale in (.6, 1., 2.):
        size = panel.image(scale).size
        assert size == (round(860 * scale), round(776 * scale))
        for (x0, y0, x1, y1), action in panel.spots:
            assert 0 <= x0 < x1 <= 860 and 0 <= y0 < y1 <= 776, action
    panel.do("add", "sun")
    assert len(evan.looks["House"]) == 9 and "most" in panel.note
