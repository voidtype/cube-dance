"""Autopilot gives each song its look on channel 1, and turns the other channels down unless told not to."""

import pytest

from cube_dance.app import CubeWindow
from tests.test_menu import click, names, window  # noqa: F401
from tests.test_song_search import app, press  # noqa: F401


@pytest.fixture
def night(window, tmp_path):  # noqa: F811
    window._left = 1
    window.genre_looks, window.songs = True, window._library
    window.f1.mark_dirty = lambda: None
    return window


def song(app, title, seconds=0.0):  # noqa: F811
    """Play a song for a while. The window's own loop does these two each time round."""
    app.deck.title = title
    app._maybe_recall_track_controls()
    for _ in range(round(seconds * 60)):
        app._apply_perf_controls(None, 1 / 60)


def test_it_is_on_unless_told_otherwise():
    assert CubeWindow.autopilot and CubeWindow.clear_channels


def test_a_new_song_turns_the_others_down_gently(night):
    night.controls.faders[:] = [0.85, 0.6, 0.0, 1.0]
    night.controls.focus_deck = 1
    song(night, "Night Swim", 0.3)
    assert night.visual.preset_name[0] == "swim" and night.controls.focus_deck == 0  # the knobs play what's showing
    assert 0.2 < night.controls.faders[1] < 0.4 and 0.6 < night.controls.faders[3] < 0.8
    song(night, "Night Swim", 1)
    assert night.controls.faders == [0.85, 0.0, 0.0, 0.0] == night.visual.volumes


def test_people_can_still_play_with_the_others_until_the_next_song(night):
    song(night, "Night Swim", 1.2)
    night.controls.faders[2] = 0.7
    song(night, "Night Swim", 2)
    assert night.controls.faders[2] == 0.7
    song(night, "Harbour Lights", 1.2)
    assert night.controls.faders[2] == 0 and night.visual.preset_name[0] == "harbour"


def test_a_fader_somebody_moves_is_theirs(night):
    night.controls.faders[:] = [0.85, 0.9, 0.9, 0.0]
    song(night, "Night Swim", 0.2)
    night.controls.faders[1] = 0.8
    song(night, "Night Swim", 2)
    assert night.controls.faders[1:3] == [0.8, 0.0]


def test_the_song_is_seen_even_if_channel_one_was_down(night):
    night.controls.faders[:] = [0.0, 0.9, 0.0, 0.0]
    song(night, "Night Swim", 1.2)
    assert night.visual.preset_name[0] == "swim" and night.controls.faders == [0.85, 0.0, 0.0, 0.0]


def test_the_sub_setting_leaves_the_others_alone(night):
    click(night, "menu")
    click(night, "clear")
    assert night.autopilot and not night.clear_channels
    night.controls.faders[:] = [0.5, 0.6, 0.0, 1.0]
    night.controls.focus_deck = 1
    song(night, "Night Swim", 2)
    assert night.visual.preset_name[0] == "swim" and night.controls.focus_deck == 1
    assert night.controls.faders == [0.5, 0.6, 0.0, 1.0]


def test_off_leaves_everything_to_the_person_and_on_picks_up_the_song_that_is_playing(night):
    click(night, "menu")
    assert "clear" in names(night)
    click(night, "autopilot")
    assert not night.autopilot and "clear" not in names(night)
    before = list(night.visual.preset_name)
    night.controls.faders[:] = [0.85, 0.6, 0.0, 0.0]
    song(night, "Night Swim", 2)
    assert night.visual.preset_name == before and night.controls.faders[1] == 0.6
    press(night, "O")
    song(night, "Night Swim", 1.2)
    assert night.autopilot and night.visual.preset_name[0] == "swim" and night.controls.faders[1] == 0


def test_turning_it_off_stops_the_faders_where_they_are(night):
    night.controls.faders[:] = [0.85, 0.9, 0.0, 0.0]
    song(night, "Night Swim", 0.3)
    press(night, "O")
    now = night.controls.faders[1]
    song(night, "Night Swim", 1)
    assert 0.5 < now == night.controls.faders[1]


def test_a_look_saved_with_its_faders_keeps_them(night):
    song(night, "Night Swim", 1.2)
    night.controls.faders[1] = 0.4
    night._bind_active_track_controls()
    song(night, "Harbour Lights", 1.2)
    assert night.controls.faders[1] == 0
    song(night, "Night Swim", 1.2)
    assert night.controls.faders[1] == pytest.approx(0.4)


@pytest.mark.parametrize("flags,on", [([], True), (["--no-autopilot"], False), (["--program", "examples/tide.py"], False),
                                      (["--set", "dustlight"], False), (["--genre-looks"], True)])
def test_starting_it(monkeypatch, flags, on):
    from cube_dance import app as module
    from cube_dance import cli

    seen = {}
    monkeypatch.setattr(module, "run", lambda *a, **k: seen.update(k))
    cli.main(["--demo", "--mute", *flags])
    assert seen["autopilot"] is on and seen["genre_looks"] and seen["song_programs"].endswith("songs")
