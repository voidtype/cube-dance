"""Everything the keys do can be clicked in the menu, and it does exactly the same."""

from types import SimpleNamespace

import pytest

from cube_dance.render.menu import MARGIN, Menu
from tests.test_song_search import KEYS, app, press  # noqa: F401

SIZE = (1280, 800)


@pytest.fixture
def window(app):  # noqa: F811
    app.recorder = SimpleNamespace(is_recording=False)
    app.audio = SimpleNamespace(sound_live=True, _is_live=True, playing=True)
    app.link_hud = app.mix_panel = app._link_snapshot = None
    app.show_help, app.show_controls, app.clean, app.mode, app.decks_big = True, False, False, "fly", False
    app._mouse_capture, app._buttons, app._shift, app.paused = False, set(), False, False
    app._wave_pressed = app._mix_pressed = False
    app.wnd.size = app.wnd.buffer_size = SIZE
    app.fly = SimpleNamespace(look=lambda *a: app.looked.append(a), set_from_orbit=lambda o: None)
    app.orbit = SimpleNamespace(reset=lambda: app.looked.append("reset"))
    app.looked = []
    app.menu = Menu(None, app._menu_rows, app._menu_do)
    return app


def click(app, name):  # noqa: F811
    """Press the middle of a line, as a hand on a mouse would."""
    app.menu.fit(*SIZE)
    app.menu.image()
    y0, y1 = next((a, b) for a, b, n in app.menu.spots if n == name)
    x, y = MARGIN + 60 * app.menu.scale, MARGIN + (y0 + y1) / 2 * app.menu.scale
    app.on_mouse_press_event(round(x), round(y), 1)
    app.on_mouse_release_event(round(x), round(y), 1)


def names(app):  # noqa: F811
    return [r[0] for r in app._menu_rows() if not isinstance(r, str)]


def test_open_it_and_shut_it(window):
    window._left = 1
    click(window, "menu")
    assert window.menu.open
    click(window, "menu")
    assert not window.menu.open
    click(window, "menu")
    press(window, "ESCAPE")
    assert not window.menu.open and not window.closed and not window._notice[0]  # Esc only shuts the menu
    click(window, "menu")
    window.on_mouse_press_event(900, 500, 1)
    assert not window.menu.open and window._buttons == {1}  # a click beside it does what it always did


def test_each_line_does_what_its_key_does(window):
    window._left = 1
    click(window, "menu")
    click(window, "dark")
    assert window.controls.buttons["CAPTURE"]
    assert next(r for r in window._menu_rows() if r[0] == "dark")[3] is True
    click(window, "dark")
    assert not window.controls.buttons["CAPTURE"]
    before = window.controls.p
    click(window, "next")
    assert window.controls.p == before + 1 and not window._keys_down
    click(window, "reset")
    assert "reset" in window.looked and window.menu.open
    click(window, "record")
    assert window._record_next


def test_opening_the_search_leaves_every_letter_for_typing(window):
    window._left = 1
    click(window, "menu")
    click(window, "find")
    assert window._search == "" and not window.menu.open and not window._menu_up()
    window.on_unicode_char_entered("f")
    assert window._search == "f"
    press(window, "ESCAPE")
    click(window, "menu")
    click(window, "profiles")
    assert window.profile_panel.open and not window._menu_up()
    window.on_unicode_char_entered("l")
    assert window.profile_panel.query == "l"


def test_quitting_takes_two_clicks(window):
    window._left = 1
    click(window, "menu")
    click(window, "quit")
    assert not window._quit_next and "again" in window._menu_rows()[-1][1]
    click(window, "quit")
    assert window._quit_next and not window.closed  # the window shuts it, not the click


def test_hide_everything_and_come_back(window):
    window._left = 1
    click(window, "menu")
    click(window, "clean")
    assert window.clean and not window._menu_up() and "U" in window._notice[0]
    window.on_mouse_press_event(40, 25, 1)  # nothing is there to click now
    assert not window.menu.open
    window.on_mouse_release_event(40, 25, 1)
    press(window, "U")
    assert window._menu_up()


def test_dragging_from_the_menu_does_not_turn_the_view(window):
    window._left = 1
    window.menu.fit(*SIZE)
    window.menu.image()
    window.on_mouse_press_event(30, 25, 1)
    window.on_mouse_drag_event(60, 60, 30, 35)
    assert not window.looked and not window._buttons
    window.on_mouse_release_event(60, 60, 1)
    window.on_mouse_press_event(700, 400, 1)
    window.on_mouse_drag_event(710, 410, 10, 10)
    assert window.looked == [(10, 10)]


def test_it_only_offers_what_works(window):
    assert "play" not in names(window) and "decks" not in names(window)  # a live feed can't pause
    window.audio._is_live = False
    window.link_hud = object()
    assert {"play", "restart", "decks"} <= set(names(window))
    window.mode = "orbit"
    assert "free" not in names(window)
    window.audio, window.visual = None, object()
    assert "pause" in names(window) and not {"find", "next", "dark"} & set(names(window))


@pytest.mark.parametrize("size", [(1280, 800), (2560, 1600), (640, 400), (900, 1400), (3440, 1440)])
def test_all_of_it_fits_in_the_window(window, size):
    window.audio._is_live, window.link_hud = False, object()
    window.menu.open = True
    window.menu.fit(*size)
    wide, tall = window.menu.image().size
    assert wide + MARGIN <= size[0] and tall + MARGIN <= size[1]
