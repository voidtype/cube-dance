"""Mapping mode: one real strip lights up, and a click on the 3D cube says where it is."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from cube_dance.hardware.live import LedOutput
from cube_dance.hardware.model import build_hardware_model
from cube_dance.hardware.strip_map import StripMap
from cube_dance.mapper import Mapper, runway
from cube_dance.render.camera import FlyCamera, OrbitCamera
from cube_dance.render.mapper import BUTTONS, GAP, TALL, WIDE, MapButtons, ray
from tests.test_menu import SIZE, click, window  # noqa: F401
from tests.test_song_search import KEYS, app, press  # noqa: F401

MODEL = build_hardware_model()
NAMES = list(MODEL.fixture_slices)
LONG = [n for n in NAMES if MODEL.fixture_slices[n][1] == 113]


def test_nothing_changes_until_something_is_mapped():
    strips = StripMap(MODEL.fixture_slices)
    assert len(NAMES) == 188 and (strips.order() == np.arange(MODEL.n)).all()


def test_the_lights_sent_out_follow_the_map():
    strips = StripMap(MODEL.fixture_slices)
    a, b = LONG[:2]
    strips.put(a, b, flip=True)
    strips.put(b, a)
    colors = np.random.default_rng(1).random((MODEL.n, 3), np.float32)
    sent = colors[strips.order()]
    (at_a, n), (at_b, _) = MODEL.fixture_slices[a], MODEL.fixture_slices[b]
    assert (sent[at_a:at_a + n] == colors[at_b:at_b + n][::-1]).all()
    assert (sent[at_b:at_b + n] == colors[at_a:at_a + n]).all()
    rest = np.ones(MODEL.n, bool)
    rest[at_a:at_a + n] = rest[at_b:at_b + n] = False
    assert (sent[rest] == colors[rest]).all()


def test_the_output_uses_the_order_except_for_raw_frames():
    sink = SimpleNamespace(send_frame=lambda f: 1, blackout=lambda: None, close=lambda: None)
    out = LedOutput(sink)
    out.order = np.array([2, 1, 0])
    colors = np.arange(9.).reshape(3, 3)
    out.show(colors)
    assert (out._latest == colors[::-1]).all()
    out.show(colors, raw=True)
    assert (out._latest == colors).all()
    out.close()


def test_it_is_kept_in_a_file(tmp_path):
    path = tmp_path / "strip_map.json"
    strips = StripMap(MODEL.fixture_slices, path)
    strips.put(LONG[0], LONG[1], flip=True)
    strips.save()
    again = StripMap(MODEL.fixture_slices, path)
    assert again.places == strips.places and not again.problem
    # Another cube's strips, one of the wrong length, and two in one place
    short = next(n for n in NAMES if MODEL.fixture_slices[n][1] == 18)
    path.write_text(json.dumps({"strips": {"gone": {"place": LONG[0]}, LONG[2]: {"place": short},
                                           LONG[3]: {"place": LONG[4]}, LONG[5]: {"place": LONG[4]}}}))
    again = StripMap(MODEL.fixture_slices, path)
    assert list(again.places) == [LONG[3]] and "3 strips" in again.problem


@pytest.mark.parametrize("text", ["{oh no", "[]", '{"strips": 3}', '{"strips": {"a": 1}}'])
def test_a_broken_file_is_kept_aside(tmp_path, text):
    path = tmp_path / "strip_map.json"
    path.write_text(text)
    strips = StripMap(MODEL.fixture_slices, path)
    assert not strips.places and strips.problem and not path.exists()
    assert (tmp_path / "strip_map.broken.json").read_text() == text


def test_red_is_the_start_green_the_finish_and_the_dot_runs_that_way():
    for n in (18, 25, 113):
        rgb = runway(n, .8)  # half way
        assert (rgb[0] == [1, 0, 0]).all() and (rgb[-1] == [0, 1, 0]).all()
        spots = [int(runway(n, t).sum(1).argmax()) for t in (.1, .6, 1.1, 1.5)]
        assert spots == sorted(spots) and spots[0] < n * .1 and spots[-1] > n * .85


def test_every_strip_can_be_clicked_from_in_front_of_it():
    strips = StripMap(MODEL.fixture_slices)
    m = Mapper(MODEL, strips)
    for name, (first, n) in MODEL.fixture_slices.items():
        m.now = name
        p = MODEL.positions[first + n // 3].astype(float)
        normal = MODEL.normal[first].astype(float)
        assert m.place_at(p + normal * .1, -normal) == name
        assert m.place_at(p - normal * .1, normal) is None  # not through the back of its panel


def test_a_panel_in_front_hides_the_ones_behind():
    m = Mapper(MODEL, StripMap(MODEL.fixture_slices))
    m.now = LONG[0]
    for p in (p for p in MODEL.panels if p["kind"] == "long" and p["face"] == "out"):
        place = m.place_at(p["center"] + p["normal"] * 5, -p["normal"])  # the far side of the cube is in line too
        assert MODEL.fixture_slices[place] in p["spans"]


def test_only_places_of_the_right_length_are_offered():
    m = Mapper(MODEL, StripMap(MODEL.fixture_slices))
    corner = next(p for p in MODEL.panels if p["kind"] == "corner")
    origin, straight = corner["center"] + corner["normal"], -corner["normal"]
    m.now = LONG[0]
    assert m.place_at(origin, straight) is None
    for n in (18, 25):
        m.now = next(s for s in NAMES if MODEL.fixture_slices[s][1] == n)
        assert MODEL.fixture_slices[m.place_at(origin, straight)][1] == n


def test_the_whole_job():
    strips = StripMap(MODEL.fixture_slices)
    m = Mapper(MODEL, strips)
    first, second = NAMES[:2]
    target = next(n for n in reversed(NAMES) if strips.fits(first, n))
    assert m.now == first and not m.flip() and not m.cancel()
    assert m.wire(0).any(1).sum() == strips.slices[first][1]  # only that strip is lit
    assert m.click(target) and m.placed and m.flip() and strips.places[first].flip
    # The dot is at the same real light on both
    at, n = strips.slices[first]
    assert np.allclose(m.picture(.4)[strips.order()][at:at + n], m.wire(.4)[at:at + n])
    m.next()
    assert m.now == second and not m.placed
    assert not m.click(target) and m.now == first  # taken: look at that one, change nothing
    assert strips.places[first].name == target
    assert m.cancel() and m.now == first and not strips.places
    for _ in NAMES:
        m.click(m.now)
        m.next()
    assert m.now is None and len(strips.places) == 188 and not m.wire(0).any()
    assert "188 of 188" in m.lines()[0] and m.where() is None
    m.click(first)
    assert m.now == first
    m.now = None
    m.back()
    assert m.now == NAMES[-1]


@pytest.mark.parametrize("cam", [OrbitCamera(), FlyCamera()])
def test_the_mouse_points_at_what_is_drawn_there(cam):
    cam.aspect = 1.6
    p = np.array([.4, .3, .2])
    q = cam.proj_matrix() @ cam.view_matrix() @ np.append(p, 1)
    x, y = (q[0] / q[3] + 1) / 2 * 1280, (1 - q[1] / q[3]) / 2 * 800
    start, way = ray(cam, x, y, (1280, 800))
    assert np.linalg.norm(np.cross(p - start, way)) < 1e-6 and (p - start) @ way > 0


@pytest.mark.parametrize("size", [(1280, 800), (2560, 1600), (640, 400)])
def test_the_buttons_stay_on_screen_and_hang_beside_the_strip(size):
    buttons, cam = MapButtons(None), OrbitCamera()
    cam.aspect = size[0] / size[1]
    for name in NAMES:
        first, n = MODEL.fixture_slices[name]
        buttons.put(cam, MODEL.positions[first:first + n], *size)
        (x, y), (w, h) = buttons.at, buttons.size()
        assert 0 <= x and 0 <= y and x + w <= size[0] and y + h <= size[1]
    for i, (name, _) in enumerate(BUTTONS):
        k = buttons.scale
        at = buttons.at[0] + (GAP + i * (WIDE + GAP) + WIDE / 2) * k, buttons.at[1] + (GAP + TALL / 2) * k
        assert buttons.press(*at, size, size) == name
        assert buttons.press(at[0] / 2, at[1] / 2, (size[0] / 2, size[1] / 2), size) == name  # a Retina screen
    assert buttons.press(buttons.at[0] - 5, buttons.at[1], size, size) is None


@pytest.fixture
def mapping(window, tmp_path):  # noqa: F811
    window._left = 1
    window.model = MODEL
    window.strips = StripMap(MODEL.fixture_slices, tmp_path / "strip_map.json")
    window.map_buttons = MapButtons(None)
    window.orbit = OrbitCamera()
    window.orbit.aspect = 1.6
    window.fly = FlyCamera()
    window.leds = SimpleNamespace(order=None)
    window.wnd.keys = SimpleNamespace(**vars(KEYS), LEFT="LEFT", RIGHT="RIGHT", DELETE="DELETE")
    click(window, "menu")
    click(window, "map")
    return window


def tap(app, x, y):  # noqa: F811
    app.on_mouse_press_event(x, y, 1)
    app.on_mouse_release_event(x, y, 1)


def spot(app):  # noqa: F811
    """Somewhere on screen that the lit strip can be clicked."""
    for y in range(100, 700, 10):
        for x in range(200, 1100, 10):
            place = app._map_place(x, y)
            if place:
                return x, y, place


def test_click_flip_cancel_next_in_the_window(mapping):
    m = mapping.mapper
    assert m and mapping.mode == "orbit" and not mapping._menu_up()
    x, y, place = spot(mapping)
    mapping.on_mouse_position_event(x, y, 0, 0)
    assert m.hover == place
    mapping.on_mouse_press_event(x, y, 1)
    mapping.on_mouse_drag_event(x + 40, y, 40, 0)
    mapping.on_mouse_release_event(x + 40, y, 1)
    assert not mapping.strips.places and mapping.orbit.azimuth_deg != 35  # that turned the cube
    mapping.orbit.azimuth_deg = 35
    strip = m.now
    tap(mapping, x, y)
    saved = lambda: json.loads(mapping.strips.path.read_text())["strips"]  # noqa: E731
    assert saved() == {strip: {"place": place, "flip": False}}

    def button(i):
        mapping.map_buttons.put(mapping.orbit, m.where(), *SIZE)
        left, top = mapping.map_buttons.at
        tap(mapping, left + GAP + i * (WIDE + GAP) + 10, top + GAP + 10)

    button(1)
    assert saved()[strip]["flip"] and (mapping.leds.order == mapping.strips.order()).all()
    button(2)
    assert not saved() and m.now == strip
    tap(mapping, x, y)
    button(0)
    assert m.now != strip and saved()
    press(mapping, "LEFT", "F", "BACKSPACE", "ENTER")
    assert not saved()
    press(mapping, "N", "NUMBER_0", "O")  # the show's keys do nothing here
    assert not mapping.controls.buttons.get("CAPTURE")
    press(mapping, "ESCAPE")
    assert mapping.mapper is None and mapping.mode == "fly" and not mapping.closed and mapping._menu_up()
    press(mapping, "Y")
    assert mapping.mapper


def test_a_full_disk_is_said_and_the_map_stays(mapping):
    mapping.strips.path = mapping.strips.path / "not" / "there"
    x, y, _ = spot(mapping)
    tap(mapping, x, y)
    assert mapping.strips.places and "NOT SAVED" in mapping.mapper.lines()[-1]


def test_the_cube_shows_only_that_strip_and_the_show_returns(mapping):
    sent = []
    mapping.leds = SimpleNamespace(show=lambda c, raw=False: sent.append((c.copy(), raw)))
    mapping.audio, mapping.link, mapping.show, mapping._pattern_time = None, None, None, 0.
    mapping.visual = SimpleNamespace(update=lambda model, t, f: model.colors.fill(.5))
    mapping._decay_pad_glow = lambda dt: None
    mapping._step(.1)
    colors, raw = sent[-1]
    assert raw and colors.any(1).sum() == MODEL.fixture_slices[mapping.mapper.now][1]
    mapping._toggle_mapping()
    mapping._step(.1)
    assert (sent[-1][0] == .5).all() and not sent[-1][1]
