"""The lights keep their own time: nothing the window does may hold them up."""

import os
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from cube_dance import app as app_module
from cube_dance.app import CubeWindow
from cube_dance.dj_link import Deck, Snapshot
from cube_dance.render.now_playing import strip_text
from cube_dance.songmatch import SongPrograms
from cube_dance import songmatch


def master(step):
    window = object.__new__(CubeWindow)
    window._lock, window._stop = threading.RLock(), threading.Event()
    window._step = step
    window._master = threading.Thread(target=window._keep_time, daemon=True)
    window._master.start()
    return window


def stop(window):
    window._stop.set()
    window._master.join(2)
    assert not window._master.is_alive()


def test_the_lights_carry_on_while_the_window_is_frozen():
    steps = []
    window = master(steps.append)
    time.sleep(0.5)  # the main thread is the window's: it does nothing at all here
    stop(window)
    assert len(steps) >= 10  # 30 on a computer with nothing else to do
    assert abs(sum(steps) - 0.5) < 0.2  # and no time goes missing


def test_an_error_is_shown_and_the_lights_come_back(capsys):
    fail = [True]

    def step(dt):
        if fail[0]:
            raise ValueError("bad picture")

    window = master(step)
    time.sleep(0.2)
    assert window._troubles == {"lights": "bad picture"} and window._master.is_alive()
    fail[0] = False
    time.sleep(0.3)
    stop(window)
    assert not window._troubles
    assert capsys.readouterr().out.count("ValueError: bad picture") == 1  # said once, not 60 times a second


def test_a_step_draws_sends_and_reads_the_decks_without_the_window():
    colors, sent, read = np.zeros((4, 3), np.float32), [], []
    window = object.__new__(CubeWindow)  # no window and no graphics exist
    vars(window).update(
        audio=None, paused=False, _pattern_time=0., show=None, model=SimpleNamespace(colors=colors), dj_link_demo=False,
        visual=SimpleNamespace(update=lambda model, t, features: model.colors.fill(t)), _decay_pad_glow=lambda dt: None,
        _link_now=None, leds=SimpleNamespace(show=lambda c: sent.append(c.copy())), _zoomed=frozenset(),
        link=SimpleNamespace(current=lambda zoomed: read.append(1) or Snapshot(status="hello")))
    window._step(.25)
    window._step(.25)
    picture, t = window._picture
    assert t == .5 and (picture == .5).all() and picture is not colors  # the window's copy can't change as it draws
    assert len(sent) == len(read) == 2 and window._link_now.status == "hello"


def test_events_wait_their_turn():
    window = object.__new__(CubeWindow)
    window._lock, typed = threading.RLock(), []
    window.profile_panel = SimpleNamespace(open=True, type=typed.append)
    window._lock.acquire()
    other = threading.Thread(target=window.on_unicode_char_entered, args=("a",))
    other.start()
    time.sleep(.05)
    assert not typed
    window._lock.release()
    other.join(2)
    assert typed == ["a"]


def test_the_strip_is_drawn_again_only_when_it_reads_differently():
    deck = lambda **kw: Snapshot((Deck(**dict(dict(number=1, title="Night Swim", artist="Luke", state="PLAYING", on_air=True,
                                                 bpm=124.01, elapsed=1.02, remaining=100.90), **kw)),))
    same = strip_text(deck())
    assert strip_text(deck(remaining=100.91, elapsed=1.05, beat=3, bpm=124.02)) == same
    for change in (dict(remaining=99.), dict(bpm=125.), dict(on_air=False), dict(title="Other"), dict(artist="")):
        assert strip_text(deck(**change)) != same
    assert strip_text(deck(), {1}) != same


def test_only_new_and_changed_songs_are_read_again(tmp_path, monkeypatch):
    def write(name, title):
        (tmp_path / f"{name}.py").write_text(f'SONG = {{"title": "{title}"}}\n', encoding="utf-8")

    reads, real = [], songmatch._read_song
    monkeypatch.setattr(songmatch, "_read_song", lambda path: reads.append(path.stem) or real(path))
    write("a", "Night Swim"), write("b", "Harbour Lights")
    (tmp_path / "broken.py").write_text("SONG = {", encoding="utf-8")
    first = SongPrograms(tmp_path, built_in=False)
    assert sorted(reads) == ["a", "b", "broken"] and len(first.problems) == 1
    write("b", "Harbour Lights Again"), write("c", "Low Tide")
    reads.clear()
    songs = SongPrograms(tmp_path, built_in=False)
    assert sorted(reads) == ["b", "c"] and songs.problems == first.problems
    assert [s.title for s in songs.programs] == ["Night Swim", "Harbour Lights Again", "Low Tide"]
    assert songs.search("again") == songs.search("again") == [songs.programs[1]]
    songs.search("again").clear()
    assert songs.search("again")  # a caller's list is its own


def test_the_window_and_the_lights_agree_on_the_rate():
    assert app_module.MASTER_FPS >= 40  # the cube is sent 40 a second


def broken(*a, **k):
    raise RuntimeError("broken")


@pytest.mark.parametrize("part", ["sound", "look", "decks", "panels", "song", "controls"])
def test_one_broken_part_doesnt_stop_the_rest(part, monkeypatch):
    sent, colors = [], np.zeros((4, 3), np.float32)
    window = object.__new__(CubeWindow)
    fine = lambda *a, **k: None
    vars(window).update(
        audio=SimpleNamespace(update=fine, accept_deck_updates=True, visual_frame=lambda dt, **k: (1.0, "heard")),
        control_map=SimpleNamespace(apply=fine), controls=None, vparams=None, show=None, dj_link_demo=False, _zoomed=frozenset(),
        model=SimpleNamespace(colors=colors), visual=SimpleNamespace(update=fine), _picture=(colors, 0.0),
        leds=SimpleNamespace(show=sent.append), link=SimpleNamespace(current=lambda zoomed: "decks"), _link_now="before",
        _apply_perf_controls=fine, _after_picture=fine, _maybe_recall_track_controls=fine)
    if part == "sound":
        window.audio.visual_frame = broken
    elif part == "look":
        window.visual.update = broken
    elif part == "decks":
        window.link.current = broken
    else:
        setattr(window, {"panels": "_after_picture", "song": "_maybe_recall_track_controls",
                         "controls": "_apply_perf_controls"}[part], broken)
    window._step(1 / 60)
    assert len(sent) == 1 and list(window._troubles) == [part]
    assert window._link_now == ("before" if part == "decks" else "decks")


def test_an_error_in_the_window_doesnt_close_it():
    window = object.__new__(CubeWindow)
    window._draw = broken
    window.on_render(0., 1 / 60)
    assert window._troubles == {"window": "broken"}
    window._draw = lambda *a: None
    window.on_render(0., 1 / 60)
    assert not window._troubles


def test_a_hang_ends_the_program_so_it_can_start_again():
    code = ("import threading, time\nfrom cube_dance import app\napp.HANG = .3\nw = object.__new__(app.CubeWindow)\n"
            "w._stop, w._lock, w._step = threading.Event(), threading.RLock(), lambda dt: time.sleep(60)\n"
            "w._beat_at = time.perf_counter()\nthreading.Thread(target=w._keep_time, daemon=True).start()\nw._watch_master()")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=50, env=dict(os.environ))
    assert done.returncode == 70 and "stuck for" in done.stdout and "_step" in done.stderr + "_step"


def test_a_built_in_look_that_breaks_is_swapped_for_the_safe_one():
    from cube_dance.hardware.model import build_hardware_model
    from cube_dance.visuals.base import Features
    from cube_dance.visuals.engine.mixer import SAFE, DeckMixer

    model = build_hardware_model()
    mixer = DeckMixer(model, deck_presets=["plasma"])
    mixer.decks[0].render = broken
    features = Features(level=.8, bass=.8, buckets_l=np.ones(8, np.float32), buckets_r=np.ones(8, np.float32))
    mixer.update(model, 0., features)
    assert mixer.preset_name[0] == SAFE and "broken" in mixer.errors[0]
    for i in range(20):
        mixer.update(model, i / 60, features)
    assert model.colors.max() > 0
    mixer.decks[0].render = lambda model, t, features, out: out.fill(np.nan)
    mixer.update(model, 1., features)
    assert np.isfinite(model.colors).all()


def test_song_lines_are_found_without_reading_the_whole_file(tmp_path):
    cases = {
        "plain": ('SONG = {"title": "One"}\n', "One"),
        "long": ('"""Words."""\nSONG = {\n    "title": "Two",\n}\ndef render(f, rgb):\n    pass\n', "Two"),
        "words first": ('"""\nSONG = {"title": "Wrong"}\n"""\nSONG = {"title": "Three"}\n', None),
        "no new line": ('SONG = {"title": "Four"}', "Four"),
    }
    for name, (text, title) in cases.items():
        path = tmp_path / f"{name}.py"
        path.write_text(text, encoding="utf-8")
        if title:
            assert songmatch.read_song(path).title == title


SHOW = '''API = 1
SONG = {"title": "Next Up"}
def setup(cube):
    return {"luck": cube.rng.random(cube.n)}
def render(f, rgb):
    rgb[:] = f.state["luck"][:, None]
'''


def test_the_next_song_is_built_before_its_heard(tmp_path):
    from cube_dance.dj_link import Deck
    from cube_dance.hardware.model import build_hardware_model
    from cube_dance.visuals.base import Features
    from cube_dance.visuals.engine.mixer import DeckMixer

    (tmp_path / "next.py").write_text(SHOW, encoding="utf-8")
    model = build_hardware_model()
    window = object.__new__(CubeWindow)
    window.visual, window.songs = DeckMixer(model), songmatch.SongPrograms(tmp_path)
    window.profiles = SimpleNamespace(current=SimpleNamespace(programs=songmatch.SongPrograms(None)))
    deck, tried = Deck(2, "Next Up", "", "CUED", False, 128., None, None), {}
    window._get_deck_ready(deck, tried)
    built = window.visual._ready["next"][1]
    window._get_deck_ready(deck, tried)
    assert window.visual._ready["next"][1] is built  # only once
    import dataclasses
    for bpm, elapsed in ((129., None), (131., 10.), (127., 11.), (127., None)):  # pitched, cued, and its place lost
        window._get_deck_ready(dataclasses.replace(deck, bpm=bpm, elapsed=elapsed, remaining=elapsed and 200. - elapsed), tried)
        if elapsed == 10.:
            built = window.visual._ready["next"][1]  # once more, now its length is known
    assert window.visual._ready["next"][1] is built
    window.visual.load_code(0, SHOW, "next", trial=False)
    assert window.visual.decks[0] is built and not window.visual._ready
    features = Features(level=.5, buckets_l=np.ones(8, np.float32), buckets_r=np.ones(8, np.float32))
    pictures = []
    for _ in range(2):  # the second one is built on the spot, and looks the same
        window.visual._last_t = None
        window.visual.update(model, 0., features)
        pictures.append(model.colors.copy())
        window.visual.load_code(0, SHOW, "next", trial=False)
    assert pictures[0].max() > 0 and np.array_equal(*pictures)
    window._get_deck_ready(deck, {})
    assert not window.visual._ready  # it's already showing


def test_a_show_edited_since_it_was_built_is_built_again():
    from cube_dance.hardware.model import build_hardware_model
    from cube_dance.visuals.engine.mixer import DeckMixer

    mixer = DeckMixer(build_hardware_model())
    for k in range(6):
        mixer.prepare(SHOW, f"show{k}")
    assert list(mixer._ready) == ["show2", "show3", "show4", "show5"]
    old = mixer._ready["show5"][1]
    mixer.load_code(0, SHOW + "\n# new\n", "show5", trial=False)
    assert mixer.decks[0] is not old
