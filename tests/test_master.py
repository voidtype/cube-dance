"""The lights keep their own time: nothing the window does may hold them up."""

import threading
import time
from types import SimpleNamespace

import numpy as np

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
    assert window._stuck == "bad picture" and window._master.is_alive()
    fail[0] = False
    time.sleep(0.3)
    stop(window)
    assert window._stuck == ""
    assert capsys.readouterr().err.count("ValueError: bad picture") == 1  # said once, not 60 times a second


def test_a_step_draws_sends_and_reads_the_decks_without_the_window():
    colors, sent, read = np.zeros((4, 3), np.float32), [], []
    window = object.__new__(CubeWindow)  # no window and no graphics exist
    vars(window).update(
        audio=None, paused=False, _pattern_time=0., show=None, model=SimpleNamespace(colors=colors), dj_link_demo=False,
        visual=SimpleNamespace(update=lambda model, t, features: model.colors.fill(t)), _decay_pad_glow=lambda dt: None,
        leds=SimpleNamespace(show=lambda c: sent.append(c.copy())), _zoomed=frozenset(),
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
