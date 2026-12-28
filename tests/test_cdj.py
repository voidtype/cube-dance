"""The two practice CDJs: what they play and what they tell the lights."""
import dataclasses
import random
import socket
import struct
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cube_dance import cli
from cube_dance.audio.file import AudioFile
from cube_dance.automix import AutoMix, in_key
from cube_dance.cdj import CdjMix
from cube_dance.cdj_app import CdjWindow, songs_with_looks
from cube_dance import dj_link_udp as udp
from cube_dance.cdj_link import HOST, SOUND, CdjSender, CdjSound, position_packet, status_packet
from cube_dance.dj_link import DirectLinkMonitor
from cube_dance.dj_link_db import DbServerClient, query_dbserver_port
from cube_dance.rekordbox import Library, LibrarySong, read_tags
from cube_dance.render.browser import HEAD, NAMES, ROW, SongBrowser
from cube_dance.render.mixer import CDJ_BUTTONS, ORIGINS, CdjPanel
from cube_dance.song import BeatGrid, Cue
from cube_dance.songmatch import SongPrograms


def tag(name, header, body):
    return name + struct.pack(">II", 12 + len(header), 12 + len(header) + len(body)) + header + body


def anlz(*tags):
    return b"PMAI" + struct.pack(">II", 28, 28 + sum(map(len, tags))) + bytes(16) + b"".join(tags)


def song(tmp_path, id, title, bpm, seconds=60, **extra):
    """A song whose analysis files hold a grid, one phrase change and both waveforms."""
    beats = int(seconds * bpm / 60)
    grid = b"".join(struct.pack(">HHI", i % 4 + 1, round(bpm * 100), round(i * 60000 / bpm)) for i in range(beats))
    phrases = b"".join(struct.pack(">HHH", n, at, kind) + bytes(18) for n, at, kind in ((1, 1, 1), (2, 33, 5)))
    dat = tmp_path / f"{id}.DAT"
    dat.write_bytes(anlz(tag(b"PQTZ", bytes(12), grid)))
    dat.with_suffix(".EXT").write_bytes(anlz(
        tag(b"PWV5", bytes(12), b"\xff\xfc" * (seconds * 150)), tag(b"PWV4", bytes(12), bytes([9] * 6) * 1200),
        tag(b"PSSI", struct.pack(">IH", 24, 2) + struct.pack(">H6xH4x", 1, beats), phrases)))
    return LibrarySong(id, title, Path(f"{id}.wav"), "Luke", bpm=float(bpm), seconds=float(seconds), analysis=dat,
                       genre="Techno", words=f"{title} luke".lower(), **extra)


def tone(path):
    t = np.arange(44100 * 60) / 44100
    return AudioFile(np.column_stack([.4 * np.sin(2 * np.pi * 220 * t)] * 2), 44100)


@pytest.fixture
def mix(tmp_path):
    songs = [song(tmp_path, "1", "Night Swim", 120, cues=(Cue(2.), Cue(8., "drop", "B", None, 9.))), song(tmp_path, "2", "Harbour Lights", 126)]
    return CdjMix(Library(songs), load=tone)


def load(mix, deck, n):
    mix.load(deck, mix.library.songs[n]).join(10)
    assert not mix.problem


def play(mix, seconds):
    out = [np.empty((512, 2), "f4") for _ in range(round(seconds * mix.sr / 512))]
    for block in out:
        mix.render(block)
    return np.concatenate(out)


@pytest.fixture
def wired(mix):
    """The decks joined to Cube Dance's own CDJ and sound inputs, on spare ports."""
    sound = CdjSound(port=0)
    sound.start()
    # The song finder's port is only known once it's listening, and Cube Dance's once it is
    sender = CdjSender(mix, sound_port=sound.port, songs_port=0)
    link = DirectLinkMonitor(bind_address=HOST, ports=(0, 0, 0), portmapper_port=sender.songs.port)
    sender.ports = link._rx.bound_ports
    yield SimpleNamespace(mix=mix, link=link, sound=sound, sender=sender)
    sender.close()
    link.close()
    sound.close()


def until(check, link=None, seconds=8):
    end = time.monotonic() + seconds
    while not (found := check()):
        if link is not None:
            link.current()  # as Cube Dance does each time it draws
        assert time.monotonic() < end, "never happened"
        time.sleep(.02)
    return found


def test_cube_dance_hears_and_sees_what_real_players_would_send(wired):
    mix, link, sound = wired.mix, wired.link, wired.sound
    assert sound.error and not sound.active
    load(mix, 0, 0)
    until(lambda: link.current().decks)
    assert link.on_air_deck() is None  # loaded isn't playing
    mix.control(0, "play")
    stop = threading.Event()

    def clock():
        begin = time.monotonic()
        while not stop.wait(.005):
            while mix.frames / mix.sr < time.monotonic() - begin:
                mix.render(np.empty((512, 2), "f4"))

    thread = threading.Thread(target=clock)
    thread.start()
    try:
        until(lambda: (t := link.active_track()) and t.phrases and t.cues and t.grid, link)
        deck, bundle = link.on_air_deck()
        assert (deck.title, deck.artist, deck.number, deck.info.genre) == ("Night Swim", "Luke", 1, "Techno")
        assert bundle.detail.is_detail and bundle.preview.is_color
        track = link.active_track()
        assert track.elapsed == pytest.approx(mix.decks[0].seconds, abs=.06)
        assert [(c.time, c.hot, c.name) for c in track.cues] == [(2., "", ""), (8., "B", "drop")] and track.cues[1].loop_end == 9
        assert track.phrases[0].name == "Intro 2" and track.phrases[1].time == pytest.approx(16) and track.mood == "high"
        assert np.allclose(track.grid.times, mix.decks[0].bundle.grid.times)
        assert until(lambda: link.active_tempo(), link)[0] == pytest.approx(120, abs=.1)
        mix.control(0, "tempo", 1.)
        until(lambda: abs(link.active_tempo()[0] - 134.4) < .1, link)
        assert sound.active and not sound.error and np.abs(sound.window_at(0, 2048)).max() > .3
        # B plays with its channel down, then the fader goes across
        load(mix, 1, 1)
        mix.control(1, "play")
        time.sleep(.3)
        assert link.on_air_deck()[0].title == "Night Swim"
        mix.control(0, "crossfade", 1.)
        until(lambda: (d := link.on_air_deck()) and d[0].title == "Harbour Lights", link)
        until(lambda: link.active_track().title == "Harbour Lights", link)
    finally:
        stop.set()
        thread.join()
    until(lambda: sound.error and not sound.active)  # the app was closed


def test_the_song_server_shrugs_off_strangers(wired):
    with socket.create_connection((HOST, wired.sender.songs.port)) as stranger:
        stranger.sendall(b"GET / HTTP/1.1\r\n\r\n" * 3)
    assert query_dbserver_port(HOST, portmapper_port=wired.sender.songs.port)
    with DbServerClient(HOST, query_dbserver_port(HOST, portmapper_port=wired.sender.songs.port)) as client:
        assert client.fetch_metadata(3, 1, 999) is None and client.fetch_grid(3, 1, 999) is None


def test_only_this_computer_is_ever_addressed(wired):
    sent = []
    wired.sender._sock = SimpleNamespace(sendto=lambda data, to: sent.append(to), close=lambda: None)
    wired.sender._sound = SimpleNamespace(sendto=lambda data, to: sent.append(to), close=lambda: None)
    play(wired.mix, .1)
    until(lambda: len(sent) > 20)
    assert {host for host, _ in sent} == {"127.0.0.1"}


def test_cue_jump_hot_cue_and_the_end(mix):
    load(mix, 0, 0)
    d = mix.decks[0]
    assert d.seconds == pytest.approx(2)
    mix.control(0, "play")
    play(mix, 1)
    mix.control(0, "jump", 4)
    assert d.seconds == pytest.approx(5, abs=.02)  # four beats are two seconds here
    mix.control(0, "jump", -400)
    assert 0 <= d.seconds < .5
    mix.control(0, "hot", 1)
    assert d.seconds == pytest.approx(8) and d.playing
    mix.control(0, "cue")
    assert d.seconds == pytest.approx(2) and not d.playing
    mix.control(0, "seek", .5)
    mix.control(0, "cue")  # paused somewhere new: that's the cue point now
    mix.control(0, "play")
    play(mix, 1)
    mix.control(0, "cue")
    assert d.seconds == pytest.approx(30, abs=.01)
    mix.control(0, "seek", .99)
    mix.control(0, "play")
    out = play(mix, 2)
    assert not d.playing and not out[-4800:].any()  # stops, doesn't loop
    mix.control(0, "play")
    assert not d.playing


def test_sync_matches_tempo_and_the_bar(mix):
    load(mix, 0, 0)
    load(mix, 1, 1)
    mix.control(0, "play")
    play(mix, 3.3)
    mix.control(1, "play")
    play(mix, .7)
    mix.control(1, "sync")
    a, b = mix.decks
    assert a.bpm == pytest.approx(b.bpm, rel=1e-3)
    play(mix, 5)
    assert abs((sum(a.beat()) - sum(b.beat()) + 2) % 4 - 2) < .03


def test_loading_keeps_the_faders_and_survives_a_missing_file(mix):
    mix.control(1, "level", .4)
    load(mix, 1, 1)
    assert mix.decks[1].level == .4 and mix.version == 1

    def missing(path):
        raise FileNotFoundError(path)

    mix._load_audio = missing
    mix.load(1, mix.library.songs[0]).join(10)
    assert "Couldn't load Night Swim" in mix.problem and mix.decks[1].song.title == "Harbour Lights"
    assert mix.loading == [None, None]


def test_a_song_with_no_or_broken_analysis_still_plays(mix, tmp_path):
    broken = tmp_path / "bad.DAT"
    broken.write_bytes(b"PMAI" + bytes(40))
    for analysis in (None, broken, tmp_path / "gone.DAT"):
        plain = LibrarySong("9", "Plain", Path("p.wav"), analysis=analysis)
        assert plain.bundle().grid is None
        mix.load(0, plain).join(10)
        mix.control(0, "jump", 4)
        mix.control(0, "sync")
        assert mix.decks[0].bpm is None
        assert len(status_packet(1, mix.decks[0], True, True)) == 204 and len(position_packet(1, mix.decks[0])) == 60
    with pytest.raises(ValueError):
        read_tags(b"nope")


def test_search_puts_real_songs_first():
    def entry(id, title, artist="", bpm=None, seconds=None, ext="wav"):
        return LibrarySong(id, title, Path(f"/{id}.{ext}"), artist, bpm=bpm, seconds=seconds, words=f"{title} {artist}".lower().strip())

    lib = Library([entry("1", "Sand hit"), entry("2", "Quicksand", "Bo", 120, 200), entry("3", "Sandstorm", "Darude", 136, 445, "mp3"),
                   entry("4", "Sandstorm", "Darude", 136, 445)])
    assert [s.id for s in lib.search("sand")] == ["4", "2", "1"]  # the lossless copy, and one line for both
    assert [s.id for s in lib.search("dar storm")] == ["4"]
    assert lib.search("") == [] == lib.search("zzz")


def test_panel_buttons(mix):
    panel = CdjPanel(None, mix)
    assert panel.image().size[0] == 1500
    load(mix, 1, 1)
    assert panel.image().getbbox()
    middle = {text: ORIGINS[1] + at + w / 2 for at, w, text, _, _ in CDJ_BUTTONS}
    panel.press(middle["Load"], 30)
    assert panel.wants == 1
    assert mix.decks[1].key_lock  # on until it's turned off, and it stays off for the next song
    panel.press(middle["Key"], 30)
    load(mix, 1, 1)
    assert not mix.decks[1].key_lock
    panel.press(middle["Key"], 30)
    assert mix.decks[1].key_lock
    panel.press(middle["4>"], 30)
    assert mix.decks[1].seconds == pytest.approx(4 * 60 / 126, abs=.01)
    d = mix.decks[1]
    mix.control(1, "crossfade", 1.)
    mix.control(1, "seek", .5)
    mix.control(1, "play")
    panel.press(ORIGINS[1] + 300, 90)  # hold it: it stops
    play(mix, .5)
    assert d.seconds == pytest.approx(30, abs=.01)
    for x in range(300, 451, 10):  # a second to the right is a second back
        panel.move(ORIGINS[1] + x)
        play(mix, .02)
    assert np.abs(play(mix, .02)).max() >= 0 and d.seconds == pytest.approx(29, abs=.1)
    panel.move(ORIGINS[1] - 300)  # a fast pull the other way still ends up under the hand
    play(mix, 1)
    assert d.seconds == pytest.approx(34, abs=.02)
    panel.release()
    assert d.scratch_target is None and d.playing and d.seconds == pytest.approx(34, abs=.02)
    panel.press(ORIGINS[1] + 139, 213)  # a quarter of the way along the lower one
    assert d.seconds == pytest.approx(15, abs=.1) and d.playing
    panel.move(ORIGINS[1] + 278)
    panel.release()
    assert d.seconds == pytest.approx(30, abs=.1)


def test_reads_the_library_rows():
    row = ("7", "Café del Mar", "Energy 52", None, "Trance", "Am", None, None, 0, 13200, 400, "/music/cafe.wav", "/PIONEER/USBANLZ/1/ANLZ0000.DAT", "cafe.wav")
    lib = Library.from_rows(Path("/share"), [row, ("8", None, None, None, None, None, None, None, None, None, None, "/music/loop.wav", None, "loop.wav")],
                            [("7", 1500, -1, 0, None), ("7", 9000, 13000, 5, "drop"), ("7", 1, -1, 99, "")])
    song = lib.search("cafe energy")[0]
    assert song.bpm == 132 and song.year is None and song.analysis == Path("/share/PIONEER/USBANLZ/1/ANLZ0000.DAT")
    assert [(c.time, c.hot, c.name, c.loop_end) for c in song.cues] == [(1.5, "", "", None), (9.0, "D", "drop", 13.0)]
    assert lib.search("loop")[0].title == "loop"


class Overlay:
    """Stands in for a HudOverlay: one image pixel is one window pixel."""

    def __init__(self, top, tall):
        self.top, self.tall = top, tall

    def image_point(self, x, y, *_, **__):
        return (x, y - self.top) if self.top <= y < self.top + self.tall else None

    def image_x(self, x, *_):
        return x

    def set_text(self, lines):
        self.text = lines


@pytest.fixture
def window(mix):
    keys = SimpleNamespace(ACTION_PRESS=1, ACTION_RELEASE=0, **{k: k for k in (
        "ESCAPE", "BACKSPACE", "UP", "DOWN", "LEFT", "RIGHT", "ENTER", "SPACE", "NUMBER_1", "NUMBER_2", "L", "Y", "K", "A")})
    app = object.__new__(CdjWindow)
    app.looks = tuple(mix.library.songs)
    app.begin()
    vars(app).update(mix=mix, wnd=SimpleNamespace(keys=keys, size=(1500, 800), buffer_size=(1500, 800)), mute=True, left=1,
                     panel=CdjPanel(None, mix), list_hud=Overlay(0, 370), held_hud=Overlay(0, 1))
    app.panel.hud = Overlay(380, 420)
    app.draw = lambda: app.browser.image(1500, 370, typed=app.search, typing=app.typing, songs=app.songs(), picked=app.pick,
                                         hover=app.hover, stars=app.stars, decks=(None, None), hint="", note="")
    app.draw()
    return app


def row(n):
    return 400, HEAD + NAMES + ROW * n + 10


def press(app, *names):
    for name in names:
        app.on_key_event(name, 1, None)
        app.on_key_event(name, 0, None)


def test_click_selects_double_click_loads_and_drag_picks_the_deck(window, mix):
    window.on_mouse_press_event(*row(1), 1)
    window.on_mouse_release_event(*row(1), 1)
    assert window.pick == 1 and mix.loading == [None, None] and mix.decks[0].song is None
    window.on_mouse_press_event(*row(1), 1)
    window.on_mouse_release_event(*row(1), 1)
    until(lambda: mix.decks[0].song)  # the free deck
    assert mix.decks[0].song.title == "Harbour Lights"
    # Drag the other one to deck B
    window.on_mouse_press_event(*row(0), 1)
    window.on_mouse_drag_event(402, row(0)[1], 2, 0)
    assert window.held is None  # a shaky click isn't a drag
    window.on_mouse_drag_event(1100, 600, 800, 400)
    assert window.held.title == "Night Swim" and window.deck_at(1100, 600) == 1
    window.on_mouse_release_event(1100, 600, 1)
    until(lambda: mix.decks[1].song)
    assert mix.decks[1].song.title == "Night Swim" and window.held is None
    # Dropped back on the list: nothing happens
    window.on_mouse_press_event(*row(1), 1)
    window.on_mouse_drag_event(500, 100, 200, 0)
    window.on_mouse_release_event(500, 100, 1)
    assert mix.loading == [None, None] and mix.decks[1].song.title == "Night Swim"
    window.on_mouse_press_event(1100, 380 + 213, 1)  # the decks still work
    assert mix.decks[1].seconds > 10


def test_type_to_find_a_song(window, mix):
    window.on_key_event("L", 1, None)
    window.on_unicode_char_entered("l")  # the window sends the opening key as text too
    for ch in "harb":
        window.on_unicode_char_entered(ch)
    assert window.search == "harb" and [s.title for s in window.songs()] == ["Harbour Lights"]
    press(window, "ENTER")
    until(lambda: mix.decks[0].song)
    assert mix.decks[0].song.title == "Harbour Lights" and not window.typing and window.search == "harb"
    press(window, "NUMBER_1")
    assert mix.decks[0].playing
    press(window, "RIGHT")
    assert mix.decks[0].seconds == pytest.approx(4 * 60 / 126, abs=.01)
    press(window, "SPACE")
    assert not mix.decks[0].playing
    window.on_mouse_press_event(604, 25, 1)  # the x empties the box
    assert window.search == "" and window.typing and len(window.songs()) == 2
    for ch in "zzz":
        window.on_unicode_char_entered(ch)
    window.draw()
    press(window, "DOWN", "ENTER", "ESCAPE")
    assert not window.typing and mix.loading == [None, None]


def test_the_list_scrolls_and_keeps_the_selection_in_view():
    songs = [LibrarySong(str(i), f"Song {i}", Path("x.wav")) for i in range(100)]
    b = SongBrowser()
    draw = lambda: b.image(1500, 370, typed="", typing=False, songs=songs, picked=3, hover=4, stars={"1"}, decks=("2", None), hint="", note="")
    draw()
    assert b.rows == 10 and b.hit(400, HEAD + NAMES + 5, 100) == 0 and b.hit(1300, 10, 100) is None
    b.scroll(500, 100)
    assert b.top == 90
    b.show(5, 100)
    assert b.top == 5 and b.hit(400, HEAD + NAMES + 5, 100) == 5
    assert b.image(750, 185, typed="", typing=False, songs=songs[:2], picked=None, hover=None, stars=(), decks=(), hint="", note="").size == (750, 185)
    assert b.top == 0 and b.hit(200, (HEAD + NAMES + ROW * 1.5) / 2, 2) == 1  # half size
    assert b.hit(200, (HEAD + NAMES + ROW * 2.5) / 2, 2) is None


def test_playlists_open_folders_scroll_and_can_be_searched(window, mix):
    row_ = lambda id, name: (id, name, None, None, None, None, None, None, None, 12600, 300, f"/x/{name}.wav", None, "")
    lib = Library.from_rows(Path("/x"), [row_(1, "One"), row_(2, "Two")], [],
                            [("9", "Summer", "root", 1), ("8", " beach ", "9", 0), ("7", "warmup", "root", 0), ("5", "lost", "nowhere", 0)],
                            [("8", 2), ("8", 1), ("7", "1"), ("7", "404")])
    assert [(p.name, p.folders, [s.title for s in p.songs]) for p in lib.playlists] == [
        ("Summer", (), []), ("beach", ("9",), ["Two", "One"]), ("warmup", (), ["One"])]
    mix.library = lib
    line = lambda n: (100, HEAD + ROW * n + 10)
    names = lambda: [p and p.name for p in window.side()]
    assert names() == [None, "Summer", "warmup"]
    window.on_mouse_press_event(*line(1), 1)
    assert names() == [None, "Summer", "beach", "warmup"] and window.playlist is None
    window.on_mouse_press_event(*line(2), 1)
    window.on_mouse_release_event(*line(2), 1)
    assert [s.title for s in window.songs()] == ["Two", "One"]
    window.on_mouse_press_event(*row(1), 1)
    assert window.pressed[0].title == "One"
    window.on_mouse_press_event(100, 25, 1)
    for ch in "warm":
        window.on_unicode_char_entered(ch)
    assert names() == [None, "warmup"]  # typing finds playlists too
    window.on_mouse_press_event(*line(1), 1)
    assert window.search == "" and window.playlist.name == "warmup"
    window.on_mouse_press_event(*line(0), 1)
    assert window.playlist is None and window.songs() == window.looks


def test_songs_with_a_look_are_found_in_the_library():
    def entry(id, title, artist, bpm, seconds):
        return LibrarySong(id, title, Path(f"{id}.wav"), artist, bpm=bpm, seconds=seconds, words=f"{title} {artist}".lower())

    lib = Library([entry("1", "Sandstorm", "Darude", 136, 445), entry("2", "Sandstorm Hit", "Darude", None, 2), entry("3", "Sandstorm", "Someone Else", 90, 200),
                   entry("4", "Nothing Like It", "Nobody", 120, 300)])
    looks, copies = songs_with_looks(lib, SongPrograms())
    assert [s.id for s in looks] == ["1"] and "1" in copies


@pytest.fixture
def network(mix):
    """The decks on this computer's real network address, with Cube Dance's inputs there too."""
    ours = udp._route_local_ip("192.0.2.1")
    if not ours or ours.startswith("127."):
        pytest.skip("no network")
    sound = CdjSound(port=0, source=ours)
    sound.start()
    sender = CdjSender(mix, sound_port=sound.port, songs_port=0, network=ours, hear_port=0)
    link = DirectLinkMonitor(bind_address=ours, ports=(0, 0, 0), portmapper_port=sender.songs.port)
    sender.ports = link._rx.bound_ports
    sender._everyone = (ours,)  # a broadcast needn't come back to the computer that sent it

    def announce(name="cube-dance", number=7):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.sendto(udp.build_keepalive_packet(number, ours, bytes(6), name, 1), (ours, sender._ears.getsockname()[1]))

    yield SimpleNamespace(mix=mix, link=link, sound=sound, sender=sender, ours=ours, announce=announce)
    sender.close()
    link.close()
    sound.close()


def test_on_a_network_only_those_who_announce_themselves_get_the_status(network):
    sent = []
    network.sender._sock.close()
    network.sender._sock = SimpleNamespace(sendto=lambda data, to: sent.append((data[10], to)), close=lambda: None)
    network.sender._everyone = ("everyone",)
    load(network.mix, 0, 0)
    network.mix.control(0, "play")
    until(lambda: play(network.mix, .02) is not None and len({kind for kind, _ in sent}) >= 3)
    assert udp.PACKET_CDJ_STATUS not in {kind for kind, _ in sent} and {to[0] for _, to in sent} == {"everyone"}
    network.announce()
    until(lambda: any(kind == udp.PACKET_CDJ_STATUS for kind, _ in sent))
    assert all((to[0] == network.ours) == (kind == udp.PACKET_CDJ_STATUS) for kind, to in sent)


def test_cube_dance_follows_the_decks_over_a_network(network):
    load(network.mix, 0, 0)
    network.mix.control(0, "play")
    time.sleep(.3)
    assert network.link.on_air_deck() is None and not network.sound.active  # it hasn't announced itself
    assert query_dbserver_port(network.ours, portmapper_port=network.sender.songs.port) is None
    network.announce()
    until(lambda: play(network.mix, .02) is not None and (t := network.link.active_track()) and t.title == "Night Swim" and t.grid, network.link)
    until(lambda: play(network.mix, .02) is not None and network.sound.active)
    assert np.abs(network.sound.window_at(0, 2048)).max() > .3


def test_other_devices_get_no_sound_and_leavers_are_forgotten(network, monkeypatch):
    sent = []
    network.sender._sound.close()
    network.sender._sound = SimpleNamespace(sendto=lambda data, to: sent.append(data), close=lambda: None)
    network.announce("rekordbox", 17)
    until(lambda: network.sender._status_to)
    play(network.mix, .1)
    assert not sent
    network.announce()
    until(lambda: network.sender._sound_to)
    play(network.mix, .1)
    assert sent and all(len(data) <= 1400 for data in sent)  # each fits in one network packet
    monkeypatch.setattr("cube_dance.cdj_link.FORGET", 0.)
    until(lambda: not network.sender._status_to and not network.sender._sound_to)


def test_sound_from_anywhere_else_is_ignored():
    sound = CdjSound(port=0, source="192.0.2.9")
    sound.start()
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as stranger:
        for _ in range(5):
            stranger.sendto(SOUND + np.ones((128, 2), "<f4").tobytes(), (HOST, sound.port))
    time.sleep(.2)
    assert not sound.active
    sound.close()


def test_cube_dance_can_follow_another_computer(monkeypatch, capsys):
    seen = {}
    monkeypatch.setattr("cube_dance.app.run", lambda **kw: seen.update(kw))
    monkeypatch.setattr("cube_dance.dj_link_udp._route_local_ip", lambda to: "192.168.1.30")
    assert cli.main(["--cdj", "192.168.1.20"]) == 0
    assert seen["audio_file"].source == "192.168.1.20" and seen["dj_link_bind"] == "192.168.1.30" and seen["dj_link_announce"]
    monkeypatch.setattr("cube_dance.dj_link_udp._route_local_ip", lambda to: None)
    with pytest.raises(SystemExit):
        cli.main(["--cdj", "192.168.1.20"])
    assert "there's no network to 192.168.1.20" in capsys.readouterr().err


def test_cube_dance_follows_the_app_only_on_this_computer(monkeypatch):
    seen = {}
    monkeypatch.setattr("cube_dance.app.run", lambda **kw: seen.update(kw))
    assert cli.main(["--cdj"]) == 0
    assert isinstance(seen["audio_file"], CdjSound) and seen["dj_link_udp"] and seen["dj_link_bind"] == HOST
    assert not seen["dj_link_announce"] and seen["genre_looks"] and seen["song_programs"]
    with pytest.raises(SystemExit):
        cli.main(["--cdj", "--live"])


# --- Automix ------------------------------------------------------------------

def mixing(mix, **extra):
    auto = AutoMix(mix, lambda: mix.library.songs, rng=random.Random(1), **extra)
    auto.on, auto._fresh, mix.auto = True, True, auto  # as when it's clicked, but at the test's own pace

    def run(seconds, until=lambda: False):
        for _ in range(round(seconds * 50)):
            auto.tick()
            for i in (0, 1):
                deadline = time.monotonic() + 10
                while mix.loading[i] and time.monotonic() < deadline:
                    time.sleep(.001)
            if until():
                return True
            play(mix, .02)
        return False

    return auto, run


def test_automix_starts_and_mixes_the_next_song_in_time(mix):
    auto, run = mixing(mix)
    auto.songs = lambda: [dataclasses.replace(s, seconds=120.) for s in mix.library.songs]  # long enough to pick
    run(.2)
    first = next(d for d in mix.decks if d.playing)
    i = int(mix.decks[1] is first)
    mix.control(i, "seek", .1)
    assert run(60, lambda: auto._blend)
    second = mix.decks[1 - i]
    assert second.song.id != first.song.id and second.low_cut and mix.crossfade == i
    run(2)
    assert first.bpm == pytest.approx(second.bpm, rel=1e-3)
    assert abs((sum(first.beat()) - sum(second.beat()) + 2) % 4 - 2) < .05
    assert mix.volume(i) > mix.volume(1 - i)  # the lights stay with the first until the drop
    takeover = auto._blend[3]
    assert run(40, lambda: second.seconds >= takeover + .1)
    assert mix.volume(1 - i) > mix.volume(i) and first.low_cut and not second.low_cut
    assert run(20, lambda: not auto._blend)
    assert not first.playing and second.playing and mix.crossfade == 1 - i


def test_automix_takes_over_and_gives_back(mix):
    load(mix, 0, 0)
    load(mix, 1, 1)
    mix.control(0, "play")
    play(mix, 1)
    auto, run = mixing(mix)
    run(1)
    assert mix.decks[1].song.title in auto.line  # the song already waiting is the next one
    mix.control(0, "play")
    run(1)
    assert not any(d.playing for d in mix.decks) and auto.line == "Paused"
    mix.control(0, "play")
    run(1)
    mix.control(0, "crossfade", .3)
    auto.tick()
    assert not auto.on and mix.decks[0].playing and mix.crossfade == pytest.approx(.3)


def test_automix_finishes_a_mix_that_was_under_way(mix):
    load(mix, 0, 0)
    load(mix, 1, 1)
    mix.control(0, "play")
    mix.control(1, "play")
    mix.control(0, "crossfade", .6)
    auto, run = mixing(mix)
    assert run(12, lambda: not mix.decks[0].playing)
    assert mix.crossfade == 1 and mix.decks[1].playing


def test_automix_chooses_by_speed_grid_look_and_key():
    make = lambda id, bpm, key, seconds=200., grid=Path(__file__): LibrarySong(id, id, Path(id), bpm=bpm, key=key, seconds=seconds, analysis=grid)
    songs = [make("on", 174., "Am"), make("slow", 128., "Am"), make("plain", 174., "Am"), make("clash", 174., "Bbm"),
             make("fits", 172., "Em"), make("sample", 174., "Am", 10.),
             make("gridless", 174., "Am", grid=None)]
    auto = AutoMix(SimpleNamespace(), lambda: songs, stars={"on", "slow", "clash", "fits", "gridless"})
    assert {auto.choose(None).id for _ in range(60)} == {"on", "slow", "clash", "fits"}  # to start: any with a grid and a look
    auto._played = ["on"]
    after = SimpleNamespace(bpm=174., song=songs[0])
    order = []
    for _ in range(5):
        order.append(auto.choose(after).id)
        auto._played.append(order[-1])
    assert order == ["fits", "clash", "plain", "gridless", "slow"]
    assert auto.choose(after).id != "slow"  # round again, but not the one that's just been on
    auto.songs = lambda: []
    assert auto.choose(after) is None


def test_keys_that_go_together():
    assert in_key("Am", "C") and in_key("Am", "Em") and in_key("8A", "Am") and in_key("F#m", "A") and in_key("Ebm", "Bbm")
    assert not in_key("Am", "Bbm") and not in_key("Am", "") and not in_key("Am", "E")


def test_automix_button(mix):
    panel = CdjPanel(None, mix)
    panel.image()
    mix.auto = AutoMix(mix, lambda: [])
    panel.press(750, 30)
    assert mix.auto.on and panel.image().getbbox()
    panel.press(750, 30)
    assert not mix.auto.on
