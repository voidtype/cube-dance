"""The two practice CDJs: what they play and what they tell the lights."""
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
from cube_dance.cdj import CdjMix
from cube_dance.cdj_app import CdjWindow
from cube_dance.cdj_link import HOST, CdjSender, CdjSound, position_packet, status_packet
from cube_dance.dj_link import DirectLinkMonitor
from cube_dance.dj_link_db import DbServerClient, query_dbserver_port
from cube_dance.rekordbox import Library, LibrarySong, read_tags
from cube_dance.render.mixer import CDJ_BUTTONS, ORIGINS, CdjPanel
from cube_dance.song import BeatGrid, Cue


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


def test_picking_a_song_in_the_window(mix, monkeypatch):
    keys = SimpleNamespace(ACTION_PRESS=1, ACTION_RELEASE=0, **{k: k for k in (
        "ESCAPE", "BACKSPACE", "UP", "DOWN", "LEFT", "RIGHT", "ENTER", "SPACE", "NUMBER_1", "NUMBER_2", "L", "Y")})
    app = object.__new__(CdjWindow)
    vars(app).update(mix=mix, search=None, pick=0, load_to=0, skip=False, shift=False, wnd=SimpleNamespace(keys=keys), mute=True)

    def press(*names):
        for name in names:
            app.on_key_event(name, 1, None)
            app.on_key_event(name, 0, None)

    app.on_key_event("L", 1, None)
    app.on_unicode_char_entered("l")  # the window sends the opening key as text too
    for ch in "harb":
        app.on_unicode_char_entered(ch)
    assert app.search == "harb" and "Harbour Lights" in app.lines()[1]
    press("RIGHT", "ENTER")
    until(lambda: mix.decks[1].song)
    assert mix.decks[1].song.title == "Harbour Lights" and app.search is None
    press("NUMBER_2")
    assert mix.decks[1].playing
    press("RIGHT")
    assert mix.decks[1].seconds == pytest.approx(4 * 60 / 126, abs=.01)
    press("SPACE")
    assert not mix.decks[1].playing


def test_cube_dance_follows_the_app_only_on_this_computer(monkeypatch):
    seen = {}
    monkeypatch.setattr("cube_dance.app.run", lambda **kw: seen.update(kw))
    assert cli.main(["--cdj"]) == 0
    assert isinstance(seen["audio_file"], CdjSound) and seen["dj_link_udp"] and seen["dj_link_bind"] == HOST
    assert not seen["dj_link_announce"] and seen["genre_looks"] and seen["song_programs"]
    with pytest.raises(SystemExit):
        cli.main(["--cdj", "--live"])
