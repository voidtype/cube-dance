"""The two practice CDJs: what they play and what they tell the lights."""
import struct
from pathlib import Path

import numpy as np
import pytest

from cube_dance.audio.file import AudioFile
from cube_dance.cdj import CdjMix
from cube_dance.dj_link_db import TrackBundle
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
    songs = [song(tmp_path, "1", "Night Swim", 120, cues=(Cue(2.), Cue(8., hot="B"))), song(tmp_path, "2", "Harbour Lights", 126)]
    return CdjMix(Library(songs), load=tone)


def load(mix, deck, n):
    mix.load(deck, mix.library.songs[n]).join(10)
    assert not mix.problem


def play(mix, seconds):
    out = [np.empty((512, 2), "f4") for _ in range(round(seconds * mix.sr / 512))]
    for block in out:
        mix.render(block)
    return np.concatenate(out)


def test_tells_the_lights_what_a_cdj_would(mix):
    link = mix.link
    assert link.on_air_deck() is None and not link.current().decks and link.active_track() is None
    load(mix, 0, 0)
    assert link.on_air_deck() is None  # loaded isn't playing
    mix.control(0, "play")
    assert np.abs(play(mix, 1)).max() > .3
    deck, bundle = link.on_air_deck()
    assert (deck.title, deck.artist, deck.number, deck.info.genre) == ("Night Swim", "Luke", 1, "Techno")
    assert deck.elapsed == pytest.approx(3, abs=.02)  # it starts at the memory cue
    assert deck.elapsed + deck.remaining == pytest.approx(60)
    assert bundle.detail.is_detail and bundle.preview.is_color
    track = link.active_track()
    assert track.phrase.name == "Intro 2" and track.next_phrase.name.startswith("Chorus")
    assert track.next_phrase_in == pytest.approx(16 - track.elapsed, abs=.05) and track.mood == "high"
    bpm, phase, own = link.active_tempo()
    assert bpm == pytest.approx(120) == own and phase == pytest.approx(track.elapsed * 2 % 1, abs=.05)
    mix.control(0, "tempo", 1.)
    assert link.active_tempo()[0] == pytest.approx(134.4)
    assert link.active_lookahead().is_quiet() in (True, False)


def test_the_lights_follow_the_fader(mix):
    load(mix, 0, 0)
    load(mix, 1, 1)
    mix.control(0, "play")
    mix.control(1, "play")
    assert mix.link.on_air_deck()[0].title == "Night Swim"  # B is playing but its channel is down
    mix.control(0, "crossfade", .5)
    assert mix.link.on_air_deck(prefer=1)[0].title == "Night Swim"
    assert mix.spare_deck() in (0, 1)
    mix.control(0, "crossfade", 1.)
    assert mix.link.on_air_deck(prefer=1)[0].title == "Harbour Lights"
    assert mix.link.active_track().title == "Harbour Lights"
    assert mix.spare_deck() == 0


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
        assert mix.link.active_tempo() is None
        mix.link.current()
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
    panel.press(ORIGINS[1] + 300, 90)
    assert mix.decks[1].scratch_target is not None
    panel.release()
    assert mix.decks[1].scratch_target is None


def test_reads_the_library_rows():
    row = ("7", "Café del Mar", "Energy 52", None, "Trance", "Am", None, None, 0, 13200, 400, "/music/cafe.wav", "/PIONEER/USBANLZ/1/ANLZ0000.DAT", "cafe.wav")
    lib = Library.from_rows(Path("/share"), [row, ("8", None, None, None, None, None, None, None, None, None, None, "/music/loop.wav", None, "loop.wav")],
                            [("7", 1500, -1, 0, None), ("7", 9000, 13000, 5, "drop"), ("7", 1, -1, 99, "")])
    song = lib.search("cafe energy")[0]
    assert song.bpm == 132 and song.year is None and song.analysis == Path("/share/PIONEER/USBANLZ/1/ANLZ0000.DAT")
    assert [(c.time, c.hot, c.name, c.loop_end) for c in song.cues] == [(1.5, "", "", None), (9.0, "D", "drop", 13.0)]
    assert lib.search("loop")[0].title == "loop"
