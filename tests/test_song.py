"""Song data for programs: decoding, fetching, choosing the deck, and staying out of the timing."""

import struct
import time
from types import SimpleNamespace

import numpy as np
import pytest

import test_dj_link_db as db
from cube_dance import dj_link
from cube_dance.dj_link_db import (
    ANLZ_TAG_COLOR_DETAIL, ANLZ_TAG_COLOR_PREVIEW, ANLZ_TAG_SONG_STRUCTURE, MSG_ANLZ_TAG, MSG_ANLZ_TAG_REQ, MSG_BEAT_GRID, MSG_BEAT_GRID_REQ,
    MSG_CUE_LIST, MSG_CUE_LIST_EXT, MSG_CUE_LIST_EXT_REQ, MSG_CUE_LIST_REQ, MSG_UNAVAILABLE,
    MetadataCache, TrackBundle, TrackMeta, binary_field, encode_message, int4,
)
from cube_dance.dj_link_udp import LinkSnapshot, PlayerState
from cube_dance.lookahead import TrackLookahead, WaveformEnvelope
from cube_dance.program import program_namespace
from cube_dance.song import (
    BeatGrid, Cue, Track, parse_beat_grid, parse_cues, parse_extended_cues, parse_structure,
)

BEATS = 64  # at 120 BPM, starting with one pickup beat


def grid_blob():
    return bytes(20) + b"".join(
        struct.pack("<HHI8x", (i - 1) % 4 + 1, 12000, 100 + 500 * i) for i in range(BEATS))


def cue(number, flag, start, end=0, name="", rgb=(0, 0, 0), memory_colour=0):
    text = (name + "\0").encode("utf-16-le") if name else b""
    e = bytearray(0x4A) + text + bytes([0, 0, 0, 0, 0x2A, *rgb, 0, 0])
    e[4], e[6], e[0x22] = number, flag, memory_colour
    struct.pack_into("<II", e, 12, start, end)
    struct.pack_into("<H", e, 0x48, len(text))
    struct.pack_into("<I", e, 0, len(e))
    return bytes(e)


CUES = [cue(2, 1, 9000, name="Drop é", rgb=(255, 0, 51)), cue(0, 2, 4000, 6000, memory_colour=5),
        cue(0, 0, 0), cue(1, 1, 100)]


def structure_blob(mood=1, scramble=False, entries=None):
    # (beat, kind, k1, k2, k3, fill, fill beat)
    entries = entries or [(2, 1, 1, 0, 0, 0, 0), (18, 2, 0, 0, 1, 1, 30), (34, 5, 0, 0, 0, 0, 0)]
    body = struct.pack(">H6xH2xBx", mood, 50, 0)
    for i, (beat, kind, k1, k2, k3, fill, fill_beat) in enumerate(entries):
        body += struct.pack(">HHHxBxBxB6xxBxBH", i + 1, beat, kind, k1, k2, 0, k3, fill, fill_beat)
    if scramble:
        key = [0xCB, 0xE1, 0xEE, 0xFA, 0xE5, 0xEE, 0xAD, 0xEE, 0xE9, 0xD2, 0xE9, 0xEB, 0xE1,
               0xE9, 0xF3, 0xE8, 0xE9, 0xF4, 0xE1]
        body = bytes(b ^ (key[i % 19] + len(entries)) % 256 for i, b in enumerate(body))
    size = 18 + len(body)
    return struct.pack("<I", size) + struct.pack(">4sIIIH", b"PSSI", 32, size, 24, len(entries)) + body


def test_beat_grid_and_bars():
    grid = parse_beat_grid(grid_blob())
    assert len(grid.times) == BEATS and grid.times[2] == pytest.approx(1.1)
    assert list(grid.bars[:6]) == [0, 1, 1, 1, 1, 2]
    assert parse_beat_grid(bytes(20)) is None
    with pytest.raises(ValueError):
        parse_beat_grid(bytes(20) + struct.pack("<HHI8x", 9, 0, 0))


@pytest.mark.parametrize("scramble", [False, True])
def test_phrases_plain_and_scrambled(scramble):
    s = parse_structure(structure_blob(scramble=scramble))
    intro, up, chorus = s.phrases(parse_beat_grid(grid_blob()))
    assert (s.mood, intro.name, up.name, chorus.name) == ("high", "Intro 1", "Up 2", "Chorus 2")
    assert (intro.time, intro.end, up.fill, chorus.end) == pytest.approx((0.6, 8.6, 14.6, 24.6))
    assert chorus.kind == "chorus" and intro.fill is None
    assert s.phrases(None) == ()
    high = parse_structure(structure_blob(1, scramble, [(1, 3, 0, 0, 0, 0, 0), (9, 6, 1, 0, 0, 0, 0), (17, 6, 0, 0, 0, 0, 0)]))
    assert [e[1] for e in high.entries] == ["Down", "Outro 1", "Outro 2"]
    low = parse_structure(structure_blob(3, scramble, [(1, 4, 0, 0, 0, 0, 0), (9, 10, 0, 0, 0, 0, 0)]))
    assert low.mood == "low" and [e[1] for e in low.entries] == ["Verse 1", "Outro"]


def test_cues_with_names_colours_and_loops():
    a, loop, drop = parse_extended_cues(b"".join(CUES), len(CUES))
    assert (a.hot, a.time, a.name, a.colour) == ("A", 0.1, "", None)
    assert (loop.hot, loop.time, loop.loop_end, loop.colour) == ("", 4.0, 6.0, (0.0, 1.0, 0.0))
    assert drop == Cue(9.0, "Drop é", "B", (1.0, 0.0, 0.2))
    # Some players leave the colour bytes off the end
    assert parse_extended_cues(struct.pack("<I", 0x4A) + cue(1, 1, 1500)[4:0x4A], 1) == (Cue(1.5, hot="A"),)
    with pytest.raises(ValueError):
        parse_extended_cues(CUES[0][:-1], 1)
    old = bytearray(72)
    old[0:3] = 1, 1, 3
    struct.pack_into("<II", old, 12, 300, 450)
    assert parse_cues(bytes(old)) == (Cue(2.0, hot="C", loop_end=3.0),)


class _Server(db._MockPioneerServer):
    """The mock player, with song data. ``broken`` requests hang up instead of answering."""

    def __init__(self, *, broken=(), old_cues=False, once=()):
        self.broken, self.old_cues, self.asked, self.once = set(broken), old_cues, [], set(once)
        super().__init__()

    def _handle_db_conn(self, conn):
        server = self

        def read(sock):
            while True:
                msg = original(sock)
                kind = msg.msg_type
                tag = msg.args[2].value if kind == MSG_ANLZ_TAG_REQ else None
                if tag in server.once:
                    server.once.discard(tag)
                    raise EOFError
                if kind == MSG_ANLZ_TAG_REQ and msg.args[2].value != ANLZ_TAG_SONG_STRUCTURE:
                    return msg
                if kind not in (MSG_ANLZ_TAG_REQ, MSG_BEAT_GRID_REQ, MSG_CUE_LIST_EXT_REQ, MSG_CUE_LIST_REQ):
                    return msg
                server.asked.append(kind)
                if kind in server.broken:
                    raise EOFError
                reply = {
                    MSG_BEAT_GRID_REQ: (MSG_BEAT_GRID, grid_blob(), 0),
                    MSG_ANLZ_TAG_REQ: (MSG_ANLZ_TAG, structure_blob(), 1),
                    MSG_CUE_LIST_EXT_REQ: (MSG_CUE_LIST_EXT, b"".join(CUES), len(CUES)),
                    MSG_CUE_LIST_REQ: (MSG_CUE_LIST, bytes([0, 1, 1]) + bytes(33), 0x24),
                }[kind]
                if kind == MSG_CUE_LIST_EXT_REQ and server.old_cues:
                    sock.sendall(encode_message(msg.tx_id, MSG_UNAVAILABLE))
                    continue
                t, blob, last = reply
                sock.sendall(encode_message(msg.tx_id, t, int4(0), int4(0), int4(len(blob)),
                                            binary_field(blob), int4(last)))

        original = db.read_message
        # The parent handler reads through this name, so answer our requests on the way past.
        handler = type(self).__mro__[1]._handle_db_conn
        scope = dict(handler.__globals__, read_message=read)
        type(handler)(handler.__code__, scope)(self, conn)


def fetch(server, done, **options):
    cache = MetadataCache(portmapper_port=server.pm_port, timeout=0.5, **options)
    try:
        until = time.monotonic() + 5
        while time.monotonic() < until:
            bundle = cache.get("127.0.0.1", 3, 1, 7)
            if bundle and done(bundle):
                return bundle
            time.sleep(0.01)
        raise AssertionError("Timed out")
    finally:
        cache.close()


@pytest.mark.parametrize("old_cues", [False, True])
def test_song_data_arrives_after_the_title(old_cues):
    with _Server(old_cues=old_cues) as server:
        b = fetch(server, lambda b: b.cues)  # cues are asked for last
    assert b.meta.title == "Solaris" and b.detail
    assert len(b.grid.times) == BEATS and b.structure.mood == "high"
    assert [c.hot for c in b.cues] == (["A"] if old_cues else ["A", "", "B"])


def test_a_player_that_hangs_up_keeps_its_title_and_the_rest():
    broken = {MSG_BEAT_GRID_REQ, MSG_ANLZ_TAG_REQ}
    with _Server(broken=broken) as server:
        cache = MetadataCache(portmapper_port=server.pm_port, timeout=0.5, retry_after=0.05)
        try:
            until = time.monotonic() + 5
            while time.monotonic() < until and min(server.asked.count(k) for k in broken) < 3:
                b = cache.get("127.0.0.1", 3, 1, 7)
                time.sleep(0.01)
            time.sleep(0.4)
        finally:
            cache.close()
    assert b.meta.title == "Solaris" and b.preview and len(b.cues) == 3
    assert b.grid is None and b.structure is None
    assert all(server.asked.count(k) == 3 for k in broken)  # then it leaves the player alone


@pytest.mark.parametrize("lost", [ANLZ_TAG_COLOR_PREVIEW, ANLZ_TAG_COLOR_DETAIL])
def test_a_lost_waveform_does_not_cost_the_title_and_is_asked_for_again(lost):
    with _Server(once={lost}) as server:
        first = fetch(server, lambda b: True, retry_after=30)
        assert first.meta.title == "Solaris"
        assert (first.preview is None) or (first.detail is None)
    with _Server(once={lost}) as server:
        b = fetch(server, lambda b: b.preview and b.detail and b.cues, retry_after=30)
    assert b.meta.title == "Solaris" and b.grid


GRID = parse_beat_grid(grid_blob())
STRUCTURE = parse_structure(structure_blob())
BUNDLE = TrackBundle(TrackMeta(title="Solaris", genre="Drum & Bass", key="Fm", duration=32), None, None,
                     GRID, parse_extended_cues(b"".join(CUES), len(CUES)), STRUCTURE)


def deck(n=3, at=8.1, **over):
    now = time.monotonic()
    return PlayerState(**{**dict(
        number=n, address=f"10.0.0.{n}", is_playing=True, is_on_air=True, track_source_player=n,
        track_source_slot=3, track_type=1, rekordbox_id=7, last_seen=now, status_at=now, tempo=120.,
        position_ms=None if at is None else int(at * 1000), position_at=now), **over})


def monitor():
    m = dj_link.DirectLinkMonitor.__new__(dj_link.DirectLinkMonitor)
    m._bundles = {n: BUNDLE for n in range(1, 5)}
    m._loaded = {n: (f"10.0.0.{n}", 3, 1, 7) for n in range(1, 5)}

    def show(*players, active=3, on_air_known=True):
        snap = LinkSnapshot(players={p.number: p for p in players}, master=None, active_player=active,
                            packet_count=1, last_packet_at=0, stale=False, errors={}, on_air_known=on_air_known)
        m._rx = SimpleNamespace(snapshot=lambda: snap)
        return m.active_track()

    return show


def test_track_position_phrases_and_cues():
    t = monitor()(deck())
    assert (t.title, t.genre, t.key, t.duration, t.mood) == ("Solaris", "Drum & Bass", "Fm", 32.0, "high")
    assert (t.bar, t.beat, t.phrase.name, t.next_phrase.name, t.next_cue.name) == (4, 4, "Intro 1", "Up 2", "Drop é")
    assert t.next_phrase_in == t.next_bar_in == t.next_beat_in == pytest.approx(0.5)
    assert t.next_cue_in == pytest.approx(0.9) and t.remaining == pytest.approx(23.9)
    late = monitor()(deck(at=25.0))
    assert late.phrase is None and late.next_phrase_in is None and late.next_cue_in is None
    early = monitor()(deck(at=0.0))
    assert (early.bar, early.beat, early.phrase, early.next_phrase.name) == (None, None, None, "Intro 1")
    assert monitor()(deck(at=14.7)).in_fill and not t.in_fill


def test_times_ahead_allow_for_pitch_and_direction():
    show = monitor()
    assert show(deck(pitch_multiplier=1.25)).next_phrase_in == pytest.approx(0.4)
    back = show(deck(play_state_1=3, play_state_3=dj_link_reverse()))
    assert back.next_phrase_in is None and back.phrase.name == "Intro 1"
    e = np.r_[np.full(1200, 0.1), np.full(1200, 1.0)].astype(np.float32)
    env = WaveformEnvelope.from_arrays(e)
    normal, fast = (TrackLookahead(lambda: env, 2.0, 120.0, rate=r).drop_in(16.0) for r in (1.0, 1.25))
    assert fast == pytest.approx(normal / 1.25) and normal == pytest.approx(6.0, abs=0.05)


def dj_link_reverse():
    from cube_dance.dj_link_udp import PLAY_STATE_3_REVERSE
    return PLAY_STATE_3_REVERSE


@pytest.mark.parametrize("count, anchor", [(17, 4), (16, 4), (18, 4)])
def test_older_players_get_their_place_from_the_beat_count(count, anchor):
    # Beat 17 is a 4. The count may be one behind or ahead of the last beat packet.
    now = time.monotonic()
    p = deck(at=None, position_at=0.0, beat_number=count, anchor_beat=anchor, beat_at=now - 0.2)
    t = monitor()(p)
    assert t.elapsed == pytest.approx(8.3, abs=0.05) and (t.bar, t.beat) == (4, 4)
    p = deck(at=None, position_at=0.0, beat_number=count, anchor_beat=anchor, beat_at=now - 1.9)
    assert monitor()(p).elapsed == pytest.approx(8.6)  # never runs past the next beat


def test_only_the_deck_being_heard_and_one_at_a_time():
    show = monitor()
    assert show(deck(is_on_air=False)) is None
    assert show(deck(is_playing=False)) is None
    assert show(deck(status_at=0.0)) is None
    assert show(deck(rekordbox_id=8)) is None  # nothing loaded for it yet
    assert show(deck(is_on_air=False), on_air_known=False).title == "Solaris"
    show = monitor()
    assert show(deck(3), active=3).id.startswith("3:")
    assert show(deck(1), deck(3), active=1).id.startswith("3:")  # deck 1 comes into the mix
    assert show(deck(1), deck(3, is_on_air=False), active=1).id.startswith("1:")


def test_empty_track_answers_everything_safely():
    for t in (Track(), Track(elapsed=5.0), Track(grid=GRID, cues=BUNDLE.cues, phrases=STRUCTURE.phrases(GRID))):
        for name in ("remaining", "progress", "beat", "bar", "next_beat_in", "next_bar_in", "phrase",
                     "next_phrase", "next_phrase_in", "next_cue", "next_cue_in"):
            assert getattr(t, name) is None
        assert t.phrase_progress == 0 and not t.in_fill


def test_beat_link_trigger_supplies_what_it_can():
    track = {"id": 7, "title": "Solaris", "genre": "House", "mood": "High", "duration": 100,
             "phrases": [{"ms": 10000, "label": "Up 1"}, {"ms": 30000, "label": "Chorus 1"}]}
    player = {"is-playing": True, "is-on-air": True, "track": track, "tempo": 128.0,
              "time-played": {"raw-milliseconds": 20000}, "address": "10.0.0.3"}
    m = dj_link.LinkMonitor.__new__(dj_link.LinkMonitor)
    m._latest = (time.monotonic(), dj_link.parse_params({"players": {"3": player}, "mixers": {"33": {}}}))
    t = m.active_track()
    assert (t.title, t.genre, t.mood, t.phrase.name, t.next_phrase.kind) == ("Solaris", "House", "high", "Up 1", "chorus")
    assert t.next_phrase_in == pytest.approx(10) and t.phrase_progress == pytest.approx(0.5)
    assert t.duration == 100 and "10.0.0.3" not in t.id
    m._latest = (time.monotonic() - 3, m._latest[1])
    assert m.active_track() is None


def test_song_data_never_changes_the_sound_and_goes_when_it_stops():
    from cube_dance.audio.source import AudioSource

    sr = 44100

    class Live:
        is_live, channels, end = True, 2, 0
        gain = 0.4

        def latest_window(self, n):
            Live.end += sr // 60
            return Live.end, (rng2.standard_normal((n, 2)) * self.gain).astype(np.float32)

    Live.sr = sr
    runs = []
    for track in (None, lambda: Track(title="Solaris", elapsed=1.0)):
        rng2 = np.random.default_rng(1)
        Live.end = 0
        live = Live()
        source = AudioSource(live)
        source.playing = True
        runs.append([source.visual_frame(1 / 60, track=track) for _ in range(60)])
    for (t0, a), (t1, b) in zip(*runs):
        assert t0 == t1 and (a.level, a.bass, a.beat, len(a.events)) == (b.level, b.bass, b.beat, len(b.events))
        assert a.track is None
    assert b.track.title == "Solaris"
    live.gain = 0.0
    assert [source.visual_frame(1 / 60, track=track) for _ in range(5)][-1][1].track is None


def test_a_program_reads_the_song_and_works_without_one():
    from cube_dance.visuals.base import Features
    from cube_dance.program import Program
    from cube_dance.hardware.model import build_hardware_model

    source = ("API = 1\ndef render(f, rgb):\n"
              "    if f.track and f.track.genre == 'Drum & Bass':\n        rgb[:] = f.track.phrase_progress\n")
    engine = SimpleNamespace(model=build_hardware_model(), vparams=SimpleNamespace(
        reverse=False, freeze=False, size_boost=False, mono=False))
    program = Program(engine, program_namespace(source, "song"))
    out = np.zeros((engine.model.n, 3), np.float32)
    program.render(engine, 0.0, Features(), out)
    assert not out.any()
    program.render(engine, 0.1, Features(track=monitor()(deck(at=4.6))), out)
    assert out == pytest.approx(0.5, abs=0.01)


def test_example_runs_with_and_without_a_song():
    from pathlib import Path

    from cube_dance.check_program import check

    check(Path(__file__).resolve().parents[1] / "examples/phrases.py")
