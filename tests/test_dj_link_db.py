"""End-to-end tests for the pure-Python Pioneer dbserver metadata & waveform client."""

from __future__ import annotations

import socket
import struct
from types import SimpleNamespace
import threading
import time

import pytest

from cube_dance import dj_link
from cube_dance.dj_link_db import (
    ANLZ_FILE_EXT,
    ANLZ_TAG_COLOR_DETAIL,
    ANLZ_TAG_COLOR_PREVIEW,
    ITEM_ALBUM,
    ITEM_ARTIST,
    ITEM_DURATION,
    ITEM_GENRE,
    ITEM_KEY,
    ITEM_LABEL,
    ITEM_TEMPO,
    ITEM_TITLE,
    ITEM_YEAR,
    LEADING_BLUE_DETAIL_JUNK_BYTES,
    LEADING_COLOR_JUNK_BYTES,
    MENU_DATA,
    MENU_TRACK_INFO,
    MSG_ANLZ_TAG,
    MSG_ANLZ_TAG_REQ,
    MSG_MENU_AVAILABLE,
    MSG_MENU_FOOTER,
    MSG_MENU_HEADER,
    MSG_MENU_ITEM,
    MSG_REKORDBOX_METADATA_REQ,
    MSG_RENDER_MENU_REQ,
    MSG_SETUP_REQ,
    MSG_TEARDOWN_REQ,
    MSG_UNAVAILABLE,
    MSG_WAVE_DETAIL,
    MSG_WAVE_DETAIL_REQ,
    MSG_WAVE_PREVIEW,
    MSG_WAVE_PREVIEW_REQ,
    PORTMAPPER_QUERY,
    TX_SETUP,
    DbServerClient,
    MetadataCache,
    WaveformData,
    asking_player,
    binary_field,
    build_rmst,
    encode_field,
    encode_message,
    int4,
    query_dbserver_port,
    read_field,
    read_message,
    render_waveform_detail,
    render_waveform_preview,
    string_field,
)
from cube_dance.dj_link_udp import (
    FLAG_MASTER,
    FLAG_ON_AIR,
    FLAG_PLAYING,
    PACKET_CDJ_STATUS,
    PACKET_PRECISE_POSITION,
    PITCH_NEUTRAL,
    PLAY_STATE_1_PLAYING,
    PORT_BEAT,
    PORT_DISCOVERY,
    PORT_STATUS,
    PROLINK_MAGIC,
    DirectLinkReceiver,
    PlayerState,
    build_keepalive_packet,
)
from cube_dance.render.now_playing import draw_panel


def _sample_color_preview_bytes(segments: int = 400) -> bytes:
    buf = bytearray()
    for i in range(segments):
        r = 28 if i % 3 == 0 else 8
        g = 24 if i % 3 == 1 else 10
        b = 30 if i % 3 == 2 else 14
        buf.extend((0, 0, 2, r, g, b))
    return bytes(buf)


def _sample_color_detail_bytes(frames: int = 600) -> bytes:
    buf = bytearray()
    for i in range(frames):
        r = 7 if i % 3 == 0 else 2
        b = 7 if i % 3 == 1 else 2
        g = 7 if i % 3 == 2 else 2
        h = 10 + (i % 20)
        word = (r << 13) | (b << 10) | (g << 7) | (h << 2)
        buf.extend(struct.pack(">H", word))
    return bytes(buf)


def _sample_blue_preview_bytes(segments: int = 400) -> bytes:
    return bytes([((10 + (i % 20)) & 0x1F) for i in range(segments) for _ in (0,)]).__class__(
        b for i in range(segments) for b in ((10 + (i % 20)) & 0x1F, i % 8)
    )


def _sample_blue_detail_bytes(frames: int = 600) -> bytes:
    return bytes(((i % 8) << 5) | (8 + (i % 22)) for i in range(frames))


def _menu_item(tx: int, item_type: int, num: int = 0, label: str = "") -> bytes:
    return encode_message(
        tx,
        MSG_MENU_ITEM,
        int4(0),
        int4(num),
        int4(0),
        string_field(label),
        int4(0),
        string_field(""),
        int4(item_type),
        int4(0),
        int4(0),
        int4(0),
        int4(0),
        int4(0),
    )


class _MockPioneerServer:
    """Minimal TCP portmapper + Pioneer dbserver on ephemeral localhost ports."""

    def __init__(self, *, support_color: bool = True) -> None:
        self.support_color = support_color
        self._stop = threading.Event()
        self.db_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.db_sock.bind(("127.0.0.1", 0))
        self.db_sock.listen(5)
        self.db_sock.settimeout(0.1)
        self.db_port = self.db_sock.getsockname()[1]

        self.pm_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.pm_sock.bind(("127.0.0.1", 0))
        self.pm_sock.listen(5)
        self.pm_sock.settimeout(0.1)
        self.pm_port = self.pm_sock.getsockname()[1]

        self._pm_thread = threading.Thread(target=self._serve_pm, daemon=True)
        self._db_thread = threading.Thread(target=self._serve_db, daemon=True)
        self._pm_thread.start()
        self._db_thread.start()

    def close(self) -> None:
        self._stop.set()
        self._pm_thread.join(timeout=1.0)
        self._db_thread.join(timeout=1.0)
        self.pm_sock.close()
        self.db_sock.close()

    def __enter__(self) -> _MockPioneerServer:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def _serve_pm(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self.pm_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with conn:
                conn.settimeout(1.0)
                q = conn.recv(64)
                if q == PORTMAPPER_QUERY:
                    conn.sendall(struct.pack(">H", self.db_port))

    def _serve_db(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self.db_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle_db_conn, args=(conn,), daemon=True).start()

    def _handle_db_conn(self, conn: socket.socket) -> None:
        with conn:
            conn.settimeout(2.0)
            try:
                greet = read_field(conn)
                assert greet.value == 1
                conn.sendall(encode_field(int4(1)))
                while not self._stop.is_set():
                    msg = read_message(conn)
                    if msg.msg_type == MSG_SETUP_REQ:
                        conn.sendall(encode_message(msg.tx_id, MSG_MENU_AVAILABLE, int4(0), int4(0)))
                    elif msg.msg_type == MSG_REKORDBOX_METADATA_REQ:
                        conn.sendall(encode_message(msg.tx_id, MSG_MENU_AVAILABLE, int4(0), int4(9)))
                    elif msg.msg_type == MSG_RENDER_MENU_REQ:
                        conn.sendall(encode_message(msg.tx_id, MSG_MENU_HEADER))
                        for raw in (
                            _menu_item(msg.tx_id, ITEM_TITLE | 0x01000000, 101, "Solaris"),  # CDJ-3000s fill the high bytes
                            _menu_item(msg.tx_id, ITEM_ARTIST, 12, "Voidtype"),
                            _menu_item(msg.tx_id, ITEM_ALBUM, 3, "Cube Nights"),
                            _menu_item(msg.tx_id, ITEM_GENRE | 0xFFFF0000, 4, "Drum & Bass"),
                            _menu_item(msg.tx_id, ITEM_KEY, 5, "Fm"),
                            _menu_item(msg.tx_id, ITEM_LABEL, 6, "Dustlight"),
                            _menu_item(msg.tx_id, ITEM_DURATION, 240, ""),
                            _menu_item(msg.tx_id, ITEM_TEMPO, 17400, ""),
                            _menu_item(msg.tx_id, ITEM_YEAR, 2026, ""),
                        ):
                            conn.sendall(raw)
                        conn.sendall(encode_message(msg.tx_id, MSG_MENU_FOOTER))
                    elif msg.msg_type == MSG_ANLZ_TAG_REQ:
                        if not self.support_color:
                            conn.sendall(encode_message(msg.tx_id, MSG_UNAVAILABLE))
                            continue
                        tag = msg.args[2].value
                        if tag == ANLZ_TAG_COLOR_PREVIEW:
                            blob = bytes(LEADING_COLOR_JUNK_BYTES) + _sample_color_preview_bytes()
                            conn.sendall(encode_message(msg.tx_id, MSG_ANLZ_TAG, int4(0), int4(0), int4(len(blob)), binary_field(blob)))
                        elif tag == ANLZ_TAG_COLOR_DETAIL:
                            blob = bytes(LEADING_COLOR_JUNK_BYTES) + _sample_color_detail_bytes()
                            conn.sendall(encode_message(msg.tx_id, MSG_ANLZ_TAG, int4(0), int4(0), int4(len(blob)), binary_field(blob)))
                        else:
                            conn.sendall(encode_message(msg.tx_id, MSG_UNAVAILABLE))
                    elif msg.msg_type == MSG_WAVE_PREVIEW_REQ:
                        blob = _sample_blue_preview_bytes()
                        conn.sendall(encode_message(msg.tx_id, MSG_WAVE_PREVIEW, int4(0), int4(0), int4(len(blob)), binary_field(blob)))
                    elif msg.msg_type == MSG_WAVE_DETAIL_REQ:
                        blob = bytes(LEADING_BLUE_DETAIL_JUNK_BYTES) + _sample_blue_detail_bytes()
                        conn.sendall(encode_message(msg.tx_id, MSG_WAVE_DETAIL, int4(0), int4(0), int4(len(blob)), binary_field(blob)))
                    elif msg.msg_type == MSG_TEARDOWN_REQ:
                        break
            except (EOFError, OSError):
                return


def test_wire_encoding_matches_beat_link_exactly():
    setup_hex = encode_message(TX_SETUP, MSG_SETUP_REQ, int4(7)).hex()
    assert setup_hex == "11872349ae11fffffffe1000000f01140000000c0600000000000000000000001100000007"

    rmst = build_rmst(7, MENU_TRACK_INFO, 3, 1)
    meta_hex = encode_message(1, MSG_REKORDBOX_METADATA_REQ, rmst, int4(101)).hex()
    assert meta_hex == "11872349ae11000000011020020f02140000000c06060000000000000000000011070303011100000065"

    rmst_data = build_rmst(7, MENU_DATA, 3, 1)
    cwprev_hex = encode_message(4, MSG_ANLZ_TAG_REQ, rmst_data, int4(101), int4(ANLZ_TAG_COLOR_PREVIEW), int4(ANLZ_FILE_EXT)).hex()
    assert cwprev_hex == "11872349ae1100000004102c040f04140000000c0606060600000000000000001107080301110000006511345657501100545845"

    assert encode_field(string_field("Hi")).hex() == "2600000003004800690000"


@pytest.mark.parametrize("support_color", [True, False])
def test_dbserver_client_metadata_and_waveforms(support_color):
    with _MockPioneerServer(support_color=support_color) as srv:
        port = query_dbserver_port("127.0.0.1", portmapper_port=srv.pm_port)
        assert port == srv.db_port

        with DbServerClient("127.0.0.1", port, requesting_player=7) as client:
            meta = client.fetch_metadata(slot=3, track_type=1, rekordbox_id=101)
            assert meta is not None
            assert meta.title == "Solaris"
            assert meta.artist == "Voidtype"
            assert meta.album == "Cube Nights"
            assert meta.genre == "Drum & Bass"
            assert meta.key == "Fm"
            assert meta.label == "Dustlight"
            assert meta.duration == 240
            assert meta.tempo == pytest.approx(174.0)
            assert meta.year == 2026

            prev = client.fetch_waveform_preview(slot=3, track_type=1, rekordbox_id=101)
            det = client.fetch_waveform_detail(slot=3, track_type=1, rekordbox_id=101)
            assert prev is not None and prev.is_color is support_color
            assert det is not None and det.is_color is support_color

            img_prev = render_waveform_preview(prev, dj_link.WAVE_SIZE, elapsed_s=60.0, duration_s=240.0)
            img_det = render_waveform_detail(det, dj_link.WAVE_SIZE, elapsed_s=1.5)
            assert img_prev is not None and img_prev.size == dj_link.WAVE_SIZE and img_prev.mode == "RGBA"
            assert img_det is not None and img_det.size == dj_link.WAVE_SIZE and img_det.mode == "RGBA"
            # Playhead line is pure white at x = w//2 on detail view
            assert img_det.getpixel((dj_link.WAVE_SIZE[0] // 2, 10)) == (255, 255, 255, 255)


def test_direct_link_monitor_enriches_decks_with_metadata_and_waveforms():
    with _MockPioneerServer(support_color=True) as srv:
        mon = dj_link.DirectLinkMonitor(
            bind_address="127.0.0.1",
            announce=False,
            ports=(0, 0, 0),
            portmapper_port=srv.pm_port,
            fetch_metadata=True,
        )
        try:
            p_disc = mon._rx.bound_ports[PORT_DISCOVERY]
            p_beat = mon._rx.bound_ports[PORT_BEAT]
            p_stat = mon._rx.bound_ports[PORT_STATUS]

            # Build a realistic status + precise position packet for player 3
            status = bytearray(204)
            status[0:10] = PROLINK_MAGIC
            status[10] = PACKET_CDJ_STATUS
            status[11:21] = b"CDJ-3000\x00\x00"
            status[33] = 3
            status[40] = 3  # source player
            status[41] = 3  # USB slot
            status[42] = 1  # rekordbox
            struct.pack_into(">I", status, 44, 101)
            status[123] = PLAY_STATE_1_PLAYING
            status[137] = FLAG_PLAYING | FLAG_ON_AIR | FLAG_MASTER
            struct.pack_into(">I", status, 140, PITCH_NEUTRAL)
            struct.pack_into(">H", status, 146, 17400)
            struct.pack_into(">I", status, 160, 44)
            status[166] = 2

            pos = bytearray(60)
            pos[0:10] = PROLINK_MAGIC
            pos[10] = PACKET_PRECISE_POSITION
            pos[11:21] = b"CDJ-3000\x00\x00"
            pos[33] = 3
            struct.pack_into(">I", pos, 36, 240)
            struct.pack_into(">I", pos, 40, 60000)
            struct.pack_into(">I", pos, 56, 1740)

            tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                tx.sendto(build_keepalive_packet(3, "127.0.0.1", device_name="CDJ-3000"), ("127.0.0.1", p_disc))
                tx.sendto(bytes(status), ("127.0.0.1", p_stat))
                tx.sendto(bytes(pos), ("127.0.0.1", p_beat))
            finally:
                tx.close()

            deadline = time.monotonic() + 3.0
            snap = mon.current()
            while time.monotonic() < deadline and (
                not snap.decks or snap.decks[0].title == "Unknown track" or snap.decks[0].waveform is None
            ):
                time.sleep(0.05)
                snap = mon.current()

            assert len(snap.decks) == 1
            deck = snap.decks[0]
            assert deck.title == "Solaris"
            assert deck.artist == "Voidtype"
            assert deck.info is not None and deck.info.genre == "Drum & Bass" and deck.info.key == "Fm"
            assert deck.waveform is not None and deck.waveform.size == dj_link.WAVE_SIZE
            assert draw_panel(snap).mode == "RGBA"

            # Nothing is drawn while nobody can see it, and the song's details stay
            mon.draw_waves, mon._until = False, 0.
            hidden = mon.current().decks[0]
            assert hidden.waveform is None and hidden.title == "Solaris"
            mon.draw_waves, mon._until = True, 0.

            # Zooming deck 3 flips to rendered detail waveform
            zoomed_snap = mon.current(frozenset({3}))
            while time.monotonic() < deadline and zoomed_snap.decks[0].waveform is None:  # drawn on its own thread
                time.sleep(0.01)
                zoomed_snap = mon.current(frozenset({3}))
            assert zoomed_snap.decks[0].waveform is not None
            assert zoomed_snap.decks[0].waveform.getpixel((dj_link.WAVE_SIZE[0] // 2, 10)) == (255, 255, 255, 255)
        finally:
            mon.close()


def test_metadata_cache_handles_refused_port_without_blocking():
    # Grab an unused port so connection is immediately refused
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    dead_port = s.getsockname()[1]
    s.close()

    cache = MetadataCache(retry_after=30.0, timeout=0.2, portmapper_port=dead_port)
    try:
        assert cache.get("127.0.0.1", slot=3, track_type=1, rekordbox_id=101) is None
        time.sleep(0.35)
        # Negative cache prevents repeated blocking attempts
        assert cache.get("127.0.0.1", slot=3, track_type=1, rekordbox_id=101) is None
    finally:
        cache.close()


def _player(number, name="CDJ-2000NXS2", source=None, track=101, at=10.0):
    return PlayerState(number=number, name=name, address=f"10.0.0.{number}", rekordbox_id=track,
                       track_type=1, track_source_slot=3 if track else 0,
                       track_source_player=(source or number) if track else 0,
                       status_at=at, last_seen=at)


def test_older_players_are_asked_as_another_real_deck():
    one, two = _player(1), _player(2)
    assert asking_player({1: one, 2: two}, one, 7, 10.0) == 2
    # Deck 2 has loaded its track from deck 1, so deck 1 won't accept its number.
    assert asking_player({1: one, 2: _player(2, source=1)}, one, 7, 10.0) is None
    assert asking_player({1: one}, one, 7, 10.0) is None
    assert asking_player({1: one, 2: two}, one, 7, 60.0) is None  # deck 2 has gone quiet
    assert asking_player({1: _player(1, "CDJ-3000")}, _player(1, "CDJ-3000"), 7, 10.0) == 1  # its own number: it hangs up on ours


@pytest.fixture
def monitor(monkeypatch):
    class Cache:
        def __init__(self):
            self.bundles, self.asked, self.forgotten = {}, [], []

        def forget(self, key):
            self.forgotten.append(key)

        def get(self, *key, requesting_player):
            self.asked.append((key, requesting_player))

    clock = [10.0]
    monkeypatch.setattr(dj_link.time, "monotonic", lambda: clock[0])
    mon = dj_link.DirectLinkMonitor.__new__(dj_link.DirectLinkMonitor)
    mon._rx = DirectLinkReceiver()
    mon._rx.store._packet_count, mon._rx.store._last_telemetry_at = 1, 10.0
    mon._meta, mon._loaded, mon._wave_cache = Cache(), {}, {}
    return mon


def test_a_new_load_is_fetched_again_in_case_the_stick_changed(monitor):
    decks = monitor._rx.store._players
    decks[1] = _player(1)
    key = ("10.0.0.1", 3, 1, 101)
    monitor._read()
    monitor._read()
    assert monitor._meta.forgotten == [key]  # once per load, not per frame
    decks[2] = _player(2, source=1)
    monitor._read()
    assert monitor._meta.forgotten == [key]  # same track, same stick, still loaded
    del decks[2]
    decks[1] = _player(1, track=0)
    monitor._read()
    decks[1] = _player(1)
    monitor._read()
    assert monitor._meta.forgotten == [key, key]


def test_a_track_from_an_unknown_player_is_never_looked_up_elsewhere(monitor):
    decks = monitor._rx.store._players
    decks[2] = _player(2, source=1)
    monitor._read()
    assert not monitor._meta.asked
    decks[1] = _player(1, track=0)
    monitor._read()
    assert monitor._meta.asked == [(("10.0.0.1", 3, 1, 101), None)]


def test_forgetting_a_track_fetches_the_new_title():
    with _MockPioneerServer() as srv:
        cache = MetadataCache(portmapper_port=srv.pm_port)
        try:
            def title():
                end = time.monotonic() + 3
                while time.monotonic() < end:
                    bundle = cache.get("127.0.0.1", 3, 1, 101)
                    if bundle:
                        return bundle
                    time.sleep(.01)

            first = title()
            assert cache.get("127.0.0.1", 3, 1, 101, requesting_player=None) is first
            cache.forget(("127.0.0.1", 3, 1, 101))
            assert cache.get("127.0.0.1", 3, 1, 101, requesting_player=None) is None
            second = title()
            assert second.meta.title == "Solaris" and second is not first
        finally:
            cache.close()


@pytest.mark.parametrize("color", [True, False])
@pytest.mark.parametrize("loudest", [10, 31, 127])
def test_overview_is_scaled_to_the_loudest_part_of_the_track(color, loudest):
    if not color and loudest > 31:
        pytest.skip("mono heights have five bits")
    levels = [loudest // 2] * 204 + [loudest] * 204
    row = (lambda v: (0, 0, 0, v, 0, 0)) if color else (lambda v: (v, 0))
    wave = WaveformData(bytes(b for v in levels for b in row(v)), color, False)
    image = render_waveform_preview(wave, dj_link.WAVE_SIZE)

    def height(x):
        return sum(image.getpixel((x, y))[:3] != (9, 16, 30) for y in range(dj_link.WAVE_SIZE[1]))

    assert height(300) == 51  # the loud half fills the panel
    assert height(100) == pytest.approx(height(300) * (loudest // 2) / loudest, abs=2)


def test_a_deck_that_has_not_let_us_in_says_what_to_press(monitor, monkeypatch, capsys):
    now = [10.0]
    monkeypatch.setattr(dj_link.time, "monotonic", lambda: now[0])
    monitor._announce, monitor._shut_since, monitor._told = True, {}, set()

    def look(*players):
        return monitor._shut_decks(SimpleNamespace(players={p.number: p for p in players}))

    def deck(n, status):
        return PlayerState(number=n, name="CDJ-3000", address=f"10.0.0.{n}", last_seen=now[0], status_at=status)

    assert look(deck(2, 0.0), deck(3, 10.0)) == set()  # it may still be answering
    now[0] = 15.0
    assert look(deck(2, 0.0), deck(3, 15.0)) == {2}
    playing = dj_link.Deck(3, "Song", "", "PLAYING", True, 120.0, 1.0, 2.0)
    shown = monitor._with_hints(dj_link.Snapshot((playing,)), {2}).decks  # deck 2 is paused, so it had no row
    assert [d.number for d in shown] == [2, 3] and "Press SOURCE" in shown[0].hint and not shown[1].hint
    assert monitor._with_hints(dj_link.Snapshot((playing,)), set()).decks == (playing,)
    look(deck(2, 0.0), deck(3, 15.0))
    out = capsys.readouterr().out
    assert out.count("[link] Deck 2") == 1 and "Deck 3" not in out and "unencrypted" in out
    now[0] = 16.0
    assert look(deck(2, 16.0), deck(3, 16.0)) == set()
    assert "Deck 2 is connected" in capsys.readouterr().out
    monitor._announce = False
    now[0] = 30.0
    assert look(deck(2, 0.0)) == set()  # it was let in a moment ago
    now[0] = 34.0
    assert look(deck(2, 0.0)) == {2} and not capsys.readouterr().out
    assert "--dj-link-announce" in monitor._with_hints(dj_link.Snapshot(status="x"), {2}).decks[0].hint


def test_slow_waveform_drawing_never_holds_up_the_lights(monkeypatch):
    from types import SimpleNamespace

    mon = dj_link.DirectLinkMonitor(bind_address="127.0.0.1", ports=(0, 0, 0), fetch_metadata=False)
    try:
        monkeypatch.setattr(mon, "_render_deck_wave", lambda deck, bundle, detail: time.sleep(0.2) or bundle.preview)
        deck = SimpleNamespace(number=2)
        first, second = SimpleNamespace(preview="first"), SimpleNamespace(preview="second")
        began = time.perf_counter()
        assert mon._deck_wave(deck, first, False) is None
        assert time.perf_counter() - began < 0.1
        deadline = time.monotonic() + 3
        while mon._deck_wave(deck, first, False) is None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert mon._deck_wave(deck, first, False) == "first"
        assert mon._deck_wave(deck, second, False) is None  # a new song never shows the last one's
    finally:
        mon.close()
