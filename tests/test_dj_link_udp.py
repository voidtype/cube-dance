"""Unit and loopback UDP tests for the standalone direct Pro DJ Link receiver."""

from __future__ import annotations

import socket
import struct
import threading
import time

import pytest

from cube_dance.dj_link_udp import (
    BEAT_UNKNOWN,
    BPM_UNKNOWN,
    FLAG_MASTER,
    FLAG_ON_AIR,
    FLAG_PLAYING,
    FLAG_SYNCED,
    NEXT_BEAT_UNKNOWN,
    PACKET_BEAT,
    PACKET_CDJ_STATUS,
    PACKET_PRECISE_POSITION,
    PITCH_NEUTRAL,
    PLAY_STATE_1_PAUSED,
    PLAY_STATE_1_PLAYING,
    PLAY_STATE_3_REVERSE,
    PORT_BEAT,
    PORT_DISCOVERY,
    PORT_STATUS,
    PROLINK_MAGIC,
    DirectLinkReceiver,
    LinkStateStore,
    build_keepalive_packet,
    format_pitch,
    format_time_ms,
    parse_announcement,
    parse_beat,
    parse_cdj_status,
    parse_packet,
    parse_precise_position,
)
from cube_dance import dj_link, dj_link_udp
from cube_dance.cli import build_parser
from cube_dance.render.now_playing import draw_panel


def _make_beat_packet(
    player: int = 3,
    name: str = "LUMI-SIM-3",
    bpm_x100: int = 17400,
    pitch_raw: int = PITCH_NEUTRAL,
    next_beat_ms: int = 345,
    beat_in_bar: int = 1,
) -> bytes:
    pkt = bytearray(96)
    pkt[0:10] = PROLINK_MAGIC
    pkt[10] = PACKET_BEAT
    encoded = name.encode("ascii")[:20]
    pkt[11 : 11 + len(encoded)] = encoded
    pkt[33] = player
    struct.pack_into(">I", pkt, 36, next_beat_ms)
    struct.pack_into(">I", pkt, 44, NEXT_BEAT_UNKNOWN if next_beat_ms == NEXT_BEAT_UNKNOWN else next_beat_ms * 4)
    struct.pack_into(">I", pkt, 84, pitch_raw)
    struct.pack_into(">H", pkt, 90, bpm_x100)
    pkt[92] = beat_in_bar
    return bytes(pkt)


def _make_precise_position_packet(
    player: int = 3,
    name: str = "LUMI-SIM-3",
    track_length_s: int = 240,
    playhead_ms: int = 61500,
    pitch_hundredths: int = 0,
    bpm_x10: int = 1740,
) -> bytes:
    pkt = bytearray(60)
    pkt[0:10] = PROLINK_MAGIC
    pkt[10] = PACKET_PRECISE_POSITION
    encoded = name.encode("ascii")[:20]
    pkt[11 : 11 + len(encoded)] = encoded
    pkt[33] = player
    struct.pack_into(">I", pkt, 36, track_length_s)
    struct.pack_into(">I", pkt, 40, playhead_ms)
    struct.pack_into(">i", pkt, 44, pitch_hundredths)
    struct.pack_into(">I", pkt, 56, bpm_x10)
    return bytes(pkt)


def _make_status_packet(
    player: int = 3,
    name: str = "LUMI-SIM-3",
    *,
    length: int = 204,
    bpm_x100: int = 17400,
    pitch_raw: int = PITCH_NEUTRAL,
    flags: int = FLAG_PLAYING | FLAG_ON_AIR | FLAG_MASTER,
    beat_number: int = 42,
    beat_in_bar: int = 2,
    rekordbox_id: int = 101,
    play_state_1: int = PLAY_STATE_1_PLAYING,
    play_state_3: int = 0x09,
    firmware: str = "1.85",
) -> bytes:
    pkt = bytearray(length)
    pkt[0:10] = PROLINK_MAGIC
    pkt[10] = PACKET_CDJ_STATUS
    encoded = name.encode("ascii")[:20]
    pkt[11 : 11 + len(encoded)] = encoded
    pkt[33] = player
    pkt[40] = player
    pkt[41] = 3  # USB
    pkt[42] = 1  # rekordbox
    struct.pack_into(">I", pkt, 44, rekordbox_id)
    struct.pack_into(">H", pkt, 50, 7)
    pkt[123] = play_state_1
    fw = firmware.encode("ascii")[:4]
    pkt[124 : 124 + len(fw)] = fw
    pkt[137] = flags
    struct.pack_into(">I", pkt, 140, pitch_raw)
    struct.pack_into(">H", pkt, 146, bpm_x100)
    pkt[157] = play_state_3
    pkt[159] = 0xFF
    struct.pack_into(">I", pkt, 160, beat_number)
    struct.pack_into(">H", pkt, 164, 511)
    pkt[166] = beat_in_bar
    return bytes(pkt)


def test_keepalive_roundtrip_and_invalid_packets():
    pkt = build_keepalive_packet(7, "192.168.1.66", mac=b"\x01\x02\x03\x04\x05\x06", device_name="cube-dance", peer_count=3)
    assert len(pkt) == 54
    ann = parse_announcement(pkt)
    assert ann is not None
    assert ann.device_number == 7
    assert ann.device_name == "cube-dance"
    assert ann.ip == "192.168.1.66"
    assert ann.mac == b"\x01\x02\x03\x04\x05\x06"
    assert ann.peer_count == 3

    assert parse_announcement(b"not-prolink" * 6) is None
    assert parse_announcement(pkt[:30]) is None
    assert parse_packet(PORT_DISCOVERY, b"short") is None


def test_parse_beat_precise_position_and_status_packets():
    beat = parse_beat(_make_beat_packet(player=3, bpm_x100=12000, pitch_raw=int(PITCH_NEUTRAL * 1.05), next_beat_ms=476, beat_in_bar=3))
    assert beat is not None
    assert beat.device_number == 3
    assert beat.track_bpm == pytest.approx(120.0)
    assert beat.effective_bpm == pytest.approx(126.0, abs=0.01)
    assert beat.next_beat_ms == 476
    assert beat.beat_within_bar == 3

    pos = parse_precise_position(_make_precise_position_packet(player=4, track_length_s=300, playhead_ms=90500, pitch_hundredths=-250, bpm_x10=1677))
    assert pos is not None
    assert pos.device_number == 4
    assert pos.track_length_ms == 300_000
    assert pos.playhead_ms == 90500
    assert pos.pitch_pct == pytest.approx(-2.5)
    assert pos.effective_bpm == pytest.approx(167.7)

    # Millisecond-encoded length from simulator packets stays in milliseconds
    pos_ms = parse_precise_position(_make_precise_position_packet(player=3, track_length_s=276279, playhead_ms=154489, bpm_x10=1720))
    assert pos_ms is not None
    assert pos_ms.track_length_ms == 276279

    # Minimal 171-byte status packet (matching simulator minimum) and unknown BPM/beat handling
    st_min = parse_cdj_status(_make_status_packet(player=3, length=171, bpm_x100=BPM_UNKNOWN, beat_number=BEAT_UNKNOWN))
    assert st_min is not None
    assert st_min.track_bpm is None
    assert st_min.effective_bpm is None
    assert st_min.beat_number == -1

    st_full = parse_cdj_status(_make_status_packet(player=4, length=204, bpm_x100=17200, flags=FLAG_PLAYING | FLAG_SYNCED, beat_number=192, beat_in_bar=4, rekordbox_id=102))
    assert st_full is not None
    assert st_full.is_playing is True
    assert st_full.is_on_air is False
    assert st_full.is_synced is True
    assert st_full.is_tempo_master is False
    assert st_full.rekordbox_id == 102
    assert st_full.effective_bpm == pytest.approx(172.0)
    assert st_full.beat_number == 192
    assert st_full.beat_within_bar == 4


def test_formatting_helpers():
    assert format_pitch(0.0) == "  0.00%"
    assert format_pitch(2.5) == "+ 2.50%"
    assert format_pitch(-6.25) == "- 6.25%"
    t = format_time_ms(65500)
    assert t["raw-milliseconds"] == 65500
    assert t["minutes"] == 1
    assert t["seconds"] == 5
    assert t["display"].startswith("01:05:")


def test_store_handover_extrapolation_and_blt_params():
    store = LinkStateStore(device_timeout=10.0, stale_timeout=2.0)

    # Player 3 starts playing on-air at 120 BPM (500 ms per beat), Player 4 cued off-air at 172 BPM.
    store.apply(parse_packet(PORT_DISCOVERY, build_keepalive_packet(3, "192.168.1.10", device_name="LUMI-SIM-3")), addr="192.168.1.10", now=100.0)
    store.apply(parse_packet(PORT_STATUS, _make_status_packet(player=3, name="LUMI-SIM-3", bpm_x100=12000, flags=FLAG_PLAYING | FLAG_ON_AIR | FLAG_MASTER, beat_number=10, beat_in_bar=2, rekordbox_id=101)), addr="192.168.1.10", now=100.0)
    store.apply(parse_packet(PORT_BEAT, _make_beat_packet(player=3, name="LUMI-SIM-3", bpm_x100=12000, next_beat_ms=500, beat_in_bar=2)), addr="192.168.1.10", now=100.0)
    store.apply(parse_packet(PORT_BEAT, _make_precise_position_packet(player=3, name="LUMI-SIM-3", track_length_s=200, playhead_ms=10000, bpm_x10=1200)), addr="192.168.1.10", now=100.0)

    store.apply(parse_packet(PORT_STATUS, _make_status_packet(player=4, name="LUMI-SIM-4", bpm_x100=17200, flags=0, beat_number=0, beat_in_bar=1, rekordbox_id=102, play_state_1=PLAY_STATE_1_PAUSED)), addr="192.168.1.10", now=100.0)

    # 250 ms later (half a beat at 120 BPM) -> beat phase ~0.5, playhead ~10250 ms
    snap = store.snapshot(now=100.25)
    assert snap.stale is False
    assert snap.master == 3
    assert snap.active_player == 3
    p3 = snap.players[3]
    assert p3.live_beat_phase(now=100.25) == pytest.approx(0.5, abs=1e-3)
    assert p3.live_time_ms(now=100.25) == 10250

    # BLT /params.json shape compatibility
    params = snap.to_blt_params(now=100.25)
    assert set(params["players"]) == {"3", "4"}
    assert params["master"]["number"] == 3
    assert params["players"]["3"]["is-playing"] is True
    assert params["players"]["3"]["is-on-air"] is True
    assert params["players"]["3"]["source-slot"] == "USB Slot"
    assert params["players"]["3"]["track"]["id"] == 101
    assert params["players"]["3"]["track"]["slot"] == "USB Slot"
    assert params["players"]["3"]["tempo"] == pytest.approx(120.0)
    assert params["players"]["3"]["time-played"]["raw-milliseconds"] == 10250
    assert params["players"]["3"]["time-remaining"]["raw-milliseconds"] == 189750

    # Handover: Player 3 pauses & drops off-air, Player 4 starts playing on-air
    store.apply(parse_packet(PORT_STATUS, _make_status_packet(player=3, name="LUMI-SIM-3", bpm_x100=12000, flags=0, beat_number=12, play_state_1=PLAY_STATE_1_PAUSED)), now=101.0)
    store.apply(parse_packet(PORT_STATUS, _make_status_packet(player=4, name="LUMI-SIM-4", bpm_x100=17200, flags=FLAG_PLAYING | FLAG_ON_AIR | FLAG_MASTER, beat_number=1, beat_in_bar=1, rekordbox_id=102)), now=101.0)
    snap2 = store.snapshot(now=101.1)
    assert snap2.master == 4
    assert snap2.active_player == 4
    assert snap2.players[3].live_beat_phase(now=101.5) == 0.0  # frozen when paused

    # Reverse playback decrements extrapolated playhead cleanly
    store.apply(parse_packet(PORT_STATUS, _make_status_packet(player=4, name="LUMI-SIM-4", bpm_x100=12000, flags=FLAG_PLAYING | FLAG_ON_AIR, play_state_3=PLAY_STATE_3_REVERSE)), now=101.2)
    store.apply(parse_packet(PORT_BEAT, _make_precise_position_packet(player=4, name="LUMI-SIM-4", track_length_s=200, playhead_ms=5000, bpm_x10=1200)), now=101.2)
    assert store.snapshot(now=101.7).players[4].live_time_ms(now=101.7) == 4500

    # Stale after > 2 s, expired after > 10 s
    assert store.snapshot(now=103.5).stale is True
    assert store.snapshot(now=112.0).players == {}


def test_lost_status_expires_even_when_announcements_continue():
    """Review item #1: announcements alone must not keep play state or playhead alive."""
    store = LinkStateStore(device_timeout=10.0, stale_timeout=2.0)
    store.apply(
        parse_packet(PORT_STATUS, _make_status_packet(player=3, bpm_x100=12000, flags=FLAG_PLAYING | FLAG_ON_AIR, beat_number=10)),
        addr="192.168.1.10",
        now=10.0,
    )
    store.apply(
        parse_packet(PORT_BEAT, _make_precise_position_packet(player=3, track_length_s=300, playhead_ms=5000, bpm_x10=1200)),
        addr="192.168.1.10",
        now=10.0,
    )
    # Keep sending only 0x06 announcements for 60 s after status & position stop.
    for sec in range(11, 71):
        store.apply(
            parse_packet(PORT_DISCOVERY, build_keepalive_packet(3, "192.168.1.10", device_name="LUMI-SIM-3")),
            addr="192.168.1.10",
            now=float(sec),
        )
    snap = store.snapshot(now=70.0)
    assert snap.stale is True
    p3 = snap.players[3]
    assert p3.live_time_ms(now=70.0) is None
    params = snap.to_blt_params(now=70.0)
    assert params["players"]["3"]["is-playing"] is None
    assert params["players"]["3"]["is-on-air"] is None
    assert "time-played" not in params["players"]["3"]


def test_listen_only_beats_without_status_and_pitch_scaled_next_beat():
    """Review items #2 & #6: beats-only mode works without status; next_beat_ms scales by pitch."""
    store = LinkStateStore(device_timeout=10.0, stale_timeout=2.0)
    # 120 BPM normal-speed next_beat_ms=500 at +25% pitch -> effective 150 BPM -> 400 ms beat period.
    pitch_125 = int(round(PITCH_NEUTRAL * 1.25))
    store.apply(
        parse_packet(PORT_BEAT, _make_beat_packet(player=1, name="CDJ-3000", bpm_x100=12000, pitch_raw=pitch_125, next_beat_ms=500, beat_in_bar=2)),
        addr="192.168.1.21",
        now=50.0,
    )
    snap = store.snapshot(now=50.2)
    assert snap.stale is False
    assert snap.active_player == 1
    p1 = snap.players[1]
    assert p1.is_playing is None
    # 200 ms elapsed out of 400 ms pitch-adjusted period -> phase 0.50 (not 0.40)
    assert p1.live_beat_phase(now=50.2) == pytest.approx(0.5, abs=1e-3)

    # Unknown next_beat_ms sentinel (0xFFFFFFFF) falls back cleanly to 60/tempo
    pkt_unknown = parse_beat(_make_beat_packet(player=1, name="CDJ-3000", bpm_x100=12000, pitch_raw=PITCH_NEUTRAL, next_beat_ms=NEXT_BEAT_UNKNOWN))
    assert pkt_unknown is not None and pkt_unknown.next_beat_ms == 0

    # parse_params + draw_panel render a listen-only BEAT deck cleanly
    blt_snap = dj_link.parse_params(snap.to_blt_params(now=50.2))
    assert len(blt_snap.decks) == 1
    assert blt_snap.decks[0].state == "BEAT"
    assert blt_snap.decks[0].bpm == pytest.approx(150.0, abs=0.05)
    assert draw_panel(blt_snap).mode == "RGBA"


def test_bind_subnet_filter_announce_target_and_exclusive_port_clash():
    """Review items #3, #4, #5: exclusive bind clash, non-loopback subnet filter, dynamic broadcast."""
    rx_net = DirectLinkReceiver(bind_address="192.168.1.66", announce=True)
    assert rx_net._socket_bind_host() == ""  # never bind unicast IP (would drop broadcasts on POSIX)
    assert rx_net._accept_source_ip("192.168.1.21") is True
    assert rx_net._accept_source_ip("10.42.0.9") is False
    assert rx_net._resolve_announce_target() == ("192.168.1.66", "192.168.1.255")

    # Second receiver binding the same ports must record bind errors instead of silently sharing
    with DirectLinkReceiver(bind_address="127.0.0.1", ports=(0, 0, 0)) as first:
        ports = (
            first.bound_ports[PORT_DISCOVERY],
            first.bound_ports[PORT_BEAT],
            first.bound_ports[PORT_STATUS],
        )
        with DirectLinkReceiver(bind_address="127.0.0.1", ports=ports) as second:
            assert len(second.errors) == 3


def test_cli_dj_link_udp_flags():
    parser = build_parser()
    ns = parser.parse_args(["--live", "--dj-link-udp", "--dj-link-announce", "--dj-link-bind", "192.168.1.66"])
    assert ns.dj_link_udp is True
    assert ns.dj_link_announce is True
    assert ns.dj_link_bind == "192.168.1.66"
    assert ns.dj_link is None
    with pytest.raises(SystemExit):
        parser.parse_args(["--dj-link", "--dj-link-udp"])
    with pytest.raises(SystemExit):
        parser.parse_args(["--dj-link-demo", "--dj-link-udp"])


def test_unknown_on_air_without_mixer_evidence_and_opt_in_announce():
    # Default receiver is listen-only (announce=False)
    rx = DirectLinkReceiver(ports=(0, 0, 0))
    assert rx.announce is False

    store = LinkStateStore(device_timeout=10.0, stale_timeout=2.0)
    # Two playing decks with NO mixer on the LAN and NO on-air flags set -> is-on-air is None (unknown)
    store.apply(
        parse_packet(
            PORT_STATUS,
            _make_status_packet(player=1, name="CDJ-2000NXS2", bpm_x100=12800, flags=FLAG_PLAYING | FLAG_MASTER, rekordbox_id=55),
        ),
        addr="192.168.1.21",
        now=10.0,
    )
    params = store.snapshot(now=10.1).to_blt_params(now=10.1)
    assert params["players"]["1"]["is-playing"] is True
    assert params["players"]["1"]["is-on-air"] is None
    assert params["players"]["1"]["source-slot"] == "USB Slot"
    assert params["players"]["1"]["track"]["id"] == 55

    # Once a DJM mixer (player #33) announces on the network, on-air becomes known (False when bit is clear)
    store.apply(
        parse_packet(PORT_DISCOVERY, build_keepalive_packet(33, "192.168.1.33", device_name="DJM-900NXS2")),
        addr="192.168.1.33",
        now=10.2,
    )
    params_with_mixer = store.snapshot(now=10.3).to_blt_params(now=10.3)
    assert params_with_mixer["players"]["1"]["is-on-air"] is False
    assert "33" in params_with_mixer["mixers"]


def test_direct_udp_receiver_loopback_end_to_end():
    beat_event = threading.Event()
    status_event = threading.Event()
    seen_beats = []
    seen_statuses = []

    with DirectLinkReceiver(
        bind_address="127.0.0.1",
        ports=(0, 0, 0),
        announce=False,
        on_beat=lambda st, pkt: (seen_beats.append((st.number, pkt.effective_bpm)), beat_event.set()),
        on_status=lambda st, pkt: (seen_statuses.append((st.number, pkt.beat_number)), status_event.set()),
    ) as rx:
        assert rx.active
        assert not rx.errors
        p_disc = rx.bound_ports[PORT_DISCOVERY]
        p_beat = rx.bound_ports[PORT_BEAT]
        p_stat = rx.bound_ports[PORT_STATUS]

        tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            tx.sendto(build_keepalive_packet(3, "127.0.0.1", device_name="LUMI-SIM-3"), ("127.0.0.1", p_disc))
            tx.sendto(_make_beat_packet(player=3, name="LUMI-SIM-3", bpm_x100=17400, next_beat_ms=345, beat_in_bar=1), ("127.0.0.1", p_beat))
            tx.sendto(_make_precise_position_packet(player=3, name="LUMI-SIM-3", track_length_s=210, playhead_ms=12345, bpm_x10=1740), ("127.0.0.1", p_beat))
            tx.sendto(_make_status_packet(player=3, name="LUMI-SIM-3", bpm_x100=17400, flags=FLAG_PLAYING | FLAG_ON_AIR | FLAG_MASTER, beat_number=37, beat_in_bar=1), ("127.0.0.1", p_stat))
            # Send a bogus packet to verify silent rejection
            tx.sendto(b"garbage", ("127.0.0.1", p_stat))
        finally:
            tx.close()

        assert beat_event.wait(timeout=2.0)
        assert status_event.wait(timeout=2.0)

        params = rx.params()
        assert "3" in params["players"]
        p3 = params["players"]["3"]
        assert p3["name"] == "LUMI-SIM-3"
        assert p3["tempo"] == pytest.approx(174.0)
        assert p3["is-playing"] is True
        assert p3["is-on-air"] is True
        assert p3["beat-number"] == 37
        assert params["master"]["number"] == 3
        assert seen_beats[0][0] == 3
        assert seen_statuses[0] == (3, 37)


def test_two_talking_decks_do_not_flood_the_network_with_announcements(monkeypatch):
    from cube_dance import dj_link_udp

    decks = ["10.0.0.3", "10.0.0.4"]
    turn = []

    class Wire:
        def recvfrom(self, size):
            if len(turn) % 2:
                turn.append(None)
                raise BlockingIOError
            turn.append(None)
            source = decks[len(turn) // 2 % 2]
            return _make_beat_packet(int(source[-1])), (source, PORT_BEAT)

    rx = DirectLinkReceiver(announce=True, announce_interval=60)
    wire = Wire()
    rx._sockets = {wire: PORT_BEAT}
    sent = []
    monkeypatch.setattr(rx, "_send_keepalive", sent.append)

    def ready(*args):
        if len(turn) >= 200:
            rx._stop.set()
        return [wire], [], []

    monkeypatch.setattr(dj_link_udp.select, "select", ready)
    rx._loop()
    assert set(rx.store.snapshot().players) == {3, 4}
    assert 1 <= len(sent) <= 3  # at the start, then once for each new deck


def test_viewer_panel_is_steady_between_updates_and_reports_a_partial_port_clash(monkeypatch):
    from cube_dance import dj_link

    clock = [100.0]
    monkeypatch.setattr(dj_link.time, "monotonic", lambda: clock[0])
    monitor = dj_link.DirectLinkMonitor.__new__(dj_link.DirectLinkMonitor)
    monitor._cached, monitor._until = dj_link.Snapshot(), 0.0
    monitor._rx = DirectLinkReceiver()
    monitor._rx.store.apply(parse_packet(PORT_BEAT, _make_beat_packet(3)), now=100.0)
    first = monitor.current()
    assert first.decks[0].state == "BEAT"
    clock[0] += 0.01
    assert monitor.current() is first
    clock[0] += 0.1
    assert monitor.current() is first  # nothing visible changed, so nothing to redraw
    monitor._rx.bound_ports = {PORT_DISCOVERY: PORT_DISCOVERY}
    monitor._rx.errors = {PORT_STATUS: "in use"}
    clock[0] += 0.1
    assert "50002" in monitor.current().status


def test_players_without_a_router_are_announced_to_across_their_whole_network():
    from cube_dance.dj_link_udp import _same_subnet, _subnet_broadcast

    assert _subnet_broadcast("169.254.12.40") == "169.254.255.255"
    assert _same_subnet("169.254.12.40", "169.254.99.5")
    assert _subnet_broadcast("192.168.1.20") == "192.168.1.255"
    assert not _same_subnet("192.168.1.20", "192.168.2.5")


def test_keepalive_ends_the_way_newer_players_expect():
    assert build_keepalive_packet(7, "10.0.0.1")[52:] == b"\x01\x64"


def test_a_port_another_program_held_is_picked_up_once_it_is_free():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as other:
        other.bind(("127.0.0.1", 0))
        taken = other.getsockname()[1]
        receiver = DirectLinkReceiver(bind_address="127.0.0.1", ports=(0, 0, taken))
        receiver.start()
        try:
            assert receiver.errors
            other.close()
            end = time.monotonic() + 10
            while receiver.errors and time.monotonic() < end:
                time.sleep(0.05)
            assert not receiver.errors and receiver.bound_ports[PORT_STATUS] == taken
        finally:
            receiver.close()


def test_our_address_is_the_same_every_start(monkeypatch):
    real = 0x00E04C0B6950
    monkeypatch.setattr(dj_link_udp.uuid, "getnode", lambda: real)
    assert dj_link_udp._our_mac() == real.to_bytes(6, "big")
    invented = []
    for node in (0x83E6D592C702, 0xB306CE6683DD):  # what two starts on a Mac gave
        monkeypatch.setattr(dj_link_udp.uuid, "getnode", lambda node=node: node)
        invented.append(dj_link_udp._our_mac())
    assert invented[0] == invented[1] and len(invented[0]) == 6
    assert invented[0][0] == 2  # one device, not a group
