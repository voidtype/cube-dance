"""Unit and loopback UDP tests for the standalone direct Pro DJ Link receiver."""

from __future__ import annotations

import socket
import struct
import threading

import pytest

from cube_dance.dj_link_udp import (
    BEAT_UNKNOWN,
    BPM_UNKNOWN,
    FLAG_MASTER,
    FLAG_ON_AIR,
    FLAG_PLAYING,
    FLAG_SYNCED,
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
    struct.pack_into(">I", pkt, 44, next_beat_ms * 4)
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
