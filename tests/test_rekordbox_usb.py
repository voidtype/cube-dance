import struct

import pytest

from cube_dance.rekordbox_usb import FILE, open_usb, read_cues

SIZE = 4096


def text(s):
    return bytes([(len(s) + 1) << 1 | 1]) + s.encode("latin-1")


def page(number, table, rows, dead=()):
    body, starts = b"", []
    for r in rows:
        starts.append(len(body))
        body += r
    block = bytearray(SIZE)
    struct.pack_into("<III", block, 4, number, table, 0)
    block[24:27] = (len(rows) | len(rows) << 13).to_bytes(3, "little")
    block[27] = 0x24
    block[40:40 + len(body)] = body
    for n, at in enumerate(starts):
        base = SIZE - n // 16 * 0x24
        struct.pack_into("<H", block, base - 6 - 2 * (n % 16), at)
        if n not in dead:
            block[base - 4 + n % 16 // 8] |= 1 << n % 8
    return bytes(block)


def track(id, title, artist):
    words = [""] * 21
    words[14], words[17], words[19], words[20] = "/PIONEER/USBANLZ/1/ANLZ0000.DAT", title, "a.wav", "/Contents/a.wav"
    head, tail, at = bytearray(94), b"", []
    struct.pack_into("<I", head, 56, 12600), struct.pack_into("<I", head, 68, artist), struct.pack_into("<I", head, 72, id)
    struct.pack_into("<H", head, 84, 300)
    for w in words:
        at.append(94 + 42 + len(tail))
        tail += text(w)
    return bytes(head) + struct.pack("<21H", *at) + tail


def stick(tmp_path):
    artist = lambda id, name: struct.pack("<HHIBB", 0x60, 0, id, 3, 10) + text(name)
    tables = [(0, [track(7, "One", 3), track(8, "Deleted", 3), track(9, "Two", 3)], {1}), (2, [artist(3, "Someone")], ()),
              (7, [struct.pack("<IIIII", 0, 0, 0, 5, 0) + text("Tonight")], ()), (8, [struct.pack("<III", 2, 7, 5), struct.pack("<III", 1, 9, 5)], ())]
    head = bytearray(SIZE)
    struct.pack_into("<II", head, 4, SIZE, len(tables))
    for i, (kind, _, _) in enumerate(tables):
        struct.pack_into("<IIII", head, 28 + 16 * i, kind, 0, i + 1, i + 1)
    (tmp_path / FILE).parent.mkdir(parents=True)
    (tmp_path / FILE).write_bytes(bytes(head) + b"".join(page(i + 1, *t) for i, t in enumerate(tables)))
    return tmp_path


def test_reads_songs_and_playlists_in_order_without_deleted_ones(tmp_path):
    lib = open_usb(stick(tmp_path))
    assert [(s.title, s.artist, s.bpm, s.seconds) for s in lib.songs] == [("One", "Someone", 126.0, 300.0), ("Two", "Someone", 126.0, 300.0)]
    assert lib.songs[0].path == tmp_path / "Contents/a.wav"
    assert [(p.name, [s.title for s in p.songs]) for p in lib.playlists] == [("Tonight", ["Two", "One"])]


def test_a_damaged_export_says_so(tmp_path):
    (tmp_path / FILE).parent.mkdir(parents=True)
    (tmp_path / FILE).write_bytes(b"nonsense" * 9)
    with pytest.raises(RuntimeError, match="Couldn't read"):
        open_usb(tmp_path)


def test_reads_hot_cues_and_loops(tmp_path):
    entry = lambda hot, kind, a, b: b"PCPT" + struct.pack(">IIIIIHHBBHII", 28, 56, hot, 4, 0x10000, 0, 0, kind, 0, 1000, a, b) + bytes(16)
    body = entry(2, 1, 5000, 0xFFFFFFFF) + entry(1, 2, 1000, 3000)
    part = b"PCOB" + struct.pack(">IIIHHI", 24, 24 + len(body), 1, 0, 2, 0) + body
    f = tmp_path / "ANLZ0000.DAT"
    f.write_bytes(b"PMAI" + struct.pack(">II", 28, 28 + len(part)) + bytes(16) + part)
    assert [(c.hot, c.time, c.loop_end if hasattr(c, "loop_end") else c.end) for c in read_cues(f)] == [("A", 1.0, 3.0), ("B", 5.0, None)]
