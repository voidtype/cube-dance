"""The frame is a failing memory bank: twelve edges, ten hard blocks on each, every one a bit that
is really stored. Each bass note WRITES a word of blocks at the write head, lime-white while it sounds
and then a dim stored bit. A kick COPIES that word to the parallel edge, a snare GARBLES bits into split
red halves, and a scanning plane WIPES whatever it crosses to black.

Intro: one edge, one cursor, one word at a time, with a second and third edge opened later. Breakdown:
power is lost, and one intact block tumbles through the frame, seen only where it cuts it. Drop: a parity
check. The whole bank shows at once as a 3D chequer of voxels, burnt in white, then the read head
splits it and it swaps sides. Second drop: the chequer has
come loose from the frame and turns, red with error, and the memory itself starts to shift.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, box, inside, skin, slab, turned

API = 1
SONG = {"title": "Memory Block", "artist": "Billain", "bpm": 180.0, "seconds": 201}
SWATCHES = {"bit": "#b6ff1c", "head": "#f2ffe0", "error": "#ff2408", "cold": "#0077a8"}
KNOBS = {"write": Knob(1.0, 0, 1.4), "corrupt": Knob(0.5, 0, 1)}
PADS = {"wipe": Pad("fire", "head"), "garble": Pad("fire", "error")}
CELLS = 10
# Scanning planes, one for each scene: yaw, roll. The last two lean across the frame.
PLANES = ((0.0, np.pi / 2), (0.0, 0.0), (np.pi / 2, np.pi / 2), (0.7, 0.8))


def setup(cube):
    at = Place(cube)
    # Places 0-3 run along x, 4-7 y, 8-11 z, whatever the numbers in Place
    place = np.stack((at.x, at.y, at.z), 1)
    axis = np.abs(place).argmin(axis=1)
    edge = np.zeros(cube.n, int)
    for a in range(3):
        others = [j for j in range(3) if j != a]
        mine = axis == a
        edge[mine] = a * 4 + 2 * (place[mine, others[0]] > 0) + (place[mine, others[1]] > 0)
    along = np.clip((place[np.arange(cube.n), axis] + 1) / 2, 0, 0.9999) * CELLS
    cell = along.astype(int)
    part = along - cell
    index = edge * CELLS + cell
    # Middle of every block, for the plane that wipes it
    count = np.maximum(np.bincount(index, minlength=12 * CELLS), 1)
    middle = np.stack([np.bincount(index, cube.xyz[:, k], 12 * CELLS) / count for k in range(3)], 1)
    return {"hero": Hero("bass", 60, 420), "score": Score(), "at": at, "index": index, "part": part,
            "solid": part < 0.80, "middle": middle.astype(np.float32), "rng": np.random.default_rng(291),
            "bit": np.zeros(120, np.float32), "hot": np.zeros(120, np.float32), "bad": np.zeros(120, np.float32), "word": np.zeros(0, int),
            "edge": 4, "cell": 0, "scan": 0.0, "side": None, "tumble": 0.0, "copies": 0, "wipe": 9.0}


def render(f, rgb):
    st, c, at = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, rng, xyz = s.ear, st["rng"], f.cube.xyz
    bit, hot, bad = st["bit"], st["hot"], st["bad"]
    beats = f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        bit[:] = hot[:] = bad[:] = 0
        st["word"], st["side"] = st["word"][:0], None
    if s.drop:
        bit[:] = hot[:] = bad[:] = 0
        st["scan"], st["side"] = 0.0, None
    late = s.drops >= 2
    calm = float(np.clip((s.calm - 6) / 6, 0, 1))
    raging = s.drive > 0.5 and (s.drops > 0 or s.opened > 64)

    # --- the memory: write, copy, garble, forget
    hot *= np.exp(-beats / 0.5)
    bit *= np.exp(-beats / (16.0 if raging else 10.0))
    bad *= np.exp(-beats / 1.6)
    if s.drops:
        banks = 12
    else:
        banks = min(4, 1 + s.opened // 24)  # the intro opens one edge at a time
    if h.note:
        size = 2 + int(2.9 * h.pitch) if raging else 2
        if st["cell"] + size > CELLS:
            st["cell"] = 0
            order = (4, 7, 0, 11, 5, 3, 8, 6, 1, 10, 2, 9)
            now = order.index(st["edge"]) if st["edge"] in order else 0
            st["edge"] = order[(now + 1) % banks]
        word = st["edge"] * CELLS + st["cell"] + np.arange(size)
        if s.opened > 32 or s.drops:  # the mirror bank: the edge diagonally across, written backwards
            word = np.concatenate((word, word // 40 * 40 + (3 - st["edge"] % 4) * CELLS + CELLS - 1 - word % CELLS))
        st["word"] = word
        st["cell"] += size + int(rng.integers(0, 2))
        bit[st["word"]] = hot[st["word"]] = 1.0
        bad[st["word"]] = 0
        st["copies"] = 0
    word = st["word"]
    if len(word) and ear.kick and s.opened > 16 and st["copies"] < (3 if s.storm > 0.7 or not s.drops else 1):
        st["copies"] += 1
        twin = word // 40 * 40 + (word % 40 + 10 * (1, 2, 3)[st["copies"] - 1]) % 40
        bit[twin] = 0.9
        hot[twin] = np.maximum(hot[twin], 0.45)
    if ear.snap and (s.drops or s.opened > 48) or f.pad["garble"].pressed:
        many = int(4 + (14 if late else 7) * f.knob["corrupt"] * 2)
        kept = np.flatnonzero(bit > 0.12)
        hit = rng.choice(kept, min(many, len(kept)), replace=False) if len(kept) else kept
        bad[hit] = 1.0
        bit[(hit // CELLS) * CELLS + (hit + 3) % CELLS] = 0.6  # and it lands in the wrong place
    if ear.beat and raging and (s.scene % 4 == 1 or late and s.scene % 2 == 0):
        for name in ("bit", "hot", "bad"):  # a shift register: every edge moves on one block
            bank = st[name].reshape(12, CELLS)
            bank[::2], bank[1::2] = np.roll(bank[::2], 1, axis=1), np.roll(bank[1::2], -1, axis=1)

    # --- the scanning plane wipes the blocks it crosses
    yaw, roll = PLANES[(s.scene + (3 if late else 0)) % 4] if s.drops else PLANES[1 if s.opened < 64 else 0]
    st["scan"] += beats / (8 if raging else 16)
    st["wipe"] += beats
    if f.pad["wipe"].pressed:
        st["wipe"] = 0.0
    swing = 1 - 4 * abs(st["scan"] % 1.0 - 0.5)  # -1 to 1 and back
    reach = 1.42 if roll != 0.8 else 1.9
    flat = turned(xyz, yaw, 0, roll)[:, 1] - swing * reach
    side = turned(st["middle"], yaw, 0, roll)[:, 1] - swing * reach > 0
    key = (yaw, roll)
    if st["side"] is not None and st["side"][0] == key:
        crossed = side != st["side"][1]
        bit[crossed] = hot[crossed] = bad[crossed] = 0
    st["side"] = (key, side)
    if st["wipe"] < 2:
        gone = np.abs(st["middle"][:, 1]) < st["wipe"] * 0.8
        bit[gone] = 0

    # --- stored bits: hard blocks. A garbled one splits into thin red halves.
    i, solid = st["index"], st["solid"]
    broken = bad[i] > 0.15
    shape = np.where(broken, (st["part"] * 4 % 1 < 0.5), solid)
    kept = np.where(bit > 0.1, 0.16 + 0.50 * bit, 0.0)[i] * shape * (1 - 0.6 * calm) * (0.55 + 0.45 * min(1.0, s.storm / 0.7))
    rgb += c["bit"] * (kept * ~broken * alive)[:, None]
    rgb += c["error"] * (np.clip(0.3 + bad[i], 0, 1) * broken * shape * alive)[:, None]
    scan = skin(flat, 0.11 if raging else 0.07)
    rgb += c["cold"] * (scan * alive * (1.2 if raging else 0.9) * (s.opened > 8 or calm > 0))[:, None]

    # In a chorus the scan reads whole voxels: a chequered window rides along behind the plane
    window = float(np.clip((s.storm - 0.6) / 0.3, 0, 1)) * (s.since >= 16) * (s.drops > 0)
    if window > 0.01:
        read = (flat < 0) & (flat > -0.95)
        chequer = (np.floor(xyz / 0.44 + 0.01).sum(axis=1).astype(int) + ear.beats // 2) % 2 == 0
        tone = c["error"] if late else c["bit"]
        rgb += tone * (read * chequer * solid * window * (0.35 + 0.65 * ear.thump) * alive)[:, None]

    # --- power lost: one intact block tumbles through the frame
    if calm > 0.01:
        st["tumble"] += beats / 8
        a = st["tumble"]
        where = (0.75 * np.sin(a), 0.6 * np.sin(0.7 * a + 1), 0.75 * np.cos(a))
        body = box(turned(xyz, 0.8 * a, 0.5 * a, 0.3, where), 0.62, 0.62, 0.62)
        rgb += c["cold"] * (inside(body) * 0.5 * calm * alive)[:, None]
        rgb += c["head"] * (skin(body, 0.09) * calm * alive)[:, None]

    # --- the drop: a parity check of the whole bank, in voxels
    if s.since < 16:
        t = s.since
        fade = float(np.clip((16 - t) / 3, 0, 1))
        rgb *= 1 - 0.9 * fade
        p = turned(xyz, 0.18 * t, 0.12 * t, 0.4) if late else xyz
        size = 0.66 if t < 8 else 0.44
        odd = (np.floor(p / size + 0.01).sum(axis=1).astype(int) + int(t // 2)) % 2 == 0
        gaps = (np.abs((p / size + 0.01) % 1.0 - 0.5) < 0.46).all(axis=1)
        # The read head crosses every four beats. What it has checked is good, the rest isn't.
        across = p[:, int(t // 4) % 3] if not late else p[:, 0]
        head = across - (-0.7 + 2.2 * (t % 4) / 4) if int(t // 4) % 2 == 0 else (0.7 - 2.2 * (t % 4) / 4) - across
        dump = t < 2  # first the whole bank at once, before the head has checked anything
        good = np.ones(at.n, bool) if dump else head < 0
        thump = 1.0 if dump else 0.55 + 0.45 * ear.thump
        burn = float(np.exp(-t / 0.5))
        first, second = ("error", "bit") if late else ("bit", "error")
        rgb += (c[first] * (1 - burn) + c["head"] * burn) * (odd * gaps * good * thump * fade)[:, None]
        sparse = ~odd & gaps & ~good & (np.floor(p[:, 1] / size).astype(int) % 2 == 0)
        rgb += c[second] * (sparse * 0.7 * thump * fade)[:, None]
        if not dump:
            rgb += c["head"] * (skin(head, 0.07) * fade)[:, None]

    rgb *= (1 - 0.45 * h.shine * (s.since >= 16)) * s.light

    # --- the word being written now, and the cursor after it
    lit = hot.copy()
    if len(word):
        lit[word] = np.maximum(lit[word], h.level * h.on)
    glow = np.clip(lit[i], 0, 1) * solid * (bad[i] < 0.15) * alive * s.hero_light * f.knob["write"]
    white = np.clip(glow * 1.3 - 0.4, 0, 1)[:, None]
    rgb += (c["bit"] * (1 - white) + c["head"] * white) * (glow * 1.1)[:, None]
    cursor = st["edge"] * CELLS + min(st["cell"], CELLS - 1)
    here = (i == cursor) & (st["part"] < 0.3)
    rgb[here] = np.maximum(rgb[here], c["head"] * (0.35 + 0.6 * ear.thump) * alive * s.hero_light)
