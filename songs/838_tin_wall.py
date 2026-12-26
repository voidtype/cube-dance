"""A tommy gun through a tin wall. The frame is a dark sheet of tin with a lamp swinging behind it.

Every brrrap stitches a ragged row of holes along one edge and round the corner into the next,
each hole punched white-hot and then left open with hard yellow light poking through. The rows meet
and cross until there are more holes than wall. In a breakdown the shooting stops and the lamp
wanders behind the holes. At the drop the tin itself flashes cold steel with its holes black,
tears loose at one side, drops off whole and clangs on the floor, and the guns start on a new one.
After the second drop the room behind is on fire: old holes smoulder red.
"""
import numpy as np
from cube_dance.program import Pad
from cube_dance.songkit import TAU, Hero, Score

API = 1
SONG = {"title": "03. Tsuruda - Brrrap!!", "artist": "", "bpm": 146.0, "seconds": 218}
SWATCHES = {"lamp": "#ffc400", "hot": "#fff3c8", "torn": "#ff5a00", "steel": "#8db8e6", "fire": "#ff2200"}
PADS = {"burst": Pad("fire", "lamp"), "new wall": Pad("fire", "steel")}
EACH = 10  # holes along one edge


def setup(cube):
    rng = cube.rng
    xyz = np.asarray(cube.xyz)
    axis = np.abs(xyz).argmin(axis=1)
    rest = np.array([(1, 2), (0, 2), (0, 1)])[axis]
    row = np.arange(cube.n)
    along = xyz[row, axis]
    one, two = xyz[row, rest[:, 0]], xyz[row, rest[:, 1]]
    edge = axis * 4 + (one > 0) * 2 + (two > 0)
    across = (np.abs(one) - 1.15 + np.abs(two) - 1.15) / 0.36
    spots = np.linspace(-1.2, 1.2, EACH) + rng.uniform(-0.05, 0.05, (12, EACH))
    slant = rng.uniform(-0.06, 0.06, (12, EACH))
    gap = np.abs(along[:, None] - spots[edge] - slant[edge] * across[:, None])
    near = gap.argmin(axis=1)
    gap = gap[row, near]
    hole = edge * EACH + near
    lane = np.zeros(cube.n)
    for part in cube.runs:
        lane[part] = rng.random()
    size = rng.uniform(0.055, 0.085, 12 * EACH)[hole] * (0.75 + 0.5 * lane)
    where = np.zeros((12 * EACH, 3), np.float32)
    signs = [(a, i, j) for a in range(3) for i in (-1, 1) for j in (-1, 1)]
    for e, (a, i, j) in enumerate(signs):
        o = [k for k in range(3) if k != a]
        block = where[e * EACH:(e + 1) * EACH]
        block[:, a], block[:, o[0]], block[:, o[1]] = spots[e], i * 1.15, j * 1.15
    # the holes in order from every corner, along every edge that leaves it
    ways = np.zeros((8, 3, EACH), int)
    for c in range(8):
        up = [bool(c & b) for b in (4, 2, 1)]
        for a in range(3):
            o = [k for k in range(3) if k != a]
            ids = (a * 4 + up[o[0]] * 2 + up[o[1]]) * EACH + np.arange(EACH)
            ways[c, a] = ids[::-1] if up[a] else ids
    gaps = np.linalg.norm(xyz[:, None] - np.asarray(cube.corner_xyz)[None] * 1.15 / 1.3, axis=2)
    spikes = np.stack([np.clip(1.5 - 1.5 * gaps[:, c] / (0.25 + 0.75 * lane ** 2), 0, 1) for c in range(8)])
    return {
        "hero": Hero("stab", 250, 2000), "score": Score(), "rng": rng, "xyz": xyz.astype(np.float32),
        "hole": hole, "cut": np.clip(1.5 - gap / size, 0, 1).astype(np.float32),
        "lip": (np.clip(1.6 - gap / (size + 0.035), 0, 1) * (gap > size)).astype(np.float32),
        "where": where, "ways": ways, "spikes": spikes.astype(np.float32), "floor": xyz[:, 1] < -1.0,
        "open": np.zeros(12 * EACH), "heat": np.zeros(12 * EACH), "queue": [], "wait": 9.0,
        "lamp": 0.0, "fall": 9.0, "tilt": 0.0, "flash": np.zeros(8), "gun": 7, "scene": 0, "shots": 0, "clang": 0.0,
    }


def shoot(s, start, first, length):
    """Queue one row: out of a corner along one edge, then on round the next corner."""
    turn = (first + 1 + s["shots"] % 2) % 3
    far = start ^ (4, 2, 1)[first]
    path = np.concatenate((s["ways"][start, first], s["ways"][far, turn]))
    skip = int(s["rng"].integers(0, 4))
    s["queue"].append([0.0, 0, path[skip:skip + length]])
    s["queue"] = s["queue"][-6:]
    s["flash"][start] = 1.0
    s["shots"] += 1


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    beats = f.dt / s.span
    if f.discontinuity or not st["open"].any() and st["fall"] > 3.5:
        st["open"][:] = st["heat"][:] = 0
        st["open"][st["ways"][7, 1, 2:5]] = 1.0  # somebody has been here before
        st["queue"], st["fall"], st["clang"] = [], 9.0, 0.0
        st["flash"][:] = 0
    st["wait"] += beats
    st["heat"] *= np.exp(-beats / 0.45)
    st["flash"] *= np.exp(-beats / 0.3)
    storm, kind = s.storm > 0.5, (s.scene + s.drops) % 3

    # A new sheet at the drop, and every eight bars while the guns are going
    fresh = s.drop or storm and s.scene != st["scene"] and s.drive > 0.5 or f.pad["new wall"].pressed
    st["scene"] = s.scene
    if fresh:
        st["fall"], st["tilt"], st["queue"] = 0.0, float(st["rng"].uniform(0, TAU)), []
    before = st["fall"]
    st["fall"] += beats
    if before < 2.4 <= st["fall"]:
        st["clang"] = 1.0
        st["open"][:] = st["heat"][:] = 0

    # --- the gun ---
    pull = h.note and st["wait"] > (0.45 if storm else 0.9) or f.pad["burst"].pressed
    if pull and st["fall"] > 0.6:
        st["wait"] = 0.0
        if not storm:
            st["gun"] = int(st["rng"].integers(0, 8))
            shoot(st, st["gun"], st["shots"] % 3, 5 + 3 * (s.opened > 64))
        elif kind == 0:    # one gun that never stays put
            st["gun"] ^= (4, 2, 1)[st["shots"] % 3]
            shoot(st, st["gun"], int(st["rng"].integers(0, 3)), 12)
        elif kind == 1:    # two of them, corner to corner
            a = st["shots"] // 2 % 3
            shoot(st, st["gun"], a, 9)
            shoot(st, st["gun"] ^ 7, a, 9)
            st["gun"] = (st["gun"] + 3) % 8
        else:              # a row up one side and down the other
            start = (0, 1, 5, 4)[st["shots"] // 2 % 4]
            shoot(st, start, 1, 14)
            shoot(st, (start ^ 5) | 2, 1, 14)
    if (s.ear.snap or s.ear.kick or h.on) and st["wait"] > (1.8 if s.drive < 0.4 else 3.5):
        st["wait"] = 0.0  # a stray few in the quiet
        shoot(st, int(st["rng"].integers(0, 8)), st["shots"] % 3, 3)
    for row in st["queue"]:
        row[0] += beats * 8  # eight rounds a beat
        upto = min(int(row[0]) + 1, len(row[2]))
        new = row[2][row[1]:upto]
        st["open"][new] = 1.0
        st["heat"][new] = 1.0
        row[1] = upto
    st["queue"] = [row for row in st["queue"] if row[1] < len(row[2])]

    # --- the holes, lit by a lamp that swings about behind the sheet ---
    st["lamp"] += beats / (12 if s.drive > 0.5 else 24) * TAU
    lamp = np.array([1.3 * np.cos(st["lamp"]), 0.9 * np.sin(1.7 * st["lamp"]), 1.3 * np.sin(st["lamp"])])
    close = np.exp(-np.square(st["where"] - lamp).sum(axis=1) / 1.3)
    base = 0.30 * s.drive + 0.08
    glow = st["open"] * (base + (1 - base) * 0.85 * close + 0.12 * s.ear.thump * s.drive)
    wall = 1.0 if st["fall"] > 2.4 else 0.0
    hole, heat = st["hole"], st["heat"]
    red = 0.75 if s.drops > 1 and s.drops % 2 == 0 else 0.0
    tone = c["lamp"] * (1 - red) + c["fire"] * red
    lit = (glow * (1 - 0.8 * heat))[hole] * st["cut"] * wall
    rgb += lit[:, None] * tone
    rgb *= s.light

    # --- the sheet coming off ---
    if st["fall"] < 2.4:
        p = max(0.0, st["fall"] - 0.5) / 1.9
        x, y, z = st["xyz"].T
        lean = (x * np.cos(st["tilt"]) + z * np.sin(st["tilt"])) * 0.55 * min(1.0, 3 * p)
        under = 1.95 - 3.9 * p * p - y - lean
        dark = 1 - 0.95 * st["open"][hole] * np.minimum(1, 1.6 * st["cut"])
        tin = np.clip(under / 0.03, 0, 1) * dark * (0.26 + 0.55 * np.exp(-st["fall"] / 0.35))
        rim = np.clip(1.4 - np.abs(under - 0.06) / 0.07, 0, 1) * (p > 0)
        rgb += (tin + 0.6 * rim)[:, None] * c["steel"]
    st["clang"] *= np.exp(-beats / 0.5)
    if st["clang"] > 0.03:
        rgb[st["floor"]] += c["steel"] * (0.8 * st["clang"])

    # --- the rounds going in, and the muzzle ---
    hot = heat[hole] * s.hero_light
    rgb += (hot * st["cut"])[:, None] * c["hot"] + (0.8 * hot * hot * st["lip"])[:, None] * c["torn"]
    if st["flash"].max() > 0.03:
        burst = (st["flash"] * (0.9 if storm else 0.45) * s.hero_light) @ st["spikes"]
        rgb += burst[:, None] * c["torn"] + (0.5 * burst * burst)[:, None] * c["hot"]
