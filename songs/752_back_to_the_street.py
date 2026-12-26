"""Hopscotch chalked on the street at dusk. A trail of pale blue squares is chalked up the frame one at a time,
and a warm apricot hopper lands in one on every sung syllable: one foot, one foot, two feet, turn. In the breakdown
rain runs down the posts and washes the chalk away from the ground up, so the hopper has to climb.

At the drop the hopper leaps off the last square. Each time it lands a whole side of the cube is chalked under it, one
square, drawn both ways round from its foot, and the old one is left as a thin scuffed outline. The second drop is a
game for two: a pair of hoppers on opposite sides, chalking towards each other in the wet.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Back To The Street (BCee's Re-fix)", "artist": "BCee feat. Philippa Hanna", "bpm": 174, "seconds": 299}
SWATCHES = {"chalk": "#6ba2ff", "apricot": "#ff8a2e", "glow": "#ffd0a0", "dusk": "#3a22b0", "rain": "#1f5cff"}
KNOBS = {"chalk": Knob(1.0, 0.2, 1.5), "rain": Knob(1.0, 0, 1.5)}
PADS = {"leap": Pad("fire", "apricot"), "rain": Pad("hold", "rain")}
TRAIL = (1, 5, 4, 0, 2, 6, 7, 3)  # corners the trail goes through: round the ground, up a post, round the top
FACES = ((0, 1), (1, -1), (2, 1), (1, 1), (0, -1), (2, -1))  # the sides it lands on, each touching the last


def setup(cube):
    p = cube.xyz
    # Three squares along each edge and one on each corner. A square's name is its place in a 5 x 5 x 5 grid.
    q = np.digitize(p, (-0.95, -0.32, 0.32, 0.95))
    key = q @ np.array([25, 5, 1])
    mid = (q > 0) & (q < 4)
    off = np.where(mid, np.abs(p - (q - 2) * 0.635), 0).max(axis=1)
    square = np.where(mid.any(axis=1), off < 0.255, 1.0).astype(np.float32)
    rim = np.where(mid.any(axis=1), (off > 0.19) & (off < 0.255), np.abs(p).min(axis=1) > 1.22).astype(np.float32)
    spots = []
    for a, b in zip(TRAIL, TRAIL[1:]):
        ca, cb = cube.corner_xyz[a], cube.corner_xyz[b]
        spots += [ca + (cb - ca) * w for w in (0, 0.255, 0.5, 0.745)]
    spots = np.array(spots + [cube.corner_xyz[TRAIL[-1]]])
    grid = lambda v: np.digitize(v, (-0.95, -0.32, 0.32, 0.95)) @ np.array([25, 5, 1])
    rounds, foot = [], []
    for axis, side in FACES:
        u, v = p[:, (axis + 1) % 3], p[:, (axis + 2) % 3]
        far = np.maximum(np.abs(u), np.abs(v))
        turn = np.where(v <= -far + 1e-4, u, np.where(u >= far - 1e-4, 2 * 1.3 + v,
                        np.where(v >= far - 1e-4, 4 * 1.3 - u, 6 * 1.3 - v)))
        where = np.flatnonzero(p[:, axis] * side > 0.93)
        rounds.append((where, ((turn[where] / 2.6 + 0.5) % 4).astype(np.float32), p[where, axis] * side > 1.2))
        ring = []
        for k in range(16):  # the sixteen squares round this side, in the same order
            leg, w = k // 4, (0, 0.255, 0.5, 0.745)[k % 4] * 2.6 - 1.3
            c = np.zeros(3)
            c[axis] = 1.3 * side
            c[(axis + 1) % 3], c[(axis + 2) % 3] = ((w, -1.3), (1.3, w), (-w, 1.3), (-1.3, -w))[leg]
            ring.append(grid(c))
        foot.append(ring)
    return {"hero": Hero("voice", 300, 1100), "score": Score(), "at": Place(cube), "key": key, "square": square, "rim": rim,
            "spots": spots, "names": grid(spots), "twins": grid(spots * [-1, 1, -1]), "rounds": rounds, "foot": foot,
            "dust": 0.45 + 0.55 * cube.rng.random(cube.n).astype(np.float32),
            "chalk": np.zeros(125, np.float32), "warm": np.zeros(125, np.float32), "step": 0, "way": 1, "hops": 0,
            "since": 9.0, "air": 1.0, "old": spots[0], "sides": [], "side": 0, "spot": 0, "wet": 0.0, "fall": 0.0, "clock": 0.0}


def render(f, rgb):
    st, c, h, g = f.state, f.colour, f.state["hero"], f.state["at"]
    s = st["score"].follow(f, h)
    beats = 0.0 if f.freeze else f.dt / s.span
    if f.discontinuity:
        st["sides"].clear()
        st["chalk"][:] = st["warm"][:] = 0
    chalk, warm, key, n = st["chalk"], st["warm"], st["key"], len(st["names"])
    st["since"] += beats
    st["clock"] += beats
    storm = s.storm if s.drops else 0.0
    party = s.drops > 0 and s.storm > 0.6
    calm = 1 - s.drive

    # Rain comes with the breakdown. The puddle climbs until the drop.
    rising = np.clip(s.calm / 48, 0, 0.55) if s.togo > 32 else np.clip(1 - s.togo / 36, 0.2, 0.85)
    goal = max(f.pad["rain"].held * 0.6, rising if s.calm > 4 or s.togo < 24 else 0.0)
    st["wet"] += (goal - st["wet"]) * (1 - np.exp(-beats / (6 if goal > st["wet"] else 1.5)))
    wet = st["wet"]
    st["fall"] += beats * (0.22 + 0.2 * storm)

    # --- the hopper: every syllable is a hop, or the beat when nobody sings
    hop = h.note and st["since"] > 0.45 or st["since"] > (2.0 if s.drive > 0.5 else 4.0) and (s.ear.beat or st["since"] > 4.5)
    if hop:
        st["since"], st["hops"] = 0.0, st["hops"] + 1
        both = st["hops"] % 3 == 0
        if party and st["sides"]:
            one = st["sides"][-1]
            st["spot"] += 1 if st["hops"] % 6 else 2
            for k in {0, 8 if both or s.drops > 1 else 0}:
                warm[st["foot"][one[0]][(one[1] * 4 + st["spot"] + k) % 16]] = 1.0
        else:
            st["old"], st["air"] = st["spots"][st["step"]], 0.0
            if s.togo < 20:  # the water is coming: up, up
                st["way"] = 1
                st["step"] = max(st["step"], int((n - 4) * (1 - s.togo / 20)))
            if not 0 <= st["step"] + st["way"] < n:
                st["way"] *= -1
            st["step"] += st["way"]
            for names in (st["names"], st["twins"])[: 1 + both]:
                warm[names[st["step"]]] = 1.0
                chalk[names[st["step"]]] = 1.0
            ahead = np.clip(st["step"] + st["way"] * np.arange(1, 4), 0, n - 1)
            chalk[st["names"][ahead]] = np.maximum(chalk[st["names"][ahead]], (0.9, 0.7, 0.5))
    warm *= np.exp(-beats / (0.9 + 0.9 * h.level))
    chalk *= np.exp(-beats / (13 if s.drive > 0.4 else 30))

    # --- the trail of squares, washed out below the water
    show = 1 - min(1.0, storm * 1.6) if party else 1.0
    dry = np.clip((g.up - wet) * 7 + 0.5, 0, 1) if wet > 0.01 else 1.0
    pulse = 0.75 + 0.35 * s.ear.thump * s.drive
    if show > 0.01:
        line = chalk[key] * (0.24 * st["square"] + 0.9 * st["rim"]) * st["dust"] * dry
        rgb += c["chalk"] * (line * show * pulse * f.knob["chalk"])[:, None]
    if wet > 0.02 or storm > 0.3 and s.drops > 1:
        much = max(wet, 0.45 * (storm if s.drops > 1 else 0)) * f.knob["rain"]
        drop = (g.up * 1.3 + st["fall"] * (0.7 + 0.6 * g.lane) + g.lane * 7) % 1.0
        streak = np.clip(1 - drop / 0.16, 0, 1) * g.post * (g.lane < 0.35 + 0.5 * wet)
        rgb += c["rain"] * (streak * min(1.2, 2.6 * much))[:, None]
        smear = (1 - dry) * chalk[key] * (0.26 + 0.16 * np.sin(9 * g.up + 3 * st["fall"] + 6 * g.lane)) if wet > 0.02 else 0
        rgb += c["dusk"] * (smear + 1.1 * np.clip(1 - np.abs(g.up - wet) / 0.05, 0, 1) * min(1, 8 * wet) * (calm > 0.4))[:, None]

    # --- the drop: land, and a whole side of the cube is chalked from the foot outwards
    leap = f.pad["leap"].pressed or s.drop
    if leap or party and s.ear.beat and (s.ear.beats - s._began) % (4 if s.scene % 2 else 2) == 0 and (not st["sides"] or st["sides"][-1][2] > 1):
        st["side"] = 0 if leap else st["side"] + 1
        st["spot"] = 0
        k = st["side"] % 6
        st["sides"] = st["sides"][-3:] + [[k, int(st["side"] * 3 % 4), 0.0]]
        warm[:] = 0
    for one in st["sides"]:
        one[2] += beats
    st["sides"] = [one for one in st["sides"] if one[2] < 6]
    for i, (k, corner, age) in enumerate(st["sides"]):
        newest = i == len(st["sides"]) - 1
        for twin in range(1 + (s.drops > 1 and newest)):
            where, turn, outer = st["rounds"][(4, 3, 5, 1, 0, 2)[k] if twin else k]
            way = np.abs((turn - corner - 2 * twin + 2) % 4 - 2)
            front = 2.15 * min(1.0, age / 0.9) ** 0.7
            drawn = way < front
            if newest:
                level = (0.72 + 0.6 * np.exp(-age / 0.8) + 0.25 * s.ear.thump) * st["dust"][where]
                level = level * np.where(outer, 1.1, 0.75)
                pen = np.clip(1 - np.abs(way - front) / 0.3, 0, 1) * (age < 1.0)
                rgb[where] += c["apricot"] * (1.6 * pen)[:, None]
            else:
                level = (0.7 * st["square"][where] + 0.12) * np.exp(-(age - 2) / 1.8) * outer * st["dust"][where]
            rgb[where] += c["chalk"] * (level * drawn * f.knob["chalk"] * min(1.0, storm + 0.2))[:, None]

    rgb *= (1 - 0.35 * h.shine) * s.light
    # --- the hopper last. It leaves the ground, lands, and the square fills with warm light.
    lit = warm[key]
    rgb *= (1 - 0.9 * np.minimum(1, lit))[:, None]
    rgb += (c["apricot"] + (c["glow"] - c["apricot"]) * (lit**4)[:, None]) * (1.5 * lit * st["square"] * s.hero_light)[:, None]
    if show > 0.4:
        st["air"] = min(1.0, st["air"] + beats / 0.35)
        w, new = st["air"], st["spots"][st["step"]]
        at = st["old"] + (new - st["old"]) * w + np.array([0, 0.55 * np.sin(np.pi * w) + 0.05 * np.sin(st["clock"] * 1.57), 0])
        ball = np.clip((0.36 * f.size - np.sqrt(np.square(f.cube.xyz - at).sum(axis=1))) * 14, 0, 1)
        rgb += c["apricot"] * (ball * (0.8 + 0.5 * h.level) * s.hero_light)[:, None]
    f.light("leap", c["apricot"], 0.3 + 0.7 * h.level)
