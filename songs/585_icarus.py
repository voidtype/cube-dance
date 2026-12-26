"""Icarus on a flying wire. One white dot is hoisted up the front post by a hair-thin thread, a pair of
pale feathered wings beating either side of it, towards a gold disc hung in the top ring that swells as he
nears it. Every synth note is a wingbeat: the quills flare and a feather flicks outward. Just before the drop
the sun shrinks to four points. Then it flares white and the wax goes all at once: thick bright honey pours
down all four posts together and floods the floor. After that each note shakes a row of beads off the sun,
while the thread goes slack and the dot swoops down one post, skims an inch off the floor and is flung up
the next. In the second drop the wings burst instead, a storm of white feathers thrown up every post, and
the sun itself comes loose and sinks through the frame after him.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Icarus", "artist": "Madeon", "bpm": 126, "seconds": 214}
SWATCHES = {"dot": "#ffffff", "feather": "#8fcaff", "sun": "#ffb000", "honey": "#ff6a00", "thread": "#5a78c8"}
KNOBS = {"honey": Knob(1.0, 0.0, 1.5), "wings": Knob(1.0, 0.2, 1.6)}
PADS = {"melt": Pad("fire", "honey"), "fall": Pad("hold", "dot")}
HOME = 0  # the nearest post, on the walk round the four of them
BEADS = 10


def setup(cube):
    at = Place(cube)
    x, z = at.x, at.z
    # 0-4 round the square, whole numbers at the posts, starting at the front right and going left
    front, back = z >= np.abs(x), -z >= np.abs(x)
    left = ~front & ~back & (x < 0)
    walk = np.where(front, (1 - x) / 2, np.where(left, 1 + (1 - z) / 2, np.where(back, 2 + (1 + x) / 2, 3 + (1 + z) / 2)))
    walk = (walk % 4).astype(np.float32)
    column = np.flatnonzero((np.abs(x) > 0.66) & (np.abs(z) > 0.66))
    side = ((walk - HOME + 2) % 4 - 2).astype(np.float32)  # -2 to 2, how far to his left or right
    return {"hero": Hero("stab", 350, 1700), "score": Score(), "at": at, "walk": walk, "side": side,
            "reach": np.abs(side), "column": column, "which": np.round(walk[column]).astype(int) % 4,
            "y": cube.xyz[:, 1].astype(np.float32), "x": cube.xyz[:, 0].astype(np.float32), "z": cube.xyz[:, 2].astype(np.float32),
            "flat": np.hypot(cube.xyz[:, 0], cube.xyz[:, 2]).astype(np.float32),
            "home": np.flatnonzero((np.abs(side) < 0.1)), "tail": np.zeros(cube.n, np.float32),
            "high": 0.08, "flap": 0.0, "beat": 0.0, "ages": np.full(BEADS, 99.0), "next": 0, "swoop": 0.0,
            "pool": 0.0, "sink": 0.0, "far": 1.0, "melt": 0.0, "nth": 0}


def which_drop(f, q):
    """Which drop of the song this is, even when it was mixed in halfway."""
    song = f.track
    if song is not None and song.phrases and song.elapsed is not None:
        n = sum(b.kind == "chorus" and a.kind != "chorus" and b.time <= song.elapsed + 0.5
                for a, b in zip(song.phrases, song.phrases[1:]))
        if n:
            return n
    return q.drops


def _dot(s, walk, y, size):
    """A round light at a place on the frame."""
    w = walk % 4
    k, u = int(w), 2 * (w % 1) - 1
    x, z = ((-u, 1), (-1, -u), (u, -1), (1, u))[k]
    gap = np.sqrt((s["x"] - 1.3 * x) ** 2 + (s["y"] - y) ** 2 + (s["z"] - 1.3 * z) ** 2)
    return np.clip(1.6 - 1.6 * gap / size, 0, 1)


def _swoop(p):
    """One edge down, one across the floor, one up: where he is for p from 0 to 1."""
    if p < 0.36:
        return 0.0, 1.2 - 2.35 * (p / 0.36) ** 2
    if p < 0.64:
        return (p - 0.36) / 0.28, -1.17
    q = (p - 0.64) / 0.36
    return 1.0, -1.17 + 2.35 * (1 - (1 - q) ** 2)


def render(f, rgb):
    m, c, k = f.state, f.colour, f.knob
    h = m["hero"]
    s = m["score"].follow(f, h)
    beats, y, reach = f.dt / s.span, m["y"], m["reach"]
    if f.discontinuity:
        m["tail"][:] = 0
        m["ages"][:] = 99
    alive = min(1.0, 4 * f.energy)
    falling = s.storm > 0.5 or f.pad["fall"].active
    if s.drop:
        m["nth"] = which_drop(f, s)
        m["melt"] = 1.0
    second = falling and m["nth"] % 2 == 0 and m["nth"] > 0
    burst = float(np.exp(-s.since / 1.6)) if falling and s.since < 12 else 0.0
    m["ages"] += beats
    if h.note or f.pad["melt"].pressed or falling and s.ear.beat and m["ages"].min() > 0.8:
        m["flap"] = 1.0
        if m["ages"][m["next"] - 1] > 0.9:
            m["ages"][m["next"]] = 0.0
            m["next"] = (m["next"] + 1) % BEADS
    m["flap"] *= np.exp(-beats / 0.45)
    m["beat"] += beats
    m["melt"] += (falling - m["melt"]) * (1 - np.exp(-beats / 0.7))
    if s.drop:
        m["swoop"], m["sink"], m["pool"] = 0.0, 0.0, 0.0
    m["tail"] *= np.exp(-beats / 1.3)

    # The sun: a disc lying in the top ring. It only shows where it's wide enough to reach the frame.
    near = np.clip(m["high"], 0, 1)
    shrink = float(np.clip((s.togo - 1) / 15, 0, 1))  # it draws itself in before it bursts
    wide = 1.25 + (0.04 + 0.22 * near ** 1.5 + 0.04 * s.ear.thump) * shrink if not falling else (1.80 if s.since < 6 else 1.40) + 0.26 * s.ear.thump
    top = 1.28
    if second:
        m["sink"] = (m["sink"] + beats / 16) % 1
        top = 1.28 - 2.56 * m["sink"] ** 1.3
        sun = np.clip(1.5 - np.abs(y - top) / 0.20, 0, 1)
        rgb += (0.95 * alive * sun)[:, None] * c["sun"]
    else:
        sun = (y > 1.12) * np.clip((wide - m["flat"]) / 0.05, 0, 1)
        rgb += (alive * ((0.20 + 0.45 * near) * (1 - m["melt"]) + m["melt"] * (0.6 + 0.4 * s.ear.thump)) * sun)[:, None] * c["sun"]

    if burst > 0.03:  # white hot on the first beat
        flare = (y > 0.92) * (m["flat"] < 1.30 + 0.60 * min(1.0, 0.5 + s.since))
        rgb += (alive * burst * flare)[:, None] * (0.75 * c["dot"] + 0.35 * c["sun"])

    if m["melt"] > 0.02:
        # Honey (or, the second time, feathers) comes off the sun with every note
        col, yc = m["column"], y[m["column"]]
        lag = (m["which"] * 5 % 4) * 0.09
        a = m["ages"][None, m["ages"] < 3.4].astype(np.float32) - lag[:, None].astype(np.float32)
        run = np.clip(a / 2.6, 0, 1.3)
        fall = -1.32 + 2.7 * run ** 0.8 if second else 1.30 - 2.62 * run ** 1.7
        d = yc[:, None] - fall
        ahead = -d if second else d  # honey drags a string behind it
        bead = np.where(np.abs(d) < 0.14, 1.0, np.where((ahead > 0) & (ahead < 0.42), 0.6 * (1 - ahead / 0.42), 0.0))
        bead = (bead * (a >= 0) * (a < 3.0)).max(axis=1, initial=0.0)
        # and on the first beat the whole rim gives way: a sheet of it pours down every post, thins and breaks
        gold = np.zeros(len(yc))
        if s.since < 9:
            along = -yc if second else yc
            front = 1.3 - 2.8 * min(1.0, 0.40 + s.since / 1.1) ** 1.2
            back = 1.4 - 2.8 * np.clip((s.since - 2) / 3.5, 0, 1) ** 1.4
            pour = (along > front) & (along < back)
            strand = np.sin(9 * along + 6 * m["beat"]) if not second else np.sin(20 * along + 9 * m["beat"]) * 4 - 2.6
            bead = np.maximum(bead, pour * np.clip(0.80 + 0.30 * strand, 0.0 if second else 0.5, 1.0))
            gold = pour * (along < front + 0.35)
        shade = c["feather"] * 0.5 + c["dot"] * 0.5 if second else c["honey"] * 0.75 + c["sun"] * 0.30
        rgb[col] *= (1 - 0.8 * np.clip(bead, 0, 1))[:, None]
        rgb[col] += (k["honey"] * m["melt"] * alive * bead * (0.9 if second else 1.15))[:, None] * shade
        rgb[col] += (0.7 * alive * gold)[:, None] * c["dot"]
        # It gathers on the floor, one side at a time
        if not second:
            m["pool"] = min(4.0, m["pool"] + beats / 6) if m["pool"] < 4 or s.since < 10 else 0.0
            if s.since < 10 and s.since > 0.6:  # the flood
                m["pool"] = max(m["pool"], min(4.0, 4 * (s.since - 0.6)))
            wet = (y < -0.95) * np.clip((m["pool"] / 2 - reach) / 0.03, 0, 1)
            ripple = 0.5 + 0.5 * np.sin(2 * np.pi * (reach * 2.5 - m["beat"] / 2))
            rgb += (k["honey"] * m["melt"] * alive * wet * (0.05 + 0.85 * ripple ** 3 + 0.7 * float(np.exp(-max(0.0, s.since - 1.0) / 1.5)) * (s.since < 16)))[:, None] * c["honey"]

    rgb *= s.light
    glow = max(0.35, alive) * s.hero_light
    if falling:
        # The thread is cut. Four beats a swoop, and the next one starts from the post he was thrown up.
        m["swoop"] += beats / 4 * (1.6 if s.since < 1.4 else 1)
        lap, p = divmod(m["swoop"], 1)
        along, dy = _swoop(p)
        way = 1 if int(m["swoop"] // 8) % 2 == 0 else -1
        spot = way * (lap % 8 + along) + HOME
        dot = _dot(m, spot, dy, 0.25 + 0.05 * m["flap"])
        np.maximum(m["tail"], dot, out=m["tail"])
        rgb += (0.75 * glow * m["tail"] ** 1.5 * (1 - dot))[:, None] * c["feather"]
        if second:  # and his shadow, on the far side
            dot = np.maximum(dot, 0.8 * _dot(m, spot + 2, dy, 0.2))
        m["high"] = 0.05
    else:
        # Hoisted: slowly in the verses, faster when the beat has gone, all the way as the chorus nears
        climb = 1 / 90 if s.drive > 0.5 else 1 / 40
        goal = min(0.9, m["high"] + beats * climb)
        if s.togo < 32:
            goal = max(goal, m["high"] + (1.0 - m["high"]) * min(1.0, beats / max(s.togo, 0.5)))
        m["high"] = goal if f.energy > 0.03 else m["high"]
        dy = -1.16 + 2.3 * m["high"] + 0.10 * m["flap"]
        home = m["home"]
        thread = (y[home] > dy) * (np.abs(m["side"][home]) < 0.03)
        rgb[home] += (0.38 * glow * thread)[:, None] * c["thread"]
        # The wings: three quills a side, hinged on him. A note throws them up, then they settle.
        lift = 0.75 * m["flap"] - 0.28 + 0.10 * np.sin(np.pi * m["beat"] / 2)
        span = 0.55 + 0.75 * min(1.0, h.level + m["flap"])
        wing = np.zeros(len(y), np.float32)
        for j in range(3):
            line = dy + (lift - 0.24 * j) * 1.35 * np.minimum(reach, 1.15) ** 0.8
            wing = np.maximum(wing, (np.abs(y - line) < 0.085 + 0.01 * j) * (1 - 0.12 * j))
        wing *= (reach > 0.07) * (reach < span + 0.75)
        # Barbs on the rails, spread as wide as the note is loud
        rail = (np.abs(y) > 1.14) & (reach > 0.12) & (reach < span)
        barb = rail * ((reach * 9 - 1.5 * m["flap"]) % 1 < 0.45) * (1 - 0.5 * reach / span)
        nearer = np.clip(1.25 - np.abs(y - dy) / 2.6, 0.12, 1) ** 2
        rgb += (k["wings"] * glow * (0.75 + 0.45 * m["flap"]) * np.maximum(wing, 0.8 * barb * nearer))[:, None] * c["feather"]
        dot = _dot(m, HOME, dy, 0.25 + 0.06 * m["flap"])
    rgb *= 1 - 0.8 * dot[:, None]
    rgb += (glow * dot)[:, None] * c["dot"]
