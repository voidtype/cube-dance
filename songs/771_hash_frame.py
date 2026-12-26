"""A hash sign as a climbing frame. Two uprights and two crossbars, thick loud cyan and blue plates, slant
right through the cube and show only where they cut it; they swing in one at a time in the intro. A manic
tomato-red character leaps from bar to bar with the voice, and each shout throws jagged spikes along the
strips round him. At the drop the sign tips flat and multiplies into a stack that streams up past him while
he pinballs down through the holes from post to post, each hit lighting that whole storey yellow. In the
second drop the stack twists like a corkscrew, and he has a rival falling the other way round.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, turned

API = 1
SONG = {"title": "Hashtag ft. Egoraptor (ak9 remix)", "artist": "Geezy", "bpm": 174, "seconds": 257}
SWATCHES = {"cyan": "#00f4ff", "blue": "#1550ff", "tomato": "#ff2a12", "shout": "#ffe23a"}
KNOBS = {"spikes": Knob(1.0, 0.2, 1.8), "bars": Knob(0.12, 0.06, 0.2)}
PADS = {"shout": Pad("fire", "shout"), "flat": Pad("hold", "cyan")}
POSTS = np.array([(-1.24, 1.24), (1.24, 1.24), (1.24, -1.24), (-1.24, -1.24)], np.float32)
STEPS = 5                               # hits on the way down


def setup(cube):
    return {"hero": Hero("voice", 380, 1400), "score": Score(), "at": Place(cube), "xyz": np.array(cube.xyz, np.float32),
            "bars": np.zeros(4), "flat": 0.0, "yaw": 0.35, "fall": 0.0, "kicked": 0.0, "twist": 0.0,
            "me": np.array([1.24, 0.4, 1.24], np.float32), "was": np.array([1.24, 0.4, 1.24], np.float32), "leap": 9.0,
            "teeth": cube.rng.random(len(cube.runs)), "loud": 0.0, "n": 0, "hits": [], "wait": 0.0}


def render(f, rgb):
    st, c, k, xyz = f.state, f.colour, f.knob, f.state["xyz"]
    h, g, rng = st["hero"], st["at"], f.cube.rng
    s = st["score"].follow(f, h)
    beats = f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    storm, second = s.storm if s.drops else 0.0, s.drops >= 2
    if f.discontinuity:
        st["hits"].clear()
    ease = lambda now, to, b: float(now + (to - now) * (1 - np.exp(-beats / b)))

    # --- the sign. Standing and slanted, or tipped flat for the drop
    falling = s.drops > 0 and (s.since < 16 or storm > 0.6) or f.pad["flat"].held
    st["flat"] = ease(st["flat"], float(falling), 0.22 if falling else 2.0)
    flat = st["flat"]
    st["kicked"] = 1.0 if s.ear.snap else ease(st["kicked"], 0.0, 0.5)
    st["yaw"] += beats * (0.035 + 0.05 * s.ear.lift) * (1 - flat)
    st["twist"] += beats * flat * second * 0.10
    st["bars"] += (np.clip(s.opened / 8 + 1.2 - np.arange(4), 0, 1) if not s.drops else 1.0) * (1 - np.exp(-beats / 0.5)) \
        - st["bars"] * (1 - np.exp(-beats / 0.5))
    thick = float(k["bars"] * f.size**0.5)
    sign = None
    if flat < 0.98:
        p = turned(xyz, st["yaw"], 0.30 + 1.27 * flat, 0.20)
        u, v = p[:, 0] + 0.20 * p[:, 1], p[:, 1]
        gaps = [np.abs(u + 0.5), np.abs(v - 0.46), np.abs(u - 0.5), np.abs(v + 0.46)]
        push = 0.55 + 0.25 * s.ear.thump * s.drive + 0.35 * st["kicked"] * s.drive
        sign = np.zeros(len(xyz), bool)
        for j, gap in enumerate(gaps):
            on = float(st["bars"][j])
            if on < 0.03:
                continue
            lit = np.clip((thick * on - gap) * 45, 0, 1)
            sign |= lit > 0.5
            rgb += c["cyan" if j % 2 == 0 else "blue"] * (lit * push * alive * on * (1 - flat) * (1 if j % 2 == 0 else 1.25))[:, None]
    if flat > 0.02:
        # The stack: storeys stream up the posts, faster just after each hit
        st["fall"] += beats * (0.22 + 0.35 * st["kicked"])
        a = float(0.0 if not second else st["twist"])
        ca, sa = float(np.cos(a)), float(np.sin(a))
        x, z = xyz[:, 0] * ca - xyz[:, 2] * sa, xyz[:, 0] * sa + xyz[:, 2] * ca
        lean = 0.22 * (g.x if s.scene % 2 else g.z) if not second else 0.65 * (g.around - a / 6.283) * 2
        floor = (xyz[:, 1] - 0.65 * st["fall"] - lean) / 0.65
        storey = np.abs(floor - np.round(floor)) * 0.65
        level = np.clip((0.085 - storey) * 45, 0, 1) * (np.abs(xyz[:, 1]) < 1.12)
        near = np.minimum(np.abs(np.abs(x) - 0.46), np.abs(np.abs(z) - 0.46))
        hatch = np.clip((thick - near) * 45, 0, 1) * (np.abs(xyz[:, 1]) > 1.0) * ~g.corner
        arrive = float(np.clip(flat * 1.5 - 0.3, 0, 1)) * alive
        rgb += c["cyan"] * (hatch * arrive * (0.55 + 0.4 * s.ear.thump))[:, None]
        odd = np.round(floor) % 2 == 0
        rgb += np.where(odd[:, None], c["cyan"] * 0.85, c["blue"] * 1.2) * (level * arrive)[:, None]

    # --- each hit lights its storey yellow, spreading from the post he struck
    for one in st["hits"]:
        one[0] += beats
        i, d, edge = one[1:]
        band = edge * np.clip((one[0] * 5.0 - d) * 6, 0, 1)
        fade = float(np.exp(-one[0] / 0.5))
        rgb[i] *= (1 - 0.8 * band * fade)[:, None]
        rgb[i] += c["shout"] * (band * fade * alive * 1.1)[:, None]
    st["hits"] = [o for o in st["hits"] if o[0] < 2.4]

    rgb *= s.light * (1 - 0.45 * h.shine * (1 - flat))
    # --- where he goes next
    st["wait"] += beats
    st["leap"] += beats
    shout = h.note or f.pad["shout"].pressed
    if falling:
        go = s.drop or s.ear.beat and st["wait"] > 0.7 or st["wait"] > 1.35
    else:
        go = shout and st["wait"] > 0.45 or s.ear.snap and st["wait"] > 1.5 or st["wait"] > 4
    if go and alive > 0.1:
        st["was"], st["leap"], st["wait"] = st["me"], 0.0, 0.0
        if falling:
            st["n"] = 0 if s.drop else st["n"] + 1
            x, z = POSTS[(st["n"] * (1 if s.scene % 2 == 0 else 3) + 1) % 4]
            st["me"] = np.array([x, 1.2 - 2.4 * (st["n"] % STEPS) / (STEPS - 1), z], np.float32)
            me, high = st["me"], np.abs(xyz[:, 1] - st["me"][1])
            i = np.flatnonzero(high < 0.12)
            st["hits"] = st["hits"][-2:] + [[0.0, i, np.hypot(xyz[i, 0] - me[0], xyz[i, 2] - me[2]),
                                             np.clip((0.12 - high[i]) * 40, 0, 1)]]
        elif sign is not None:
            # any bar within reach, but not the one he's on
            d = np.square(xyz - st["was"]).sum(1)
            there = np.flatnonzero(sign & (d > 0.35) & (d < 3.6))
            if len(there):
                st["me"] = xyz[there[int(rng.integers(len(there)))]]
    if shout or go and falling:
        st["loud"] = max(st["loud"], 1.0 if shout else 0.55)
        st["teeth"] = rng.random(len(f.cube.runs))
    st["loud"] = ease(st["loud"], 0.35 * h.level * h.shine, 0.45)

    # --- him: a hard red ball with spikes of a different length down every strip
    t = min(1.0, st["leap"] / 0.35)
    mid = st["was"] + (st["me"] - st["was"]) * t
    if t < 1:
        # leaps bulge outward, so he swings round the frame and not through the empty middle
        mid = np.clip(mid * (1 + 0.8 * np.sin(np.pi * t)), -1.28, 1.28)
    teeth = st["teeth"][g.run]
    for way in (1, -1)[:1 + (second and falling)]:
        off = xyz - np.array([mid[0] * way, mid[1], mid[2] * way], np.float32)
        d = np.einsum("ij,ij->i", off, off)
        i = np.flatnonzero(d < 2.9)
        di = np.sqrt(d[i])
        size = 0.31 + 0.05 * st["loud"]
        reach = size + (0.08 + 1.05 * teeth[i] ** 1.5) * st["loud"] * float(k["spikes"])
        halo = np.clip((di - size - 0.12) * 12, 0, 1) if st["loud"] < 0.3 else np.clip((di - reach) * 10, 0.1, 1)
        rgb[i] *= halo[:, None]
        body = np.clip((size - di) * 40, 0, 1)
        spike = np.clip((reach - di) * 30, 0, 1) * (1 - body)
        tip = np.clip((di - reach + 0.16) * 12, 0, 1)[:, None]
        show = alive * s.hero_light
        rgb[i] += c["tomato"] * (body * 1.35 * show)[:, None]
        rgb[i] += (c["tomato"] * (1 - tip) + c["shout"] * tip) * (spike * show)[:, None]
        # two bright eyes, so there's somebody in there
        eyes = (np.abs(np.abs(off[i, 1]) - 0.09) < 0.03) & (di < size) if abs(mid[1]) < 1.0 else (di < 0.07)
        rgb[i[eyes]] = c["shout"] * show
    f.light("shout", c["tomato"], 0.3 + 0.7 * st["loud"])
