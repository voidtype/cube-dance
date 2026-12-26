"""A New Orleans funeral. A black casket with thin brass trim goes slowly round the bottom of the cube, one
step a beat, seen only because the purple ground goes dark under it, with dim white gloves before and behind.
A horn far off lights a bar of brass on the top rail. At the drop the lid flips right over the cube, the
gloves jump up the posts and open parasols, purple and brass, twirling over every corner, and the coffin does
the bouncing, tipping from end to end between two posts. The second time there are two coffins, and beads fly.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Music Is Dead", "artist": "Doctor P, Dillon Francis", "bpm": 112.0, "seconds": 261}
SWATCHES = {"purple": "#7a10e6", "brass": "#ffa01e", "glove": "#f2ecff"}
KNOBS = {"twirl": Knob(1.0, -2.0, 2.0), "bounce": Knob(1.0, 0.3, 1.5)}
PADS = {"parasols": Pad("fire", "purple"), "bounce": Pad("fire", "brass")}
SIDES = ((2, 1), (0, 1), (2, -1), (0, -1))  # the axis and end of the side a coffin jumps on


def setup(cube):
    p = cube.xyz.astype(np.float32)
    x, y, z = p.T
    front = np.abs(z) >= np.abs(x)
    path = np.where(front, np.where(z > 0, (x + 1.35) / 2.7, 2 + (1.35 - x) / 2.7),
                    np.where(x > 0, 1 + (1.35 - z) / 2.7, 3 + (z + 1.35) / 2.7)).astype(np.float32)
    corner = (x > 0) * 2 + (z > 0) * 1
    off = np.where(np.abs(x) < np.abs(z), 1.17 - np.abs(x), 1.17 - np.abs(z))    # metres out from the post, along a rail
    off = np.where(np.abs(x) < np.abs(z), off, -off)                             # one rail is left of it, the other right
    out = np.maximum(np.abs(x), np.abs(z))
    ay = np.minimum(np.abs(x), np.abs(z))
    return {"hero": Hero("stab", 300, 2000), "score": Score(), "at": Place(cube), "p": p, "path": path,
            "low": y < -0.94, "trim": (y < -0.94) & (y > -1.06), "top": y > 0.94, "corner": corner, "off": off.astype(np.float32),
            "post": (np.abs(x) > 0.94) & (np.abs(z) > 0.94), "stem": (np.abs(x) < 1.06) & (np.abs(z) < 1.06) & (np.abs(y) < 0.95),
            "outer": (out > 1.25) & (ay > 0.94), "lid": np.arctan2(y + 1.35, 1.35 - z), "far": np.hypot(y + 1.35, 1.35 - z),
            "pos": 0.5, "goal": 0.5, "foot": 9.0, "horn": 0.0, "horn_at": 2.5, "spin": 0.0, "open": np.zeros(4), "pop": 0.0,
            "high": 0.0, "speed": 0.0, "tip": 0.0, "lean": 1.0, "side": 0, "jumps": 0, "beads": [], "wait": 0.0}


def coffin(st, side, high, tip):
    """A long box on one side of the cube, seen on that side's posts and, when it's down, its rail."""
    axis, end = SIDES[side]
    p = st["p"]
    lift = p[:, 1] - (-1.17 + high + tip * p[:, 2 - axis])
    here = p[:, axis] * end > 0.94
    body = here & (np.abs(lift) < 0.32)
    return body, body & (np.abs(lift) > 0.15)


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, p = st["hero"], st["p"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(beads=[], high=0.0, speed=0.0, open=np.zeros(4))
    way = -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    party = float(np.clip(s.storm * 1.5 - 0.25, 0, 1)) if s.drops else 0.0
    scene = (s.scene + 2 * (s.drops > 1)) % 4

    # --- the procession: one slow step a beat
    st["foot"] += step
    if ear.beat or st["foot"] > 2 and alive > 0.2:
        st["foot"], st["goal"] = 0.0, st["goal"] + 0.11 * way
    st["pos"] += (st["goal"] - st["pos"]) * (1 - np.exp(-step / 0.35))
    walk = 1 - party
    if walk > 0.02:
        rel = (st["path"] - st["pos"] + 2) % 4 - 2
        gone = np.abs(rel)
        ground = st["low"] * (gone > 0.33) * np.clip(1.25 - gone, 0.10, 1)
        rgb += c["purple"] * (ground * 0.42 * alive * walk)[:, None]
        rgb += c["brass"] * ((st["trim"] & (gone < 0.24)) * (0.45 + 0.3 * np.exp(-st["foot"] / 0.3)) * alive * walk)[:, None]
        rgb += c["brass"] * ((st["low"] & (np.abs(gone - 0.24) < 0.014)) * 0.9 * alive * walk)[:, None]
        for i, there in enumerate((-0.42, -0.31, 0.31, 0.42)):  # left foot, right foot
            up = np.exp(-st["foot"] / 0.5) if (ear.beats + i) % 2 else 0.15
            hand = st["low"] & (np.abs(rel - there) < 0.035)
            rgb[hand] = c["glove"] * ((0.30 + 0.70 * up) * alive * walk)
    # the horn, up on the other side of the street
    st["horn"] = max(h.level * h.on, st["horn"] * np.exp(-step / 0.5))
    if h.note:
        st["horn_at"] = (st["pos"] + 2 + 0.5 * (h.pitch - 0.5)) % 4
    if walk > 0.02:
        near = np.abs((st["path"] - st["horn_at"] + 2) % 4 - 2)
        bar = st["top"] & (near < 0.04 + 0.30 * st["horn"])
        rgb += c["brass"] * (bar * st["horn"] ** 1.5 * 0.7 * walk * alive)[:, None]
    rgb *= s.light if party < 0.5 else 1.0

    # --- the lid goes right over
    if s.since < 2.2:
        turn = np.pi * 0.5 * min(1.0, s.since / 1.8) ** 1.6
        d = st["far"] * np.sin(np.abs(st["lid"] - turn))
        rgb += c["brass"] * ((d < 0.16) * min(1.0, 2.2 - s.since) * 1.1)[:, None]

    # --- parasols
    st["wait"] -= step
    popped = s.drop or f.pad["parasols"].pressed or party > 0.3 and h.note and st["wait"] < 0
    if popped:
        st["pop"], st["wait"] = 1.0, 0.9
    st["pop"] *= np.exp(-step / 0.5)
    st["spin"] += step * way * k["twirl"] * (0.22 + 0.5 * st["pop"])
    pair = (ear.beats // 2) % 2
    want = np.full(4, party)
    if scene == 1:  # they pump by turns, one diagonal pair and then the other
        want *= np.where(np.array([0, 1, 1, 0]) == pair, 1.0, 0.30)
    if f.pad["parasols"].pressed:
        st["open"][:] = 1.0
    st["open"] += (want - st["open"]) * (1 - np.exp(-step / 0.25))
    if st["open"].max() > 0.03:
        down = scene == 3  # upside down, like cups on the floor
        wide = (0.80 + 0.36 * st["pop"]) * st["open"][st["corner"]] * f.size
        part = np.clip(st["off"] / np.maximum(wide, 0.05), -1, 1)
        # a turning canopy seen from the side: the ribs crowd together towards its edges
        rib = np.floor((np.arcsin(part) / np.pi + st["spin"] * np.where(st["corner"] % 3 == 0, 1, -1)) * 5).astype(int) % 2
        canopy = (st["low"] if down else st["top"]) & (np.abs(st["off"]) < wide) & ((np.abs(st["off"]) > 0.02) | st["post"])
        shine = (0.55 + 0.60 * st["pop"])
        rgb += c["purple"] * (canopy * (rib == 0) * shine * 1.15)[:, None]
        rgb += c["brass"] * (canopy * (rib == 1) * shine)[:, None]
        # a thin handle, and the glove that holds it, pumping with the beat
        stem = st["stem"] * st["open"][st["corner"]]
        rgb += c["brass"] * (stem * 0.30)[:, None]
        grip = 0.15 + 0.35 * np.abs(np.cos(np.pi * (ear.beats + f.audio.beat) / 2)) * (1 if not down else -1)
        held = st["post"] & (np.abs(p[:, 1] - grip) < 0.10)
        rgb += c["glove"] * (held * party * 0.9)[:, None]

    # --- the coffin, bouncing
    if (ear.beat or f.pad["bounce"].pressed or s.drop) and max(party, f.pad["bounce"].pressed) > 0.3 and st["high"] < 0.25:
        st["speed"] = 4.2 * np.sqrt(k["bounce"]) * (1.0 if ear.beats % 2 else 0.8)   # metres a beat
        st["lean"] = -st["lean"]
        st["jumps"] += 1
        if st["jumps"] % 8 == 0:
            st["side"] = (st["side"] + 1) % 4
    st["speed"] -= step * 8.6
    st["high"] += step * st["speed"]
    if st["high"] <= 0:
        st["high"], st["speed"] = 0.0, max(0.0, -0.25 * st["speed"])
    st["tip"] = st["lean"] * 0.30 * min(1.0, st["high"] / 0.4)
    if party > 0.05 or st["high"] > 0.02:
        show = max(party, 0.6 * (st["high"] > 0.02))
        jobs = [(st["side"], st["high"], st["tip"])]
        if s.drops > 1 or scene == 2:
            jobs.append(((st["side"] + 2) % 4, max(0.0, 1.0 * k["bounce"] - st["high"]), -st["tip"]))
        for side, high, tip in jobs:
            body, edge = coffin(st, side, high, tip)
            rgb[body] = c["purple"] * (0.12 * show)              # black wood
            rgb[edge] = c["brass"] * (show * (1.0 + 0.4 * ear.thump))
            rgb[body & ~edge & (np.abs(p[:, 2 - SIDES[side][0]]) < 0.07)] = c["glove"] * show

    # --- beads thrown off the balconies
    if party > 0.4 and ear.snap and (scene >= 2 or s.drops > 1):
        st["beads"] = st["beads"][-5:] + [[0.0, int(f.cube.rng.integers(4)), int(f.cube.rng.integers(2))]]
    for bead in st["beads"]:
        bead[0] += step
        t = bead[0]
        at = 0.9 + 0.9 * t - 1.5 * t * t
        string = (st["corner"] == bead[1]) & st["outer"] & (np.abs(p[:, 1] - at) < 0.22) & (p[:, 1] * 11 % 1.0 < 0.55)
        rgb[string] = (c["glove"] if bead[2] else c["brass"]) * party
    st["beads"] = [b for b in st["beads"] if b[0] < 2.2]
    f.light("parasols", c["purple"] if int(st["spin"] * 4) % 2 else c["brass"], 0.4 + 0.6 * st["pop"])
    f.light("bounce", c["brass"], 0.3 + 0.7 * min(1.0, st["high"]))
