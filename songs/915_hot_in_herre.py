"""A ceiling fan losing the fight. Four fat blades of shadow turn on the top ring and are thrown on the front
of the frame like a shadow on a bedroom wall, cutting through a coat of cool paint. Brick-red heat stands on the
floor and every kick shoves it higher up the posts. The voice is sweat: each syllable is a gold bead that swells
at the top, runs down a post and splashes along the floor. The drop stalls the fan dead, shuddering, and sweat
runs down everything. Every eight bars of chorus peel another coat off, from the top corner down, to a hotter one."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Hot In Herre", "artist": "Nelly", "bpm": 107.08, "seconds": 228}
SWATCHES = {"denim": "#1238ff", "plum": "#8a14ff", "rose": "#ff1468", "teal": "#00c4a0",
            "brick": "#ff2406", "gold": "#ffa81c", "sweat": "#fff0b8"}
COATS = ("denim", "teal", "plum", "rose")


def fade(beats, length):
    return float(np.exp(-beats / length))


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    axis = np.abs(np.stack((x, y, z), 1)).argmin(axis=1)
    along = np.abs(np.where(axis == 0, x, z))
    # How far sweat has run by here: middle of a top rail 0, its corner 1, the foot of the post 3, mid floor 4
    flow = np.where(axis == 1, 2 - y, np.where(y > 0, along, 4 - along)).astype(np.float32)
    front = z > 0.7
    wall = np.where(front | (y < 0.7), np.arctan2(y, x), np.arctan2(z, x)) / (np.pi / 2)
    lane = np.random.default_rng(7).random(24)[at.edge.astype(int) + 12 * (x > 0)]
    return {"hero": Hero("voice", 260, 1400), "score": Score(), "at": at,
            "y": y, "flow": flow, "wall": wall.astype(np.float32), "front": front, "lane": lane.astype(np.float32),
            "side": [np.flatnonzero(x < 0), np.flatnonzero(x >= 0)],
            "slant": (0.5 - 0.36 * y + 0.14 * x).astype(np.float32), "high": (y > 0.7),
            "rail": ((y > 0.7) | front).astype(np.float32),
            "fan": 0.0, "speed": 0.06, "heat": 0.15, "shove": 0.0, "gust": 0.0, "run": 0.0,
            "beads": [], "next": 0, "coat": 0, "peel": 9.0, "scene": 0, "slam": 0.0, "wait": 9.0,
            "near": np.where(front, 1.0, np.where(z < -0.7, 0.12, 0.45)).astype(np.float32)}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["beads"] = []
        st.update(scene=0, peel=9.0, slam=0.0)
    y, flow = st["y"], st["flow"]
    alive, sung, light = float(min(1.0, 3 * f.energy)), float(h.shine), float(s.light)
    chorus = float(np.clip((s.storm - 0.6) / 0.25, 0, 1))
    hold = 0.35 + 0.65 * float(np.clip((s.togo - 1) / 7, 0, 1))  # the air gets close before a drop

    # Kicks shove the heat up, snares push a gust off the blades
    st["shove"] = 1.0 if ear.kick else st["shove"] * fade(beats, 0.45)
    st["gust"] = 1.0 if ear.snap else st["gust"] * fade(beats, 0.35)
    if s.drop:
        st["slam"] = 1.0
    st["slam"] *= fade(beats, 2.5)
    if s.drop or (chorus > 0.5 and s.scene != st["scene"]):
        st["coat"] += 1
        st["peel"] = 0.0
    st["scene"] = s.scene
    st["peel"] += beats / 7

    # The fan. It stalls at a drop and struggles round again eight bars later
    stalled = s.since < 32 or (chorus > 0.5 and s.scene % 3 == 0)
    want = 0.0 if stalled else 0.055 + 0.05 * s.drive
    st["speed"] += (want - st["speed"]) * (1 - fade(beats, 0.8 if stalled else 4))
    st["fan"] += st["speed"] * beats * 4
    shudder = 0.10 * st["shove"] * float(np.sin(38 * f.t)) if stalled else 0.0
    blade = np.abs((st["wall"] - st["fan"] - shudder) % 1.0 - 0.5) * 2      # 1 in the middle of a shadow
    lit = np.clip((0.36 - blade) * 14, 0, 1)
    rim = np.clip(1 - np.abs(blade - 0.34) / 0.07, 0, 1)

    # The coat of paint, and the one under it
    old, new = (c[COATS[(st["coat"] + k) % 4]] for k in (-1, 0))
    under = np.clip((st["peel"] * 1.15 - st["slant"]) * 16, 0, 1)
    curl = np.clip(1 - np.abs(st["peel"] * 1.15 - st["slant"] - 0.04) / 0.07, 0, 1)
    opened = min(1.0, s.opened / 16) if not s.drops else 1.0
    paint = lit * (st["high"] + (st["rail"] - st["high"]) * opened)
    paint *= (0.34 + 0.18 * s.drive + 0.22 * st["gust"]) * alive * (1 - 0.35 * sung)
    rgb += old * (paint * (1 - under))[:, None] + new * (paint * under)[:, None]
    rgb += c["sweat"] * (rim * st["rail"] * (0.12 + 0.75 * st["gust"]) * alive * s.drive)[:, None]

    # Heat, with a hard top
    goal = 0.10 + 0.22 * s.drive * opened + 0.20 * chorus
    st["heat"] += (goal - st["heat"]) * (1 - fade(beats, 3))
    top = -1.0 + 2 * (st["heat"] + 0.24 * st["shove"] * s.drive + 0.35 * st["slam"])
    deep = top - y
    body = np.clip(deep * 12, 0, 1)
    glow = body * np.clip(1.25 - deep / (0.55 + 0.35 * st["slam"]), 0, 1)
    rgb *= (1 - 0.85 * body)[:, None]
    glow = glow * np.maximum(st["near"], st["slam"])      # the front of the room is the hottest
    rgb += c["brick"] * (glow * (0.42 + 0.45 * st["shove"] * s.drive) * alive)[:, None]
    rgb += c["gold"] * (np.clip(1 - np.abs(deep - 0.05) / 0.09, 0, 1) * (0.35 + 0.65 * st["shove"]) * alive * st["near"])[:, None]

    # Sweat running down everything, chorus only
    st["run"] += beats * (0.42 + 0.35 * st["slam"])
    if chorus > 0.01:
        gone = (st["run"] - flow * 0.62 + st["lane"]) % 1.0       # 0 at the head of a bead, then its trail
        bead = np.clip(1 - gone / (0.17 + 0.14 * st["slam"]), 0, 1) * (st["near"] + 0.2 * st["slam"])
        much = chorus * (1.0 if stalled else 0.6) * alive
        rgb *= (1 - 0.6 * much * bead)[:, None]
        rgb += c["gold"] * (bead * much * (0.62 + 0.3 * st["slam"]))[:, None]
    rgb += c["sweat"] * (curl * np.clip(1.4 - st["peel"], 0, 1) * 1.1)[:, None]
    rgb *= light * hold

    st["wait"] += beats
    # The voice: beads of sweat, left and right in turn
    if h.note and st["wait"] > 0.45:
        st["wait"] = 0.0
        st["next"] ^= 1
        st["beads"] = st["beads"][-5:] + [[0.35 + 0.5 * float(h.pitch), st["next"], 0.0]]
    for b in st["beads"]:
        b[2] += beats
        b[0] += beats * (0.55 + 1.5 * min(1.0, b[2]))             # it hangs a moment, then goes
        idx = st["side"][b[1]]
        back = b[0] - flow[idx]
        glow = np.where(back > 0, np.clip(1 - back / 0.42, 0, 1) ** 2 * 0.8, 0) + np.clip(1.6 - np.abs(back) / 0.12, 0, 1)
        glow *= np.where(st["front"][idx], 1.0, 0.3) * float(s.hero_light) * alive
        rgb[idx] *= (1 - 0.7 * np.clip(glow, 0, 1))[:, None]
        rgb[idx] += (c["gold"] * 0.45 + c["sweat"] * 0.7) * glow[:, None]
    st["beads"] = [b for b in st["beads"] if b[0] < 4.7]
