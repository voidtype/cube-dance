"""Evening primroses, which wait for the sun to go and then open fast enough to watch.

A wide apricot band sinks down the back of the cube. As it leaves each height, the bud there
trembles and springs open in pale yellow, and every sung note after that makes one open flower
glow. The last sliver goes under just as the drop lands: four big petals untwist across one
whole side, green sepals behind them, and moths come spiralling in along the frame. Each
breakdown is another evening, and each night the big bloom faces a different way.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Sunset Ballad (Moodena Remix)", "artist": "Bellaire", "bpm": 124.0, "seconds": 392}
SWATCHES = {"sun": "#ff7a2a", "ember": "#e01c10", "petal": "#fff04a", "pale": "#fffbc0", "sepal": "#1fa02c",
            "moth": "#8f5cff", "dusk": "#3a1c9a"}
KNOBS = {"petals": Knob(1.0, 0.2, 1.4), "moths": Knob(1.0, 0, 1.5)}
PADS = {"bloom": Pad("fire", "petal")}
TAU = 2 * np.pi
# Buds: on the front, the two sides, never behind where the sun is. (x, y, z)
BUDS = np.array([(-1.2, .95, 1.2), (.5, 1.2, 1.2), (1.2, .7, 1.2), (1.2, 1.2, -.1), (-1.2, .3, 1.2), (1.2, .05, 1.2),
                 (-1.2, -.35, 1.2), (1.2, -.6, 1.2), (-.6, 1.2, 1.2), (-.55, -1.2, 1.2), (.6, -1.2, 1.2), (1.2, -1.2, .1),
                 (-1.2, -1.2, .2), (-1.2, 1.2, .1)], np.float32)


def _side(x, y, z):
    """One side as (its lights, their angle round its middle, the lights behind it, how deep)."""
    face = np.flatnonzero(z > .98)
    behind = np.flatnonzero((z <= .98) & (z > .2))
    return face, np.arctan2(y, x)[face], behind, z[behind]


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    gap = np.linalg.norm(cube.xyz[:, None] - BUDS[None], axis=2).astype(np.float32)
    # The moths' way in: round the far side, along an edge, round the near side.
    a = 1.22
    ring = np.array([(-a, -a), (a, -a), (a, a), (-a, a)])
    way = [(*ring[k % 4], -a) for k in range(5)] + [(*ring[k % 4], a) for k in range(9)]
    return {"hero": Hero("voice", 280, 1000), "score": Score(), "at": Place(cube), "y": y, "behind": z < -.98, "bed": np.flatnonzero(gap.min(1) < .55),
            "gap": gap[gap.min(1) < .55],
            "xyz": cube.xyz.astype(np.float32),
            "sides": [_side(x, y, z), _side(-z, y, x), _side(x, -z, y)], "way": np.array(way, np.float32),
            "sun": 1.15, "open": np.zeros(len(BUDS)), "speed": np.zeros(len(BUDS)), "glow": np.zeros(len(BUDS)), "next": 0,
            "bloom": 0.0, "twist": 0.0, "moth": np.arange(5) * -1.7, "clock": 0.0, "note": 0.0, "night": 0.0}


def _bloom(side, opened, turn, wide=1.0):
    """Four heart-shaped petals across one side, wound up when closed. Petals, their rims, sepals."""
    _, angle, _, depth = side
    wound = angle - np.pi / 4 - turn - (1 - opened) * 2.2
    off = np.abs((wound + np.pi / 4) % (np.pi / 2) - np.pi / 4)     # 0 in the middle of a petal
    half = (.04 + .52 * opened) * wide
    petal = np.clip((half - off) / .035, 0, 1)
    rim = np.clip(1 - np.abs(off - half + .05) / .06, 0, 1)
    sepal = np.clip((depth - (1.0 - .75 * opened)) / .05, 0, 1)
    return petal, rim, sepal


def render(f, rgb):
    s, c, k, dt = f.state, f.colour, f.knob, f.dt
    h = s["hero"]
    sc = s["score"].follow(f, h)
    ear, beats = sc.ear, dt / sc.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        s.update(sun=1.15, bloom=0.0, night=0.0, note=0.0, moth=np.arange(5) * -1.7)
        s["open"][:] = s["speed"][:] = s["glow"][:] = 0
    s["clock"] += beats

    night = sc.drops > 0 and sc.calm < 4 and sc.since < 900
    # --- the sun goes down over a verse, and is gone exactly when the drop is due
    if night:
        s["sun"] = max(-2.0, s["sun"] - 1.2 * beats)
        s["night"] = 1.0
    else:
        if s["night"]:                          # another evening
            s["sun"], s["night"] = 1.15, 0.0
        goal = -1.7 + 2.85 * np.clip(sc.togo / 28, 0, 1) if sc.togo < 90 else -.9
        if sc.togo < 90:
            s["sun"] += float(np.clip(goal - s["sun"], -.35 * beats, 0))
        else:
            s["sun"] = max(goal, s["sun"] - .030 * beats)
    low = np.clip((1.2 - s["sun"]) / 2.6, 0, 1)
    band = np.clip((.46 - np.abs(s["y"] - s["sun"])) / .03, 0, 1) * s["behind"]
    warm = c["sun"] * (1 - .6 * low) + c["ember"] * .6 * low
    rgb += band[:, None] * warm * (.85 + .15 * ear.thump) * alive * max(sc.light, sc.hero_light)

    # --- the buds: a spring lets go as the light leaves each one
    due = BUDS[:, 1] > s["sun"] + .44
    field = not night or sc.scene % 4 in (1, 3)
    goal = np.where(due & field, 1.0, 0.0) * alive
    s["speed"] += ((goal - s["open"]) * 9 - 2.6 * s["speed"]) * min(beats, .1)
    s["open"] = np.clip(s["open"] + s["speed"] * min(beats, .1) * 1.6, 0, 1.35)
    s["glow"] *= np.exp(-beats / .9)
    s["note"] *= np.exp(-beats / .7)
    if h.note:
        s["note"] = 1.0
        ready = np.flatnonzero(s["open"] > .5)
        if len(ready):
            s["next"] += 5
            s["glow"][ready[s["next"] % len(ready)]] = 1.0
    near = np.abs(BUDS[:, 1] - s["sun"] - .15) < .46                # about to go
    shake = np.where(near & (s["open"] < .3), .025 * np.sin(s["clock"] * TAU * 2 + np.arange(len(BUDS))), 0)
    size = .055 + .30 * s["open"] + .12 * s["glow"] + shake
    gap = s["gap"]
    petal = np.clip((size.astype(np.float32) - gap) / .03, 0, 1)
    heart = np.clip(((.06 + .02 * s["open"]).astype(np.float32) - gap) / .02, 0, 1)
    shine = (.34 + .66 * s["glow"]) * np.clip(s["open"] * 2, 0, 1) * (1 - .35 * sc.storm)
    bed = s["bed"]
    rgb[bed] += ((petal - heart).clip(0, 1) @ shine.astype(np.float32))[:, None] * c["petal"] * sc.hero_light * alive
    rgb[bed] += (heart @ (.25 + .5 * np.clip(s["open"], 0, 1)).astype(np.float32))[:, None] * c["sepal"] * sc.light * alive * (1.0 if field else 0)

    # --- the night: one bloom the size of a side, and what it brings in
    if sc.drop or f.pad["bloom"].pressed:
        s["bloom"], s["twist"] = .2, 0.0
        s["moth"] = np.arange(5) * -.9
    if f.pad["bloom"].pressed or night:
        act = sc.scene % 4
        big = 1.0 if act in (0, 2) else (.5 + .5 * np.cos(np.pi * np.clip(ear.beats % 8 - 3, 0, 1))) if act == 3 else .12
        s["bloom"] += (big - s["bloom"]) * (1 - np.exp(-beats / (.55 if big > .5 else 2)))
        if act == 2 and ear.beat:
            s["twist"] += np.pi / 8                                 # a pinwheel, a notch each beat
        s["turn"] = s.get("turn", 0.0) + (s["twist"] - s.get("turn", 0.0)) * (1 - np.exp(-beats / .12))
        which = (max(sc.drops, 1) - 1 + (act == 3)) % 3
        petals, rim, sepals = _bloom(s["sides"][which], s["bloom"], s["turn"], .86 + .14 * ear.thump)
        lit = sc.light * alive * k["petals"]
        face, _, behind, _ = s["sides"][which]
        rgb[face] += petals[:, None] * c["petal"] * (.42 + .38 * s["note"] + .2 * ear.thump) * lit
        rgb[face] += rim[:, None] * c["pale"] * (.45 + .55 * s["note"]) * lit
        rgb[behind] += sepals[:, None] * c["sepal"] * .5 * lit
        # moths
        s["moth"] += beats * (.8 + .12 * np.sin(np.arange(5) * 2.1))
        way = s["way"]
        q = np.where(s["moth"] > len(way) - 1.01, 5 + (s["moth"] - 5) % 8, np.maximum(s["moth"], 0))
        q = np.minimum(q, len(way) - 1.01)
        i = q.astype(int)
        there = way[i] + (way[i + 1] - way[i]) * (q - i)[:, None]
        if which == 1:
            there = there[:, [2, 1, 0]] * (1, 1, -1)
        elif which == 2:
            there = there[:, [0, 2, 1]] * (1, 1, -1)
        out = s["moth"] > 0
        if out.any():
            p = there[out].astype(np.float32)
            d = np.square(s["xyz"]).sum(1)[:, None] - 2 * s["xyz"] @ p.T + np.square(p).sum(1)
            wing = .25 + .08 * np.sin(s["clock"] * TAU * 1.5 + np.flatnonzero(out))
            m = np.clip((np.square(wing) - d).max(1) / .015, 0, 1) * min(1, k["moths"]) * lit
            on = np.flatnonzero(m > 0)
            rgb[on] = rgb[on] * (1 - m[on, None]) + m[on, None] * c["moth"]
    f.light("bloom", c["petal"], s["bloom"])
