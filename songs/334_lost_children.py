"""Look on your path: lost children walk the front of the cube in the dark, hand in hand, four small candles and then seven, joined
by a thin amber thread, stepping from one line of the truss to the other on every beat. One stray, cold blue, is always a
corner behind. The choir is their flames: each held note makes every candle flare longer and whiter.

Before a drop they huddle until they're one small light. At the drop the line springs open right round the square with
one place left empty, and the stray races in to fill it and turns gold. Then the whole string runs: it lunges on every
kick, the snare pulls the thread tight all the way round, and the bass lights the cold cobbles under them. The second
time the inner line of the frame carries another string running the other way, and after that they swap about.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Vois sur ton chemin - DnB Remix", "artist": "BENNETT", "bpm": 170.0, "seconds": 127}
SWATCHES = {"candle": "#ffdc9c", "thread": "#ff8a1c", "stray": "#5aa0ff", "cobble": "#3a34c0", "white": "#fff6e6"}
CHILDREN = 7


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    m = np.maximum(np.abs(x), np.abs(y))
    u, w = x / m, y / m
    # once round the square, a whole number at each corner: top, right, bottom, left
    lap = np.where(np.abs(y) >= np.abs(x), np.where(y > 0, (u + 1) / 2, 2 + (1 - u) / 2),
                   np.where(x > 0, 1 + (1 - w) / 2, 3 + (w + 1) / 2)).astype(np.float32) % 4
    ring = np.abs(z) > 0.9  # the front square, and the same behind it
    return {
        "hero": Hero("voice", 300, 900), "score": Score(), "at": Place(cube),
        "lap": np.where(z > 0, lap, (1 - lap) % 4).astype(np.float32),  # behind, they come the other way
        "weight": np.where(z > 1.15, 1.0, np.where(z < -1.15, 0.6, 0.0)).astype(np.float32),
        "outer": (m > 1.17), "stone": ring & (m <= 1.17) & ((lap * 5) % 1 < 0.4),
        "head": 0.6, "other": 2.0, "space": 0.36, "lag": 1.0, "run": 0.0, "step": 0, "foot": 9.0, "home": 0.0,
    }


def gap(lap, place):
    return np.abs((lap - place + 2) % 4 - 2)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, lap = s.ear, f.dt / s.span, st["lap"]
    if f.discontinuity:
        st.update(run=0.0, space=0.36, lag=1.0, foot=9.0, home=0.0)

    def ease(name, to, slow):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / slow))

    st["foot"] += beats
    if ear.beat:
        st["step"] += 1
        st["foot"] = 0.0
    alive = min(1.0, 3 * f.energy)
    huddle = float(np.clip(1 - s.togo / 8, 0, 1)) if s.since > 8 else 0.0
    going = max(s.drive * (s.opened > 8 or s.drops > 0), 1.0 if s.since < 16 else 0.0) * (1 - huddle)
    ease("run", going, 0.10 if s.since < 2 else 1.0)
    run = st["run"]
    if s.drops == 0 and s.togo < 90 and s.storm < 0.6:
        run *= 0.25  # four of them, at a walk, until the first drop
    many = CHILDREN if s.drops or s.storm > 0.6 else 4
    lunge = np.exp(-st["foot"] / 0.35)
    way = -1 if f.reverse else 1
    pace = beats * (0.10 + 0.05 * huddle + run * (0.22 + 0.75 * lunge)) * way
    st["head"] = (st["head"] + pace) % 4
    st["other"] = (st["other"] - 1.15 * pace) % 4
    # one place is left open in the ring until the stray gets there
    ease("space", 0.36 + 0.14 * run - 0.24 * huddle, 0.25 if s.since < 4 else 1.2)
    late = s.since < 2.0
    ease("lag", 1.0 if run < 0.5 or late else st["space"], 0.7)
    ease("home", 0.0 if run < 0.5 or late else 1.0, 0.8)
    space, head = st["space"], st["head"]

    flame = h.level * h.shine
    size = 0.050 + 0.028 * run + 0.018 * lunge * run + 0.030 * flame * (1 - 0.5 * huddle)
    # Feet: they step from the outer line to the inner one. Running, they fill both.
    left = st["step"] % 2 == 0
    foot = np.where(st["outer"] == left, 1.0, max(0.12, run))
    crossing = s.drops >= 2 and run > 0.3
    if crossing:  # two strings, one on each line of the truss, running through each other
        foot = np.where(st["outer"] == (s.scene % 2 == 0), 1.0, 0.0)

    # --- the cobbles, lit by the bass, and the thread between their hands
    stone = st["stone"] * alive * (0.06 + ear.rumble * (0.20 + 0.45 * run)) * (1 - 0.9 * huddle)
    rgb += c["cobble"] * stone[:, None]
    behind = (head - lap) % 4
    held = (behind < (many - 1) * space + st["home"] * space) * st["outer"] * st["weight"]
    rgb += c["thread"] * (held * alive * (0.09 + 0.75 * ear.crack * run + 0.08 * flame + 0.6 * np.exp(-s.since / 1.5)))[:, None]

    if crossing:
        body = np.clip((size * 1.15 - np.abs((lap - st["other"] + 0.25) % 0.5 - 0.25)) * 40, 0, 1)
        body = body * (1 - foot) * st["weight"] * alive * run
        rgb *= (1 - 0.9 * body)[:, None]
        rgb += c["thread"] * (body * (0.75 + 0.35 * lunge))[:, None]
    rgb *= s.light

    # --- the children
    nearest = np.clip(np.round(behind / space), 0, many - 1) * space
    away = np.minimum(np.abs(behind - nearest), 4 - behind)  # to the closest child
    line = np.clip((size - away) * 40, 0, 1)
    core = np.clip((size * (0.35 + 0.5 * flame) - away) * 40, 0, 1)
    glow = foot * st["weight"] * alive * s.hero_light
    rgb *= (1 - 0.85 * line * foot)[:, None]
    rgb += c["candle"] * (line * glow * (0.50 + 0.25 * flame + 0.25 * lunge * run))[:, None]
    rgb += c["white"] * (core * glow * (0.35 + 0.6 * flame))[:, None]

    # --- the stray: cold and quick, then gold like the others
    far = gap(lap, head - (many - 1) * space - st["lag"])
    lone = np.clip((size * 1.25 - far) * 40, 0, 1) * st["weight"] * alive * s.hero_light
    lone = lone * np.where(st["outer"] != left, 1.0, max(0.25, run)) if not crossing else lone * foot
    rgb *= (1 - 0.85 * np.clip(lone, 0, 1))[:, None]
    tone = c["stray"] + (c["white"] - c["stray"]) * st["home"]
    rgb += tone * (lone * (0.95 + 0.25 * ear.thump))[:, None]
