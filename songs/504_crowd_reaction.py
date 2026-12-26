"""A crowd against a crush barrier. Hundreds of people are tight dots on the front of the cube, all leaning on
one steel post. Every kick surges them into it, bunching brighter where they squeeze, and every snare shoves them
back in a wave. In the breakdown they hold up cold phone lights and sway.

At the drop the steel bar topples over their heads and the mass spills away to the far wall. Then the floor belongs
to them: a wall of death that parts and slams shut on the snare, a circle pit, and a slam from wall to wall. The
bass is their roar, a white-hot crest that rides up and down the crowd. From the second drop on, the broken barrier
is passed along over their heads.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Crowd Reaction VIP", "artist": "Dimension", "bpm": 174, "seconds": 259}
SWATCHES = {"skin": "#ff7a18", "far": "#c81e08", "hot": "#ffe2a0", "steel": "#9fd4ff", "phone": "#7fb0ff"}
PITCH = 0.17  # metres from one person to the next


def setup(cube):
    at = Place(cube)
    along = np.zeros(cube.n, np.float32)
    level = np.zeros(cube.n, bool)  # strips that run left to right
    for part in cube.runs:
        axis = int(np.ptp(cube.xyz[part], axis=0).argmax())
        along[part] = cube.xyz[part, axis]
        level[part] = axis == 0
    x, y, z = (v.astype(np.float32) for v in cube.xyz.T)
    # Once round the front, in metres: along the bottom, up, back along the top and down
    big = np.maximum(np.maximum(np.abs(x), np.abs(y)), 1e-3)
    a, b = x / big * 1.3, y / big * 1.3
    ring = np.where(b <= -1.29, a + 1.3, np.where(a >= 1.29, 3.9 + b, np.where(b >= 1.29, 6.5 - a, 9.1 - b)))
    return {
        "hero": Hero("bass"), "score": Score(), "at": at, "along": along, "level": level,
        "x": x, "y": y, "z": z, "ring": ring.astype(np.float32), "lane": at.lane.astype(np.float32),
        "front": z > 1.0, "back": z < -1.0, "side": np.abs(z) <= 1.0,
        "floor": np.flatnonzero(np.abs(z) <= 1.0),
        "push": 0.0, "speed": 0.0, "hop": 0.0, "gap": 0.8, "shove": 9.0, "slam": 1.0, "over": 1.0,
        "run": 0.0, "flow": 0.0, "crest": 0.0, "breath": 0.0, "calm": 0.0,
    }


def people(lane, where, fill, seed=0.0):
    """Dots at every PITCH along ``where``, some missing. Gives light and a number for each person."""
    spot = where / PITCH + lane * 7
    who = np.floor(spot)
    part = np.abs(spot - who - 0.5)
    name = np.sin(who * 12.99 + lane * 78.2 + seed) * 437.58
    name = name - np.floor(name)
    return np.clip((0.33 - part) * 9, 0, 1) * (name < fill), name


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    x, y, z, front = st["x"], st["y"], st["z"], st["front"]
    if f.discontinuity:
        st.update(push=0.0, speed=0.0, hop=0.0, shove=9.0, calm=0.0)

    # The crowd's weight is on a spring: kicks throw it at the bar, snares throw it back
    if ear.kick:
        st["speed"] += 2.6
        st["hop"] = 1.0
    if ear.snap:
        st["speed"] -= 2.0
        st["shove"] = 0.0
        st["slam"] = -st["slam"]
    for _ in range(2):
        st["speed"] += (-9.0 * (st["push"] - 0.35 * ear.rumble) - 3.5 * st["speed"]) * step / 2
        st["push"] = float(np.clip(st["push"] + st["speed"] * step / 2, -0.6, 1.2))
    st["hop"] *= np.exp(-step / 0.45)
    st["shove"] += step
    st["over"] += (st["slam"] - st["over"]) * (1 - np.exp(-step / 0.14))
    if st["shove"] < 0.3:
        st["gap"] *= np.exp(-step / 0.07)
    else:
        st["gap"] += (1.0 - st["gap"]) * (1 - np.exp(-step / 0.6))
    st["run"] += step * (2.2 + 1.6 * st["hop"])
    st["flow"] += step * (0.7 + 1.2 * st["hop"])
    st["breath"] += step / 8
    st["calm"] += ((s.drive < 0.45) - st["calm"]) * (1 - np.exp(-step / 2.0))
    st["crest"] += ((h.pitch * 2.2 - 1.1) - st["crest"]) * (1 - np.exp(-step / 0.15))
    push, hop, calm = float(st["push"]), float(st["hop"]), float(st["calm"])
    storm = s.storm if s.drops else 0.0
    loose = storm > 0.5  # the bar is down
    build = float(np.clip(1 - s.togo / 16, 0, 1)) if s.togo < 90 else 0.0

    glow = np.zeros(len(x), np.float32)
    heat = np.zeros(len(x), np.float32)
    away = st["side"] | st["back"]
    if not loose:
        # Leaning on the bar. After the first drop the bar is at the other end.
        turn = -1.0 if s.drops % 2 else 1.0
        X = x * turn
        near = np.exp(np.minimum(X - 1.3, 0) / 0.7)
        squeeze = 1.1 * max(push, -0.3) + 0.5 + 0.9 * build
        sway = 0.35 * np.sin(st["breath"] * 2 * np.pi) * calm
        where = np.where(st["level"], X + squeeze * 0.7 * near - 0.45 * push - sway,
                         st["along"] - 0.16 * hop * (0.5 + st["lane"]) + 0.3 * sway)
        fill = min(0.95, 0.45 + s.opened / 90) * (1 - 0.45 * calm)
        dot, name = people(st["lane"], where, fill)
        # The rush: they pack closer to the bar as the drop comes
        room = np.clip((X + 1.35 - 1.7 * build) * 6, 0, 1)
        crush = 0.5 + 0.7 * near * (0.45 + 0.75 * max(push, 0))
        wave = np.clip(1 - np.abs(X - (1.3 - 2.4 * st["shove"])) / 0.35, 0, 1) * (1 - calm)
        beat = 0.55 + 0.45 * hop + 0.3 * calm
        glow += dot * front * room * np.clip(crush * beat * 1.6 + 0.7 * wave, 0, 1.2)
        heat += np.clip(near * max(push, 0) * 1.1 + 0.8 * wave, 0, 1)
        # Those behind: the same lean on the sides and the far wall, seen through the cube
        glow += dot * away * room * (0.17 + 0.5 * np.clip(near * push, 0, 1) + 0.35 * wave) * (1 - 0.6 * calm)
        # The crush barrier, a post of steel bars that rattles
        rattle = 0.03 * np.sin(st["shove"] * 40) * ear.crack
        bars = np.abs((y + rattle) * 2.6 % 1.0 - 0.5) < 0.3
        steel = (X > 0.95) * front * np.where(bars, 0.5 + 0.5 * ear.crack + 0.3 * build, 0.0) * (1 - 0.55 * calm)
        glow = np.where(front & (X > 0.95), glow * 0.25, glow)
    else:
        mode = (s.scene + s.drops - 1) % 3
        if mode == 0:  # a wall of death: they part, then run at each other
            gap = 1.15 * st["gap"]
            where = np.where(st["level"], np.abs(x) - gap, st["along"] - 0.35 * gap - 0.12 * hop)
            here = np.where(np.abs(y) > 0.95, np.clip((np.abs(x) - gap) * 8, 0, 1), 1.0)
            heat += np.exp(-np.abs(x) / 0.5) * np.exp(-st["shove"] / 0.5)
        elif mode == 1:  # a circle pit
            where = st["ring"] - st["run"]
            turnby = (st["ring"] - st["run"]) / 10.4 * 2 % 1.0
            here = np.clip((0.68 - turnby) * 14, 0, 1)
            heat += np.clip(1 - np.abs(turnby - 0.60) / 0.10, 0, 1)
        else:  # thrown from wall to wall on the snare
            lean = x * st["over"]
            where = np.where(st["level"], x - 1.1 * st["over"], st["along"] - 0.25 * hop)
            here = np.clip((lean + 0.45) * 5, 0, 1)
            heat += np.clip(lean, 0, 1) * np.exp(-st["shove"] / 0.6)
        dot, name = people(st["lane"], where, 0.96)
        glow += dot * front * here * (0.62 + 0.38 * hop) + 0.10 * front * here
        # The spill: ranks running away over the floor and the roof to the far wall
        reach = np.clip((s.since * 1.1 - (1.3 - z)) * 3, 0, 1)
        i = st["floor"]
        rank = np.clip((0.55 - (z[i] * 0.55 + st["flow"]) % 1.0) * 10, 0, 1)
        run, _ = people(st["lane"][i], st["along"][i] + st["flow"] * 1.8, 0.9, 2.0)
        glow[i] += run * rank * reach[i] * 0.75
        glow += dot * st["back"] * here * reach * (0.25 + 0.4 * ear.crack)
        # The roar
        crest = np.clip(1.4 - np.abs(y - float(st["crest"])) / 0.28, 0, 1) * float(h.level)
        glow += crest * front * 0.75
        heat += crest * front
        # The bar goes over, swinging down over their heads. Later they carry it.
        steel = np.zeros(len(x), np.float32)
        turn = 1.0 if s.drops % 2 else -1.0
        if s.since < 3:
            a = np.pi / 2 * (1 + min(1.0, (s.since / 2.0) ** 2))
            dx, dy = x * turn - 1.15, y + 1.15
            off = np.abs(dx * np.sin(a) - dy * np.cos(a))
            steel += (off < 0.2) * front * (dx * np.cos(a) + dy * np.sin(a) > -0.3) * min(1.0, 3 - s.since)
        elif s.drops > 1:
            spot = 1.7 * np.sin(st["breath"] * 2 * np.pi)
            steel += (np.abs(x - spot) < 0.34) * (y > 0.95) * front * (0.75 + 0.25 * hop)
        glow *= 1 - 0.8 * np.minimum(steel, 1)

    heat = np.clip(heat, 0, 1)[:, None]
    tone = c["far"] + (c["skin"] - c["far"]) * np.clip(name * 1.5, 0, 1)[:, None]
    tone = tone + (c["phone"] - tone) * (calm * (name < 0.3))[:, None]
    tone = tone + (c["hot"] - tone) * heat
    rgb += glow[:, None] * tone * (1 - 0.35 * build)
    rgb += np.minimum(steel, 1)[:, None] * c["steel"]
    rgb *= max(s.light, 0.35 * s.hero_light)
    np.clip(rgb, 0, 1, out=rgb)
