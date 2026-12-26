"""Sunset on Mars. A cold blue-white sun sinks down one front post, halo and all, while every kick rolls a bank of
butterscotch dust along the floor and every snare blows a column of it up the far posts. When the bass goes, all the dust
settles and there is only the sun, touching the ground. The drop is the splash: solid white and blue over the
whole floor and up all four posts. Out of it come two big moons, a rusty one and a pale one, that circle the frame, and
the drums knock shells of light off them. The next night they go opposite ways on one track and eclipse each other.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "9926677_Mystic_Sunset_Original_Mix", "artist": "", "bpm": 174, "seconds": 325}
SWATCHES = {"sun": "#d8eeff", "blue": "#1466ff", "dust": "#e0801c", "phobos": "#ff4a12", "deimos": "#ffdca8"}

FEET = (5, 1)  # the front posts take turns to have the sun, by the corner at the foot
RUSTY, PALE = 0.80, 0.68  # metres from the middle of each moon to its edge


class Weight:
    """Hears the bass leave and come back, on the very frame it does. ``gone`` is seconds without it."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.peak = self.usual = self.heard = self.gone = self.away = 0.0
        self.full, self.since, self.count, self.hit = 0.02, 999.0, 0, False

    def follow(self, f, s):
        dt, wave, loud = f.dt, f.audio.wave, 0.3 * f.audio.bass
        if f.discontinuity:
            self.clear()
        if wave is not None and len(wave) >= 32:
            run = np.cumsum(np.mean(wave, axis=1, dtype=np.float64))
            n = len(run) // 16
            loud = float(np.sqrt(np.mean(np.square((run[n:] - run[:-n]) / n))))
        self.heard += dt if f.energy > 0.05 else 0.0
        self.since = min(999.0, self.since + dt / s.span)
        self.away = max(self.gone, self.away - 3 * dt)  # remembered for a moment while the bass swells
        self.peak = max(loud, self.peak * np.exp(-dt / 0.5))
        self.full = max(loud, self.full * np.exp(-dt / 120), 0.02)
        jump = loud > 0.5 * self.full and loud > 0.03 and loud > 2.5 * self.usual
        back = self.heard > 4 and jump and (self.away > 1.2 or loud > 4.5 * self.usual)
        self.hit = bool(self.since > 12 and (back or s.drop))
        self.usual += (self.peak - self.usual) * (1 - np.exp(-dt / 1.3))
        self.gone = self.gone + dt if self.peak < 0.42 * self.full and self.heard > 4 else 0.0
        if self.hit:
            self.since, self.gone, self.away = 0.0, 0.0, 0.0
            self.count += 1
        return self


def _where(cube, corners, turn):
    i = int(turn % 4)
    a, b = cube.corner_xyz[corners[i]], cube.corner_xyz[corners[(i + 1) % 4]]
    return a + (b - a) * (turn % 1.0)


def setup(cube):
    at = Place(cube)
    x, y, z = np.array(cube.xyz.T, np.float32)
    pillar = (np.abs(at.x) > 0.70) & (np.abs(at.z) > 0.70)
    low = at.y < -0.70
    front, side, roof = (5, 7, 3, 1), (5, 7, 6, 4), (7, 3, 2, 6)
    feet = []
    for k in FEET:
        fx, _, fz = cube.corner_xyz[k]
        other = pillar & (x * fx < 0)  # the posts on the far side from the sun, one of them in front
        feet.append({"at": cube.corner_xyz[k], "far": np.where(low, np.abs(x - fx) + np.abs(z - fz), 99.0).astype(np.float32),
                     "other": other, "sky": (at.y > 0.70) & (at.z > 0.70), "along": np.abs(x - fx)})
    return {"hero": Hero("voice", 280, 1500), "score": Score(fade=False), "weight": Weight(), "feet": feet,
            "tracks": ((front, side), (front, roof), (side, front), (roof, front)),
            "xyz": (x, y, z), "y": y, "pillar": pillar, "low": low, "shore": low & (at.z > 0.70),
            "age": 0.0, "day": 0, "night": False, "rings": [], "shells": [], "banks": [], "puff": 9.0,
            "moon": [0.0, 2.0], "spin": 0.0, "touch": False, "splash": 9.0, "bass": 0.0, "still": 0.0}


def _gap(st, there):
    """Metres from every light to a point."""
    x, y, z = st["xyz"]
    dx, dy, dz = x - np.float32(there[0]), y - np.float32(there[1]), z - np.float32(there[2])
    return np.sqrt(dx * dx + dy * dy + dz * dz)


def _add(rgb, tone, power):
    """Add light only where there is some."""
    i = np.flatnonzero(power)
    if len(i):
        rgb[i] += np.multiply.outer(power[i].astype(np.float32), tone)


def render(f, rgb):
    st, c, dt, y = f.state, f.colour, f.dt, f.state["y"]
    hero = st["hero"]
    s = st["score"].follow(f, hero)
    ear, beats, up = s.ear, dt / s.span, st["weight"].follow(f, s)
    if f.discontinuity:
        for name in ("rings", "shells", "banks"):
            st[name].clear()
        st.update(age=0.0, night=False, splash=9.0, puff=9.0, still=0.0)
    alive = min(1.0, 3 * f.energy)
    if up.hit:
        st.update(night=True, splash=0.0, moon=[0.0, 2.0], touch=True)
        for name in ("rings", "shells", "banks"):
            st[name].clear()
    elif st["night"] and up.since > 20 and s.calm > 6:
        st["night"], st["age"] = False, 0.0  # another day, on the other front post
        st["day"] += 1
        st["shells"].clear()
    foot = st["feet"][st["day"] % 2]
    # Without the bass the dust settles, quickly, until there's only the sun
    # (in a long breakdown the wind gets up again, and drops for the last bar of every four)
    beat = s.span if s.span < 0.6 else s.span * 2 / 3
    phrases = up.gone / (16 * beat)
    calm = up.gone > 0.7 and (phrases < 1 or phrases % 1 > 0.72)
    st["still"] += (calm - st["still"]) * (1 - np.exp(-dt / 0.12))
    stir = (1 - st["still"]) * alive
    st["bass"] += (ear.rumble - st["bass"]) * (1 - np.exp(-dt / (0.03 if ear.rumble > st["bass"] else 0.18)))
    drums = (1.0 if up.since < 12 else min(1.0, 1.4 * s.drive)) * stir

    if not st["night"]:
        # --- the sun going down, all the way from the roof to the ground ----------------------------------
        st["age"] += beats * alive * (1.0 if s.drive > 0.5 else 1.9)
        height = 1.05 - 2.0 * min(1.0, st["age"] / 122)
        sun = np.array([foot["at"][0], height, foot["at"][2]], np.float32)
        gap = _gap(st, sun)
        _add(rgb, c["sun"], (gap < 0.44) * (0.85 + 0.3 * hero.level))
        breath = 0.06 * hero.level
        _add(rgb, c["blue"], (np.abs(gap - 0.68 - breath) < 0.10) * (0.85 + 0.4 * hero.level))
        _add(rgb, c["blue"], (np.abs(gap - 1.02 - 2 * breath) < 0.06) * (0.45 + 0.5 * hero.level))
        # Its light on the ground in front, a longer road the lower it gets
        road = 0.7 + 1.9 * (1.05 - height) / 2
        _add(rgb, c["dust"], (st["shore"] & (foot["along"] < road)) * 0.55 * stir)
        if s.opened >= 16:  # and the cold sky over it, as wide as the bass
            _add(rgb, c["blue"], (foot["sky"] & (foot["along"] < 0.4 + 1.9 * st["bass"])) * 0.6 * drums)
        # The kick rolls a bank of dust round the floor, both ways from the foot of the post
        if ear.kick and drums > 0.3:
            st["banks"] = st["banks"][-2:] + [0.0]
        for i, old in enumerate(st["banks"]):
            head = 0.4 + 4.6 * old
            _add(rgb, c["dust"], ((foot["far"] < head) & (foot["far"] > head - 1.15)) * (1.1 - 0.5 * old) * drums)
            st["banks"][i] = old + beats
        st["banks"] = [a for a in st["banks"] if a < 1.3]
        # The snare blows it up the posts across from the sun
        st["puff"] += beats
        if ear.snap and drums > 0.3 and s.opened >= 8:
            st["puff"] = 0.0
        if st["puff"] < 2:
            top = -1.3 + 1.8 * (1 - np.exp(-(st["puff"] + 0.08) / 0.10)) * np.exp(-st["puff"] / 0.8)
            _add(rgb, c["dust"], (foot["other"] & (y < top)) * 0.95 * drums)
    else:
        # --- the glow left along the horizon, as wide as the bass ----------------------------------------------
        sun = np.array([foot["at"][0], -1.0, foot["at"][2]], np.float32)
        gap = _gap(st, sun)
        _add(rgb, c["blue"], (st["low"] & (foot["far"] < 0.9 + 3.3 * st["bass"])) * (0.35 + 0.45 * st["bass"]) * stir)
        # --- the moons --------------------------------------------------------------------------------------------
        meet = up.count % 2 == 0
        tracks = st["tracks"][int(up.since // 24) % 4 if up.since < 900 else 0]
        if meet:
            tracks = (tracks[0], tracks[0])
        fling = (1 + 3.0 * np.exp(-up.since / 0.5)) * (1 - 0.9 * st["still"])
        st["moon"][0] += beats * (0.30 + 0.60 * ear.thump) * fling
        st["moon"][1] += beats * (0.18 + 0.35 * ear.crack) * fling * (-1 if meet else 1)
        st["spin"] += beats * 0.9
        spots = [_where(f.cube, tracks[k], st["moon"][k]) for k in (0, 1)]
        x, _, z = st["xyz"]
        for k, (name, size) in enumerate((("phobos", RUSTY), ("deimos", PALE))):
            far = _gap(st, spots[k])
            size = size * (1 - 0.55 * st["still"] * (k == 0)) + 0.10 * (ear.thump if k == 0 else ear.crack) * stir
            i = np.flatnonzero(far < 1.3 * size)
            lumps = 1 + 0.14 * np.sin(6 * x[i] + st["spin"] + 2 * k) + 0.12 * np.sin(7 * y[i] - 1.3 * st["spin"]) + 0.08 * np.sin(8 * z[i])
            crater = np.abs(far[i] - 0.55 * size) < 0.06 * size
            body = (far[i] < size * lumps) * (1 - 0.85 * crater) * (1.0 + 0.2 * ear.thump) * (1.0 if k == 0 else 1 - st["still"])
            on = body > 0
            rgb[i[on]] = np.multiply.outer(body[on].astype(np.float32), c[name])
        # The kick knocks a shell of light off the rusty one, the snare off the pale one
        for hit, k, name in ((ear.kick, 0, "phobos"), (ear.snap, 1, "sun")):
            if hit and drums > 0.3 and up.since > 1.6:
                st["shells"] = st["shells"][-3:] + [[0.0, _gap(st, spots[k]), name, (RUSTY, PALE)[k]]]
        close = float(np.linalg.norm(spots[0] - spots[1])) < 0.6
        if meet and close and not st["touch"]:  # an eclipse
            st["rings"] = st["rings"][-3:] + [[0.0, _gap(st, spots[0]), 1.0]]
        st["touch"] = close
        for one in st["shells"]:
            one[0] += beats
            edge = one[3] + 2.3 * one[0]
            _add(rgb, c[one[2]], ((one[1] < edge) & (one[1] > edge - 0.34)) * (0.95 - 0.55 * one[0]) * drums)
        st["shells"] = [one for one in st["shells"] if one[0] < 1.1]

    # --- a ring for every note, blue by the sun and dusty far from it -----------------------------------------
    if hero.note and up.since > 2 and (not st["rings"] or st["rings"][-1][0] > 0.9):
        st["rings"] = st["rings"][-3:] + [[0.0, None, 0.0]]
    for ring in st["rings"]:
        ring[0] += beats
        away, big = gap if ring[1] is None else ring[1], ring[2]
        radius = 0.45 + ring[0] * (1.0 + 0.8 * big)
        i = np.flatnonzero(np.abs(away - radius) < 0.085 + 0.14 * big * np.exp(-ring[0]))
        far = np.clip((away[i] - 0.5) / 1.8, 0, 1)[:, None].astype(np.float32)
        near, late = (c["sun"], c["blue"]) if big else (c["blue"], c["dust"])
        rgb[i] += (near * (1 - far) + late * far * np.float32(1 - st["still"])) * np.float32(np.exp(-ring[0] / 1.1) * alive * (1.2 if big else 1.0))
    st["rings"] = [r for r in st["rings"] if r[0] < 2.2]

    # --- the splash: the sun hits the ground ----------------------------------------------------------------------
    st["splash"] += beats * (1.0 if s.span < 0.6 else 1.5)
    b = st["splash"]
    if b < 2.6:
        reach = 0.8 + 16 * b  # over the floor at once
        fall = 1.0 if b < 1.5 else max(0.0, (2.6 - b) / 1.1)
        rgb *= np.float32(min(1.0, b / 2.6))
        _add(rgb, c["sun"], (foot["far"] < reach) * 1.15 * fall)
        high = -1.3 + 2.7 * (1 - np.exp(-b / 0.16)) * (1.0 if b < 1.1 else max(0.0, 1 - ((b - 1.1) / 1.5) ** 2))
        column = st["pillar"] & (y < high) & ~st["low"]
        _add(rgb, c["blue"], column * 1.2)
        _add(rgb, c["sun"], (column & ((y > high - 0.55) | (y < -1.3 + 0.45 * (high + 1.3)))) * 1.0)
