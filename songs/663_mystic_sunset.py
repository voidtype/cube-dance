"""Sunset on Mars. A small, cold blue sun sinks down one post through butterscotch dust, with its
halo slipping down around it, and every note sends another thin ring out from it, blue near the sun and dusty
far away. When it touches the floor, the drop flings up two lumpy little moons: a rusty one that
races round the frame and a pale one that takes its time, each dragging dust. In the second night they go
opposite ways on the same track, and each time they cross there's an eclipse. In a breakdown a new
day ends on another post.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "9926677_Mystic_Sunset_Original_Mix", "artist": "", "bpm": 174, "seconds": 325}
SWATCHES = {"sun": "#cfeaff", "blue": "#1f7dff", "dust": "#e58a2c", "phobos": "#ff6a2a", "deimos": "#ffe2b8"}

FEET = (5, 1, 4, 0)  # the post each day's sun goes down, by the corner at its foot


class Surge:
    """The weight coming in, even after an intro with a beat. There may be no deck to say so."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.fast = self.slow = self.heard = self.due = 0.0
        self.since, self.count, self.hit = 999.0, 0, False

    def follow(self, f, s):
        dt, wave, loud = f.dt, f.audio.wave, 0.3 * f.audio.bass
        if f.discontinuity:
            self.clear()
        if wave is not None and len(wave) >= 32:
            run = np.cumsum(np.mean(wave, axis=1, dtype=np.float64))
            n = len(run) // 16
            loud = float(np.sqrt(np.mean(np.square((run[n:] - run[:-n]) / n))))
        beats = dt / s.span
        self.heard += dt if f.energy > 0.05 else 0.0
        self.since = min(999.0, self.since + beats)
        self.fast += (loud - self.fast) * (1 - np.exp(-dt / 0.2))
        self.slow += (loud - self.slow) * (1 - np.exp(-dt / min(8.0, 0.5 + self.heard)))
        self.due = max(0.0, self.due - beats)
        if self.heard > 8 and self.fast > 1.45 * self.slow > 0.004:
            self.due = 1.2
        self.hit = bool(self.since > 40 and (s.drop or self.due and (s.ear.beat or s.ear.kick)))
        if self.hit:
            self.since, self.due = 0.0, 0.0
            self.count += 1
        return self


def _loop(cube, corners):
    """How far round four edges each light is, 0 to 4, and -9 off the track."""
    at = np.full(cube.n, -9.0, np.float32)
    for i, a in enumerate(corners):
        idx, along = cube.route(a, corners[(i + 1) % 4])
        new = at[idx] < 0
        at[idx[new]] = (along + i)[new]
    return at


def _where(cube, corners, turn):
    i = int(turn % 4)
    a, b = cube.corner_xyz[corners[i]], cube.corner_xyz[corners[(i + 1) % 4]]
    return a + (b - a) * (turn % 1.0)


def setup(cube):
    at = Place(cube)
    front, side, roof, back = (5, 7, 3, 1), (5, 7, 6, 4), (7, 3, 2, 6), (4, 6, 2, 0)
    return {"hero": Hero("voice", 280, 1500), "score": Score(fade=False), "surge": Surge(), "at": at,
            "loops": {k: _loop(cube, k) for k in (front, side, roof, back)},
            "tracks": ((front, side), (roof, front), (side, roof), (front, back)),
            "xyz": np.asarray(cube.xyz, np.float32), "long": (at.x + at.y + at.z).astype(np.float32),
            "ground": (at.y < -0.93) & (np.maximum(np.abs(at.x), np.abs(at.z)) > 0.93),
            "age": 0.0, "day": 0, "night": False, "rings": [], "drift": 0.0,
            "moon": [0.0, 0.0], "spin": 0.0, "touch": False, "flare": 0.0}


def _moon(xyz, there, size, spin, seed):
    """A lump of rock: a ball with dents, tumbling, and a dark bite out of one side."""
    p = xyz - there.astype(np.float32)
    far = np.sqrt(np.einsum("ij,ij->i", p, p))
    lumps = 1 + 0.20 * np.sin(9 * p[:, 0] + spin + seed) + 0.20 * np.sin(11 * p[:, 1] - 1.3 * spin) \
        + 0.14 * np.sin(8 * p[:, 2] + 0.7 * spin)
    body = far < size * lumps
    crater = np.abs(far - 0.55 * size) < 0.14 * size
    return body * (1 - 0.8 * crater)


def render(f, rgb):
    st, c, dt, at, xyz = f.state, f.colour, f.dt, f.state["at"], f.state["xyz"]
    hero = st["hero"]
    s = st["score"].follow(f, hero)
    ear, beats, up = s.ear, dt / s.span, st["surge"].follow(f, s)
    if f.discontinuity:
        st["rings"].clear()
        st.update(age=0.0, night=False, flare=0.0)
    alive = min(1.0, 3 * f.energy)
    if up.hit:
        st["night"], st["moon"], st["touch"] = True, [0.0, 0.0], True
        st["rings"] = [[0.0, None, 1.0]]
        st["flare"] = 0.0
    elif st["night"] and up.since > 20 and s.calm > 6:
        st["night"], st["age"] = False, 0.0  # another day, another post
        st["day"] += 1
    foot = f.cube.corner_xyz[FEET[st["day"] % 4]]

    # --- the dust: thin, slow, everywhere a little --------------------------------------------------
    st["drift"] += beats * (0.03 + 0.05 * ear.rumble)
    wisps = ((st["long"] * 0.55 + 3 * at.lane + st["drift"] * (0.5 + at.lane)) % 1.0) < 0.13
    rgb += c["dust"] * (wisps * (0.22 if st["night"] else 0.38 + 0.15 * ear.thump) * (0.3 + 0.7 * alive))[:, None]

    if not st["night"]:
        # --- the sun going down ---------------------------------------------------------------------------
        st["age"] += beats * alive
        height = -1.02 + 2.12 * np.exp(-st["age"] / 95)  # it only touches the floor on the drop
        sun = np.array([foot[0], height, foot[2]], np.float32)
        gap = np.sqrt(np.square(xyz - sun).sum(axis=1))
        disc = np.clip((0.27 - gap) * 40, 0, 1)
        rgb += c["sun"] * (disc * (0.85 + 0.3 * hero.level))[:, None]
        for r, power in ((0.50, 0.75), (0.78, 0.42)):  # the halo
            rgb += c["blue"] * ((np.abs(gap - r - 0.05 * hero.level) < 0.05) * power * (0.7 + 0.5 * hero.level))[:, None]
        # Its light on the dusty ground, nearer as it sinks
        shine = st["ground"] * np.clip(1.25 - np.hypot(gap, 0) / 1.9, 0, 1)
        rgb += c["dust"] * (shine * 0.8)[:, None]
    else:
        sun = foot
        # --- the glow that's left along the horizon ---------------------------------------------------------
        gap = np.sqrt(np.square(xyz - sun).sum(axis=1))
        rgb += c["blue"] * (st["ground"] * (gap < 1.0 + 0.9 * hero.level) * (0.35 + 0.5 * hero.level))[:, None]
        # --- the moons ----------------------------------------------------------------------------------------
        meet = up.count % 2 == 0
        scene = int(up.since // 32) % 4 if up.since < 900 else 0
        tracks = st["tracks"][scene]
        if meet:
            tracks = (tracks[0], tracks[0])
        fling = 1 + 3.0 * np.exp(-up.since / 0.5)
        st["moon"][0] += beats * (0.26 + 0.55 * ear.thump) * fling
        st["moon"][1] += beats * (0.13 + 0.12 * ear.thump) * fling * (-1 if meet else 1)
        st["spin"] += beats * 0.9
        spots = []
        for k, (name, size, tail) in enumerate((("phobos", 0.40, 1.15), ("deimos", 0.27, 0.6))):
            turn, track = st["moon"][k], tracks[k]
            there = _where(f.cube, track, turn)
            spots.append(there)
            loop = st["loops"][track]
            way = -1 if meet and k else 1
            behind = ((turn - loop) * way) % 4
            dust = (loop >= 0) & (behind < tail) & (((loop * 9 + 5 * at.lane) % 1.0) < 0.75 - 0.6 * behind / tail)
            rgb += c["dust"] * (dust * (0.75 - 0.55 * behind / tail))[:, None]
            rock = _moon(xyz, there, size, st["spin"] * (1 + k), 2.0 * k)
            rgb *= (1 - 0.85 * (rock > 0))[:, None]
            rgb += c[name] * (rock * (0.95 + 0.35 * ear.thump))[:, None]
        close = float(np.linalg.norm(spots[0] - spots[1])) < 0.5
        if meet and close and not st["touch"]:
            st["rings"] = st["rings"][-3:] + [[0.0, spots[0].astype(np.float32), 0.9]]
            st["flare"] = 1.0
        st["touch"] = close
        st["flare"] *= np.exp(-beats / 0.8)
        if st["flare"] > 0.03:
            glow = np.sqrt(np.square(xyz - spots[0].astype(np.float32)).sum(axis=1))
            rgb += c["sun"] * ((np.abs(glow - 0.5) < 0.07) * st["flare"])[:, None]
    rgb *= 1 - 0.25 * hero.shine

    # --- a ring for every note, blue by the sun and dusty far from it ------------------------------------------
    if hero.note and (not st["rings"] or st["rings"][-1][0] > 0.4):
        st["rings"] = st["rings"][-3:] + [[0.0, None, 0.5]]
    for ring in st["rings"]:
        ring[0] += beats
        centre = sun if ring[1] is None else ring[1]
        away = gap if ring[1] is None else np.sqrt(np.square(xyz - centre).sum(axis=1))
        big = ring[2] > 0.9
        radius = 0.3 + ring[0] * (1.5 if big else 0.75)
        thick = 0.30 * np.exp(-ring[0] / 2) + 0.05 if big else 0.055
        fade = np.exp(-ring[0] / (1.6 if big else 2.0))
        far = np.clip((away - 0.5) / 1.8, 0, 1)[:, None]
        tone = (c["sun"] if big else c["blue"]) * (1 - far) + (c["blue"] if big else c["dust"]) * far
        rgb += tone * ((np.abs(away - radius) < thick) * fade * (1.3 if big else 1.15) * (0.3 + 0.7 * alive))[:, None]
    st["rings"] = [r for r in st["rings"] if r[0] < 5]
