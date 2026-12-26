"""A scratchcard, and it had better be this one. The front of the cube is a flat panel of dull silver foil.
Every organ stab is one quick stroke of a coin: a hard white bar rubs across a patch, the foil goes, and
grey crumbs drop down the posts. Under the top left there's the round shoulder of a coral heart. Under the
top right, another. The third patch, at the bottom, is shaved away a sliver at a time and never quite goes.

The drop takes the lot off in one swipe from left to right. The three pieces are one big heart: two lobes
over the corners with a dark notch between them, and the point on the floor. It beats on all four sides,
then a gold coin spins through the cube, then the coin's strokes flip the hearts from coral to pink.
When it calms down a new card is printed from the floor up and everybody tries again.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, skin, slab, turned

API = 1
SONG = {"title": "Show Me Love - EDX Remix / Radio Edit", "artist": "Sam Feldt/Kimberly Anne/EDX",
        "bpm": 121.0, "seconds": 180}
SWATCHES = {"foil": "#9fb0c8", "coin": "#fff4dc", "coral": "#ff3340", "pink": "#ff2fa0", "gold": "#ffb21a"}


def _spread(v, mask):
    """0 to 1 over the lights in the mask, evenly."""
    out = np.full(len(v), 9.0, np.float32)
    idx = np.flatnonzero(mask)
    out[idx[np.argsort(v[idx])]] = np.linspace(0, 1, len(idx))
    return out


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    front = z > 0.7
    # How far from the notch of the heart: 0 mid top, 1 corner, 3 floor corner, 4 mid floor. Same on every side.
    along = np.where(np.isin(at.edge, (1, 10, 5, 8)), np.abs(x), np.abs(z))
    level = ~np.isin(at.edge, (0, 2, 4, 6))
    v = np.where(level, np.where(y > 0, along, 4 - along), 2 - y)
    patch = np.where(y < -0.12, 2, np.where(x < 0, 0, 1))
    order, cross = np.full(cube.n, 9.0, np.float32), np.full(cube.n, 9.0, np.float32)
    for p in range(3):
        mask = front & (patch == p)
        slope = y + 0.5 * x * (1 if p == 0 else -1) if p < 2 else -x
        order[mask] = _spread(slope + 0.12 * at.grain, mask)[mask]
        cross[mask] = _spread(x - 0.6 * y, mask)[mask]
    return {"hero": Hero("stab", 280, 1600), "score": Score(), "at": at, "xyz": cube.xyz,
            "front": front.astype(np.float32), "rest": (~front).astype(np.float32),
            "sides": ((np.abs(x) > 0.9) & ~front).astype(np.float32),
            "v": v.astype(np.float32), "patch": patch, "order": order, "cross": cross,
            "gone": np.zeros(3), "goal": np.zeros(3), "stroke": 9.0, "way": 1, "on": 0,
            "crumbs": 0.0, "fall": 0.0, "printed": 1.0, "won": False, "beat": 9.0, "n": 0,
            "spin": 0.0, "tint": 0.0, "flip": 0, "run": 0.0}


def render(f, rgb):
    m, c = f.state, f.colour
    h, at = m["hero"], m["at"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        m["gone"][:] = m["goal"][:] = 0
        m.update(won=False, printed=1.0, stroke=9.0, crumbs=0.0, beat=9.0)
    alive = min(1.0, 3 * f.energy)
    front, rest, v, patch = m["front"], m["rest"], m["v"], m["patch"]
    drive = s.drive

    # --- the game --------------------------------------------------------------------
    if s.drop:
        m["won"] = True
        m["goal"][:] = 1.05
    elif m["won"] and s.since > 20 and drive < 0.45 and s.calm > 2:
        m["won"] = False                            # a new card, please
        m["gone"][:] = m["goal"][:] = 0
        m["printed"] = 0.0
    m["printed"] = min(1.0, m["printed"] + beats / 6)
    m["stroke"] += beats
    m["beat"] += beats
    m["fall"] += beats * 0.8
    m["run"] += beats
    m["crumbs"] *= np.exp(-beats / 3)
    if ear.beat:
        m["beat"] = 0.0
        m["n"] += 1
    if h.note and m["stroke"] > 0.3 and m["printed"] >= 1:
        m["stroke"], m["way"], m["crumbs"] = 0.0, -m["way"], 1.0
        m["flip"] += 1
        if not m["won"]:
            goal = m["goal"]
            m["on"] = p = 0 if goal[0] < 1 else 1 if goal[1] < 1 else 2
            goal[p] = min(1.05, goal[p] + 1 / 14) if p < 2 else goal[2] + (0.8 - goal[2]) * 0.04
    m["gone"] += (m["goal"] - m["gone"]) * (1 - np.exp(-beats / (0.12 if not m["won"] else 0.3)))

    swell = float(np.exp(-m["beat"] / 0.40)) * min(1.0, 1.4 * drive)
    even = m["n"] % 2 == 0
    # The heart, a little bigger on every beat
    grow = 0.30 * swell
    def heart(g):
        lobes = np.clip((v - 0.40 + 0.4 * g) * 25, 0, 1) * np.clip((1.95 + g - v) * 25, 0, 1)
        return np.maximum(lobes, np.clip((v - 3.72 + 0.8 * g) * 25, 0, 1))

    # --- the card ---------------------------------------------------------------------
    if not m["won"]:
        amount = m["gone"][patch]
        bare = m["order"] < amount
        there = front * (at.up < m["printed"])
        shimmer = 0.13 + 0.09 * at.grain + 0.10 * ear.rumble * drive
        # The clap tilts the card, and a sheen slides over what foil is left
        sheen = np.clip(1 - np.abs(0.5 * (at.x + at.y) - 1.4 + 2.8 * ear.crack) / 0.2, 0, 1) * (ear.crack > 0.05)
        rgb += c["foil"] * (there * ~bare * (shimmer + 0.40 * sheen * drive) * alive)[:, None]
        found = there * bare * heart(grow)
        rgb += c["coral"] * (found * (0.42 + 0.45 * swell) * alive)[:, None]
        if m["printed"] < 1:                         # the printer's head
            head = np.clip(1.5 - np.abs(at.up - m["printed"]) / 0.03, 0, 1)
            rgb += c["foil"] * (head * alive)[:, None]
        # Everybody round the sides can see somebody is on to something
        hope = float(m["gone"].sum()) / 2.8
        rgb += (c["foil"] * (1 - hope) + c["coral"] * hope) * (
            rest * heart(grow) * swell * (0.30 + 0.35 * hope) * alive)[:, None]
        # Crumbs
        bits = (0.5 * at.y + m["fall"] + 7.3 * at.lane) % 0.34 < 0.05
        rgb += c["foil"] * (bits * at.post * m["crumbs"] * (front + 0.5 * rest) * 0.8 * alive)[:, None]
        rgb *= s.light
        if m["stroke"] < 0.8:
            q = m["stroke"] / 0.45
            q = q if m["way"] > 0 else 1 - q
            coin = np.clip(1.5 - np.abs(m["cross"] - q) / 0.10, 0, 1) * (patch == m["on"]) * front
            rgb *= (1 - 0.8 * coin)[:, None]
            rgb += c["coin"] * (coin * alive * s.hero_light)[:, None]
        return

    # --- three in a row -----------------------------------------------------------------
    loud = 0.55 + 0.45 * s.storm
    m["tint"] += ((m["flip"] // 4 % 2 if s.scene % 3 == 2 else 0) - m["tint"]) * (1 - np.exp(-beats / 0.15))
    tone = c["coral"] + (c["pink"] - c["coral"]) * m["tint"]
    big, small = heart(0.42 * swell), heart(0.42 * swell * (not even) - 0.10)
    turn = m["sides"] * (0.10 + (0.95 * swell if not even else 0.0)) + (rest - m["sides"]) * (0.08 + (0.85 * swell if even else 0.0))
    fill = 0.78 + 0.30 * swell
    if s.drops >= 2 or s.scene % 3 == 1:              # the lights on the winner's machine, notch to point
        fill = fill * (0.35 + 0.65 * ((v * 1.5 - m["run"]) % 1.0 < 0.55))
    rgb += tone * ((front * big * fill + small * turn) * loud * alive)[:, None]
    # The gap inside the heart on the claps
    rgb += c["pink"] * (front * (1 - big) * ear.crack ** 1.5 * 0.40 * drive * alive)[:, None]
    if s.scene % 3 == 1 or s.drops >= 2:              # the coin itself, tossed
        m["spin"] += beats * np.pi / 4
        disc = skin(slab(turned(m["xyz"], pitch=m["spin"], roll=0.35), 0.0), 0.22)
        rgb *= (1 - 0.7 * disc)[:, None]
        rgb += c["gold"] * (disc * (0.80 + 0.30 * swell) * loud * alive)[:, None]
    if m["stroke"] < 0.7:                             # stabs still scratch, right across the front
        q = -1.3 + 2.6 * m["stroke"] / 0.55
        bar = np.clip(1.5 - np.abs((at.x - 0.35 * at.y) * m["way"] - q) / 0.12, 0, 1) * front
        rgb *= (1 - 0.7 * bar)[:, None]
        rgb += c["coin"] * (bar * 0.85 * loud * alive)[:, None]
    if s.since < 1.6:                                 # the big swipe
        edge = -1.2 + 2.0 * s.since
        rgb *= np.clip((edge - at.x) * 12, 0.0, 1)[:, None]
        rgb += c["foil"] * (front * (at.x > edge) * 0.35)[:, None]
        rgb += c["coin"] * np.clip(1.5 - np.abs(at.x - edge) / 0.14, 0, 1)[:, None]
    rgb *= s.light
