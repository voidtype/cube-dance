"""Bagging the best pitch before the market opens. On an empty floor at five in the morning somebody chalks a neat
white box in one corner: mine. A rival in peach draws a slightly bigger one, then mint and butter turn up. On each
piano lick one of them hops along, tips a hat and shoves whoever is in the way, so the hatched boxes overlap and squabble
up the front posts and over the top. At the drop the sun comes up from the floor and every box pops open
into a striped canopy, one after another, and there's room for all of them."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Mine World (Jazzy Mix)", "artist": "Rawling", "bpm": 120.0, "seconds": 164}
SWATCHES = {"dawn": "#3a5078", "chalk": "#f4f2ea", "peach": "#ff7a4a", "mint": "#2fe0a0", "butter": "#ffc63a", "sun": "#ff9a1e"}
WHO = ("chalk", "peach", "mint", "butter")
CLOTH = ("mint", "peach", "butter")
SIZE = np.array([0.46, 0.60, 0.52, 0.66])


def setup(cube):
    g = Place(cube)
    axis = np.abs(np.stack((g.x, g.y, g.z), 1)).argmin(axis=1)
    x, y = np.clip(g.x, -1, 1), np.clip(g.y, -1, 1)
    # Once round the front square: bottom 0-1, right post 1-2, top 2-3, left post 3-4
    q = np.where(axis == 0, np.where(y < 0, (x + 1) / 2, 2 + (1 - x) / 2),
                 np.where(x > 0, 1 + (y + 1) / 2, (3 + (1 - y) / 2) % 4))
    corner = np.where(y < 0, np.where(x < 0, 0, 1), np.where(x > 0, 2, 3))
    q = np.where(axis == 2, corner, q).astype(np.float32)
    back = np.clip((1 - g.z) / 2, 0, 1).astype(np.float32)
    return {"hero": Hero("stab"), "score": Score(), "at": g, "q": q, "back": back, "side": axis == 2,
            "floor": (g.y < -0.8), "near": np.where(back < 0.5, 1.0, 0.55).astype(np.float32),
            "sun": np.sqrt(g.x**2 + (g.y + 1) ** 2 + (g.z - 1) ** 2).astype(np.float32),
            "place": np.array([0.05, 1.3, 2.4, 3.2]), "goal": np.array([0.05, 1.3, 2.4, 3.2]), "wide": np.zeros(4),
            "hat": np.zeros(4), "way": np.array([1, -1, 1, -1]), "turn": 0, "slide": 0.0, "slid": 0.0, "steps": 0,
            "lean": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    way = -1 if f.reverse else 1
    q, back = st["q"], st["back"]
    if f.discontinuity:
        st["wide"][:] = 0
        st["hat"][:] = 0
    busy = s.drive > 0.45
    here = 4 if s.drops else 1 + (s.opened >= 14) + (s.opened >= 46) + (s.opened >= 78)
    if not busy and s.calm > 4:
        here = min(here, 2)

    # --- the squabble: one hop for each lick, and whoever is in the way gets shoved
    if ear.beat:
        st["steps"] += 1
    if h.note or busy and ear.beat and h.since > 1.5 * s.span:
        i = st["turn"] = (st["turn"] + 1) % here
        go = 0.34 * st["way"][i] * way
        st["goal"][i] += go
        st["hat"][i] = 1.0
        st["slide"] += 1.0
        gap = (st["goal"] - st["goal"][i] + 2) % 4 - 2
        shoved = (np.abs(gap) < 0.45) & (np.arange(4) != i)
        st["goal"][shoved] += 0.7 * go
        if shoved.any():
            st["way"][i] = -st["way"][i]
    st["hat"] *= np.exp(-beats / 0.6)
    glide = 1 - np.exp(-beats / 0.16)
    st["goal"] += st["way"] * beats * 0.02 * way  # nobody ever quite stands still
    st["place"] += (st["goal"] - st["place"]) * glide
    st["slid"] += (st["slide"] - st["slid"]) * glide
    want = SIZE * (np.arange(4) < here) * (1.0 if busy else 0.75) * (1.12 if s.opened > 78 else 1.0)
    st["wide"] += (want - st["wide"]) * (1 - np.exp(-beats / 0.8))

    open_ = float(np.clip(s.storm * 1.6 - 0.6, 0, 1)) if s.drops else 0.0
    if s.drops and s.since < 24:
        open_ = 1.0

    # --- five in the morning: a dim blue floor
    rgb += (st["floor"] * (0.10 + 0.05 * ear.rumble) * alive * (1 - open_))[:, None] * c["dawn"]

    # --- chalk boxes
    if open_ < 0.99:
        punch = 1 + 0.20 * ear.thump * s.drive
        for i in np.flatnonzero(st["wide"] > 0.02):
            d = (q - st["place"][i] + 2) % 4 - 2
            reach = np.abs(d) + back * np.where(st["side"], 0.55, 0.62)
            w = st["wide"][i] * punch
            in_ = reach < w
            line = np.abs(reach - w + 0.035) < 0.045
            hatch = (d * 5 + 0.25 * i) % 1.0 < (0.5 if busy else 0.22)
            ink = in_ * hatch * (0.30 + 0.45 * st["hat"][i] + 0.20 * ear.thump * s.drive) + line * (0.75 + 0.5 * st["hat"][i])
            rgb += (ink * st["near"] * alive * (1 - open_) * (1 if busy else 0.8))[:, None] * c[WHO[i]]
        if ear.crack > 0.05 and busy:  # the snare claps the chalk dust off
            i = st["turn"]
            off = np.abs((q - st["place"][i] + 2) % 4 - 2) - st["wide"][i]
            dust = (np.abs(off) < 0.30 * (1.3 - ear.crack)) & (g.grain > 0.55) & (back < 0.3)
            rgb += (dust * ear.crack * alive * (1 - open_) * 0.8)[:, None] * c["chalk"]

    # --- the market is open: canopies all round the front, reaching back along the sides
    if open_ > 0.01:
        scene = s.scene % 4
        many = 4 if scene == 2 else 8
        walk = st["slid"] * 0.25 if scene in (1, 3) else 0.0  # some eight bars they all shuffle round
        v = (q * many / 4 + 0.5 + walk) % many
        stall = v.astype(np.int64) % many
        d = (v - stall - 0.5) * 2
        reach = np.where(st["side"], np.maximum(np.abs(d), back * 1.1), np.abs(d))
        # Each pops open in its turn, a bit too far, then settles
        order = (np.arange(many) * 3) % many
        age = np.maximum(0, s.since - order * 2.0 / many) if s.since < 24 else np.full(many, 9.0)
        pop = np.where(age > 0, 1 + 0.35 * np.exp(-age / 0.5) * np.cos(age * 7) - 1.35 * np.exp(-age / 0.10), 0)
        dip = np.where((np.arange(many) + st["steps"]) % 2 == 0, 0.94, 0.58 + 0.30 * ear.thump)
        size = (np.clip(pop, 0, 1.05) * dip).astype(np.float32)[stall]
        cloth = reach < size
        band = ((d * (3.0 if many == 8 else 5.0) + st["slid"] * (0.5 if scene != 1 else 0) + 0.25) % 1.0) < 0.52
        hem = cloth & (reach > size - (0.13 if many == 8 else 0.07))
        lit = np.where(back < 0.95, 1.0, 0.7 * (stall % 2 == st["steps"] // 4 % 2)) * st["near"]
        tone = np.stack([c[CLOTH[j % 3]] for j in range(many)])[stall]
        glow = cloth * lit * alive * open_
        rgb += (glow * band * (0.62 + 0.30 * ear.thump) * ~hem)[:, None] * tone
        hail = np.where(stall == st["turn"] * 2 % many, st["hat"][st["turn"]], 0)
        rgb += (glow * (hem * 0.85 + hail * band * 0.6))[:, None] * c["chalk"]
        if s.since < 6:  # sunrise: a hard-edged ring out of the floor
            ring = np.abs(st["sun"] - 0.85 * s.since) < 0.20
            rgb += (ring * alive * 1.1)[:, None] * c["sun"]
    rgb *= s.light
