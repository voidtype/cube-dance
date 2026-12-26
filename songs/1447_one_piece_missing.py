"""A jigsaw being done at night. Knobbly pieces of dusk blue and brick slide in along the edges and lock
to their neighbours, corners first, and dim once they're down, until one ragged gap is left in the
middle of a post, shaped like nothing on the table. The voice comes out of that gap: it glows inside
and leaks away along the seams between the pieces, further the harder he sings.
The drop sweeps an arm across the table: everything it passes is gone and the pieces fly out, turning,
thin then wide. They lock again round the same hole, now raw red and swelling with the bass. Then whole
rows shunt a slot at a time looking for a fit, then the hole itself jumps from place to place. The
second drop tips the table up instead, and the pieces pour down the posts onto the floor.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Pieces", "artist": "Chase & Status, Plan B", "bpm": 176, "seconds": 289}
SWATCHES = {"dusk": "#2448d8", "brick": "#d8481a", "raw": "#ff0820", "lamp": "#ffe2b8"}
KNOBS = {"seams": Knob(1.0, 0, 1.4), "hole": Knob(1.0, 0.4, 1.6)}
PADS = {"arm": Pad("fire", "lamp"), "raw": Pad("hold", "raw")}
FLY = 18  # pieces in the air


class Weight:
    """Hears the full beat come back after a lighter stretch, in songs whose big parts aren't marked."""

    def __init__(self):
        self.heavy, self.light_for, self.since, self.count, self.full = False, 0.0, 999.0, 0, 0.0

    def follow(self, f, s):
        ear, beats = s.ear, f.dt / s.span
        if f.discontinuity:
            self.__init__()
        self.since += beats
        self.light_for = self.light_for + beats if ear.drive < 0.6 else 0.0 if ear.drive > 0.72 and self.heavy else self.light_for
        back = not self.heavy and self.light_for > 8 and ear.drive > 0.72 and ear.beat and s.togo > 8
        if self.heavy and self.light_for > 6 and self.since > 20:
            self.heavy = False
        # Cued straight into the middle of a loud part: nothing came back, but it's plainly here
        self.full = self.full + beats if ear.drive > 0.9 and f.energy > 0.3 else 0.0
        here = not self.heavy and self.full > 64 and ear.beat and s.togo > 8
        fired = s.drop or back or here
        if fired:
            self.heavy, self.light_for, self.since = True, 0.0, 0.0
            self.count += 1
        return fired


def setup(cube):
    g, rng = Place(cube), cube.rng
    xyz = cube.xyz
    axis = np.abs(xyz).argmin(axis=1)
    a = np.take_along_axis(xyz, axis[:, None], 1)[:, 0]  # along the edge, in metres from its middle
    others = np.array([[1, 2], [0, 2], [0, 1]])[axis]
    t1, t2 = (np.abs(np.take_along_axis(xyz, others[:, k:k + 1], 1)[:, 0]) > 1.15 for k in (0, 1))
    strip = t1 * 2 + t2 * 1
    # Every joint has a knob: two of the four strips stick out into the next piece
    knob = np.where(t1 ^ t2, 0.075, -0.075)
    flip = np.where(g.edge % 2 == 0, 1, -1)
    joints = np.stack([a - (at + knob * flip * way) for at, way in ((-0.74, 1), (0.0, -1), (0.74, 1))], 1)
    past = (joints > 0).sum(axis=1)  # 0 a corner, 1 and 2 the edge pieces, 3 the other corner
    corner = g.near
    piece = np.where((past == 0) | (past == 3), corner, 8 + g.edge * 2 + (past == 2))
    seam = np.abs(joints).min(axis=1)
    # The gap in the middle of the post nearest the crowd, a different length on every strip
    ragged = np.array([0.24, 0.52, 0.40, 0.31])[strip]
    order = np.concatenate((rng.permutation(8), 8 + rng.permutation(24)))
    middles = np.array([a[piece == p].mean() if p >= 8 else 0 for p in range(32)])
    lights = [np.flatnonzero(piece == p) for p in range(32)]
    edges = [np.flatnonzero(g.edge == e) for e in range(12)]
    posts = [e for e in range(12) if np.bincount(axis[edges[e]]).argmax() == 1]
    front = int(np.bincount(g.edge[(g.x > 0.7) & (g.z > 0.7) & (np.abs(g.y) < 0.5)]).argmax())
    spots = [front] + [e for e in (4, 9, 1, 6, 11, 2) if e != front]
    far = []  # how far each light is from each place the hole can be
    for e in spots:
        mid = xyz[edges[e][np.abs(a[edges[e]]) < 0.1]].mean(axis=0)
        far.append((np.linalg.norm(xyz - mid, axis=1) / 3.6).astype(np.float32))
    return {"hero": Hero("voice", 220, 1200), "score": Score(), "weight": Weight(), "at": g, "a": a, "piece": piece,
            "seam": seam, "gap": [(g.edge == e) & (np.abs(a) < ragged) for e in spots], "ragged": ragged, "spots": spots,
            "tone": rng.permutation(np.arange(32) % 2).astype(bool), "order": order, "lights": lights, "edges": edges,
            "posts": posts, "far": far, "middles": middles, "place": np.argsort(order), "down": 0, "age": np.full(32, 99.0),
            "wait": 0.0, "arm": 99.0, "way": 0, "hole": 0, "leak": 0.0, "swell": 0.0, "shunt": 0, "slide": 1.0, "part": -1,
            "fly_edge": rng.integers(0, 12, FLY), "fly_at": rng.uniform(-1.3, 1.3, FLY), "fly_way": np.ones(FLY),
            "fly_turn": rng.random(FLY) * 6, "fly_rate": rng.uniform(0.5, 1.3, FLY), "air": 0.0, "drift": 0.0}


def throw(st, rng, tip):
    """Everything on the table goes up in the air, or, if it's tipped, down the posts."""
    st["air"], st["down"] = 1.0, 0
    st["age"][:] = 99.0
    st["fly_edge"] = np.array(st["posts"])[np.arange(FLY) % 4] if tip else rng.integers(0, 12, FLY)
    st["fly_at"] = rng.uniform(-0.6, 2.6, FLY) if tip else rng.uniform(-1.2, 1.2, FLY)
    st["fly_way"] = -np.ones(FLY) if tip else rng.choice((-1.0, 1.0), FLY)


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h, a = st["hero"], st["a"]
    s = st["score"].follow(f, h)
    ear, w, rng = s.ear, st["weight"], f.cube.rng
    beats = f.dt / s.span
    launched = w.follow(f, s)
    raging = w.heavy
    part = int(min(w.since, 900) // 32) if raging else -1
    tip = w.count % 2 == 0 and w.count > 0
    if f.discontinuity:
        st["arm"], st["down"], st["air"], st["part"], st["hole"] = 99.0, 0, 0.0, -1, 0
        st["age"][:] = 99.0
    fresh = part != st["part"]
    st["part"] = part
    scene = (0, 1, 2, 0)[part % 4] if raging else -1
    if launched or f.pad["arm"].pressed or (fresh and raging and scene == 0):
        st["arm"], st["hole"], st["way"] = 0.0, 0, st["way"] + 1
        throw(st, rng, tip)
    st["arm"] += beats
    st["age"] += beats
    st["air"] *= np.exp(-beats / 7)
    st["slide"] = min(1.0, st["slide"] + beats * 2.2)
    raw = raging or f.pad["raw"].held
    calm = not raging and s.calm > 6
    st["swell"] += (max(ear.thump, 0.8 * ear.rumble) - st["swell"]) * (1 - np.exp(-f.dt / 0.04))
    lum = np.zeros((g.n, 3), np.float32)
    tones = np.where(st["tone"][:, None], c["dusk"], c["brick"])

    # --- laying pieces: one every two beats at night, one a beat round the raw hole
    st["wait"] -= beats
    if ear.beat and st["wait"] <= 0.3 and st["down"] < 32 and scene != 1 and st["arm"] > (6 if raging else 1.5) and not calm:
        st["age"][st["order"][st["down"]]] = 0.0
        st["down"] += 1
        st["wait"] = 1.0 if raging else 2.0
        if st["down"] == 32 and not raging:  # done but for the gap: pick half of it up and try again
            st["down"] = 14
    laid = st["place"] < st["down"]

    if scene != 1:
        seam = st["seam"]
        if calm:  # three pieces turned over in the hand, nothing else
            st["drift"] += beats / 10
            for k in range(3):
                p = 8 + (int(st["drift"] + k / 3) * 7 + k * 8) % 24
                q = (st["drift"] + k / 3) % 1.0
                i = st["lights"][p]
                lum[i] += tones[p] * ((seam[i] < 0.10) * 0.75 * np.sin(np.pi * q) ** 2)[:, None]
        else:
            # What's down: hardly there, but for its outline and the ones just placed
            now = np.where(laid, 0.075 + 0.9 * np.exp(-st["age"] / 2.2), 0)[st["piece"]]
            rim = (seam > 0.022) & (seam < 0.07)
            old = laid[st["piece"]]
            tapped = (st["place"] * 5 + ear.beats * 3) % 11 == 0  # a kick presses a few of them home
            now = np.maximum(now, old * tapped[st["piece"]] * 0.75 * ear.thump)
            edge_ = 0.42 if not raging else 0.30
            level = np.where(seam < 0.022, 0, np.maximum(now, old * rim * edge_))
            sliding = np.flatnonzero(st["age"] < 0.55)
            for p in sliding:  # on its way in: draw it short of its place, not in it
                level[st["lights"][p]] = 0
            lum += tones[st["piece"]] * level[:, None]
            for p in sliding:
                q = st["age"][p] / 0.55
                off = 0.95 * (1 - q) ** 2
                if p < 8:
                    d = g.gaps[:, p] * 2.6
                    on = (d > off * 1.2) & (d < off * 1.2 + 0.62)
                    lum[on] = tones[p]
                else:
                    i = st["edges"][(p - 8) // 2]
                    way = 1 if (p - 8) % 2 else -1
                    on = np.abs(a[i] - st["middles"][p] - way * off) < 0.33
                    lum[i[on]] = tones[p]
    else:
        # Whole rows shunt one slot at a time, the roof against the floor, looking for a fit
        if ear.beat:
            st["shunt"] += 1
            st["slide"] = 0.0
        ease = 1 - (1 - st["slide"]) ** 3
        for row, way in ((g.y > 0.72, 1), (g.y < -0.72, -1)):
            u = g.around * 12 - way * (st["shunt"] - 1 + ease) * 0.5
            cell, inn = np.floor(u).astype(int) % 12, u % 1.0
            on = row & (cell % 3 != 2) & (inn > 0.05) & (inn < 0.95)
            tone = np.where((cell % 3 == 0)[:, None], c["dusk"], c["brick"])
            lum += tone * (on * (0.6 + 0.4 * ear.thump))[:, None]

    # --- the arm, or the table tipping
    q = st["arm"] / 1.6
    if q < 1.25:
        if tip:
            front = 1.15 - 2.3 * q - (g.y + 0.35 * g.x)
        else:
            across = (g.x * (1 if st["way"] % 2 else -1) + 0.55 * g.z + 0.25 * g.y) / 1.5
            front = across - (-1.2 + 2.4 * q)
        lum[front > 0] *= 0.0
        arm = np.abs(front) < 0.10
        lum[arm] = c["lamp"]

    # --- pieces in the air, seen thin and wide as they turn
    if st["air"] > 0.12 and (raging or st["arm"] < 12):
        speed = (0.25 + 1.5 * st["air"]) * st["fly_rate"]
        st["fly_at"] = st["fly_at"] + st["fly_way"] * speed * beats * (1.3 if tip else 0.9)
        st["fly_turn"] = st["fly_turn"] + beats * (0.6 + 2.2 * st["air"]) * st["fly_rate"]
        gone = np.abs(st["fly_at"]) > (2.7 if tip else 1.45)
        if gone.any():
            n = int(gone.sum())
            st["fly_edge"][gone] = np.array(st["posts"])[rng.integers(0, 4, n)] if tip else rng.integers(0, 12, n)
            st["fly_at"][gone] = 1.45 if tip else -1.4 * st["fly_way"][gone]
        fade = min(1.0, st["air"] * 2.2)
        shown = min(FLY, int(4 + FLY * st["air"] * 1.2))
        for k in range(shown):
            i = st["edges"][st["fly_edge"][k]]
            half = 0.06 + 0.27 * abs(np.cos(st["fly_turn"][k]))
            off = np.abs(a[i] - st["fly_at"][k])
            on = off < half
            lum[i[on]] = (c["dusk"] if k % 2 else c["brick"]) * fade
            lum[i[(off > half - 0.035) & on]] = c["lamp"] * fade
    if tip and st["arm"] < 24 and scene == 0:  # and they pile up on the floor
        heap = 0.05 + 0.13 * min(1.0, st["arm"] / 6) * max(0.0, 1 - st["arm"] / 24)
        pile = (g.up < heap + 0.05 * (st["piece"] % 3)) & (st["seam"] > 0.03)
        lum[pile] = np.maximum(lum[pile], tones[st["piece"]][pile] * 0.55)

    if scene == 2:  # the hole won't stay put
        lum *= 0.55
        if ear.snap:
            st["hole"] = (st["hole"] + 1) % len(st["spots"])
    rgb += lum
    rgb *= s.light

    # --- the gap, and the voice that comes out of it along the seams
    st["leak"] += (h.level * h.shine - st["leak"]) * (1 - np.exp(-f.dt / (0.05 if h.level * h.shine > st["leak"] else 0.22)))
    far, gap = st["far"][st["hole"]], st["gap"][st["hole"]]
    reach = 0.10 + 1.0 * st["leak"] * f.knob["seams"]
    tone = c["raw"] if raw else c["lamp"]
    if st["leak"] > 0.05:
        wide = 0.030 + 0.045 * st["leak"]
        # It needs a seam to run along: past the first pieces it only goes where some are down
        crack = (st["seam"] < wide) & (far < reach) & (laid[st["piece"]] | (far < 0.3) | calm)
        rgb[crack] = tone * (min(1.0, 0.35 + st["leak"]) * s.hero_light)
    if raw:
        size = f.knob["hole"] * (0.75 + 0.75 * st["swell"])
        i = st["edges"][st["spots"][st["hole"]]]
        inn = np.abs(a[i]) / (st["ragged"][i] * size)
        rgb[i[(inn < 1.22)]] = 0
        rgb[i[inn < 1]] = c["raw"] * s.hero_light
    else:
        i = np.flatnonzero(gap)
        inn = np.abs(a[i]) / st["ragged"][i]
        rgb[i] = 0
        lip = inn > 0.82
        rgb[i[lip]] = c["lamp"] * (0.45 + 0.55 * st["leak"]) * s.hero_light
        rgb[i[~lip]] = c["raw"] * (0.9 * st["leak"] * s.hero_light)
    np.clip(rgb, 0, 1, out=rgb)
