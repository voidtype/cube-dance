"""A stone flower. Milk-white selenite blades jerk out of the bottom front corner, each at a wrong angle, split down
the middle into a lit and a shaded facet, with peach burning at the tips. Every kick shoves another blade out, every
snare cracks one across, and the lead slides a satin sheen up them all. Before a drop the blades shrink back to slivers.
On the drop the longest blade snaps: its broken end skids along the floor and up the far post, and where it lands a
second flower bursts, while the stump sprouts everything it has. The next drop breaks the other way, from the other corners.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Florn", "artist": "Culprate", "bpm": 160.0, "seconds": 242}
SWATCHES = {"milk": "#f4ecdc", "shade": "#4a3fa0", "peach": "#ff5a1e", "root": "#4a1430", "sheen": "#fffaf0"}

# angle up from the floor, lean away from the crowd, half width, half depth, full length
BLADES = [(7, 3, .30, .42, 3.0), (80, 4, .31, .42, 2.9), (24, 8, .27, .50, 3.3), (62, 10, .28, .5, 3.4),
          (43, 5, .34, .45, 3.7), (12, 62, .30, .46, 2.9), (70, 48, .28, .46, 3.2), (33, 36, .30, .5, 3.9)]
EACH = len(BLADES)


def setup(cube):
    xyz = np.asarray(cube.xyz, np.float32)
    half = float(np.abs(cube.corner_xyz).max())
    # Two pairs of front corners. In each pair the first is the stump, the second is where the broken end lands.
    roots = [(-1, -1), (1, 1), (1, -1), (-1, 1)]
    blades = []
    for sx, sy in roots:
        p = (xyz - np.array([sx * half, sy * half, half], np.float32)) * np.array([-sx, -sy, -1], np.float32)
        for k, (up, lean, wide, deep, full) in enumerate(BLADES):
            a, b = np.radians(up), np.radians(lean)
            u = np.array([np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)])
            w = np.array([-np.cos(a) * np.sin(b), -np.sin(a) * np.sin(b), np.cos(b)])
            v = np.cross(w, u)
            along, side, off = (p @ q.astype(np.float32) for q in (u, v, w))
            idx = np.flatnonzero((along > -.25) & (along < full) & (np.abs(side) < wide) & (np.abs(off) < deep))
            fibre = .88 + .12 * np.sign(np.sin(side[idx] * 60 + k))
            facet = (side[idx] > .04 * (k % 3 - 1))
            blades.append((idx, along[idx].astype(np.float32), np.abs(side[idx]).astype(np.float32) / wide,
                           facet, fibre.astype(np.float32), full))
    # The way the broken end skids: along the floor, then up the far post, for each side
    front = xyz[:, 2] > half - .38
    skid = []
    for sx in (-1, 1):
        far = -sx * xyz[:, 0]
        floor = front & (xyz[:, 1] < -half + .3)
        post = front & (far > half - .3) & ~floor
        way = np.full(cube.n, -99., np.float32)
        way[floor] = far[floor] + half
        way[post] = 2 * half + xyz[post, 1] + half
        skid.append(way)
    n = len(blades)
    return {"hero": Hero("lead", 300, 900), "score": Score(), "at": Place(cube), "blades": blades, "skid": skid,
            "len": np.zeros(n), "goal": np.zeros(n), "glow": np.zeros(n), "crack": np.full(n, 9.), "next": [0, 0],
            "sheen": 9.0, "side": 0, "slip": 0.0, "size": 1.0, "idle": 0.0, "last": 0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, s = st["hero"], st["score"]
    s.follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["len"][:] = st["goal"][:] = st["glow"][:] = 0
        st["crack"][:] = st["sheen"] = 9.0
    length, goal, glow, crack = st["len"], st["goal"], st["glow"], st["crack"]
    st["idle"] += beats
    st["sheen"] += beats
    crack += beats
    glow *= np.exp(-beats / .8)

    if s.drop:
        st["side"] = (s.drops - 1) % 2
        goal[:] = 0
        a = st["side"] * 2 * EACH
        goal[a:a + 2] = .45   # only the stump is left while the broken end flies
        glow[a:a + 2] = 1.2
        st["last"] = 0
    base = st["side"] * 2 * EACH
    landed = s.since > 1.5
    if landed and not st["last"] and s.drops:   # the broken end arrives, and the second flower bursts
        st["last"] = 1
        goal[base:base + 2 * EACH] = 1
        glow[base:base + 2 * EACH] = 1.3
    busy = s.drive
    early = s.opened < 32 and not s.drops   # the opening is one corner and two blades
    keep = (2, 0) if early else (3 + int(round(3 * busy)), int(round(5 * busy)))   # how many blades each corner holds
    if s.since > 24 or not s.drops:
        shove = ear.kick or (st["idle"] > (1 if busy > .5 else 4) and (ear.beat or h.note))
        if shove and f.energy > .04:
            st["idle"] = 0.0
            for flower in (0, 1):
                if not keep[flower]:
                    continue
                k = st["next"][flower]
                i = base + flower * EACH + k
                if goal[i] < .95:   # out it comes, in two or three jerks
                    goal[i] = min(1.0, goal[i] + (.6 if busy > .5 else .34))
                else:
                    st["next"][flower] = k = (k + 1) % EACH
                    i = base + flower * EACH + k
                    goal[i] = .5
                glow[i] = 1.2
                old = base + flower * EACH + (k - keep[flower]) % EACH
                if keep[flower] < EACH:
                    goal[old] = 0
    elif landed and (ear.kick or ear.beat):
        for flower in (0, 1):   # just after a drop everything stays out, and each hit lights every third blade
            k = st["next"][flower] = (st["next"][flower] + 1) % EACH
            for j in (k, (k + 3) % EACH, (k + 6) % EACH):
                glow[base + flower * EACH + j] = 1.2
    if not keep[1] and s.since > 24:
        goal[base + EACH:base + 2 * EACH] = 0
    if ear.snap:
        for flower in (0, 1):
            out = [i for i in range(base + flower * EACH, base + (flower + 1) * EACH) if length[i] > .5]
            if out:
                i = out[(ear.beats * 5 + flower) % len(out)]
                crack[i], glow[i] = 0.0, 1.0
    if h.note and st["sheen"] > .5:
        st["sheen"] = 0.0
    build = np.clip(s.togo / 8, 0, 1) if s.togo < 8 else 1.0
    st["size"] += ((.22 + .78 * build) - st["size"]) * (1 - np.exp(-beats / (.08 if s.since < 2 else .5)))
    size = st["size"]
    length += (goal - length) * (1 - np.exp(-beats / .10))
    others = np.ones(len(length), bool)
    others[base:base + 2 * EACH] = False
    goal[others] = 0

    wide = size * (1.0 if busy > .5 or s.since < 24 else .85)
    swell = .30 + .38 * ear.rumble * busy + .15 * h.level
    pulse = st["sheen"] * 2.6
    for i in np.flatnonzero(length > .03):
        idx, along, side, facet, fibre, full = st["blades"][i]
        reach = length[i] * full * (.35 + .65 * size)
        point = np.minimum(1, (reach - along) / .45) * wide   # cut to a point
        on = side < point
        if crack[i] < 3:   # split across, and the split closes slowly
            on &= np.abs(along - reach * .55 - .5 * (side - .5)) > .16 * np.exp(-crack[i])
        if not on.any():
            continue
        along, facet, fibre, idx = along[on], facet[on], fibre[on], idx[on]
        tip = np.clip(1.25 - (reach - along) / 1.0, 0, 1)[:, None]
        fresh = min(1.0, .1 + glow[i] * 1.1)   # a new blade is milk, an old one goes the blue of deep stone
        body = np.where(facet[:, None], c["shade"] + (c["milk"] - c["shade"]) * fresh, c["shade"])
        body = body + (c["root"] - body) * np.clip(.7 - along / .6, 0, .7)[:, None]
        body = body + (c["peach"] - body) * tip ** .7
        lum = (swell + .75 * min(1.1, glow[i])) * fibre
        lum = lum + (.7 * h.shine + .3) * np.clip(1 - np.abs(along - pulse) / .22, 0, 1) * (st["sheen"] < 2)
        rgb[idx] = np.maximum(rgb[idx], body * lum[:, None])
    rgb *= s.light

    if s.drops and s.since < 2.2:   # the broken end of the longest blade
        way = st["skid"][st["side"]]
        head = 1.3 + 4.2 * min(1.0, s.since / 1.5)
        gone = np.clip((2.2 - s.since) / .5, 0, 1)
        shard = ((way > head - 1.3) & (way < head)) * gone
        dust = np.clip(1 - (head - way) / 2.4, 0, 1) * (way < head - 1.3) * (way > 0) * .5 * gone
        rgb *= (1 - shard)[:, None]
        rgb += shard[:, None] * c["sheen"] + dust[:, None] * c["peach"]
