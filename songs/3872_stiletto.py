"""One stiletto heel on a black lacquer floor. A glossy cherry spike as tall as a post comes down point
first on each stab, twists on the off-beat, and picks its next spot, and every stab leaves a white star of
cracks in the bottom square. At the drop the cracks join, the floor falls away in splinters, and the heels
go on dancing over nothing. The second drop stands on its head: the heels stab up and bring down the roof.
All the while the beat runs, the club round her is a chequered dance floor of cherry tiles: they swap on each kick,
the bass fills them out, and each snare sends white cracks up the front posts.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "BVNQUET - Murder On The Dancefloor Dub", "artist": "", "bpm": 138, "seconds": 216}
SWATCHES = {"cherry": "#e00026", "gloss": "#ffb4c4", "crack": "#f4f8ff", "lacquer": "#4a0010"}
SPOTS = (0, 1, 5, 4)  # the feet of the posts, going round
STEPS = (1, 2, 1, 3, 2, 1, 3, 3)  # how far round each step goes: a dance, not a lap
SHARDS = 22


def add(rgb, tone, much, where=None):
    """Add a colour where there's any of it. ``where`` says which lights ``much`` is about."""
    lit = np.flatnonzero(much > 0.004)
    if lit.size:
        spot, much = lit if where is None else where[lit], much[lit].astype(np.float32)
        for k in range(3):
            rgb[spot, k] += tone[k] * much


def setup(cube):
    at, rng = Place(cube), cube.rng
    spikes, cracks = {}, {}
    for pivot in range(8):
        for a, bit in enumerate((4, 2, 1)):
            way, u = cube.route(pivot, pivot ^ bit)
            q = np.delete(cube.xyz[way], a, axis=1)
            q = q - (q.max(axis=0) + q.min(axis=0)) / 2
            out = np.delete(np.where(np.array([pivot & 4, pivot & 2, pivot & 1]) > 0, 1.0, -1.0), a)
            lean = (q @ out) / max(1e-6, np.abs(q @ out).max())  # 1 on the outer corner of the truss
            taper = np.where(u < 0.06, 0.0, 0.30 * (1 - lean))
            spikes[pivot, a] = way, (u + taper).astype(np.float32), u, np.arctan2(q[:, 1], q[:, 0])
            if a != 1:  # a crack jumps from one strip to the other as it runs
                piece = np.floor(u * 17 + 0.4 * rng.random()).astype(int)
                high, there = rng.random(40) < 0.5, rng.random(40) > 0.10
                strip = cube.xyz[way, 1] > np.median(cube.xyz[way, 1])
                cracks[pivot, a] = way, u, (strip == high[piece]) & there[piece], piece, rng.random(40)[piece]
    x = cube.corner_xyz
    flat = np.flatnonzero(np.abs(cube.xyz[:, 1]) > 1.05)
    fx, fz = cube.xyz[flat, 0] / 0.52 + 2.5, cube.xyz[flat, 2] / 0.52 + 2.5
    middle = np.where(np.abs(cube.xyz[flat, 0]) < np.abs(cube.xyz[flat, 2]), fx, fz) % 1.0
    climbs = []
    for foot in (5, 1, 0, 4):  # front right, front left, and the two behind
        way, u = cube.route(foot, foot | 2)
        piece = np.floor(u * 19).astype(int)
        strip = np.cos(spikes[foot, 1][3]) > 0
        climbs.append((way, u.astype(np.float32), (strip == (rng.random(40) < 0.5)[piece]) & (rng.random(40) > 0.08)[piece]))
    star = [np.flatnonzero(cube.diagonals & (at.near == k)) for k in range(8)]
    return {"hero": Hero("stab"), "score": Score(), "at": at, "spikes": spikes, "cracks": cracks, "star": star,
            "level_y": [cube.xyz[:, 1] < -0.93 * abs(x[0, 1]), cube.xyz[:, 1] > 0.93 * abs(x[0, 1])],
            "flat": flat, "tile": (np.floor(fx) + np.floor(fz) + (cube.xyz[flat, 1] > 0)).astype(int) % 2, "from": np.abs(middle - 0.5) * 2,
            "above": cube.xyz[flat, 1] > 0, "climbs": climbs, "swap": 0, "snap": 9.0, "bass": 0.0, "hand": 0,
            "legs": {}, "spot": 0, "count": 0, "turn": 0.0, "to": 0.0, "harm": np.full(8, 0.2), "hit": np.zeros(8),
            "wait": 9.0, "kick": 0.0, "whole": 1.0, "drops": 0, "rng": rng, "half": False, "dance": False,
            "sy": np.full(SHARDS, -1.0), "sv": np.zeros(SHARDS), "sp": np.zeros(SHARDS, int), "sa": np.zeros(SHARDS),
            "sl": rng.uniform(0.03, 0.09, SHARDS), "next": 0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["legs"].clear()
        st["harm"][:], st["sy"][:], st["whole"] = 0.2, -1.0, 1.0
    alive = min(1.0, 3 * f.energy)
    st["drops"] += s.drop
    storm = s.storm if s.drops else 0.0
    chorus = f.track is not None and f.track.phrase is not None and f.track.phrase.kind == "chorus"
    dancing = st["dance"] = storm > (0.2 if st["dance"] else 0.4) or bool(s.drops and st["dance"] and chorus)
    part = s.scene % 4 if dancing else -1
    roof = dancing and st["drops"] > 0 and st["drops"] % 2 == 0  # upside down: the heels stab the roof
    base = 0 if roof else 2  # what a spike hangs from: the top corners, or the bottom ones
    tip = 2 - base
    st["wait"] += beats
    st["kick"] = 1.0 if ear.beat else st["kick"] * np.exp(-beats / 0.35)

    # --- a step: the old heel lifts and the new one lands on the stab
    due = h.note and st["wait"] > (0.9 if part in (1, 2) else 1.6) or st["wait"] > 8 and ear.beat or s.drop
    landed = False
    if due and alive > 0.2:
        st["wait"], landed = 0.0, True
        st["spot"] = (st["spot"] + STEPS[st["count"] % 8]) % 4
        st["count"] += 1
        foot = SPOTS[st["spot"]]
        pair = foot ^ 4 if foot & 1 else foot ^ 5  # her other heel is always on a front post
        new = [(foot | base, 1)]
        if part in (0, 3):
            new.append((pair | base, 1))
        elif part == 1 and st["count"] % 2:  # a high kick: the spike swings out along the edge
            new = [(foot | base, 0 if st["count"] % 4 == 1 else 2), (pair | base, 1)]
        elif s.drive > 0.6:  # never alone while the beat's on
            new.append((pair | base, 1))
        for leg in st["legs"].values():
            leg[1] = 0.0
        for key in new:
            st["legs"].setdefault(key, [0.25, 1.0])[1] = 1.0
            if key[1] == 1:
                k = key[0] ^ 2
                st["hit"][k] = 1.0
                st["harm"][k] = min(0.52, st["harm"][k] + 0.022)
    # The twist comes on the off-beat, a quarter turn that stops dead
    late = (getattr(f.audio, "beat", 0.0) or 0.0) > 0.5
    if late and not st["half"]:
        st["to"] += np.pi / 2
    st["half"] = late
    spin = 1.0 if s.drive > 0.5 else 0.25
    st["to"] += beats * (0.9 if dancing else 0.0)
    st["turn"] += (st["to"] - st["turn"]) * (1 - np.exp(-beats / (0.12 if spin == 1.0 else 0.9)))
    st["hit"] *= np.exp(-beats / 0.9)

    # --- the floor (or the roof): black lacquer with one sheen, and the cracks
    if s.drop:
        st["whole"], st["harm"][:] = 0.0, 0.55
    elif not dancing or part == 3:
        if st["whole"] < 0.02:
            st["harm"][:] = 0.2
        st["whole"] = min(1.0, st["whole"] + beats / 6)
    going = s.since < 5 and dancing
    p = st["at"]
    if st["whole"] > 0.02:
        sheen = np.abs((p.around * 4 + st["turn"] / (2 * np.pi)) % 1.0 - 0.5) < 0.13
        rgb += c["lacquer"] * (st["level_y"][1 if roof else 0] * (0.10 + sheen * (0.7 + 0.6 * st["kick"] * s.drive))
                               * st["whole"] * alive * (0.45 + 0.55 * s.drive))[:, None]
    joined = float(np.clip(1 - s.togo / 12, 0, 1)) if s.togo < 90 else 0.0  # before a drop they reach for each other
    if st["whole"] > 0.02 or going:
        for foot in SPOTS:
            k = foot | tip
            reach = max(st["harm"][k], 0.53 * joined)
            for a in (0, 2):
                way, u, jag, piece, luck = st["cracks"][k, a]
                on = jag & (u < reach * (1 if going else 0.6 + 0.4 * min(1.0, 3 * st["hit"][k] + st["harm"][k])))
                power = (0.34 + 0.66 * st["hit"][k]) * st["whole"]
                if going:  # the pieces drop out one at a time
                    on = (jag | (s.since < 0.7)) & (luck > (s.since - 0.8) / 4)
                    power = 1.0
                rgb[way[on]] = np.maximum(rgb[way[on]], c["crack"] * power * alive)
    # --- the club: chequered tiles that swap on the kick, and cracks up the posts on the snare
    go = s.drive * alive * (0.60 + 0.40 * storm)
    st["bass"] += (ear.rumble - st["bass"]) * (1 - np.exp(-f.dt / (0.03 if ear.rumble > st["bass"] else 0.15)))
    st["swap"] += ear.kick
    st["snap"] += beats
    if go > 0.05:
        mine = st["tile"] == st["swap"] % 2
        gone = st["above"] if roof else ~st["above"]  # no tiles where the floor has fallen away
        there = np.where(gone, st["whole"], 1.0)
        full = np.clip((0.42 + 0.20 * storm + 0.65 * st["bass"] - st["from"]) * 12, 0, 1)
        add(rgb, c["cherry"], mine * full * there * (0.50 + 0.40 * st["kick"]) * go, st["flat"])
        if ear.snap:
            st["snap"], st["hand"] = 0.0, st["hand"] + 1
        if st["snap"] < 1.4:
            for k, (way, u, jag) in enumerate(st["climbs"]):
                if k % 2 != st["hand"] % 2:
                    continue  # one front post and one behind, then the others
                head = 1.8 * st["snap"]
                line = jag & ((1 - u if roof else u) < head)
                add(rgb, c["crack"], line * np.clip(1.4 - st["snap"], 0, 1) * 0.8 * go, way)
    for k in np.flatnonzero(st["hit"] > 0.05):
        if st["whole"] > 0.02 or going:
            rgb[st["star"][k]] = c["crack"] * st["hit"][k] * alive
    rgb *= s.light

    # --- the heel: wide at the top, one strip at the point, with a hard shine that turns
    for key, leg in list(st["legs"].items()):
        rate = 9.0 if leg[1] else (0.55 if part == 2 else 2.6)
        leg[0] = min(1.0, leg[0] + beats * rate) if leg[1] else leg[0] - beats * rate
        if leg[0] <= 0:
            del st["legs"][key]
            continue
        way, reach, u, angle = st["spikes"][key]
        length = leg[0] * 1.02
        if dancing and st["whole"] < 0.5:
            length *= 0.86  # there's nothing under it to stand on
        on = reach < length
        turned = np.cos(angle + st["turn"] * (1 if key[0] & 4 else -1) + 2.2 * u)
        shine = on & (turned > 0.72)
        bright = (0.62 + 0.38 * h.level) if leg[1] else 0.5
        body = c["cherry"] * bright * s.hero_light * alive
        rgb[way[on]] = body
        rgb[way[shine]] = c["gloss"] * (0.75 + 0.25 * h.level) * s.hero_light * alive * (1.0 if leg[1] else 0.4)

    # --- splinters: they fall down the posts, white in the dark and black across a heel
    if dancing and (ear.beat or s.drop) and part != 3:
        for _ in range(SHARDS if s.drop else 4):
            i = st["next"] = (st["next"] + 1) % SHARDS
            top = 1.0 if roof else 0.45
            st["sy"][i], st["sv"][i] = top - 0.3 * st["rng"].random() * (1 if s.drop else 0.4), 0.05
            st["sp"][i], st["sa"][i] = SPOTS[st["rng"].integers(4)], st["rng"].uniform(-np.pi, np.pi)
    st["sv"] += beats * 0.35
    st["sy"] -= beats * st["sv"]
    for i in np.flatnonzero(st["sy"] > 0):
        way, _, u, angle = st["spikes"][int(st["sp"][i]), 1]
        lo, hi = np.searchsorted(u, (st["sy"][i] - st["sl"][i], st["sy"][i] + st["sl"][i]))
        near = way[lo:hi][np.cos(angle[lo:hi] - st["sa"][i]) > 0.1]
        if len(near):
            lit = rgb[near].max(axis=1) > 0.3
            rgb[near] = np.where(lit[:, None], 0.0, c["crack"] * 0.8 * storm * alive)
