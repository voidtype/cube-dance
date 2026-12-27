"""A spy takes off a rubber face. A dull putty skin of scales covers the frame, tight on its outside
strips, and one lower corner has been picked loose. It peels back across the cube over eight bars,
and long sticky strings stretch between the lip of the skin and the wet jade underneath until each
one thins in the middle and snaps.

The voice does the pulling: every note tugs the lip, which gives and springs back, bright. Every eight bars the
last string goes and the empty skin flops to the floor. When the weight of the song comes back, the whole
frame blinks black for half a beat and then one seam rips open: a post with a roof edge and a floor edge, solid and
white hot, with scraps of the old skin thrown away from it on both sides, beat after beat. The next
time it's another corner with the colours swapped. In the breakdown the peel stops half way and shivers.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Shed My Skin", "artist": "Eelke Kleijn/Therese", "bpm": 120.0, "seconds": 188}
SWATCHES = {"putty": "#c99a78", "jade": "#00c878", "plum": "#8a1fd0", "blood": "#e0203a", "wet": "#d8ffe8"}
FACES = ("putty", "jade", "plum", "jade", "blood", "jade")
PICKED = (5, 2, 1, 6, 4, 3)                 # the corner each face is picked loose from
SEAMS = ((1, 1, 0), (1, -1, 0), (-1, -1, 0), (-1, 1, 0), (1, -1, 2))   # the post (x, z) that rips open, and which way its roof runs


def setup(cube):
    xyz = np.asarray(cube.xyz, np.float32)
    at = Place(cube)
    size = np.sort(np.abs(xyz), axis=1)
    outside = size[:, 1] > 1.25             # the strips on the very corner of each edge: the skin
    away = [np.clip(np.abs(xyz - k).sum(axis=1) / 2.6, 0, 3.1).astype(np.float32) for k in np.asarray(cube.corner_xyz)]
    runs = len(cube.runs)
    # How far every light is from each seam: up one post, along the roof one way and the floor the other
    half, seams = float(np.abs(cube.corner_xyz).max()), []
    for x, z, way in SEAMS:
        post = np.hypot(xyz[:, 0] - x * half, xyz[:, 2] - z * half)
        roof = np.hypot(xyz[:, 1] - half, xyz[:, way] - (x, 0, z)[way] * half)
        floor = np.hypot(xyz[:, 1] + half, xyz[:, 2 - way] - (z, 0, x)[way] * half)
        seams.append(np.minimum(np.minimum(post, roof), floor).astype(np.float32))
    along = np.abs(xyz).argmin(axis=1)
    here = np.take_along_axis(xyz, along[:, None], 1)[:, 0]
    return {"hero": Hero("voice", 300, 1200), "score": Score(), "at": at, "outside": outside, "away": away, "here": here,
            "stuck": (cube.rng.random(runs) * 2.6)[at.run].astype(np.float32), "gives": (0.35 + 0.7 * cube.rng.random(runs))[at.run].astype(np.float32),
            "has": (cube.rng.random(runs) < 0.45)[at.run] & ~outside, "face": 0, "count": 0, "lip": 0.25, "tug": 9.0, "pull": 0.0,
            "flop": 99.0, "clock": 0.0, "slide": 0.0, "thump": 0.0, "height": (xyz[:, 1] + 1.35) / 2.7,
            "floor": xyz[:, 1] < -1.0, "xyz": xyz,
            "seams": seams, "ragged": (0.45 * cube.rng.random(runs))[at.run].astype(np.float32),
            "rip": 99.0, "rips": 0, "thin": 0.0, "section": None}


def landed(f, st, s, beats):
    """0 nothing, 1 a new section, 2 the weight of the song comes back with it."""
    ear, song = s.ear, f.track if f.track and f.track.phrases else None
    here = song.phrase if song else None
    fresh = here is not None and st["section"] is not None and here.time != st["section"]
    st["section"] = here.time if here is not None else None
    hit = 0
    if song:
        if fresh and here.kind != "down" and song.elapsed - here.time < 0.4 and f.energy > 0.15:
            hit = 2 if st["thin"] > 2.5 else 1
        if s.drop and here is not None:       # after the last section it's only the song ending
            hit = 2
    elif s.drop or ear.drop and st["thin"] > 2.5:
        hit = 2
    st["thin"] = st["thin"] + beats if ear.drive < 0.6 else max(0.0, st["thin"] - 2 * beats)
    return hit


def add(rgb, tint, amount, where=None):
    """Add light only where there is some: most of the cube is dark."""
    lit = np.flatnonzero(amount > 0.004)
    at = lit if where is None else where[lit]
    rgb[at] += tint * amount[lit].astype(np.float32)[:, None]


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st.update(count=0, lip=0.25, flop=99.0, tug=9.0, rip=99.0, thin=0.0, section=None)
    alive = min(1.0, 3 * f.energy)
    calm = s.drive < 0.5
    st["clock"] += beats
    st["slide"] += beats * (0.10 + 0.25 * s.drive)
    st["thump"] = 1.0 if ear.beat else st["thump"] * np.exp(-beats / 0.4)
    if ear.beat and not calm:
        st["count"] += 1
    hit = landed(f, st, s, beats)
    ahead = f.track.next_phrase_in if f.track else None
    soon = ahead / s.span if ahead is not None else 99.0
    if hit == 2 and st["rip"] < 2:           # heard twice
        hit = 0
    st["rip"] += beats
    if hit == 2:
        st["rip"], st["rips"] = 0.0, st["rips"] + 1
        if f.track and f.track.phrase:       # the deck knows how far in this is, so a jump in the song keeps the order
            st["rips"] = max(1, f.track.phrases.index(f.track.phrase))
    if hit and st["flop"] > 2 or hit == 2 or st["count"] >= 32 and soon > 4:   # the last string: this face is off
        st["count"], st["flop"], st["lip"] = 0, 0.0, 0.0
        st["face"] = (st["face"] + 1) % len(FACES)
    st["flop"] += beats
    k = st["face"]
    old, skin, under = c[FACES[k - 1]], c[FACES[k]], c[FACES[(k + 1) % len(FACES)]]
    d = st["away"][PICKED[k]]

    # --- the pull --------------------------------------------------------------------------------------
    if h.note:
        st["tug"], st["pull"] = 0.0, 0.10 + 0.12 * h.level
    st["tug"] += beats
    spring = st["pull"] * np.exp(-st["tug"] / 0.5) * np.cos(st["tug"] * 7)
    n = 15 if calm and s.calm > 4 else st["count"]
    goal = 0.22 if n < 6 else 0.22 + 2.63 * min(1.0, (n - 5) / 25) ** 0.9
    st["lip"] += (goal - st["lip"]) * (1 - np.exp(-beats / 0.5))
    lip = st["lip"] + spring + (0.03 * np.sin(st["clock"] * 9) if calm else 0.0)
    on = np.clip((d - lip) * 30, 0, 1)       # still covered

    # --- the skin that is still on: rows of dull scales ----------------------------------------------------
    scale = (st["here"] * 7.0 + 40) % 1.0
    scales = (scale < 0.62) * (0.45 + 0.55 * scale)
    settle = np.clip((st["flop"] - 0.6) / 1.5, 0, 1) * np.clip((st["rip"] - 7) / 3, 0, 1)
    add(rgb, skin, (scales * st["outside"] * on * (0.42 + 0.14 * st["thump"] * s.drive) * alive * settle))
    edge = np.clip((0.10 - np.abs(d - lip - 0.06)) * 25, 0, 1)
    add(rgb, skin, (edge * (0.55 + 0.6 * h.shine) * alive * settle))
    # the skin is dragged into folds behind the lip when it is pulled
    fold = np.clip(1 - (d - lip) / 0.8, 0, 1) * (d > lip) * ((d * 5 - 2 * spring) % 1.0 < 0.35)
    add(rgb, skin, (fold * h.shine * 0.55 * alive * settle))

    # --- what is underneath, wet -----------------------------------------------------------------------------
    off = 1 - on
    gleam = (st["height"] * 1.5 + 0.35 * st["at"].lane + st["slide"]) % 1.0
    wet = np.clip(1 - gleam / 0.30, 0, 1) ** 1.5
    drop = np.clip((0.035 - gleam) * 80, 0, 1)
    body = ~st["outside"] * off * alive * s.light
    add(rgb, under, (body * (0.07 + wet * (0.55 + 0.35 * st["thump"] * s.drive))))
    add(rgb, c["wet"], (body * drop * 0.7))

    # --- the strings: stuck at one end, pulled at the other, thinnest in the middle ------------------------------
    start, gives = st["stuck"], st["gives"]
    long = lip - start
    broke = np.clip((long - gives) / 0.30, 0, 1)
    half = np.maximum(long * 0.5, 1e-3)
    middle = np.abs(d - start - half) / half                      # 0 in the middle, 1 at either end
    string = st["has"] * (middle < 1) * (long > 0.03) * (middle >= broke) * (broke < 1)
    if string.any():
        thin = 0.30 + 0.70 * middle ** 2
        pluck = 1 + 0.5 * np.exp(-st["tug"] / 0.4)
        rgb *= (1 - 0.8 * string)[:, None]
        pale = skin * 0.65 + 0.35
        add(rgb, pale, (string * thin * pluck * 0.75 * alive))

    # --- the empty skin flops to the floor ---------------------------------------------------------------------------
    t = st["flop"]
    if t < 10 and st["rip"] > 10:
        fall = 1.12 - 1.2 * min(1.0, t / 1.1) ** 2
        y = st["height"]
        if t < 1.1:
            sheet = np.clip((0.17 - np.abs(y - fall)) * 14, 0, 1)
            trail = np.clip(1 - (y - fall) / 0.55, 0, 1) * (y > fall) * (scale < 0.4)
            add(rgb, old, (np.maximum(sheet, 0.7 * trail) * 1.1))
        else:
            heap = st["floor"] * np.clip((2.2 * (t - 1.0) - np.abs(st["here"]) * 0.3), 0, 1) * (scale < 0.75)
            add(rgb, old, (heap * 0.75 * np.clip((10 - t) / 5, 0, 1) * alive))
        # the new face has a seam: it runs up from the next picked corner and over the top
        run = np.clip((t - 1.0) * 0.9, 0, 3.2)
        far = np.abs(st["xyz"] - np.asarray(f.cube.corner_xyz[PICKED[k]]))
        line = (np.sort(far, axis=1)[:, 1] < 0.09) & (d < run)
        add(rgb, c["wet"], (line * np.clip((10 - t) / 4, 0, 1) * (t > 1.0) * (0.55 + 0.35 * st["thump"]) * alive))
    rgb *= max(s.light, 0.6 * s.hero_light)

    # --- the weight comes back: one seam rips open and the old skin flies off it -----------------------------------------
    r = st["rip"]
    if r < 10:
        rgb *= np.clip((r - 5) / 4, 0, 1)
        turn = st["rips"] - 1
        d = st["seams"][turn % 5]
        hot, scrap = (c["jade"], c["blood"]) if (turn + turn // 7) % 2 == 0 else (c["blood"], c["jade"])
        white = max(np.exp(-r / 0.8), 0.55 * st["thump"])
        glow = (0.72 + 0.28 * st["thump"]) * np.clip((10 - r) / 4, 0, 1)
        seam = np.flatnonzero(d < 0.36)
        rgb[seam] = np.maximum(rgb[seam], (hot * (1 - 0.75 * white) + 0.75 * white) * 1.15 * glow)
        away = d - 0.36 + st["ragged"]
        for k in range(4):                    # thrown off again every other beat, weaker each time
            t = r - 2 * k
            if 0 <= t < 2:
                front = 0.35 + 2.9 * (1 - np.exp(-t / 0.7))
                torn = (d >= 0.36) & (away < front) & (away > front - 0.75 + 0.2 * t)
                add(rgb, scrap, torn * (1.1 * (1 - t / 2) ** 0.6 * (1 - 0.18 * k)))
    if soon < 0.5 and f.track.next_phrase and f.track.next_phrase.kind != "down":
        rgb *= 0.0                            # half a beat of nothing first
