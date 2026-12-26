"""Two pile drivers sinking bridge piers. On the front posts a small pale hammer lands a hair before the big
one, ker-thunk, and each blow knocks a striped cobalt pile deeper and sends a hot shock down it and out along
the river bed. A crane trolley on the top rail runs to every stab. At the drop all four posts take the double
hit and the deck slides across on top, slab by slab; then traffic crosses it, then the deck is jacked up the
piers. The second drop builds from both banks at once and the hammers swap sides.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Flam Mode", "artist": "Wolfgang Gartner", "bpm": 128.0, "seconds": 513}
SWATCHES = {"cobalt": "#0a2cff", "concrete": "#ffe9cf", "hazard": "#ff6a00", "river": "#00505e", "tail": "#ff0a10"}
FLAM = 0.15          # how far ahead of the big hammer the small one lands, in beats
POSTS = ((-1, 1), (1, 1), (1, -1), (-1, -1))   # front left, front right, back right, back left


def cut(d, soft=0.03):
    return np.clip(0.5 - d / (2 * soft), 0, 1)


def setup(cube):
    p = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (p.x, p.y, p.z))
    posts = []
    for px, pz in POSTS:
        here = np.flatnonzero((x * px > 0.7) & (z * pz > 0.7))
        bed = np.flatnonzero((y < -0.75) & ((z * pz > 0.7) | (x * px > 0.7)))
        posts.append({"col": here, "y": y[here], "bed": bed,
                      "far": np.abs(x[bed] - px) + np.abs(z[bed] - pz)})
    brace = np.zeros(cube.n, np.float32)
    brace[np.flatnonzero(cube.diagonals)] = 1.0
    return {"hero": Hero("stab", 300, 2000), "score": Score(), "x": x, "y": y, "z": z, "posts": posts,
            "front": (z > 0.7).astype(np.float32), "top": (y > 0.8).astype(np.float32), "brace": brace,
            "pillar": ((np.abs(x) > 0.7) & (np.abs(z) > 0.7)).astype(np.float32),
            "tops": np.array([0.6, 0.0, 0.6, 0.0]), "blows": 0, "trolley": 0.0, "flow": 0.0, "low": np.flatnonzero(y < -0.4), "hit": 9.0, "was": 0.0}


def lifted(p):
    """How high a hammer hangs over the pile at this point of its beat: hauled up, then let go."""
    if p < 0.62:
        u = p / 0.62
        return u * u * (3 - 2 * u)
    return 1 - ((p - 0.62) / 0.38) ** 2


def render(f, rgb):
    st, c, a = f.state, f.colour, f.audio
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, x, y, z = s.ear, st["x"], st["y"], st["z"]
    way = 0 if f.freeze else -1 if f.reverse else 1
    beats = f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    drive, storm = s.drive, s.storm
    calm = (1 - drive) * alive
    second = s.drops >= 2 and s.drops % 2 == 0
    if f.discontinuity:
        st["blows"], st["hit"] = 0, 9.0
    st["hit"] += beats
    if ear.beat:
        st["hit"] = 0.0
        if drive > 0.4:
            st["blows"] += 1
    phase = a.beat % 1.0 if a.beat_confidence > 0.4 else min(0.99, st["hit"])
    twice = storm > 0.5 and s.scene % 4 == 1        # double time while the traffic runs
    st["flow"] += way * beats * 0.25

    # colours are mixed at the end: cobalt, concrete, hazard, river, tail
    ink = np.zeros((f.cube.n, 5), np.float32)

    # --- the river: slaps up the piers with the bass -------------------------------------------------
    level = -0.86 + 0.22 * ear.rumble * drive + calm * min(0.75, 0.10 + 0.012 * s.calm)
    wet = st["low"] if calm < 0.05 else slice(None)
    wx, wz = x[wet], z[wet]
    wave = 0.07 * np.sin(5 * wx + 6.28 * st["flow"]) + 0.05 * np.sin(4 * wz - 9 * st["flow"])
    depth = y[wet] - level - wave
    chop = (1.7 * wx + 1.1 * wz - 2 * st["flow"]) % 1.0 < 0.34 + 0.5 * calm     # broken water, running past
    ink[wet, 3] += cut(depth, 0.03) * chop * (1 - 0.8 * st["brace"][wet] * drive) * (0.45 + 0.35 * calm + 0.45 * ear.rumble)
    ink[wet, 0] += cut(np.abs(depth) - 0.045, 0.02) * calm * 0.9

    # --- the piles and their hammers ------------------------------------------------------------------
    act = 3 if s.drops else min(3, s.opened // 32)
    flash = storm if s.drops else 0.0
    for k, post in enumerate(st["posts"]):
        lead = 0.0
        big = (k % 2 == 1) != second
        step = (st["blows"] + (0 if big else 8)) % 16
        want = 0.62 - 1.15 * step / 15
        now = st["tops"][k]
        slow = 0.05 if want < now else 0.6           # knocked down at once, a new pile hauled up in a beat
        st["tops"][k] = now = now + (want - now) * (1 - np.exp(-beats / slow))
        power = drive * (1.0 if k < 2 else 0.35 + 0.65 * flash if act >= 1 else 0.0)
        p = phase if big else (phase + FLAM) % 1.0
        if twice:
            p = 2 * p % 1.0
        yy = post["y"]
        under = now - yy
        ring = np.where((under + 9) % 0.36 < 0.19, 1.0, 0.0)
        shake = 1 + 0.9 * np.exp(-p / 0.12)
        idx = post["col"]
        still = calm * (0.55 if k < 2 else 0.25)
        ink[idx, 0] += cut(-under, 0.02) * ring * (0.62 * power * shake + still)
        size = 0.40 if big else 0.16
        gap = 0.62 * lifted(p) * power + calm * (0.7 + 0.12 * np.sin(1.57 * s.calm * 0.5 + 2 * k))
        head = yy - now - gap
        block = cut(np.abs(head - size / 2 - 0.03) - size / 2, 0.02)
        ink[idx, 1] += block * (power * (0.85 + 0.4 * np.exp(-p / 0.1)) + 0.7 * still)
        # the shock goes down the pile and on along the river bed
        run = p * 5.5
        fade = np.exp(-p / 0.45) * power
        width = 0.24 if big else 0.12
        shock = cut(np.abs(under - run) - width, 0.03) * (yy < now + 0.06) * min(1.0, 1.3 * fade)
        ink[idx, 0] *= 1 - shock
        ink[idx, 2] += shock * 1.4
        gone = now + 1 + post["far"]
        ink[post["bed"], 2] += cut(np.abs(gone - run) - width * 1.4, 0.04) * fade * 1.3

    # --- the snare lights the cross-bracing --------------------------------------------------------------
    ink[:, 1] += st["brace"] * (st["front"] * 0.7 + 0.3) * ear.crack * drive * 0.75

    # --- the deck ------------------------------------------------------------------------------------------
    top = st["top"]
    before = drive * (1 - flash) * (act >= 2)
    if before > 0.01:                                # before the drop only its outline, a plank a beat
        plank = np.floor((x + 1) * 3.999)
        ink[:, 1] += top * (np.abs(plank - st["blows"] % 8) < 0.5) * before * (0.35 + 0.45 * ear.thump)
    if flash > 0.02:
        scene = s.scene % 4
        reach = -1.25 + 2.6 * min(1.0, s.since / 8)
        place = 1 - 2 * np.abs(x) if second else x
        slab = (place - reach) % 0.52 < 0.40
        deck = top
        if scene == 2 or scene == 3 and second:      # jacked up the piers, a notch a beat
            notch = np.abs((ear.beats % 16) - 8) / 8
            lift = -0.7 + 1.6 * notch
            st["was"] += (lift - st["was"]) * (1 - np.exp(-beats / 0.08))
            deck = np.maximum(top * 0.25, cut(np.abs(y - st["was"]) - 0.13, 0.03) * st["pillar"])
            slab = np.ones_like(slab)
        built = deck * cut(place - reach, 0.03) * slab
        ink[:, 1] += built * flash * (0.60 + 0.45 * ear.thump)
        ink[:, 2] += deck * cut(np.abs(place - reach) - 0.12, 0.03) * flash * 1.5
        if scene in (1, 3):                          # traffic: lamps one way in front, tail lights behind
            go = st["flow"] * 2.6
            car = cut(np.abs((x - go) % 0.8 - 0.4) - 0.11, 0.02)
            back = cut(np.abs((x + go) % 0.8 - 0.4) - 0.11, 0.02)
            ink[:, 1] *= 1 - 0.75 * top
            ink[:, 1] += top * st["front"] * car * flash * 1.3
            ink[:, 4] += np.maximum(top * (z < -0.7), (y < -0.8) * st["front"]) * back * flash * 1.2

    ink *= (1 - 0.25 * h.shine * (1 - drive * 0.6)) * s.light

    # --- the crane trolley: runs to the pitch of each stab, and its load drops when it's let go ----------------
    if h.note:
        st["trolley"] = float(np.clip(1.7 * h.pitch - 0.85, -0.8, 0.8))
        if s.opened % 2:
            st["trolley"] *= -1
    wide = 0.14 + 0.20 * h.level
    rail = np.maximum(top * (0.45 + 0.55 * st["front"]), (y < -0.8) * st["front"] * calm)
    here = cut(np.abs(x - st["trolley"]) - wide, 0.02) * rail
    glow = h.level * alive * s.hero_light
    ink[:, :2] *= (1 - 0.9 * here * min(1, glow))[:, None]
    ink[:, 2] += here * glow * 1.5
    rgb += ink @ np.stack([c["cobalt"], c["concrete"], c["hazard"], c["river"], c["tail"]])
