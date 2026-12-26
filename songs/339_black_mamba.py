"""A black mamba wound round one post. You never see the snake, only an oily olive glint sliding along its scales
each time the bass speaks. A small warm mouse scuttles round the floor on the kicks. When the beat drops away the
coils loosen and slide, and a split pink tongue flicks out along the two top rails that meet above it.

The drop is a strike: the whole body whips across the diagonal along three edges, two white fangs close on the far
corner, and every edge of the frame, lit like living green skin, starts to die from the bite: grey blight creeps out
in blotches and leaves it black. The snake climbs, tastes the air, and strikes back the other way. When the frame is
dead only the snake is left, striking twice as often. Then it winds itself round the whole cube and squeezes on
the kick. Later drops begin with the squeeze."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Blight Mamba", "artist": "Royalston", "bpm": 172, "seconds": 231}
SWATCHES = {"olive": "#8fa000", "oil": "#00a878", "tongue": "#ff2f7d", "fang": "#f4ffe0", "blight": "#8088a0",
            "mouse": "#ff8a3c"}
ORDERS = ((4, 1, 2), (1, 2, 4), (2, 4, 1), (1, 4, 2))


def setup(cube):
    xyz = np.array(cube.xyz, np.float32)
    x, y, z = xyz.T
    at = Place(cube)
    corners = np.asarray(cube.corner_xyz, np.float32)
    # steps along the frame from each corner that gets bitten, 1 is an edge
    walk = {k: (np.abs(xyz - corners[k] * 1.03).sum(axis=1) / 2.7).astype(np.float32) for k in (0, 5)}
    blotch = cube.rng.random(cube.n // 9 + 1)[np.arange(cube.n) // 9].astype(np.float32)
    coils = {}
    for sign in (1, -1):  # the two posts the snake uses, and the way round each of them
        cx, cz = 1.15 * sign, 1.15 * sign
        idx = np.flatnonzero((np.abs(x - cx) < 0.24) & (np.abs(z - cz) < 0.24))
        turn = np.arctan2(z[idx] - cz, x[idx] - cx) / 6.2832
        coils[sign] = (idx, turn.astype(np.float32), (y[idx] / 2.66 + 0.5).astype(np.float32))
    paths = {}
    for start in (7, 2):
        for n, order in enumerate(ORDERS):
            here, legs = start, []
            for leg, flip in enumerate(order):
                idx, along = cube.route(here, here ^ flip)
                legs.append((idx, (along + leg).astype(np.float32)))
                here ^= flip
            paths[start, n] = legs
    tongues = {k: [cube.route(k, k ^ 4), cube.route(k, k ^ 1)] for k in (7, 2)}
    big = np.maximum(np.abs(x), np.abs(z))
    side = np.where(np.abs(x) >= np.abs(z), np.where(x > 0, 0, 2), np.where(z > 0, 1, 3))
    slant = np.select([side == 0, side == 1, side == 2], [z, -x, -z], x) / big
    u = ((side + slant / 2) % 4).astype(np.float32)
    return {"hero": Hero("bass"), "score": Score(), "at": at, "y": at.up.astype(np.float32), "u": u, "walk": walk,
            "blotch": blotch, "coils": coils, "paths": paths, "tongues": tongues, "floor": np.flatnonzero(at.up < 0.15),
            "glints": [], "clock": 0.0, "slack": 0.0, "slide": 0.0, "mouse": 0.0, "goal": 0.0, "lick": 9.0,
            "squeeze": 0.0}


def ramp(v):
    return np.clip(v, 0, 1)


def flick(rgb, legs, age, pink, light):
    """Both tips of the tongue shoot out along two edges, quiver and go back in. ``age`` in beats."""
    if 0 <= age < 1.5:
        out = 0.85 * np.sin(np.pi * age / 1.5) ** 0.5 + 0.05 * np.sin(age * 25)
        for idx, along in legs:
            rgb[idx] += (ramp((out - along) * 30) * light)[:, None] * pink


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, y, u = s.ear, st["y"], st["u"]
    beats = f.dt / s.span
    if f.discontinuity:
        st["glints"] = []
    st["clock"] += beats
    now = st["clock"]
    raging = s.storm > 0.5 and s.drops > 0
    scene = (s.scene + (2 if s.drops % 2 == 0 else 0)) % 3 if raging else -1
    calm = float(ramp((s.calm - 3) / 6))
    st["slack"] += (calm - st["slack"]) * (1 - np.exp(-beats / 4))
    st["slide"] += beats * (0.03 + 0.10 * st["slack"] + 0.10 * h.level)
    st["squeeze"] = 1.0 if ear.beat else st["squeeze"] * np.exp(-beats / 0.45)
    if h.note and len(st["glints"]) < 5:
        st["glints"].append(0.0)
    st["glints"] = [g + beats * 0.75 for g in st["glints"] if g < 1.25]

    # where the strike is: it comes every eight beats, then every four
    gap = 4.0 if scene == 1 else 8.0
    turn, age = int(s.since // gap), s.since % gap
    start = 7 if turn % 2 == 0 else 2      # the top of the post it left
    bitten = 0 if turn % 2 == 0 else 5     # the bottom of the post it hit

    # --- the living skin of the frame, and the blight that kills it
    if scene == 0:
        begun = s.since - 32 * s.scene
        front = 3.4 * ramp((begun - 1.0) / 26)
        far = np.minimum(st["walk"][0], st["walk"][5] + 1.05)
        sick = front * 1.25 - far - 0.55 * st["blotch"] if front > 0 else np.full(len(y), -1.0)
        scales = (st["walk"][0] * 7 - 0.5 * now - 1.5 * y) % 1.0
        skin = ramp((0.62 - scales) * 12) * (0.42 + 0.35 * ear.rumble + 0.4 * st["squeeze"])
        wake = ramp(((begun - 0.4) * 5.0 - st["walk"][0]) * 6)
        rgb += (skin * wake * (sick < 0) * ramp(-sick * 8 + 0.4))[:, None] * (
            c["olive"] + (c["oil"] - c["olive"]) * ramp(1.2 * np.sin(4 * y + 2.5 * u + 0.4 * now))[:, None])
        fresh = (sick >= 0) * ramp(1 - sick / 0.42)
        rgb += (fresh * (0.35 + 0.4 * ear.crack))[:, None] * c["blight"]
    elif scene == 1:
        # nothing left alive: a few flakes of ash
        ash = (st["blotch"] + 0.035 * now) % 1.0
        rgb += ((ash < 0.10) * 0.55)[:, None] * c["blight"]
    elif scene == 2:
        # wound round the whole cube, squeezing
        tight = 2.2 + 0.25 * st["squeeze"]
        coil = (u / 4 + tight * (y - 0.5) - 0.045 * now) % 1.0
        width = 0.46 - 0.12 * st["squeeze"]
        body = ramp((width - coil) * 22) * ramp(coil * 40)
        glint = (u / 4 * 3 + 5 * y - 0.45 * now) % 1.0
        scales = ((u * 6 + 14 * y) % 1.0 < 0.82)
        rgb += (body * scales * (0.62 + 0.5 * h.level))[:, None] * c["olive"]
        rgb += (body * ramp((0.22 - glint) * 14) * (0.7 + 0.5 * h.level))[:, None] * c["oil"]
        spine = np.abs(coil - width * 0.5)
        rgb += (ramp((0.05 - spine) * 60) * st["squeeze"] * 0.9)[:, None] * c["fang"]

    # --- the mouse
    if not raging:
        if ear.kick:
            st["goal"] += 0.24 if ear.beats % 8 else -0.5
        st["mouse"] += (st["goal"] - st["mouse"]) * (1 - np.exp(-beats / 0.18))
        k = st["floor"]
        d = np.abs((u[k] - st["mouse"] + 2) % 4 - 2)
        rgb[k] += (ramp((0.085 - d) * 60) * (0.55 + 0.5 * ear.thump))[:, None] * c["mouse"]
    rgb *= s.light

    # --- the hero: the snake
    loud = s.hero_light
    if scene in (0, 1):
        legs = st["paths"][start, turn % 4]
        head = 3.05 * ramp(age / 0.55)
        tail = 3.05 * ramp((age - 0.5) / 1.7) ** 0.8 - 0.01
        if age < 2.3:
            for idx, along in legs:
                body = ramp((head - along) * 30) * ramp((along - tail) * 30)
                bars = 0.35 + 0.65 * ((along * 9 - 2 * now) % 1.0 < 0.7)
                tip = ramp((0.30 - (head - along)) * 20) * body
                rgb[idx] *= 1 - body[:, None]
                rgb[idx] += (body * bars * loud)[:, None] * c["olive"] * 1.5 + (tip * loud)[:, None] * c["fang"]
        if 0.45 < age < 2.2:  # the jaws close on the corner
            shut = 0.62 * (1 - ramp((age - 0.45) / 0.4))
            fang = ramp((0.055 - np.abs(st["walk"][bitten] - 0.10 - shut)) * 60) + ramp((0.10 - st["walk"][bitten]) * 60)
            rgb += (np.minimum(fang, 1) * loud * 1.2 * np.exp(-max(0.0, age - 0.9) / 0.5))[:, None] * c["fang"]
        # up the post it bit, then the tongue, then it goes again
        climb = ramp((age - 0.8) / (gap * 0.45))
        side, low, high = (-1 if bitten == 0 else 1), climb * 1.05 - 0.75, climb * 1.05
        flick(rgb, st["tongues"][bitten ^ 2], age - gap * 0.62, c["tongue"], loud * 1.2)
        strength = 0.7
    else:
        side, low, high, strength = 1, -0.1, 1.1, 0.13 if raging else 0.16 + 0.18 * st["slack"]
        if not raging:
            st["lick"] += beats
            if ear.snap and st["lick"] > 7.5 - 4 * st["slack"] or st["lick"] > 12:
                st["lick"] = 0.0
            flick(rgb, st["tongues"][7], st["lick"], c["tongue"], loud * 1.2)
    if scene != 2:
        idx, around, up = st["coils"][side]
        wind = 3.4 - 1.5 * st["slack"]
        coil = (around + wind * up - st["slide"]) % 1.0
        body = ramp((0.52 - coil) * 14) * ramp(coil * 30) * (up > low) * (up < high)
        glow = np.full(len(idx), strength * (0.6 + 0.8 * h.level), np.float32)
        for g in st["glints"]:
            glow = np.maximum(glow, 1.25 * ramp((0.17 - np.abs(up - g)) * 14))
        shine = ramp((glow - 0.6) * 1.3)[:, None]
        rgb[idx] *= 1 - 0.8 * body[:, None]
        rgb[idx] += (body * glow * loud)[:, None] * (c["olive"] * (1 - 0.5 * shine) + c["fang"] * 0.45 * shine + c["oil"] * 0.35)
