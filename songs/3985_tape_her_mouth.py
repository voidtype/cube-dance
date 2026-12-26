"""A mouth that won't stay shut, for Hush Boy. The front of the cube is a pair of huge bubblegum
lips that sing along: round for ooh, wide for aah, a new shape on each syllable. Ivory teeth line the
edges running back to a throat that glows with the bass, where a little uvula swings. The hush is
silver tape, slapped across the front one strip a beat, until only a muffled pink glow leaks out from
behind it. A drop rips it all off from one side to the other in a flash of yellow, the mouth gapes and
shouts, bright yellow rings, rush out of the throat with every kick. The snare snaps the teeth.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Hush Boy (Les Visiteurs Mix)", "artist": "Basement Jaxx", "bpm": 127.22, "seconds": 207}
SWATCHES = {"lips": "#ff2f86", "teeth": "#fff0c8", "tape": "#8fb0c8", "shout": "#ffe000", "throat": "#c4002e"}
VOWELS = ((0.70, 0.80), (1.6, 0.62), (1.6, 0.18), (1.12, 0.45), (1.6, 0.80), (1.6, 0.35))  # how wide, how open


def cut(v, hard=14.0):
    return np.clip(v * hard + 0.5, 0, 1)


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    front = (z > 0.98).astype(np.float32)
    side = np.abs(z) <= 1.0
    d1, d2 = (x + y) / np.sqrt(2), (x - y) / np.sqrt(2)
    # The strips of tape in the order they go on, each only a little crooked
    strips = [cut(0.32 - np.abs(y - 0.10 * x)), cut(0.36 - np.abs(x + 0.12 * y)),
              cut(0.30 - np.abs(d1)), cut(0.30 - np.abs(d2))]
    # On the front, and wrapped a hand's width round the sides
    wrap = np.clip((z - 0.35) * 10, 0, 1)
    ridges = 0.72 + 0.28 * (np.sin(38 * (x + 0.6 * y)) > 0)
    teeth = side * (z > -0.75) * (np.abs((z * 2.35 + 0.5) % 1.0 - 0.5) < 0.23)
    return {
        "hero": Hero("voice", 300, 1300), "score": Score(), "at": Place(cube),
        "ax": np.abs(x), "ay": np.abs(y), "x": x, "y": y, "z": z, "front": front,
        "rail": np.abs(y) > 1.0, "strips": np.array([s * wrap for s in strips], np.float32), "ridges": ridges.astype(np.float32),
        "teeth": teeth.astype(np.float32), "back": (z < -0.98).astype(np.float32),
        "wide": 1.0, "open": 0.4, "goal": 0, "chomp": 0.0, "puff": 0.0, "gloss": 0.0, "say": 0.0,
        "stuck": np.zeros(4), "slap": np.zeros(4), "count": 0, "peel": 9.0, "shouts": np.full(4, 9.0), "next": 0,
        "swing": 0.0, "held": 9.0, "wild": 0.0,
    }


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["count"], st["peel"], st["shouts"][:] = 0, 9.0, 9.0
    heard = min(1.0, 2.5 * f.energy)
    drive = s.drive * heard
    x, y, z, front = st["x"], st["y"], st["z"], st["front"]

    # Hush: tape in the quiet, before a drop, and over the last two bars of every third scene
    into = (ear.beats - s._began) % 32
    hush = s.togo < 9 or s.since > 24 and (s.calm > 4 or s.scene % 3 == 2 and into >= 20)
    if hush and ear.beat and st["count"] < 4:
        st["slap"][st["count"]] = 1.0
        st["count"] += 1
    if st["count"] and (s.drop or not hush and st["peel"] > 2):
        st["peel"], st["wild"] = 0.0, 1.0
    if st["peel"] < 2:
        st["peel"] += beats / (0.5 if s.since < 4 else 0.9)
        if st["peel"] >= 1:
            st["count"], st["peel"] = 0, 9.0
    if s.drop:
        st["wild"] = 1.0
    st["slap"] *= float(np.exp(-beats / 0.3))
    st["wild"] *= float(np.exp(-beats / 14))
    taped = st["count"] / 4 if st["peel"] > 2 else 0.0

    # What the mouth is saying
    st["held"] += beats
    if h.note and st["held"] > 0.7:
        st["held"] = 0.0
        st["goal"] = (st["goal"] + 1 + int(3 * h.pitch)) % len(VOWELS)
        st["say"] = 1.0
        st["gloss"] = -1.5
    st["say"] *= float(np.exp(-beats / 1.0))
    if ear.kick:
        st["puff"] = 1.0
        if s.since < 32 or drive > 0.6 and not hush and s.scene % 2 == 0:
            st["shouts"][st["next"]] = 0.0
            st["next"] = (st["next"] + 1) % 4
    st["puff"] *= float(np.exp(-beats / 0.4))
    if ear.snap:
        st["chomp"] = 1.0
    st["chomp"] *= float(np.exp(-beats / 0.35))
    st["shouts"] += beats / 1.3
    st["gloss"] += 3.2 * beats
    st["swing"] = (st["swing"] + beats / 2) % 2.0
    wide, gape = VOWELS[st["goal"]]
    gape = gape * (0.35 + 0.65 * max(st["say"], h.level)) + 0.10 * st["puff"] * drive
    if s.since < 16:
        gape, wide = 0.82 - 0.5 * st["puff"], 1.6  # one long yell, snapping on the kick
    gape *= 1 - 0.85 * taped
    ease = 1 - np.exp(-f.dt / 0.07)
    st["wide"] += (wide - st["wide"]) * ease
    st["open"] += (gape - st["open"]) * ease
    wide, gape = st["wide"], st["open"]

    # The throat: the back of the cube, lit by the bass, and the uvula swinging in it
    deep = st["back"] * (0.05 + 0.50 * max(0.0, 1.6 * ear.rumble - 0.6) * drive) * (1 - 0.7 * taped) * heard
    deep = deep * cut(gape - 0.1 - np.where(st["rail"], np.maximum(st["ax"] - 0.3, 0), st["ay"]))
    rgb += deep[:, None] * c["throat"]
    bob = 0.45 * np.sin(np.pi * st["swing"])
    uvula = st["back"] * cut(0.17 - np.abs(x - bob)) * (y > 0.9)
    rgb += (uvula * 0.8 * heard * (1 - taped))[:, None] * c["lips"]
    # Teeth, along the edges that run back from the lips
    bite = st["teeth"] * (0.05 + 0.05 * drive + 0.45 * st["chomp"] * drive) * (1 - 0.9 * taped) * heard
    rgb += bite[:, None] * c["teeth"]

    # The lips. Along the top and bottom as far as the mouth is wide, down the posts to where it opens
    lip = np.where(st["rail"], cut(wide - st["ax"]), cut(st["ay"] - gape) * cut(wide - 1.05)) * front
    inner = lip * ~st["rail"] * cut(gape + 0.24 - st["ay"])  # front teeth, where the lips part
    bow = 0.72 + 0.28 * np.cos(2.4 * x) * np.sign(y)
    shine = cut(0.16 - np.abs(x - st["gloss"] - 0.3 * y), 8) * (y > 0)
    power = (0.36 + 0.34 * drive + 0.25 * max(st["say"] * 0.8, h.level)) * heard * (1 - 0.62 * taped)
    rgb *= 1 - lip[:, None]
    rgb += (lip * (1 - inner) * bow * power)[:, None] * c["lips"]
    rgb += (lip * shine * 0.6 * power)[:, None] * c["teeth"]
    rgb += (inner * power * (0.7 + 0.5 * st["chomp"]))[:, None] * c["teeth"]

    # Shouts: rings that start in the throat and fly out at you
    for age in st["shouts"]:
        if age < 1.15 and taped < 0.5:
            at = -1.5 + 2.6 * age
            ring = cut(0.12 + 0.06 * st["wild"] - np.abs(z - at)) * min(1.0, 2.5 * age + 0.2)
            ring = ring * (1 - front * (1 - 0.75 * st["wild"]))  # after a drop they colour the lips too
            rgb *= 1 - 0.7 * ring[:, None]
            rgb += (ring * (0.32 + 0.6 * st["wild"]) * heard)[:, None] * c["shout"]

    # The tape
    if st["count"]:
        peeling = st["peel"] < 2
        edge = -1.7 + 3.4 * st["peel"] if peeling else -9.0
        strain = 0.12 * h.level * np.sin(26 * f.t)  # it hums behind there
        for k in range(st["count"]):
            m = st["strips"][k]
            if peeling:
                m = m * cut(x - edge)
            hit = st["slap"][k]
            glow = (0.30 + 0.70 * hit + strain) * st["ridges"] * heard
            rgb *= 1 - m[:, None]
            rgb += (m * glow)[:, None] * (c["tape"] * (1 - 0.5 * hit) + c["teeth"] * 0.5 * hit)
        if peeling:
            curl = cut(0.20 - np.abs(x - edge)) * np.clip((z + 1.0) / 2, 0, 1)
            rgb += (curl * heard)[:, None] * c["shout"]

    rgb *= max(s.light, 0.22 * s.hero_light)
