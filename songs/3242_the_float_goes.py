"""A fishing float on a black pond. In the quiet the bottom of the cube is the water, faint pewter, and one
orange-tipped quill stands in it on a front post, its line slack across the top. The voice nibbles: rings
spread over the water and the quill dips. On the drop it's gone, dragged under, and the water climbs over
the whole cube. Below, every ring runs backwards: they close in on the hole where the float went, bottle
green out in the dark, pale at the hole, and all the light in the frame is sucked towards one place.

Kick: a new ring comes in from the dark and everything lurches to the hole. Snare: the line hisses past,
white, down both front posts. Bass: the rings thicken. The voice is the orange float flaring in the hole and
pushing a ring of its own out against the pull. The hole moves every eight bars and each drop goes deeper.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, skin

API = 1
SONG = {"title": "Pulling Me Under - Original", "artist": "Richard Dinsdale/Wray", "bpm": 126.68, "seconds": 437}
SWATCHES = {"pewter": "#7f93a3", "bottle": "#00a83c", "pale": "#8dffc0", "deep": "#0078a0", "tip": "#ff5a00",
            "line": "#e8fff4"}
STEP = 1.5   # metres between rings
HOLES = [[(0, 1.2)], [(-1.2, 1.2), (1.2, 1.2)], [(1.2, -1.0)], [(0, -1.2)], [(-1.2, -1.0), (1.2, 1.2)]]


def setup(cube):
    x, y, z = cube.xyz.astype(np.float32).T
    at = Place(cube)

    def gap(a, b):  # the side walls count for less, so rings stay big on the front
        return np.sqrt((x - a) ** 2 + (y - b) ** 2 + (z - 1.2) ** 2).astype(np.float32)

    ways = [np.min([gap(a, b) for a, b in spots], axis=0) for spots in HOLES]
    return {"hero": Hero("voice", 300, 1200), "score": Score(), "x": x, "y": y, "z": z, "ways": ways,
            "front": z > 0.9, "pool": np.hypot(x - 1.15, z - 1.15).astype(np.float32), "grain": at.grain,
            "water": -1.05, "pull": 0.0, "rings": [], "mine": [], "dip": 0.0, "count": 0, "hiss": 9.0,
            "slack": 0.0, "under": False, "since": 0.0}


def render(f, rgb):
    s, c = f.state, f.colour
    h = s["hero"]
    q = s["score"].follow(f, h)
    ear, x, y, front = q.ear, s["x"], s["y"], s["front"]
    beats = f.dt / q.span
    if f.discontinuity:
        s["rings"].clear(), s["mine"].clear()
        s["count"] = 0
        s["water"] = -1.05
    if q.drop:
        s["count"], s["water"], s["hiss"] = 0, -1.05, 0.0
    elif ear.beat:
        s["count"] += 1
    n = s["count"]

    # the water: over our heads while the beat plays, back down to a pond when it stops
    s["under"] = q.since < 8 or q.drive > (0.35 if s["under"] else 0.6)
    song = f.track if f.track and f.track.phrase else None
    if q.togo < 5 and q.since > 8 or song and song.phrase.kind == "intro":
        s["under"] = False
    goal = 1.5 if s["under"] else -1.05
    s["water"] += np.clip(goal - s["water"], -1.1 * beats, 3.6 * beats)
    level = s["water"] + 0.03 * np.sin(np.pi * q.calm / 4)
    wet = np.clip((level - y) / 0.03, 0, 1)

    # --- under it: rings closing on the hole
    if level > -0.95:
        way = s["ways"][(n // 32 + max(0, q.drops - 1)) % len(HOLES)]
        s["pull"] += beats * STEP * (0.25 + 1.0 * ear.thump)
        ride = (way + s["pull"]) / STEP
        part = ride - np.floor(ride)
        fresh = max(0.0, 1 - q.since / 24)  # just gone under
        thick = 0.20 + 0.13 * ear.rumble + 0.04 * (q.storm > 0.6) + 0.14 * fresh
        ring = np.clip((thick - part) / 0.04, 0, 1) * np.clip(part / 0.02, 0, 1)
        lip = np.clip(1 - part / 0.13, 0, 1) * ring  # the leading edge is brightest
        near = np.exp(-way / 1.5)
        deep = min(1.0, 0.25 * max(0, q.drops - 1)) * np.clip(way / 3, 0, 1)
        body = (c["bottle"] * (1 - deep[:, None]) + c["deep"] * deep[:, None])
        power = 0.55 + 0.45 * max(ear.thump, fresh)
        rgb += (ring * wet * (0.45 + 0.35 * power))[:, None] * body
        rgb += ((0.55 * lip + 0.8 * ring * near) * wet * power)[:, None] * c["pale"]
        # the line, hissing after the float
        if ear.snap and s["hiss"] > 0.7:
            s["hiss"] = 0.0
        s["hiss"] += beats
        top = 1.35 - 5.4 * s["hiss"]
        dash = np.clip((0.55 - np.abs(y - top - 0.55)) / 0.06, 0, 1) * front * (np.abs(x) > 0.95) * wet
        rgb *= (1 - 0.7 * dash)[:, None]
        rgb += (dash * 0.95)[:, None] * c["line"]

    # --- over it: the pond, the quill and the slack line
    dry = 1 - wet
    if level < 1.35:
        foam = skin(y - level, 0.20 if level > -0.95 else 0.05)
        moving = level > -0.95
        rgb += (foam * (0.9 if moving else 0.25))[:, None] * c["line" if moving else "pewter"]
        pool = s["pool"]
        if h.note and not moving:
            s["rings"].insert(0, 0.0)
            s["dip"] = min(0.75, s["dip"] + 0.35)
            del s["rings"][5:]
        s["dip"] *= np.exp(-beats / 0.8)
        still = (y < -0.95).astype(np.float32)
        glint = 0.15 + 0.06 * np.sin(5 * x + 3 * s["z"] + 0.8 * q.calm)
        water = still * glint
        for i, r in enumerate(s["rings"]):
            s["rings"][i] = r + beats * 0.7
            water = water + still * skin(pool - r, 0.16) * 0.9 * np.exp(-r / 2.0)
        bob = 0.55 - s["dip"] * 1.1 + 0.05 * np.sin(np.pi * q.calm / 4)
        if q.togo < 5 and q.since > 8:
            bob -= 0.22 * (5 - q.togo)
        if moving:
            bob = level - 0.4
        post = front * (x > 0.95)
        stem = post * (y < bob) * (y > -1.0)
        tip = post * np.clip((0.2 - np.abs(y - bob)) / 0.03, 0, 1)
        # the line runs from the tip, up the post and over the top to the other side
        slack = front * ((y > 0.95) | post * (y > bob + 0.2) > 0)
        run = np.where(y > 0.95, 1.2 - x, 0) + np.clip(y - bob, 0, 3) * (x > 0.95)
        s["slack"] = 0.0 if h.note else s["slack"] + beats
        wave = skin(run - 1.8 * s["slack"], 0.3) * np.exp(-s["slack"] / 3)
        far = front * (x < -0.95) * (y > -0.95) * (0.10 + 0.25 * wave)  # its reflection of the evening
        rgb += ((water + stem * 0.42) * dry)[:, None] * c["pewter"]
        rgb += ((slack * (0.16 + 0.8 * wave) + far) * dry * (0.0 if moving else 1.0))[:, None] * c["line"]
        rgb += (tip * 1.0)[:, None] * c["tip"]
    rgb *= q.light

    # the voice, orange in the hole, shouldering one ring out against the pull
    if level > 0.5:
        way = s["ways"][(n // 32 + max(0, q.drops - 1)) % len(HOLES)]
        if h.note:
            s["mine"].insert(0, 0.0)
            del s["mine"][3:]
        lit = np.clip((0.26 + 0.24 * h.shine - way) / 0.05, 0, 1) * (0.35 + 0.65 * h.level)
        for i, r in enumerate(s["mine"]):
            s["mine"][i] = r + beats * 1.5
            lit = np.maximum(lit, skin(way - 0.4 - r, 0.17) * np.exp(-r / 1.3))
        lit = lit * q.hero_light * wet
        rgb *= (1 - 0.9 * lit)[:, None]
        rgb += lit[:, None] * c["tip"]
    else:
        s["mine"].clear()
