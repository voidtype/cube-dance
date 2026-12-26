"""A one-man band who has the strut. A mulberry bass drum on his back swells out from the middle of the rear face,
two pale cymbals slide along the front of the floor and clap between his knees, and a mustard horn honks out of one
top corner, longer the brighter the note. Thin slack strings wander along the frame between all of them, tied to one
red heel that hops on the front post.

The drop is the big stamp: the strings snap straight, and drum, cymbals, horn and heel are each flung up a post of
their own and yanked back on elastic. Then he struts, left leg and right leg stamping down in turn with the horn over
the top, and then the whole band marches round the posts, one along every bar. From the second drop two of the
instruments hang from the ceiling and are flung down instead, and the horn pulls every string out of line."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Funk Master (Original Mix)", "artist": "MPH", "bpm": 140, "seconds": 222}
SWATCHES = {"drum": "#b0004c", "brass": "#d8ffe4", "horn": "#ffa200", "heel": "#ff1e0a", "string": "#7a6cff"}
WHO = ("horn", "drum", "brass", "heel")


def setup(cube):
    xyz = np.array(cube.xyz, np.float32)
    x, y, z = xyz.T
    at = Place(cube)
    post = np.array(at.post)
    # posts and corner pieces, numbered round the cube; 0 is the horn's
    ring = np.select([(x > 0) & (z > 0), (x > 0) & (z <= 0), (x <= 0) & (z <= 0)], [0, 1, 2], 3)
    columns = [np.flatnonzero((ring == k) & (at.post | at.corner)) for k in range(4)]
    # where a light sits across the thickness of its own truss, for the strings to wander over
    a = np.abs(xyz)
    axis = np.where(post, 1, np.where(a[:, 0] < a[:, 2], 0, 2))
    along = xyz[np.arange(cube.n), axis]
    off = np.where(axis == 1, a[:, 0] - a[:, 2], a[:, 1] - np.where(axis == 0, a[:, 2], a[:, 0])) / 0.36
    # the strings run from the heel, bottom front, along these edges
    front = z > 0.9
    tied = ~at.corner & (post & (front | (z < -0.9) & (x > 0)) | (at.up > 0.9) & (front | (x > 0.9)) | (at.up < 0.1) & (x > 0.9))
    line = np.flatnonzero(tied)
    mouth = np.sqrt(((xyz - np.array([1.3, 1.3, 1.3], np.float32)) ** 2).sum(1))
    back = np.flatnonzero(z < -0.93)
    knees = np.flatnonzero((at.up < 0.12) & front)
    floor = np.flatnonzero(at.up < 0.15)
    leg = np.where(np.abs(x) < 0.12, -1, np.where(x > 0, 0, 1))
    return {"hero": Hero("stab", 280, 1300), "score": Score(), "y": y, "columns": columns, "line": line,
            "along": along[line], "off": off[line].astype(np.float32), "side": axis[line] * 1.7,
            "lane": at.lane[line], "mouth": mouth, "back": back, "rear": np.hypot(x[back], y[back]),
            "knees": knees, "floor": floor, "bay": np.minimum(np.abs(x), np.abs(z))[floor], "kx": np.abs(x[knees]), "leg": leg, "low": y < -0.93,
            "ends": np.abs(z) > 0.93, "clock": 0.0, "hit": np.zeros(4), "honk": 0.0, "long": 0.4, "slack": 1.0,
            "tug": 0.0, "clap": 0.0, "stamp": np.zeros(2), "foot": 0, "turn": 0, "band": 0.0, "fling": 0.0}


def ramp(v):
    return np.clip(v, 0, 1)


def render(f, rgb):
    st, c, y = f.state, f.colour, f.state["y"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = f.dt / s.span
    st["clock"] += beats
    now = st["clock"]
    raging = s.storm > 0.5 and s.drops > 0
    second = s.drops >= 2
    scene = s.scene % 3 if raging else -1
    alive = 0.3 + 0.7 * min(1.0, 3 * f.energy)
    hit = st["hit"]
    if f.discontinuity:
        hit[:] = 0
        st["stamp"][:] = 0
        st["honk"] = st["clap"] = st["tug"] = 0.0
    if s.drop:
        hit[:] = 1.0
        st["fling"] = 1.0
        st["turn"] = 0
    if h.note:
        st["honk"], st["tug"] = 1.0, 1.0
        st["long"] = 0.55 + 0.75 * float(ramp(h.pitch))
        hit[0] = max(hit[0], 0.65 + 0.35 * float(ramp(h.pitch)))
    if ear.kick:
        hit[1] = max(hit[1], 0.85)
    if ear.snap:
        hit[2] = max(hit[2], 0.9)
        st["clap"] = 1.0
    if ear.beat:
        hit[3] = max(hit[3], 0.55)
        st["foot"] += 1
        st["stamp"][st["foot"] % 2] = 1.0
        if st["foot"] % 4 == 0:
            st["turn"] += 1
    hit *= np.exp(-beats / np.array([0.9, 0.6, 0.6, 0.5]))
    st["honk"] *= np.exp(-beats / (0.45 if raging else 0.6))
    st["clap"] *= np.exp(-beats / 0.5)
    st["tug"] *= np.exp(-beats / 0.7)
    st["stamp"] *= np.exp(-beats / 0.55)
    st["fling"] *= np.exp(-beats / 2.2)
    st["slack"] += ((0.0 if s.since < 8 else 0.3 if raging else 1.0) - st["slack"]) * (1 - np.exp(-beats / 0.2))
    st["band"] += ((st["turn"] if scene == 2 else round(st["band"] / 4) * 4) - st["band"]) * (1 - np.exp(-beats / 0.22))

    # --- the strings: thin, wandering across the truss when slack, dead straight when pulled
    pull = 0.5 * st["tug"] * (1.6 if second else 1.0)
    sway = st["slack"] * np.sin(2.6 * st["along"] + st["side"] + 0.8 * now) + pull * np.sin(6.0 * st["along"] - 5 * now)
    if not raging:
        cord = ramp(1.4 - np.abs(st["off"] - sway) * 4.5)
    else:
        cord = (st["lane"] < 0.14) * ramp(1.2 - 1.8 * np.abs(sway))
    rgb[st["line"]] += (cord * (0.34 if not raging else 0.55) * alive)[:, None] * c["string"]

    if scene in (-1, 1):
        # --- the bass drum on his back: from the middle of each side of the rear face out towards the corners
        reach = 0.9 + 0.75 * ear.thump * (0.7 if scene < 0 else 1.0)
        skin = ramp((reach - st["rear"]) * 25) * (0.35 + 0.65 * ear.thump)
        rgb[st["back"]] += (skin * alive)[:, None] * c["drum"]
    if scene == -1:
        # --- cymbals between his knees: two bars that fly together
        gap = 0.95 * (1 - st["clap"]) ** 0.6
        bar = ramp(1.5 - np.abs(st["kx"] - gap - 0.12) * 14)
        ringing = st["clap"] * ramp((0.62 * (1 - st["clap"]) + 0.12 - st["kx"]) * 25)
        rgb[st["knees"]] += ((0.4 * bar + 0.9 * ringing) * alive)[:, None] * c["brass"]
        # --- the heel hops up the front left post
        k = st["columns"][3]
        hop = -1.2 + 0.75 * abs(np.sin(np.pi * now / 2)) + 0.35 * ear.thump
        rgb[k] += (ramp((0.17 - np.abs(y[k] - hop)) * 25) * alive)[:, None] * c["heel"]
    elif scene == 1:
        # --- the strut: a leg lifts to the ceiling and stamps, then the other
        for side in (0, 1):
            down = st["stamp"][side]
            sole = -1.0 + 1.9 * (1 - down) ** 2 if down > 0.03 else 0.9
            shoe = (st["leg"] == side) & (np.abs(y - sole) < 0.16 + 0.2 * down) & st["ends"]
            paint = c["heel"] if side else c["drum"]
            rgb[shoe] = paint * (0.35 + 0.65 * down)
            flat = (st["leg"] == side) & st["low"]
            rgb[flat] = np.maximum(rgb[flat], paint * ramp(down * 1.5 - 0.4))
    rgb *= s.light

    if scene in (0, 2):
        # --- the stamp: the drum goes through the floor, wider the harder it's hit, all of it on the drop
        wide = max(1.05 * ear.thump, 1.6 * st["fling"])
        k = st["floor"]
        slam = ramp((wide - st["bay"]) * 25) * max(0.75 * ear.thump, min(1.0, 1.5 * st["fling"]))
        rgb[k] += (slam * s.light)[:, None] * c["drum"]
        # --- every instrument on its own elastic
        for i, who in enumerate(WHO):
            spot = (i + st["band"]) % 4
            near = int(np.floor(spot + 0.5)) % 4  # marching: it steps over to the next post
            shift = abs(spot + 0.5 - np.floor(spot + 0.5) - 0.5) * 2
            k = st["columns"][near]
            hang = second and i % 2 == 1
            top = -y[k] if hang else y[k]
            big = (0.80, 0.95, 0.30, 0.55)[i]
            up = min(1.0, hit[i] + 0.25 * st["fling"])
            foot = -1.33 + (2.66 - big) * up ** 0.8
            body = ramp((top - foot) * 30) * ramp((foot + big - top) * 30)
            if who == "brass":  # a pair, one above the other, that meet when they clap
                part = 0.34 * (1 - st["clap"])
                body = np.maximum(body, ramp((0.08 - np.abs(top - foot - 0.15 - part) + 0.07) * 30))
            string = (top < foot) * (np.abs(top - foot) < 2.6) * (0.35 + 0.65 * st["fling"]) * up
            light = s.hero_light * (1.0 if who == "horn" else 0.8) * (1 - 0.6 * shift)
            rgb[k] = rgb[k] * (1 - body[:, None]) + (body * light * (0.55 + 0.45 * hit[i]))[:, None] * c[who]
            rgb[k] += (string * light)[:, None] * c[who] * 0.6
    if scene in (-1, 1):
        # --- the hero: the horn honks out of its corner
        size = 0.34 + (st["long"] * 0.8 + (0.6 if scene == 1 else 0.0)) * 1.25 * st["honk"]
        bell = ramp((size - st["mouth"]) * 25)
        lip = ramp(1.5 - np.abs(st["mouth"] - size + 0.08) * 12)
        blow = (0.05 + (0.75 if raging else 0.4) * st["honk"]) * bell + 0.6 * st["honk"] * lip
        rgb *= 1 - bell[:, None]
        rgb += (blow * s.hero_light * alive)[:, None] * c["horn"]
