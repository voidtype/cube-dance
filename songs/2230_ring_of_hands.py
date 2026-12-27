"""Children of the sky, holding hands round the world. The doorway is the ring: one child in yellow, coral, white or blue
for every place in it. They turn up one at a time, and when he sings, light runs through their hands and joins them up.
The whistle is a kite, off its string, looping over their heads. In the breakdown they let go and drift apart under a
blue sky, then come back in one by one until the ring closes, and that's the drop: they jump and the ring goes round.
After each eight bars the dance changes: round together, front and back against each other, meet in the middle, a wave.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "World, Hold On (Children Of The Sky)", "artist": "Bob Sinclar", "bpm": 127, "seconds": 401}
SWATCHES = {"sun": "#ffc400", "coral": "#ff4a26", "white": "#fff3dc", "sky": "#1f8dff", "deep": "#0a3cc8"}
RING = 16  # children in the ring, so four to a side
COATS = ("sun", "sky", "coral", "white")


def setup(cube):
    at = Place(cube)
    p = cube.xyz / 1.3
    x, y, z = p.T
    # how far round the doorway, seen by the crowd: 0 is the middle of the floor, and 8 the middle of the roof
    side = np.maximum(np.maximum(np.abs(x), np.abs(y)), 1e-3)
    u, v = x / side, y / side
    place = np.where(np.abs(v) >= np.abs(u), np.where(v < 0, u * 2, 8 - u * 2), np.where(u > 0, 4 + v * 2, 12 - v * 2)) % RING
    deep = (np.abs(z) < 0.72) & (np.abs(x) > 0.6) & (np.abs(y) > 0.6)  # the edges that run from front to back
    return {"hero": Hero("voice", 300, 1500), "kite": Hero("lead", 900, 2150), "score": Score(), "at": at,
            "place": place.astype(np.float32), "deep": deep, "z": z.astype(np.float32), "y": y.astype(np.float32),
            "front": z > 0.7, "dim": np.where(z > 0.7, 1.0, 0.55).astype(np.float32),
            "turn": 0.0, "step": 0.0, "here": 0.0, "hands": 0.0, "hop": 0.0, "fly": 0.0, "speed": 0.0, "lift": 0.0, "clock": 0.0}


def apart(a, b):
    """How far apart two places on the ring are, the short way."""
    return np.abs((a - b + RING / 2) % RING - RING / 2)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    kite = st["kite"].hear(f.audio, ear, f.dt, s.span)
    if f.discontinuity:
        st["here"], st["hands"], st["lift"] = 0.0, 0.0, 0.0
    alive, storm = min(1.0, 3 * f.energy), s.storm
    raging = storm > 0.55 and s.drops > 0
    scene = s.scene % 4 if raging else 0
    st["clock"] += beats
    place, dim = st["place"], st["dim"]

    # --- who's here. More with every bar, few in a breakdown, all of them by the drop
    if raging:
        goal = RING
    elif s.togo < 64:
        goal = max(4.0, RING * (1 - s.togo / 64))
    elif s.drive > 0.4:
        goal = min(RING, 4 + s.opened / 8)
    else:
        goal = 6.0
    st["here"] += np.clip(goal - st["here"], -beats, beats * (8 if s.since < 2 else 1))
    st["hands"] += ((0.25 + 0.75 * h.level if h.on or h.shine > 0.4 else 0.15 + 0.35 * storm) - st["hands"]) * (1 - np.exp(-beats / 0.4))

    # --- the ring goes round a step at a time, on the beat
    if ear.beat:
        st["step"] += 1.0 if raging else 0.5 if s.drive > 0.4 else 0.0
        st["hop"] = 1.0
    st["hop"] *= np.exp(-beats / 0.35)
    if s.drive < 0.4:
        st["step"] += beats * 0.12  # nobody's dancing: they drift
    st["turn"] += (st["step"] - st["turn"]) * (1 - np.exp(-beats / 0.18))
    turn = st["turn"]
    if scene == 1:
        spot = place - np.where(st["front"], turn, -turn)
    elif scene == 2:  # both halves go up the sides, meet over the doorway and come back down
        half = np.where(place > 8, RING - place, place)
        spot = half + 4 * np.cos(st["clock"] * np.pi / 8)
    else:
        spot = place - turn
    who = np.floor(spot) % RING
    inside = spot % 1.0 - 0.5  # across one child, 0 is the middle
    order = (who * 7) % RING   # the order they turn up in, so they don't all stand together
    there = np.clip(st["here"] - order, 0, 1)

    jumps = (who + ear.beats) % 2 == 0  # every other one, then the rest
    wide = 0.21 + np.where(jumps, 0.21, 0.05) * st["hop"] * s.drive + 0.03 * storm
    body = np.clip((wide - np.abs(inside)) * 14, 0, 1) * there
    lively = 0.55 + 0.25 * storm + np.where(jumps, 0.45, 0.0) * st["hop"] * s.drive
    if scene == 3:  # a wave goes round and round the ring
        lively = 0.45 + 0.9 * np.clip(1 - apart(place, st["clock"] * 2 % RING) / 2.5, 0, 1) + 0.3 * st["hop"]
    level = body * lively * alive * s.light * dim * ~st["deep"]
    for k, coat in enumerate(COATS):
        rgb += c[coat] * (level * (who % 4 == k))[:, None]

    # --- their hands: a thin light between them, that brightens and runs round as he sings
    if st["hands"] > 0.03:
        run = 0.55 + 0.45 * np.cos((place - st["clock"] * 2) * np.pi / 2)
        arms = np.clip((np.abs(inside) - wide) * 14, 0, 1) * (st["at"].lane < 0.45) * ~st["deep"]
        rgb += c["white"] * (arms * there * run * st["hands"] * 0.8 * alive * s.hero_light * dim)[:, None]

    # --- the sky they belong to. It comes down over them when the drums go
    quiet = 1 - min(1.0, s.drive / 0.4)
    st["lift"] += (quiet - st["lift"]) * (1 - np.exp(-beats / 6))
    if st["lift"] > 0.03:
        low = 1.0 - 1.7 * st["lift"]
        cloud = 0.5 + 0.5 * np.sin(place * 1.6 + st["clock"] * 0.35 + 2.5 * st["at"].lane)
        blue = np.clip((st["y"] - low) * 1.5, 0, 1) * (1 - body) * (0.25 + 0.35 * cloud) * st["lift"]
        rgb += c["deep"] * (blue * alive * s.light * dim)[:, None]

    # --- front to back: each kick throws a coat's colour down the long edges
    gone = 1 - 2.2 * (f.audio.beat % 1.0) if s.drive > 0.4 else 0.75 - 0.5 * st["lift"]
    streak = np.clip(1.2 - np.abs(st["z"] / 0.72 - gone) / 0.45, 0, 1) * st["deep"]
    rgb += c[COATS[ear.beats % 4]] * (streak * (0.35 + 0.55 * s.drive) * alive * s.light)[:, None]

    # --- the kite: a bright head and a long yellow tail. The whistle gives it wind
    st["speed"] += ((0.4 + 2.2 * kite.level * kite.shine) - st["speed"]) * (1 - np.exp(-beats / 0.5))
    st["fly"] = (st["fly"] + beats * st["speed"]) % RING
    wind = kite.shine * (1 - 0.35 * storm)
    if wind > 0.05:
        head = 8 + 5.5 * np.sin(st["fly"] * np.pi / 8)  # it swings over the roof and part way down both sides
        way = 1.0 if np.cos(st["fly"] * np.pi / 8) >= 0 else -1.0
        back = (head - place) * way
        top = st["front"] & (place > 1.5) & (place < 14.5)
        tail = np.clip(1 - back / 3.2, 0, 1) * (back > 0) * (0.5 + 0.5 * np.cos(back * 6)) * (st["at"].lane > 0.35)
        rgb += c["sun"] * (tail * top * wind * alive * s.hero_light)[:, None]
        rgb += c["white"] * (np.clip((0.42 - np.abs(back)) * 8, 0, 1) * top * wind * 1.2 * alive * s.hero_light)[:, None]

    # --- the ring closes: one flash of white hands all the way round, opening into colour
    if s.drops and s.since < 2:
        rgb += c["white"] * (np.clip(1.5 - np.abs(np.abs(inside) - 0.5 * s.since) / 0.16, 0, 1) * (1 - s.since / 2) * 0.8 * alive * dim)[:, None]
