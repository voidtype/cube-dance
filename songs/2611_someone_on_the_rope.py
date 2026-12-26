"""Somebody is holding your rope. The front of the cube is a tall wall of tea-brown bricks with worn holds in
mustard and sea green. A small white climber works up its two posts: one hand reaches, tests the hold and steps,
then the other, and the whole wall slides down past them. Every sung syllable warms another handful of bricks.
A gold line runs from the climber over the roof and down the back to a steady light that hardly moves, and with
each step the slack is taken in along it. At the big chorus the hold snaps: the climber falls the height of the
wall, the line pulls tight and blazes, and they swing across the front in wide slow arcs, held, their lamp sliding
over the bricks. Later choruses begin with two people swinging through each other, then a race up all four walls.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Wonderwall - Remastered", "artist": "Oasis", "bpm": 174.24, "seconds": 258}
SWATCHES = {"brick": "#a8511c", "mustard": "#f0b010", "sea": "#1fae8c", "chalk": "#fff6e4", "rope": "#ffb52e"}
COURSE = 0.17  # height of a brick, where the cube is 2 high
HOLD = 0.70    # from one hold to the next on the same post


def setup(cube):
    at = Place(cube)
    front = at.z > 0.8
    # How far along the rope each light is: up the front from the floor, over the roof, down the back
    side = np.abs(at.x) > 0.8
    roof = side & (at.y > 0.8) & (np.abs(at.z) < 0.97)
    rope = np.where(at.post & front, (1 - at.y) / 2, np.where(roof, 1 + (1 - at.z) / 2, 9.0))
    rope = np.where(at.post & (at.z < -0.8), 2 + (1 - at.y) / 2, rope)
    # From the pin in the middle of the roof edge, which way each light hangs
    hang = np.arctan2(at.x, 1.12 - at.y)
    return {"hero": Hero("voice", 260, 1000), "score": Score(), "at": at, "front": front, "rope": rope.astype(np.float32),
            "hang": hang.astype(np.float32), "left": at.x < 0, "side": side, "roof": roof,
            "wide": np.where(np.abs(at.x) > 0.8, at.z, at.x) * 2.6,
            "face": np.where(front, 1.0, 0.45).astype(np.float32),
            "wall": 0.0, "goal": 0.0, "hands": np.array([0.35, 0.0]), "grip": np.array([0.35, 0.0]), "turn": 0,
            "warm": np.zeros(7), "word": 0, "slack": 9.0, "clock": 0.0, "kick": 0.0, "snare": 0.0, "test": 0.0}


def bricks(st, slide):
    """Which of seven sets each light's brick is in, and whether it's brick or mortar."""
    g = st["at"]
    high = (g.y + slide) / COURSE
    row = np.floor(high)
    long = st["wide"] + 0.5 * (row % 2)
    col = np.floor(long)
    mortar = (high - row < 0.16) & g.post | (long - col < 0.09) & ~g.post
    return ((row * 3 + col * 5 + np.where(st["left"], 0, 2)) % 7).astype(int), ~mortar


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, dt / s.span
    alive = min(1.0, 4 * f.energy)
    drive = s.drive * alive
    chorus = s.storm > 0.7 and s.drops > 0
    act = ((0, 2, 1, 3), (1, 2, 0, 3))[(s.drops + 1) % 2][s.scene % 4] if chorus else -1
    st["clock"] += step
    for name, hit, last in (("kick", ear.kick, 0.6), ("snare", ear.snap, 0.4), ("test", False, 0.8)):
        st[name] = 1.0 if hit else st[name] * np.exp(-step / last)
    st["slack"] += step

    # --- climbing: a hand every other beat, or every beat in the race ---
    if ear.beat and act not in (0, 1) and (ear.beats % 2 == 0 or act == 2):
        st["turn"] ^= 1
        st["goal"] += HOLD / 2
        st["grip"][st["turn"]] = st["goal"] + 0.35
        st["test"], st["slack"] = 1.0, 0.0
    if st["goal"] > 700:  # start the wall again, seven sets of bricks and holds later
        back = COURSE * 14 * int(600 / (COURSE * 14))
        st["goal"] -= back
        st["wall"] -= back
        st["grip"] -= back
        st["hands"] -= back
    st["hands"] += (st["grip"] - st["hands"]) * (1 - np.exp(-step / 0.16))
    st["wall"] += (st["goal"] - st["wall"]) * (1 - np.exp(-step / 0.5))
    if h.note:
        st["word"] = (st["word"] + 3) % 7
        st["warm"][st["word"]] = 1.0
        if chorus:
            st["warm"][(st["word"] + 2) % 7] = 0.8
    st["warm"] *= np.exp(-step / 1.1)

    # --- the wall ---
    sets, brick = bricks(st, st["wall"])
    face = st["face"] if act not in (2, 3) else np.maximum(st["face"], 0.85)
    glow = 0.07 + 0.09 * drive * st["kick"] + (0.45 + 0.40 * drive) * st["warm"][sets]
    lamp = np.zeros(g.n, np.float32)
    swinging = act in (0, 1)
    if swinging:
        sway = 1.12 * np.sin(2 * np.pi * (s.since - 1) / 16)
        lamp = np.clip(1 - np.abs(st["hang"] - sway) / 0.62, 0, 1)
        if act == 1:
            lamp = np.maximum(lamp, np.clip(1 - np.abs(st["hang"] + sway) / 0.62, 0, 1))
        glow = glow * 0.45 + 1.0 * lamp ** 1.5
    rgb += c["brick"] * (glow * brick * face * alive)[:, None]
    # holds, worn into the posts
    where = (g.y + st["wall"] + np.where(st["left"], 0.0, HOLD / 2)) / HOLD
    near = np.abs(where - np.round(where)) * HOLD
    hold = np.clip((0.10 - near) * 25, 0, 1) * g.post * face
    odd = np.round(where) % 2 == 0
    lit = (0.45 + 0.55 * max(st["test"], st["snare"] * drive)) * hold * alive * (0.15 if swinging else 1.0)
    rgb += c["mustard"] * (lit * odd)[:, None] + c["sea"] * (lit * ~odd)[:, None]
    # the snare rings along the front's top and bottom, sea green then mustard
    ring = st["front"] & ~g.post
    rgb += c["sea" if ear.beats % 4 < 2 else "mustard"] * (ring * brick * st["snare"] * drive * (0.12 if swinging else 0.6 * min(1.0, 0.3 + s.opened / 64)))[:, None]

    # --- the rope and whoever is holding it ---
    rope, r = st["rope"], c["rope"]
    tight = 1.0 if swinging else 0.0
    if swinging:
        line = (rope < 8) & (rope >= 1)
        shake = 0.55 + 0.45 * np.sin(2 * np.pi * (rope * 5 - 2 * st["clock"]))
        rgb += r * (line * (0.07 + 0.50 * shake * st["kick"] + 0.9 * np.exp(-max(0.0, s.since - 1) / 3)) * alive)[:, None]
    else:
        high = np.where(st["left"], st["hands"][0], st["hands"][1]) - st["wall"]
        up = (rope < 8) & (rope < (1 - high) / 2) | (rope >= 1) & (rope < 2.75)
        taken = np.clip(1 - np.abs(rope - 2.9 * min(1.0, st["slack"] / 1.7)) / 0.22, 0, 1)
        rgb += r * (up * (0.10 + 0.9 * taken * (0.5 + 0.5 * drive)) * alive)[:, None]
    friend = g.post & (g.z < -0.8) & (np.abs(g.y + 0.55) < 0.22)
    rgb += r * (friend * (0.55 + 0.25 * tight) * alive)[:, None]

    # --- a chorus is drawn in just before it breaks ---
    if s.togo < 12 and not chorus:
        rgb *= 0.35 + 0.65 * np.clip((s.togo - 1) / 11, 0, 1)
    rgb *= s.light

    # --- the climber ---
    chalk = c["chalk"]
    if swinging and s.since < 1:  # the hold snaps
        at_y = 1.0 - 2.0 * s.since ** 2
        body = np.clip(1 - np.maximum(np.abs(g.y - at_y) - 0.12, 0) / 0.08, 0, 1) * st["front"]
        trail = np.clip(1 - (g.y - at_y) / 1.2, 0, 1) * (g.y > at_y) * g.post * st["front"]
        rgb += chalk * body[:, None] + r * (trail * 0.8)[:, None]
    elif swinging:
        taut = np.exp(-max(0.0, s.since - 1) / 1.6)  # the moment the line catches
        for way, tint in ((1, chalk), (-1, c["sea"]))[:2 if act == 1 else 1]:
            body = np.clip(1 - np.maximum(np.abs(st["hang"] - way * sway) - 0.15, 0) / 0.05, 0, 1)
            rgb += tint * (body * st["face"] * (0.85 + 0.4 * h.level))[:, None]
        pin = st["front"] & (g.y > 0.8) & (np.abs(g.x) < 0.30 + 0.75 * taut + 0.10 * st["kick"])
        rgb += r * (pin * (0.55 + 0.6 * taut))[:, None]
    else:
        for k, mine in enumerate((st["left"], ~st["left"])):
            y = np.clip(st["hands"][k] - st["wall"], -0.95, 0.95)
            shiver = 0.03 * st["test"] * np.sin(40 * st["clock"]) * (st["turn"] == k)
            gap = np.abs(g.y - y - shiver)
            hand = np.clip((0.13 - gap) * 20, 0, 1)
            arm = (g.y < y) * np.clip(1 - (y - g.y) / 0.55, 0, 1)
            here = mine & g.post & (st["front"] | (act in (2, 3)))
            rgb += chalk * (here * (1.1 * hand + 0.35 * arm) * alive * max(s.hero_light, 0.15))[:, None]
    np.clip(rgb, 0, 1, out=rgb)
