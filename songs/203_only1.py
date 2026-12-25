"""The last seat in a dark cinema, for a track off a record about a hole in the fourth wall.

One low corner is your seat, velvet red, alone in the dark. The face across from it is the screen, and the bass
is what's on it: an eye. Its lids part up the two posts as far as the bass growls, and a black
pupil in a red iris slides along the rails, looking for somebody. Kicks step film through the gate,
one frame at a time.
At the drop it finds you. The screen floods red, crumbles brick by brick, and every bass note throws a
picture frame out of the screen, down the four long rails and over your head. Then a projector beam
hunts the room, the film runs off its reel, and the screen turns up on the wall beside you.
At the second drop you're in the film. The eye is on the wall right beside you, and every other seat is taken
and lit: yours is the only dark one. The third brings eyes to every wall. When it's over there's the seat, and a green exit sign.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score, cone, inside, skin, turned

API = 1
SONG = {"title": "Only1", "artist": "Esseks", "bpm": 150, "seconds": 179}
SWATCHES = {"velvet": "#ff0a1e", "silver": "#b8d8ff", "lamp": "#ffc36a", "exit": "#00ff62", "dusk": "#1b2f9e"}
SEAT = np.array([1.0, -1.0, -1.0])
LOOKS = (-0.55, 0.1, 0.55, -0.15, 0.55, -0.55, 0.3)  # where the eye tries next


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1)
    seat = np.abs(p - SEAT).max(axis=1)
    corners = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)], float)
    others = np.stack([np.abs(p - c).max(axis=1) < 0.24 for c in corners if (c != SEAT).any()], 1)
    # each screen is 40 bricks that fall out one by one
    when = cube.rng.random(40)
    brick = [when[np.minimum((np.arctan2(at.y, side) / (2 * np.pi) % 1.0 * 40).astype(int), 39)] for side in (at.x, at.z)]
    return {"hero": Hero("bass"), "score": Score(), "at": at, "p": p, "seat": seat, "others": others, "brick": brick,
            "gaze": 0.0, "look": 0, "open": 0.0, "shots": [], "wait": 9.0, "film": 0.0, "film_to": 0.0, "step": 0.0,
            "yaw": 0.0, "pitch": 0.0, "aim": 0, "kick": 0.0, "snap": 0.0, "sat": 0.0}


def eye(depth, across, up, wide, gaze, size):
    """An eye on one wall: how white each light is, and how red."""
    wall = depth > 0.88
    post, rail = wall & (np.abs(across) > 0.88), wall & (np.abs(up) > 0.88)
    lids = post * np.clip((wide - np.abs(up)) * 14, 0, 1)
    rim = post * np.clip(1.6 - np.abs(np.abs(up) - wide) / 0.05, 0, 1)
    gap = np.abs(across - gaze)
    seen = np.clip((wide - 0.62) * 5, 0, 1) * rail
    white = np.maximum(lids * 0.45 * ~rail + rim, seen * (gap > size * 2.1) * 0.42)
    return white, seen * (gap > size) * (gap <= size * 2.1)


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, x, y, z = s.ear, g.x, g.y, g.z
    beats = f.dt / s.span
    if f.discontinuity:
        st["shots"].clear()
    alive = min(1.0, 3 * f.energy)
    st["kick"] = 1.0 if ear.beat else st["kick"] * np.exp(-beats / 0.45)
    st["snap"] = 1.0 if ear.snap and st["snap"] < 0.2 else st["snap"] * np.exp(-beats / 0.5)
    storm, second = s.storm, s.drops > 0 and s.drops % 2 == 0
    raging = storm > 0.45 and s.drops > 0 and s.togo > 24
    third = s.drops > 0 and s.drops % 3 == 0
    second = second and not third
    act = s.scene % 4 if s.drops else min(3, s.opened // 16)

    def add(mask, name, much):
        rgb[:] += (mask * much)[:, None] * c[name]

    # The eye looks somewhere new as the bass speaks. Once it has seen you it keeps coming back.
    st["wait"] += beats
    if h.note and st["wait"] > 0.45:
        st["wait"] = 0.0
        st["look"] += 1
        if raging:
            st["shots"] = st["shots"][-3:] + [0.0]
    want = LOOKS[st["look"] % len(LOOKS)]
    if raging and st["look"] % 4 < 2:
        want = 0.55
    st["gaze"] += (want - st["gaze"]) * (1 - np.exp(-beats / 0.12))
    wide = np.clip(0.12 + 1.0 * h.level * (0.75 + 0.35 * h.pitch), 0.12, 1.05) * alive
    st["open"] += (wide - st["open"]) * (1 - np.exp(-beats / (0.07 if wide > st["open"] else 0.25)))

    # --- the room -------------------------------------------------------------------------
    scene = (act + (3 if third else 2 if second else 0)) % 4
    # Which wall is the screen: how near each light is to it, and how far across
    depth, across = (x, -z) if second else (z, x)
    if raging and scene == 3:  # the screen turns up on the next wall every two bars
        depth, across = ((z, x), (x, -z), (-z, x), (-x, z))[int(s.since) // 8 % 4]
    elif s.drops and not raging and act >= 2:  # it has seen you: between the drops it tries the far side wall
        depth, across = -x, z
    if ear.beat:
        st["film_to"] += 1.0
        st["aim"] += 1
    st["film"] += (st["film_to"] - st["film"]) * (1 - np.exp(-beats / 0.09))
    drive = s.drive * alive

    # Film: long frames with hard gaps, pulled one on at a time by the kick
    if (raging and scene == 2) or (not raging and act in (1, 3)):
        # over the top of the room, down the back, and along the floor, on one side only
        side = (x < -0.88) if (s.ear.beats // 16) % 2 == 0 or raging else (y > 0.88)
        path = np.where(np.abs(z) > 0.88, np.sign(z) * (y + 1) / 2, np.sign(y) * -(z + 1) / 2)
        if raging:
            side = np.abs(x) > 0.88
            path = path * np.sign(x)
        cut = (path * 2 + st["film"] * 0.5) % 1.0
        add(side * (cut < 0.34), "lamp", (0.35 + 0.55 * st["kick"]) * drive)

    # The projector: a beam from the screen that swings to a new place every two beats
    if (raging and scene == 1) or (not raging and act >= 2):
        n = st["aim"] // 2
        home = n % 4 == 3
        to = (0.62, 0.62) if home else (0.75 * np.sin(2.4 * n), 0.65 * np.cos(1.7 * n))
        st["yaw"] += (to[0] - st["yaw"]) * (1 - np.exp(-beats / 0.25))
        st["pitch"] += (to[1] - st["pitch"]) * (1 - np.exp(-beats / 0.25))
        p = turned(np.stack((across, y, -depth), 1) * 1.3, yaw=st["yaw"], pitch=np.pi / 2 + st["pitch"], at=(0, 0, -1.6))
        d = cone(p, 0.34)
        add(inside(d) * (depth < 0.86), "silver", (0.35 + 0.35 * st["kick"]) * drive)
        add(skin(d, 0.07) * (depth < 0.86), "lamp", 0.9 * drive)

    # The snare is the shutter: one side of the ceiling, then the other
    if not raging:
        add((y > 0.88) * (np.abs(x) > 0.88) * (x * (1 if ear.beats % 4 < 2 else -1) > 0), "dusk", 0.9 * st["snap"] * drive)
    rgb *= 1 - 0.35 * h.shine
    # The house lights go down before the feature
    hush = float(np.clip((24 - s.togo) / 4, 0, 1)) if not raging else 0.0
    rgb *= 1 - 0.7 * hush

    # --- the drop: the wall between you and the film falls in ------------------------------
    if s.since < 5:
        gone, brick = s.since / 4, st["brick"][int(second)]
        left = (depth > 0.88) * (brick > gone)
        fresh = (depth > 0.88) * (np.abs(brick - gone) < 0.07)
        add(left, "velvet", 1.0)
        # what was on it pours out along the long rails towards you, and drains away
        pour = 1.15 * min(1.0, 0.55 + s.since) * np.clip((4 - s.since) / 2.5, 0, 1)
        long_rail = (np.abs(across) > 0.88) & (np.abs(y) > 0.88) & (depth <= 0.88)
        add(long_rail * (1 - depth < pour), "velvet", 1.0)
        add(long_rail * (np.abs(1 - depth - pour) < 0.09), "silver", 1.2)
        # the first frame burns white, then the red is left
        add((depth > 0.88) * (brick > 0.35), "silver", 0.75 * np.exp(-max(0.0, s.since - 0.75) / 0.4))
        add(fresh, "silver", 1.4)

    rgb *= s.light

    # --- the seat, and everybody else ------------------------------------------------------
    st["sat"] += ((second and raging) - st["sat"]) * (1 - np.exp(-beats / 0.5))
    seat = np.maximum((st["seat"] < 0.26) * 1.0, (np.abs(st["seat"] - (0.3 + 0.3 * (1 - st["kick"]))) < 0.05) * st["kick"] * drive * 0.8)
    breath = 0.5 + 0.12 * np.sin(1.3 * f.t) + 0.5 * st["kick"] * drive
    add(seat, "velvet", breath * (1 - st["sat"]) * (0.35 + 0.65 * s.light))
    if st["sat"] > 0.02:
        turn = np.full(7, 0.16)
        turn[ear.beats * 3 % 7] = turn[(ear.beats * 3 + 4) % 7] = 0.25 + 0.95 * st["kick"]
        add(st["others"] @ turn, "velvet", st["sat"] * s.light)
        rgb[st["seat"] < 0.3] *= 1 - st["sat"]

    # The way out, when nothing's playing
    lull = np.clip((s.calm - 6) / 4, 0, 1) * (1 - storm)
    if s.opened > 16 and lull > 0:
        way = (np.maximum(np.abs(x + 1), np.abs(y - 1)) < 0.14) & (z > 0.8)
        add(way, "exit", 0.75 * lull * s.light)

    # --- the hero: what's on the screen -----------------------------------------------------
    loud = s.hero_light * alive * (0.6 + 0.6 * h.shine) * (1 - 0.35 * hush)
    white, red = eye(depth, across, y, st["open"], st["gaze"], 0.16)
    rgb *= (1 - 0.85 * (depth > 0.88) * h.shine * min(1.0, s.since / 4))[:, None]
    add(white, "silver", 1.1 * loud)
    add(red, "velvet", 1.5 * loud)

    # Every note's frame leaves the screen, runs down the long rails and goes over your head
    if st["shots"]:
        long_rail = (np.abs(across) > 0.88) & (np.abs(y) > 0.88)
        st["shots"] = [a + beats / 1.5 for a in st["shots"] if a < 1.35]
        for i, a in enumerate(st["shots"]):
            head = -depth - (-1 + 2 * min(a, 1.0))
            dash = long_rail * (head < 0.02) * (head > -0.34) if a < 1 else (depth < -0.88) * np.ones(len(z))
            add(dash, "silver" if i % 2 else "lamp", (1.1 if a < 1 else 0.8 * (1.35 - a) / 0.35) * s.hero_light)
