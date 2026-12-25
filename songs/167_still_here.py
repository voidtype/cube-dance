"""An old house, still standing. The cube is its frame, and each of its eight corners is a room
with one window: a hard-sided patch of lamplight with the dark cross of the window bars in it.

The voice is somebody at home. Every syllable carries the lamp to another room and leaves the last
one glowing like a coal. Kicks are footsteps: two feet walking round the floorboards, upstairs in
the next scene. In the verses a car goes by outside and throws a slanting window of cold light
along the walls. In the breakdown the house sleeps: moonlight creeps over the frame, one lamp is on.

First drop, the party: every window bursts on for one beat, then four rooms swap with the other
four every two beats while the shadows of people dancing pass the windows. Second drop, the
front door: it's thrown open on a hinge at one post, a hard wedge of light swings across the
whole house with the dancers black inside it, and it swings again every bar from a different post.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "02 - Still Here (club mix) (feat. ESKA)", "artist": "", "bpm": 131.98, "seconds": 387}
SWATCHES = {"lamp": "#ff9a2e", "flame": "#ffc766", "rose": "#ff3a4c", "coal": "#c22a05",
            "paper": "#e0247a", "moon": "#3f6dff", "glass": "#a9d4ff"}
WALK = (0, 1, 5, 7, 3, 2, 6, 4)  # through the rooms by the doors between them


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    corner = np.asarray(cube.corner_xyz)
    rooms = np.abs(cube.xyz[:, None] - corner[None]).max(axis=2).T.astype(np.float32)  # metres into each
    # The bars: a dark cross in every window, about a hand wide
    into = np.sort(np.abs(cube.xyz[:, None] - corner[None]), axis=2)[:, :, 2].T
    bars = np.abs(into - 0.56) > 0.055
    # How far round from each post, 0 along one wall and 1 along the other
    doors = []
    for c in corner[[0, 5, 1, 4]]:
        dx, dz = np.abs(x - c[0]), np.abs(z - c[2])
        doors.append((np.arctan2(dz, dx) / (np.pi / 2)).astype(np.float32))
    return {"hero": Hero("voice", 280, 1100), "score": Score(), "at": Place(cube),
            "window": ((rooms < 0.98) & bars).astype(np.float32),
            "wide": ((rooms < 1.2) & bars).astype(np.float32), "y": y, "doors": doors,
            "hinge": [np.hypot(x - c[0], z - c[2]) < 0.2 for c in corner[[0, 5, 1, 4]]],
            "around": (np.arctan2(z, x) / TAU % 1).astype(np.float32),
            "even": np.array([bin(i).count("1") % 2 == 0 for i in range(8)]),
            "tint": np.array([0, 1, 2, 0, 1, 2, 0, 1]),
            "glow": np.zeros(8), "party": np.zeros(8), "room": 0, "step": 0, "foot": np.zeros(2),
            "feet": np.array([0.0, 0.04]), "clock": 0.0, "door": 0.0, "swing": 9.0, "post": 0, "beats": 0}


def dancers(st, count, sway):
    """1 in the light, 0 in somebody's shadow. Leaning people who drift round the house."""
    out = np.ones(len(st["y"]), np.float32)
    tall = (st["y"] + 1.3) / 2.6
    for i in range(count):
        lean = 0.045 * sway * (-1) ** i * (tall - 0.2)
        at = i / count + st["clock"] * (0.011 + 0.004 * (i % 3)) * (-1) ** (i // 2)
        gap = np.abs((st["around"] - at - lean + 0.5) % 1 - 0.5)
        out *= gap > 0.026 + 0.014 * (np.abs(tall - 0.6) < 0.25)
    return out


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, y, beats = s.ear, st["y"], f.dt / s.span
    if f.discontinuity:
        st["glow"][:] = st["party"][:] = st["foot"][:] = 0
        st["swing"] = 9.0
    st["clock"] += beats
    st["swing"] += beats
    alive = min(1.0, 4 * f.energy)
    hush = 1 - 0.55 * h.shine
    storm, clock = s.storm, st["clock"]
    if s.drop:
        st["beats"] = 0
        st["swing"], st["party"][:] = 0.0, 0.0
    elif ear.beat:
        st["beats"] += 1
    sway = np.sin(np.pi * clock)
    second = s.drops >= 2
    # Party and door take turns, and each drop starts with its own
    open_door = storm > 0.45 and (s.scene + (1 if second else 0)) % 2 == 1
    party = storm > 0.45 and not open_door
    calm = np.clip((s.calm - 3) / 6, 0, 1)

    # Kicks: footsteps on the boards, upstairs every other scene
    if ear.beat and s.drive > 0.3:
        st["step"] += 1
        i = st["step"] % 2
        st["feet"][i] = (st["feet"][1 - i] + 0.055) % 1
        st["foot"][i] = 1.0
    st["foot"] *= np.exp(-beats / 0.9)
    if not party and not open_door:
        level = y > 1.0 if s.scene % 2 else y < -1.0
        for spot, on in zip(st["feet"], st["foot"]):
            gap = np.abs((st["around"] - spot + 0.5) % 1 - 0.5)
            rgb += ((gap < 0.026) & level)[:, None] * c["rose"] * (on * alive)

    # A car outside, or the moon: a slanting window thrown along the walls
    outside = max(calm, 0.75 * (s.opened > 24)) * (1 - min(1, 2 * storm)) * alive
    if outside > 0.02:
        pace = 0.012 if calm > 0.5 else 0.0625
        st["car"] = (st.get("car", 0.0) + pace * beats) % 1
        u = ((st["around"] - st["car"] - 0.06 * y + 0.5) % 1 - 0.5) / (0.1 - 0.03 * calm)
        pane = (np.abs(u) < 1) & (np.abs(u) > 0.1) & (np.abs(y + 0.1) > 0.09)
        rgb += pane[:, None] * (c["moon"] * 0.9 + c["glass"] * 0.35 * (1 - calm)) * (outside * hush)

    tints = np.stack((c["lamp"], c["rose"], c["paper"]))
    # The party: four rooms, then the other four
    want = np.zeros(8)
    if party:
        turn = (st["beats"] // 2) % 2 == 0
        want[st["even"] == turn] = 1.0
        if s.since < 1:  # the party starts in every room at once
            want[:] = 1.0
        elif s.scene % 4 >= 2:  # later on it moves from floor to floor
            want = np.where((np.arange(8) // 2) % 2 == turn, 1.0, 0.0)
    st["party"] += (want - st["party"]) * (1 - np.exp(-beats / np.where(want > st["party"], 0.05, 0.16)))
    if st["party"].max() > 0.02:
        lit = (st["party"] * (0.72 + 0.28 * ear.thump))[:, None] * tints[st["tint"]]
        rgb += (st["wide"].T @ lit.astype(np.float32)) * (dancers(st, 5, sway) * storm * (1 - 0.25 * h.shine) * alive)[:, None]

    # The front door, thrown open again every bar from another post
    if open_door:
        if ear.beat and st["beats"] % 4 == 0 and st["swing"] > 2:
            st["swing"], st["post"] = 0.0, (st["post"] + 1) % 4
        t = st["swing"]
        ajar = 1 - np.exp(-t / 0.35) * np.cos(2.2 * t)
        shut = np.clip((t - 2.6) / 1.2, 0, 1) ** 2
        edge = 0.06 + 0.66 * ajar
        turn = st["doors"][st["post"]]
        beam = (turn < edge) & (turn > np.maximum(edge - 0.36, shut * edge))
        leaf = np.abs(turn - edge) < 0.035
        shade = dancers(st, 5, sway)
        warm = c["lamp"] * (0.62 + 0.38 * ear.thump)
        rgb += (beam * shade)[:, None] * warm * ((1 - 0.3 * h.shine) * storm * alive)
        rgb += (leaf | st["hinge"][st["post"]])[:, None] * c["paper"] * (storm * alive * hush)
    rgb *= s.light

    # The voice: a lamp carried from room to room, coals where it's been
    if h.note:
        st["room"] = (st["room"] + 1) % 8
        st["glow"][WALK[st["room"]]] = 1.0
    here = WALK[st["room"]]
    fade = np.full(8, 0.7 + 0.5 * calm)
    if h.on:
        fade[here] = 8.0
    st["glow"] *= np.exp(-beats / fade)
    for i in np.flatnonzero(st["glow"] > 0.12):
        g = st["glow"][i]
        if i == here:
            tone = c["flame"] * (g * (0.35 + 0.65 * h.level))
        else:
            tone = c["coal"] * (0.6 * g)
        patch = st["window"][i][:, None]
        rgb *= 1 - patch * min(1.0, g * 1.5) * s.hero_light
        rgb += patch * tone * (s.hero_light * alive)
    np.clip(rgb, 0, 1, out=rgb)
