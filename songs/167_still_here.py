"""An old house, still standing. The cube is its frame, and each of its eight corners is a room
with one window: a hard-sided patch of lamplight with the dark cross of the window bars in it.

The voice is somebody at home. Every syllable carries the lamp to another room, its blind goes up
as far as the note is loud, and the last room is left glowing like a coal. Kicks are footsteps
walking round the floorboards. A car goes by outside and throws a slanting window of cold light.
Then the guests arrive, one more every eight bars: dots that walk the frame and light each room
they come into. In the breakdown the house sleeps, and a crescent moon slides over the frame.
Until the party somebody is up with a light on the stairs: thick stepped flights slant from floor
to roof up two facing walls, and every bar the light leaves them and climbs the other two.

First drop, the party: four windows burst on in gold, the other four answer on the next beat, and
they trade places for a bar, then swap slower while the shadows of dancers pass. Second drop, the front door: it's flung open and half
the house is gold up to a dead straight diagonal, the other half black. Then it narrows to a beam
with the dancers in it. Later two doors open at once, one low and one high, gold where they cross.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, Walkers, TAU

API = 1
SONG = {"title": "02 - Still Here (club mix) (feat. ESKA)", "artist": "", "bpm": 131.98, "seconds": 387}
SWATCHES = {"lamp": "#ff9a2e", "flame": "#ffc766", "rose": "#ff3a4c", "coal": "#c22a05",
            "paper": "#e0247a", "moon": "#3f6dff", "glass": "#a9d4ff"}
WALK = (0, 1, 5, 7, 3, 2, 6, 4)  # through the rooms by the doors between them
FIRST = ("rooms", "door", "guests", "floors")   # what goes on after the first drop, eight bars each
SECOND = ("door", "floors", "cross", "guests")  # and after the second


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    corner = np.asarray(cube.corner_xyz)
    rooms = np.abs(cube.xyz[:, None] - corner[None]).max(axis=2).T.astype(np.float32)  # metres into each
    # The bars: a dark cross in every window, about a hand wide
    into = np.sort(np.abs(cube.xyz[:, None] - corner[None]), axis=2)[:, :, 2].T
    bars = np.abs(into - 0.56) > 0.055
    # How far round from each post, 0 along one wall and 1 along the other. Opposite posts are pairs.
    doors = []
    for c in corner[[0, 5, 1, 4]]:
        dx, dz = np.abs(x - c[0]), np.abs(z - c[2])
        doors.append((np.arctan2(dz, dx) / (np.pi / 2)).astype(np.float32))
    around = (np.arctan2(z, x) / TAU % 1).astype(np.float32)
    # A flight of six treads up every wall, cut where the frame crosses it. Facing walls are pairs.
    flights = []
    for up, wall in ((x, z), (-z, x), (-x, -z), (z, -x)):
        go = np.clip((up + 1.3) / 2.6, 0, 0.999) * 6
        tread = (go // 1) / 6 * 2.6 - 1.3
        flights.append((wall > 0.95) & (y > tread - 0.9) & (y < tread + 0.6) & ((go % 1 > 0.16) | (np.abs(up) > 1)))
    # A door ajar: its post, the lintel along one wall and the sill along the other, a big square Z
    ajar = []
    for c in corner[[0, 5, 1, 4]]:
        dx, dz = np.abs(x - c[0]), np.abs(z - c[2])
        ajar.append(((dz < 0.36) & (y > 1.0) & (dx < 2.0)) | ((dx < 0.36) & (y < -1.0) & (dz < 2.0)))
    return {"hero": Hero("voice", 280, 1100), "score": Score(), "at": Place(cube),
            "rooms": rooms, "bars": bars, "wide": ((rooms < 1.2) & bars).astype(np.float32),
            "hall": ((rooms < 0.62) & bars).astype(np.float32),
            "xyz": cube.xyz.astype(np.float32), "y": y, "doors": doors,
            "hinge": [np.hypot(x - c[0], z - c[2]) < 0.2 for c in corner[[0, 5, 1, 4]]],
            "stairs": [np.any([np.hypot(x - c[0], z - c[2]) < 0.36 for c in corner[list(two)]], axis=0)
                       for two in ((0, 5), (1, 4))],
            "flights": flights, "rise": (x, -z, -x, z), "ajar": ajar, "around": around, "boards": (y < -1.0) & (around * 20 % 1 < 0.55),
            "even": np.array([bin(i).count("1") % 2 == 0 for i in range(8)]),
            "tint": np.array([0, 1, 1, 0, 1, 0, 0, 1]),
            "guests": Walkers(cube, 6), "trail": np.zeros((cube.n, 3), np.float32),
            "hello": np.zeros((8, 3), np.float32), "dancing": False, "asleep": False, "back": 99.0,
            "glow": np.zeros(8), "party": np.zeros(8), "room": 0, "step": 0, "foot": np.zeros(2),
            "feet": np.array([0.0, 0.04]), "clock": 0.0, "level": 0.0, "swing": 9.0, "post": 0, "beats": 0,
            "car": 0.0, "moon": 0.0}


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


def doorway(st, post, t, flung):
    """The light through a door that opened t beats ago, and the edge of the door itself."""
    turn = st["doors"][post]
    if flung:  # half the house at once, then it narrows to a beam
        edge, near = 0.5, 0.0
        if t > 1:
            edge, near = 0.5 + 0.2 * min(1, t - 1), 0.34 * min(1, t - 1)
    else:
        ajar = 1 - np.exp(-t / 0.3) * np.cos(2.2 * t)
        edge = 0.06 + 0.68 * ajar
        near = max(edge - 0.4, np.clip((t - 2.8) / 1.1, 0, 1) ** 2 * edge)
    return (turn < edge) & (turn >= near), np.abs(turn - edge) < 0.035


def visit(st, c, count, pace, beats, bright, rgb):
    """The guests: dots that walk the frame, light every room they come into and leave a trail."""
    g = st["guests"]
    was = g.start.copy()
    # On the beat they stride, between beats they nearly stand
    g.move(pace * beats * (1 + 0.85 * np.cos(TAU * st["clock"])))
    st["trail"] *= np.float32(np.exp(-beats / 0.45))
    st["hello"] *= np.float32(np.exp(-beats / 0.7))
    if bright < 0.02:
        return
    coats = np.stack([c[k] for k in ("rose", "glass", "paper", "lamp", "rose", "moon")])
    dots = g.light(0.36)[:, :count] > 0.3
    for i in range(count):
        st["trail"][dots[:, i]] = coats[i]
        if g.start[i] != was[i]:  # through a door. Two in one room and it turns gold.
            room = st["hello"][g.start[i]]
            room[:] = c["flame"] if room.max() > 0.25 else coats[i]
    rgb += np.maximum(st["trail"], st["hall"].T @ st["hello"]) * bright


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, y, beats = s.ear, st["y"], f.dt / s.span
    if f.discontinuity:
        for k in ("glow", "party", "foot", "trail", "hello"):
            st[k][:] = 0
        st["swing"] = st["back"] = 99.0
        st["dancing"] = st["asleep"] = False
    st["clock"] += beats
    st["swing"] += beats
    st["back"] += beats
    alive = min(1.0, 4 * f.energy)
    hush = 1 - 0.55 * h.shine
    if s.drop:
        st["beats"], st["swing"], st["back"], st["asleep"] = 0, 0.0, 99.0, False
        st["party"][:], st["post"] = 0.0, 1
        st["trail"][:] = st["hello"][:] = 0
    elif ear.beat:
        st["beats"] += 1
        if s.calm > 12:
            st["asleep"] = True
        elif st["asleep"] and ear.drive > 0.6:  # the beat came home, though it isn't a chorus
            st["asleep"] = False
            if s.drops:
                st["back"], st["swing"], st["post"] = 0.0, 0.0, 0  # the other half of the house
    # The party's on: held through small dips so it can't flicker
    goal = 1.0 if st["back"] < 16 else max(s.storm, 0.6 * (s.drops > 0 and ear.drive > 0.75))
    st["level"] = level = goal if s.drop else st["level"] + (goal - st["level"]) * (1 - np.exp(-beats / (1 if goal > st["level"] else 3)))
    if s.drops or s.opened > 64:
        st["dancing"] = level > (0.28 if st["dancing"] else 0.45)
    else:
        st["dancing"] = False
    power = min(1.0, 1.5 * level) * alive
    scene = (SECOND if s.drops >= 2 else FIRST)[s.scene % 4] if st["dancing"] else ""
    if scene == "door" and s.scene >= 4:
        scene = "cross"
    if st["back"] < 16:
        scene = "cross"
    sway = np.sin(np.pi * st["clock"])
    calm = np.clip((s.calm - 3) / 6, 0, 1)
    verse = not scene and calm < 0.5
    arrived = int(np.clip((s.opened - 96) // 32 + 2, 0, 4)) if s.opened >= 96 else 0

    # Kicks: footsteps on the boards, upstairs every other scene
    if ear.beat and s.drive > 0.3:
        st["step"] += 1
        i = st["step"] % 2
        st["feet"][i] = (st["feet"][1 - i] + 0.055) % 1
        st["foot"][i] = 1.0
    st["foot"] *= np.exp(-beats / 0.9)
    if verse:
        floor = y > 1.0 if s.scene % 2 else y < -1.0
        for spot, on in zip(st["feet"], st["foot"]):
            gap = np.abs((st["around"] - spot + 0.5) % 1 - 0.5)
            rgb += ((gap < 0.026) & floor)[:, None] * c["rose"] * (on * alive)

    # A car outside: a slanting window thrown along the walls, until people start to come
    if verse and s.opened > 24 and not arrived:
        st["car"] = (st["car"] + 0.0625 * beats) % 1
        u = ((st["around"] - st["car"] - 0.06 * y + 0.5) % 1 - 0.5) / 0.06
        pane = (np.abs(u) < 1) & (np.abs(u) > 0.1) & (np.abs(y + 0.1) > 0.09)
        rgb += pane[:, None] * (c["moon"] * 0.7 + c["glass"] * 0.25) * (alive * hush)

    # Asleep: a crescent moon, one ball with another cut out of it, slides over the house
    if calm > 0.02:
        st["moon"] += 0.022 * beats
        a = TAU * st["moon"]
        spot = np.array([1.15 * np.cos(a), 0.75 * np.cos(0.6 * a + 0.5), 1.15 * np.sin(a)], np.float32)
        bite = spot + np.array([-0.6 * np.sin(a), 0.25, 0.6 * np.cos(a)], np.float32)
        far = [np.square(st["xyz"] - p).sum(axis=1) for p in (spot, bite)]
        crescent = (far[0] < 1.05 ** 2) & (far[1] > 0.92 ** 2)
        rgb += crescent[:, None] * c["moon"] * (calm * alive * (1 - 0.4 * h.shine))
    # Something down in the cellar: light between the floorboards, only when the bass is all there is
    cellar = np.clip((ear.rumble - 0.5) / 0.3, 0, 1) * np.clip(2 - 2.2 * s.drive, 0, 1)
    if cellar > 0.02 and not scene:
        rgb += st["boards"][:, None] * c["coal"] * (cellar * alive)

    # A light on the stairs: up two facing walls, then the other two. Shut away before the party.
    if not scene and (not s.drops or calm > 0.02):
        turn, t = divmod(st["clock"] / 4, 1)
        climb = min(1.0, t * 4 / 1.5) * 2.8 - 1.4
        high = -1.4 + 2.8 * np.clip((s.togo - 2) / 10, 0, 1)
        up = gone = False
        for i, (flight, along) in enumerate(zip(st["flights"], st["rise"])):
            if i % 2 == int(turn) % 2:
                up = up | (flight & (along < climb))
            elif climb < 1.35:
                gone = gone | (flight & (along > climb))
        night = c["moon"] * 0.6 + c["glass"] * 0.3
        tone = c["lamp"] * (1 - calm) + night * calm if s.drops else c["lamp"]
        there = 1.0 if not s.drops else calm
        lit = (up | gone) & (y < high)
        post = tone * (max(alive, 0.45) * (0.85 - 0.25 * h.shine) * there)
        rgb[lit] = np.maximum(rgb[lit], post) if s.drops else post  # fades in over what's there

    # The guests, a few in the verse and a crowd at the party
    crowd = scene == "guests"
    visit(st, c, 6 if crowd else arrived, 0.5 if crowd else 0.25, beats,
          power * (1 - 0.2 * h.shine) if crowd else alive * (1 - 0.3 * h.shine) if verse and arrived else 0.0, rgb)

    # The party: four rooms, then the other four
    want = np.zeros(8)
    if scene in ("rooms", "floors"):
        turn = (st["beats"] // 2) % 2 == 0
        if scene == "floors":  # one floor is packed, somebody runs round the other. They swap every bar.
            packed = st["beats"] // 4 % 2
            want[np.arange(8) // 2 % 2 == packed] = 1.0
            want[(0, 1, 5, 4)[st["beats"] % 4] + 2 * (1 - packed)] = 1.0
        else:
            want[st["even"] == turn] = 1.0
        if s.since < 4 and s.drops == 1:  # gold, then the answer, there and back for a bar
            want[:] = st["even"] == (s.since % 2 < 1)
    st["party"] += (want - st["party"]) * (1 - np.exp(-beats / np.where(want > st["party"], 0.04, 0.16)))
    if st["party"].max() > 0.02:
        first = s.drops == 1 and s.since < 4
        tone = np.tile(c["flame"], (8, 1)) if first else np.stack((c["rose"], c["paper"]))[st["tint"]]
        lit = (st["party"] * (0.75 + 0.25 * ear.thump if not first else 1.0))[:, None] * tone
        shade = 1.0 if first else dancers(st, 5, sway)[:, None]
        rgb += (st["wide"].T @ lit.astype(np.float32)) * shade * (power * (1 - 0.2 * h.shine))
        if first:  # and two whole posts with them, from the floor to the roof
            rgb[st["stairs"][int(s.since) % 2]] = c["flame"] * power

    # The front door, thrown open again every bar from another post
    if scene in ("door", "cross"):
        if ear.beat and st["beats"] % 4 == 0 and st["swing"] > 2:
            st["swing"], st["post"] = 0.0, (st["post"] + 1) % 4
        t, post = st["swing"], st["post"]
        flung = s.since < 4 or st["back"] < 4
        beam, leaf = doorway(st, post, t, flung)
        shade = dancers(st, 5, sway) if not (flung and t < 1) else np.ones(len(y), np.float32)
        glow = power * (1 - 0.3 * h.shine) * (0.7 + 0.3 * ear.thump if not flung else 1.0)
        if scene == "cross" and not (flung and t < 1):  # the door across the house opens too, upstairs
            other, leaf2 = doorway(st, post ^ 1, t, flung)
            beam, other, leaf = beam & (y < 0.55), other & (y > -0.55), (leaf & (y < 0.55)) | (leaf2 & (y > -0.55))
            both = beam & other
            rgb += (shade * (beam & ~both))[:, None] * c["rose"] * glow
            rgb += (shade * (other & ~both))[:, None] * c["paper"] * glow
            rgb += (shade * both)[:, None] * c["flame"] * glow
        else:
            rgb += (beam * shade)[:, None] * (c["flame"] if flung else c["lamp"]) * glow
        frame = leaf | st["hinge"][post]
        if not flung:  # and when it's nearly shut, light still shows over it and under it
            frame = frame | st["ajar"][post]
        rgb[frame] = c["paper"] * (power * hush)
    # One dark beat before a chorus, even with no breakdown to fall out of
    held = 0.0 if s.togo < 1 and s.hero_light < 0.5 else 1.0
    rgb *= s.light * held

    # The voice: a lamp carried from room to room, coals where it's been
    if h.note:
        st["room"] = (st["room"] + 1) % 8
        st["glow"][WALK[st["room"]]] = 1.0
    here = WALK[st["room"]]
    fade = np.full(8, 0.7 + 0.3 * calm)
    if h.on:
        fade[here] = 8.0
    st["glow"] *= np.exp(-beats / fade)
    shown = s.hero_light * held * np.clip(s.since / 0.5 - 1, 0, 1)  # the drop's first half beat is its own
    if shown > 0.01:
        for i in np.flatnonzero(st["glow"] > 0.12):
            g = st["glow"][i]
            blind = 0.42 + 0.58 * min(1.0, h.level) if i == here else 0.98  # up as far as the note is loud
            tone = c["flame"] * (g * (0.4 + 0.6 * h.level)) if i == here else c["coal"] * (0.55 * g)
            around = st["rooms"][i] < (1.12 if i == here else 0.98)  # a dark wall round it keeps it clear
            rgb[around] *= 1 - min(1.0, g * 1.5) * shown
            rgb[(st["rooms"][i] < blind) & st["bars"][i]] += tone * (shown * alive)
    np.clip(rgb, 0, 1, out=rgb)
