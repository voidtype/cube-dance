"""The king of the jungle comes to town. A plum ape with a mustard chest and a wonky tin crown fills the front of the
frame: crown on the top rail, arms down the posts, fists that swing in along the floor, one for the kick and one for the
snare. At home every thump makes the lime leaves hop. Then the leaves turn to rows of putty-coloured windows, and each thump
brings one blind down.

At the drop every blind slams, he shrugs, and up the post he goes, over the top and down the other side, a grab for each
beat, drumming on the building. The blinds are leaf green: the kick shuts every other one, the snare swaps
them, and both hits bang on the corners, the kick low and the snare high. Eight bars on they ripple away from
his fists, then each wall opens as far as its own sound, then a second ape comes the other way. The singer
switches on one bright window for every word, and in a breakdown he goes home to his leaves.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Bongo Bong - Original Mix", "artist": "Ed Solo/Deekline", "bpm": 175, "seconds": 323}
SWATCHES = {"plum": "#7a12a8", "mustard": "#ffa800", "tin": "#c4e4f4", "leaf": "#7dff00", "putty": "#d9a06a", "lamp": "#fff0c0"}
FLOORS = 5  # windows on every edge


def setup(cube):
    at = Place(cube)
    use = np.flatnonzero((at.z > 0.72) | (np.abs(at.y) > 0.72) & (np.abs(at.x) > 0.72) & (at.z > -0.72))
    x, y, z = (v[use].astype(np.float32) for v in (at.x, at.y, at.z))
    front = z > 0.72
    post, rail = front & (np.abs(x) > 0.72), front & (np.abs(x) <= 0.72)
    along = np.where(front, np.where(post, y, x), z)
    # Which wall: 0 left post, 1 top, 2 right post, 3 floor, then the four side rails
    wall = np.where(post, np.where(x < 0, 0, 2), np.where(y > 0, 1, 3))
    wall = np.where(front, wall, 4 + 2 * (x > 0) + (y > 0))
    cell = np.floor((along + 0.72) / 1.44 * FLOORS)
    frac = (along + 0.72) / 1.44 * FLOORS - cell
    glass = (np.abs(along) < 0.72) & (np.abs(frac - 0.5) < 0.42)
    # A blind comes down on a post and closes from both ends on a rail. 0 is the last part to shut
    slit = np.where(post, (frac - 0.08) / 0.84, np.abs(2 * frac - 1) / 0.84)
    lap = np.where(np.abs(x) > np.abs(y), np.where(x < 0, 1 + y, 5 - y), np.where(y > 0, 3 + x, 7 - x)).astype(np.float32)
    window = np.where(glass, wall * FLOORS + np.clip(cell, 0, FLOORS - 1), 0).astype(int)
    middle = (np.arange(FLOORS) + 0.5) / FLOORS * 1.44 - 0.72
    spots = np.concatenate((1 + middle, 3 + middle, 5 - middle, 7 - middle, np.full(5, 0.0), np.full(5, 2.0), np.full(5, 6.0), np.full(5, 4.0)))
    face = np.flatnonzero(front)
    fx, fy = x[face], y[face]
    return {"hero": Hero("voice", 260, 1300), "score": Score(), "use": use, "along": along.astype(np.float32),
            "strip": (at.run[use] * 37) % 1024, "tuft": cube.rng.random(1024).astype(np.float32),
            "near": np.where(front, 1.0, 0.55).astype(np.float32), "glass": glass, "window": window, "slit": slit.astype(np.float32),
            "spots": spots, "parity": (np.arange(40) + np.arange(40) // FLOORS) % 2, "wall": np.arange(40) // FLOORS,
            "face": face, "fx": fx, "fy": fy, "lap": lap[face], "arms": (np.abs(fx) > 0.72), "sill": fy < -0.8,
            "top": fy > 0.8, "low": (np.abs(fx) > 0.72) & (fy < -0.45), "high": (np.abs(fx) > 0.72) & (fy > 0.45), "order": cube.rng.permutation(40),
            "blind": np.zeros(40), "down": 0, "thumps": 0, "flip": 0, "left": 0.0, "right": 0.0, "climb": 0.0, "at": 0.0,
            "wave": 9.0, "wave_at": 0.0, "lamps": [], "word": 0, "tilt": 0.0, "city": 0.0}


def ape(pic, st, c, where, heading, fist, thump, power):
    """An ape seen from the side of the building: plum, mustard chest, crown towards where he's going."""
    gap = (st["lap"] - where + 4) % 8 - 4
    pic[np.abs(gap) < 0.95] = 0
    size = np.abs(gap)
    pic[size < 0.76] = c["plum"] * np.float32(power * (0.75 + 0.25 * thump))
    pic[size < 0.24 + 0.10 * thump] = c["mustard"] * np.float32(power * (0.70 + 0.30 * thump))
    ahead = gap * heading
    pic[(ahead > 0.80) & (ahead < 0.94)] = c["tin"] * np.float32(power)
    if fist > 0.08:  # he pounds with the arm in front, then the one behind
        reach = 1.18 if st["flip"] % 2 else -1.05
        pic[np.abs(ahead - reach) < 0.20] = c["mustard"] * np.float32(power * fist)


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = np.float32(min(1.0, 3 * f.energy))
    if f.discontinuity:
        st["lamps"].clear()
        st.update(wave=9.0, left=0.0, right=0.0)

    climbing = s.drops > 0 and s.drive > 0.5 or s.storm > 0.8
    scene = (s.scene + 2 * max(0, s.drops - 1)) % 4
    home = not climbing and (s.calm > 6 if s.drops else st["thumps"] < 150)
    st["city"] += ((not home) - st["city"]) * (1 - np.exp(-beats / 1.5))
    fade = np.exp(-beats / 0.45)
    st["left"], st["right"] = st["left"] * fade, st["right"] * fade
    hit = ear.kick or ear.snap
    if ear.kick:
        st["left"] = 1.0
    if ear.snap:
        st["right"] = 1.0
    if hit:
        st["thumps"] += 1
        st["flip"] = 1 if ear.snap else 0
        st["wave"], st["wave_at"] = 0.0, st["at"]
        st["down"] = st["down"] + 1 if st["down"] < 26 else 0
    st["wave"] += beats
    thump = max(st["left"], st["right"])
    out = np.zeros((len(st["use"]), 3), np.float32)
    pic = np.zeros((len(st["face"]), 3), np.float32)
    fx, fy, lap = st["fx"], st["fy"], st["lap"]

    # --- the leaves, at home ----------------------------------------------------------------
    if st["city"] < 0.97:
        hop = 0.17 * thump + 0.03 * np.sin(2 * np.pi * f.t / s.span / 8)
        spot = (st["along"] - hop + 1.5) * 5.5
        tuft = st["tuft"][(st["strip"] + spot.astype(int) * 13) % 1024]
        leaf = (tuft < 0.42) & (spot % 1.0 < 0.35 + tuft)
        out += c["leaf"] * (leaf * st["near"] * alive * np.float32((1 - st["city"]) * (0.26 + 0.42 * thump)))[:, None]

    # --- the windows and their blinds ----------------------------------------------------------
    if st["city"] > 0.03 or climbing:
        shut = np.zeros(40)
        if not climbing:
            shut[st["order"][:st["down"]]] = 1.0
        elif s.since < 2:
            shut[:] = 1.0
        elif scene == 1:  # they ripple away from his fists
            far = np.abs((st["spots"] - st["wave_at"] + 4) % 8 - 4)
            shut = (np.abs(far - 4.0 * st["wave"]) < 0.8) * 1.0
        elif scene == 2:  # each wall listens to its own part of the song
            levels = np.array([ear.rumble, h.level, ear.crack, ear.thump, ear.air, ear.air, ear.voice, ear.voice])
            shut = 1 - np.clip(1.15 * levels, 0.12, 1)[st["wall"]]
        else:
            shut = 0.92 * ((st["parity"] + st["flip"]) % 2 == 0)
        st["blind"] += (shut - st["blind"]) * (1 - np.exp(-beats / 0.10))
        seen = st["glass"] & (st["slit"] < (1 - st["blind"])[st["window"]])
        power = 0.74 + 0.26 * thump if climbing else 0.34 + 0.12 * thump
        out += c["putty"] * (seen * st["near"] * alive * np.float32(power * max(st["city"], climbing)))[:, None]
        if climbing and s.since >= 2:
            cloth = st["glass"] & ~seen
            out += c["leaf"] * (cloth * st["near"] * alive * np.float32(0.34 + 0.36 * thump))[:, None]
    pic += out[st["face"]]
    if climbing and s.since >= 2:  # the whole building takes the blow
        for part, blow in ((st["low"], st["left"]), (st["high"], st["right"])):
            if blow > 0.12:
                pic[part] = c["mustard"] * np.float32(blow) * alive

    # --- the king ----------------------------------------------------------------------------------
    st["tilt"] += ((0.12 if st["word"] % 2 else -0.12) - st["tilt"]) * (1 - np.exp(-beats / 0.25))
    if s.drop:
        st["climb"] = 0.0
    if not climbing or s.since < 2:
        shrug = climbing
        swell = max(0.0, 1 - s.since / 2) if shrug else 0.0
        body = alive * np.float32(1.0 if shrug else 0.46 + 0.25 * thump)
        arm = st["arms"] & (fy < (0.95 if shrug else 0.30 + 0.12 * thump)) & (fy > -0.72)
        pic[arm] = c["plum"] * body
        # Chest in the middle of the floor, with a fist swinging in from either side
        pic[st["sill"]] = 0
        for side, blow in ((-1, st["left"]), (1, st["right"])):
            fist = st["sill"] & (np.abs(fx - side * (0.88 - 0.42 * blow)) < 0.14)
            pic[fist] = c["plum"] * body
            if blow > 0.1:
                pic[fist] = c["mustard"] * np.float32(blow) * alive
        pic[st["sill"] & (np.abs(fx) < 0.26 + 0.10 * thump + 0.5 * swell)] = c["mustard"] * alive * np.float32(0.50 + 0.50 * thump)
        # The crown sits crooked, and tips the other way for each word
        lean = fx - st["tilt"]
        wide = 0.42 + 0.6 * swell
        head = st["top"] & (np.abs(lean) < wide + 0.1)
        pic[head] = 0
        teeth = head & (np.abs(lean) < wide) & ((lean / 0.21) % 1.0 < 0.62)
        pic[teeth] = c["tin"] * alive * np.float32(0.55 + 0.45 * max(h.level, swell))
    if climbing and s.since >= 2:
        if ear.beat:
            st["climb"] += way * 0.5
        st["at"] += (st["climb"] - st["at"]) * (1 - np.exp(-beats / 0.16))
        turn = st["at"] % 11.0  # up one post, over the top, down the other, and back
        up = turn < 5.5
        place = 0.25 + (turn if up else 11.0 - turn)
        ape(pic, st, c, place, 1 if up else -1, thump, st["left"], float(alive))
        if scene == 3:  # his rival, coming the other way
            ape(pic, st, c, 6.0 - place, -1 if up else 1, thump, st["right"], float(alive))

    pic *= np.float32((1 - 0.15 * h.shine) * s.light)
    out *= np.float32(s.light)

    # --- the singer: one bright window for every word --------------------------------------------------
    if h.note:
        st["word"] += 1
        st["lamps"] = st["lamps"][-2:] + [[0.0, st["spots"][(st["word"] * 7) % 15]]]
    for i, lamp in enumerate(st["lamps"]):
        lamp[0] += 0.0 if h.on and i == len(st["lamps"]) - 1 else beats
        glow = np.exp(-lamp[0] / 0.7)
        if glow > 0.08:
            pic[np.abs(lap - lamp[1]) < 0.125] = c["lamp"] * np.float32(glow * s.hero_light) * alive
    out[st["face"]] = pic
    rgb[st["use"]] += out
