"""Sidescan sonar over a wreck. A thin amber line crawls along the floor and leaves a grainy strip of picture
behind it: ribs down one side, a long fallen mast, a hull plate with a hole in it. Above, the towfish sends a
ping at each bass note, a shell of sound that swells until the floor answers. The drop stands the ship upright
and shows how it sank: the cube is hung with rows of portholes, still lit, and a hard white waterline comes
up tilted from one floor corner, jolting with the bass and putting them out row by row, down to the last one.
Then the ribs go down past you, bow first into that corner, and sonar shells knock on the hull. In later drops
she breaks her back, and two waterlines climb from opposite ends to meet amidships.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, inside, skin

API = 1
SONG = {"title": "What It Was", "artist": "Waeys", "bpm": 174, "seconds": 242}
SWATCHES = {"amber": "#ff9a10", "rust": "#b03c00", "bone": "#ffe6b0", "deep": "#00485a"}
BOW = np.array([0.52, -0.68, 0.52], np.float32)  # the way she goes down: the near floor corner


def setup(cube):
    p = cube.xyz.astype(np.float32)
    at = Place(cube)
    x, y, z = p.T
    # The picture on the floor, 0-1, one part of the wreck to each side
    front, back = z > 1.1, z < -1.1
    left, right = x < -1.1, x > 1.1
    pic = 0.12 + 0.20 * (at.grain > 0.72)  # sand
    ribs = np.abs((x * 1.9) % 1.0 - 0.5) < 0.24
    pic = np.where(front, np.where(ribs, 1.0, 0.02), pic)
    mast = (z > -0.95) & (z < 0.75)
    pic = np.where(right & ~front, np.where(mast, 0.9, 0.05), pic)
    hole = np.abs(z + 0.15) < 0.38
    pic = np.where(left & ~front, np.where(hole, 0.0, np.where(at.grain > 0.25, 0.8, 0.3)), pic)
    spars = np.abs((x * 0.95 + 0.2) % 1.0 - 0.5) < 0.15
    pic = np.where(back, np.where(spars, 0.8, pic * 0.6), pic).astype(np.float32)
    # Portholes: hard lights at even steps along every edge, and the corners as deckhouses
    step = 0.325
    line = np.abs(p) < 1.12
    along = np.where(line[:, 0], x, np.where(line[:, 1], y, np.where(line[:, 2], z, 9)))
    port = (np.abs((along / step) % 1.0 - 0.5) < 0.17) & (along < 5)
    return {"hero": Hero("bass"), "score": Score(), "at": at, "p": p, "pic": pic, "port": port.astype(np.float32),
            "floor": (y < -1.1), "bow": p @ BOW, "scan": 0.0, "seen": np.full(cube.n, 9.0, np.float32),
            "pings": [], "knocks": [], "water": 0.0, "ribs": 0.0, "speed": 0.0, "kick": 0.0, "jolt": 0.0, "lamp": 0.0}


def render(f, rgb):
    v, c, at, p = f.state, f.colour, f.state["at"], f.state["p"]
    h = v["hero"]
    s = v["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        v["pings"].clear(), v["knocks"].clear()
        v["seen"][:] = 9.0
    if s.drop:
        v["pings"].clear(), v["knocks"].clear()
        v["water"], v["ribs"] = 0.0, 0.0
    v["kick"] = max(ear.thump, v["kick"] * np.exp(-beats / 0.6))
    v["jolt"] = 1.0 if h.note else v["jolt"] * np.exp(-beats / 0.8)
    storm = s.storm
    wreck = 1.0 if s.drops and s.calm < 4 else 0.0
    v["lamp"] += (wreck - v["lamp"]) * (1 - np.exp(-beats / (0.05 if s.since < 1 else 3)))
    ship, survey = v["lamp"], 1 - v["lamp"]
    act = s.scene % 3

    def add(mask, colour):
        rgb[:] += mask[:, None] * colour

    # --- the survey: a line crawls over the floor and leaves the picture behind it
    before = v["scan"]
    v["scan"] = (before + beats / 24) % 1.0  # one pass in six bars, back and forth
    path = 1.42 * (2 * np.abs(2 * v["scan"] - 1) - 1)
    was = 1.42 * (2 * np.abs(2 * before - 1) - 1)
    lo, hi = min(path, was) - 0.02, max(path, was) + 0.02
    v["seen"] += beats
    if hi - lo < 0.6:
        v["seen"][(p[:, 0] > lo) & (p[:, 0] < hi)] = 0.0
    if survey > 0.02:
        fresh = np.exp(-v["seen"] / 26)
        answer = 0.55 + 0.45 * v["jolt"]
        picture = v["pic"] * v["floor"] * fresh * survey * alive * answer
        add(picture * 0.95, c["amber"])
        # After a while the survey finds more: the same marks stand up the posts, thin and rusty
        tall = min(1.0, s.opened / 96) if not s.drops else 0.7
        up = (p[:, 1] < -1.1 + 1.5 * tall) & ~v["floor"] & (v["port"] > 0)
        add(up * fresh * survey * alive * 0.5 * tall, c["rust"])
        near = np.abs(p[:, 0] - path)
        add(np.clip(1.6 - near / 0.035, 0, 1) * v["floor"] * survey * 1.1, c["bone"])
    if h.note and survey > 0.5:
        v["pings"] = v["pings"][-2:] + [[0.0, path]]
    fish = np.hypot(p[:, 0] - path, (p[:, 1] - 1.3) * 1.6)
    if survey > 0.02:
        add((fish < 0.13) * survey * alive * (0.35 + 0.8 * v["jolt"]), c["bone"])

    # --- the sinking
    if ship > 0.02:
        d = v["bow"]  # metres towards the bow corner, about -2.4 to 2.4
        two = s.drops >= 1
        if act == 0:
            # 28 beats to go under. Each bass note knocks her down a little further
            v["water"] = min(1.0, v["water"] + beats / 34 * (0.75 + 0.9 * v["jolt"]))
            if two:  # broken in half: the ends go up, the middle goes under last
                level = 2.15 * v["water"] + 0.04 * np.sin(np.pi * s.since)
                dry = 2.25 - np.abs(p[:, 0] * 0.95 + p[:, 2] * 0.35) - 0.25 * (p[:, 1] + 1.3) - level
            else:
                dry = 2.2 - d - 4.35 * v["water"] - 0.05 * np.sin(np.pi * s.since)
            shake = 0.72 + 0.38 * v["kick"]
            add(v["port"] * (dry > 0) * ship * shake, c["amber"])
            add((dry < 0) * (at.grain > 0.90) * ship * 0.6, c["deep"])
            add(np.clip(1.6 - np.abs(dry) / (0.10 + 0.09 * v["jolt"]), 0, 1) * ship * 1.1, c["bone"])
            # bubbles leave the drowned part
            rise = (p[:, 1] * 0.9 - 0.35 * s.since + 7 * at.lane) % 1.0
            add((rise < 0.05) * (dry < -0.1) * (at.lane < 0.5) * at.post * ship * 0.7, c["bone"])
        elif act == 1:
            # The frames of the hull go by, bow first, a rib to a beat
            v["ribs"] += beats * (0.5 + 0.9 * v["jolt"])
            v["water"] = 0.0
            q = d if not two else np.abs(p[:, 0]) * 1.5 - 0.6 * p[:, 1]
            row = (q - 0.62 * v["ribs"]) / 0.62
            k, part = np.floor(row), row % 1.0
            hot = (k + 40) % 4 == 0  # every fourth a bulkhead
            add((part < 0.22) * ship * np.where(hot, 0.0, 0.70 + 0.3 * v["kick"]), c["rust"] * 1.35)
            add((part < 0.40) * hot * ship * (0.85 + 0.3 * v["kick"]), c["amber"])
            add((part < 0.05) * hot * ship, c["bone"])
        else:
            # On the seabed. The bass knocks on the hull from the corner she went into
            v["water"] = 0.0
            keel = p[:, 1] < -1.1
            add(v["pic"] * keel * ship * (0.35 + 0.65 * v["kick"]), c["amber"])
            if h.note:
                v["knocks"] = v["knocks"][-2:] + [[0.0, len(v["knocks"]) % 2]]
        if act != 2:
            v["knocks"].clear()

    # --- pings from the towfish, and knocks on the wreck
    for ping in v["pings"]:
        ping[0] += beats
        if ping[0] < 5 and survey > 0.05:
            far = np.sqrt(np.square(p[:, 0] - ping[1]) + np.square(p[:, 1] - 1.3) + np.square(np.abs(p[:, 2]) - 1.3))
            add(skin(far - 0.8 * ping[0], 0.05) * np.exp(-ping[0] / 2.2) * survey * alive * 0.8, c["amber"])
    for knock in v["knocks"]:
        knock[0] += beats
        if knock[0] < 4:
            far = at.gaps[:, 5] * 2.6
            if s.drops >= 1:
                far = np.minimum(far, at.gaps[:, 0] * 2.6)
            add(inside(np.abs(far - 1.25 * knock[0]) - 0.11) * np.exp(-knock[0] / 3) * ship, c["bone"])
    rgb *= max(s.light, 0.0)
    # Last thing before the drop: one porthole, alone, on the corner where the water will come in
    wait = (1 - s.light) * s.hero_light
    if wait > 0.05:
        rgb += (inside(at.gaps[:, 5] * 2.6 - 0.30) * wait)[:, None] * c["amber"]
