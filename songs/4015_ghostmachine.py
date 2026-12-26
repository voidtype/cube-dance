"""The messiah built of brass on a hill in 1853. A preacher takes dictation from the dead and their machine goes
together one part a phrase: copper plates on the posts, zinc rods that pump up and down in them, two steel balls
hung from the top that swing out in turn and clack, a brass shuttle along the floor. Everyone waits for it to
breathe, and a sea-green pulse opens from the middle of the front, or did it? The drop is one huge heave that
throws every rod to the top. Then the mob is through the door: torches climb the posts, each hammer blow lands
somewhere on the front in white and knocks brass off both ways. When it goes quiet the machine is gone and the
green pulse is still beating.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Ghostmachine", "artist": "Culprate & Zenji", "bpm": 140.0, "seconds": 323}
SWATCHES = {"brass": "#f0a020", "copper": "#b8400c", "zinc": "#a9c4e6", "pulse": "#06f0a0",
            "torch": "#ff4a00", "blow": "#fff2d8"}
KNOBS = {"steam": Knob(1.0, 0.4, 1.6), "torches": Knob(1.0, 0.0, 1.4)}
PADS = {"hammer": Pad("fire", "blow"), "pulse": Pad("fire", "pulse")}


def setup(cube):
    x, y, z = np.asarray(cube.xyz, np.float32).T
    at = Place(cube)
    front = z > 0.95
    fi = np.flatnonzero(front)
    fx, fy = x[fi], y[fi]
    # Metres round the front frame, clockwise from the top left, for things that skid along it
    ring = np.select([fy >= np.abs(fx), fx >= np.abs(fy), -fy >= np.abs(fx)],
                     [fx + 1.35, 2.7 + 1.35 - fy, 5.4 + 1.35 - fx], 8.1 + 1.35 + fy)
    posts = [np.flatnonzero((sx * x > 0.95) & (sz * z > 0.95)) for sx, sz in ((-1, 1), (1, 1), (1, -1), (-1, -1))]
    return {"hero": Hero("bass"), "score": Score(), "at": at, "y": y, "front": front, "fi": fi, "ring": ring,
            "posts": posts, "up": [y[p] + 1.35 for p in posts],
            "top": np.flatnonzero(front & (y > 0.95) & (np.abs(x) < 1.02)), "x": x,
            "low": np.flatnonzero(front & (y < -0.95) & (np.abs(x) < 1.02)),
            "side": np.flatnonzero((np.abs(z) < 1.02) & (np.abs(x) > 0.95)), "deep": 1.35 - z,
            "reach": np.hypot(x, y) + 0.8 * np.maximum(0.95 - z, 0),
            "flame": np.flatnonzero((np.abs(x) > 0.95) & (np.abs(z) > 0.95) | (y < -0.95) & front),
            "rod": np.array([0.7, 1.9, 0.7, 1.9]), "goal": np.array([0.7, 1.9, 0.7, 1.9]), "turn": 0,
            "swing": 0.0, "clack": 9.0, "slide": 0.0, "slide_to": 0.0, "pulses": [], "last": 9.0, "blows": [],
            "since_blow": 9.0, "heave": 9.0, "amp": 0.0, "full": 1e-3, "made": 0.0, "torch": 0.0}


def render(f, rgb):
    st, k, c = f.state, f.knob, f.colour
    h, s = st["hero"], st["score"].follow(f, st["hero"])
    ear, beats, rng = s.ear, f.dt / s.span, f.cube.rng
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["pulses"], st["blows"] = [], []
        st.update(heave=9.0, clack=9.0, amp=0.0, torch=0.0)
    # Half of this song's weight is outside its marked chorus, so go by how loud it is as well
    busy = s.drive
    if f.audio.wave is not None and len(f.audio.wave):
        loud = float(np.sqrt(np.square(np.asarray(f.audio.wave)).mean()))
        st["amp"] += (loud - st["amp"]) * (1 - np.exp(-beats / 2.0))
        st["full"] = max(st["amp"], st["full"] * np.exp(-f.dt / 300), 1e-3)
        busy = max(busy * 0.8, float(np.clip((st["amp"] / st["full"] - 0.35) / 0.35, 0, 1)))
    if s.since < 20:
        busy = max(busy, 0.9)
    wrecked = s.drops > 0
    squeeze = float(np.clip(1 - s.togo / 12, 0, 1)) if s.togo < 90 else 0.0
    # One more part for every phrase. After the mob there's no machine unless it's being fought over.
    if busy > 0.25:
        st["made"] += beats / 32
    made = 9.0 if wrecked else 1.0 + st["made"] + 2.5 * (busy > 0.85)
    there = (busy if wrecked else max(busy, 0.38)) * alive * (1 - 0.8 * squeeze)
    kick, way = ear.thump * busy, -1 if f.reverse else 1

    # --- the rods: pairs of posts trade places on every beat ---
    if s.drop:
        st["heave"] = 0.0
        st["goal"][:] = 2.75
        st["rod"][:] = 0.1
    st["heave"] += beats
    heaving = st["heave"] < 4
    if ear.beat and not heaving:
        st["turn"] += 1
        n = st["turn"]
        long = 0.95 * (0.35 + 0.65 * busy)
        st["goal"][:] = [1.35 + long * (1 if (n + i) % 2 else -1) for i in range(4)]
        if wrecked and n % 8 >= 6:
            st["goal"][n % 2] = 0.35  # one of the front pair jams
        st["slide_to"] += way * (0.45 if n % 8 < 4 else -0.45)
    quick = 0.35 if heaving else 0.16 + 0.5 * (1 - busy)
    st["rod"] += (st["goal"] - st["rod"]) * (1 - np.exp(-beats / quick))
    st["slide"] += (st["slide_to"] - st["slide"]) * (1 - np.exp(-beats / 0.15))
    for i, (post, up) in enumerate(zip(st["posts"], st["up"])):
        near = 1.0 if i < 2 else 0.55
        end = float(st["rod"][i])
        head = np.abs(up - end) < 0.20
        plate = ((up / 0.34) % 1.0 < 0.4) & (up > end + 0.2)
        if i < 2:
            rgb[post] += c["copper"] * (plate * there * near * (0.55 + 0.35 * ear.rumble))[:, None]
        if made > 2:
            shaft = (up < end - 0.2) & (up > end - (1.05 if i < 2 else 0.6))
            rgb[post] += c["zinc"] * (shaft * there * near * (0.34 + 0.40 * kick))[:, None]
        rgb[post] += c["brass"] * (head * there * near * (0.8 + 0.4 * kick))[:, None]

    # --- the steel balls, hung in the middle of the top, swinging out in turn ---
    was = st["swing"]
    st["swing"] += beats * (1.0 if busy > 0.85 else 0.5)
    if ear.beat:  # keep the clack on the beat
        st["swing"] += 0.25 * (round(st["swing"] * 2) / 2 - st["swing"])
    st["clack"] = 0.0 if int(was) != int(st["swing"]) else st["clack"] + beats
    top, tx = st["top"], st["x"][st["top"]]
    if made > 3:
        out = np.sin(np.pi * st["swing"])
        for mine, sign in ((max(0.0, -out), -1), (max(0.0, out), 1)):
            ball = np.abs(tx - sign * (0.19 + 0.72 * mine)) < 0.17
            rgb[top] += c["zinc"] * (ball * there * 1.15)[:, None]
        ringing = np.abs(np.abs(tx) - 1.6 * st["clack"]) < 0.10
        rgb[top] += c["brass"] * (ringing * (st["clack"] < 0.8) * there * 0.9)[:, None]

    # --- the shuttle along the floor, and shafts that run back down the sides ---
    if made > 4:
        low, lx = st["low"], st["x"][st["low"]]
        bar = (lx + st["slide"]) / 0.9 % 1.0 < 0.45
        rgb[low] += c["brass"] * (bar * there * (0.45 + 0.45 * kick))[:, None]
    if made > 5:
        side = st["side"]
        far = st["deep"][side]
        high = st["y"][side] > 0
        length = np.where(high, 0.15 + 1.0 * h.level, 0.15 + 1.0 * kick)
        rgb[side] += c["copper"] * ((far < length) * there * 0.75)[:, None]

    # --- the mob ---
    fight = wrecked and busy > 0.5 and not heaving
    st["torch"] += ((busy if fight else 0.0) - st["torch"]) * (1 - np.exp(-beats / 0.8))
    if st["torch"] > 0.02:
        i = st["flame"]
        lane = st["at"].lane[i]
        lick = 0.6 + 0.4 * np.sin(TAU * (f.t * (1.1 + 1.6 * lane) + 7 * lane))
        big = 0.45 if s.scene % 2 else 1.0  # every other eight bars the machine fights back
        tall = 2.5 * big * st["torch"] * k["torches"] * (0.28 + 0.42 * ear.thump + 0.30 * h.level) * lick
        under = tall - (st["y"][i] + 1.35)
        lit = (under > 0)
        near = np.where(st["front"][i], 1.0, 0.45)
        rgb[i] *= (1 - 0.85 * lit)[:, None]
        rgb[i] += np.where((under < 0.22)[:, None], c["brass"] * 1.1, c["torch"]) * (lit * near * alive * 0.9)[:, None]

    # Hammers: a blow lands on the front, and brass skids off both ways
    st["since_blow"] += beats
    if (fight and (ear.snap or ear.kick and s.scene % 2 == 0) and st["since_blow"] > 0.4) or f.pad["hammer"].pressed:
        st["blows"] = st["blows"][-4:] + [[0.0, float(rng.uniform(0, 10.8)), float(rng.uniform(1.6, 3.0))]]
        st["since_blow"] = 0.0
    if s.drop:
        st["blows"] = []
    st["blows"] = [b for b in st["blows"] if b[0] < 2.2]
    if st["blows"]:
        shards = np.zeros(len(st["fi"]), np.float32)
        white = np.zeros(len(st["fi"]), np.float32)
        for b in st["blows"]:
            b[0] += beats
            away = np.abs((st["ring"] - b[1] + 5.4) % 10.8 - 5.4)
            gone = b[2] * (1 - np.exp(-1.6 * b[0]))
            fade = 1 - b[0] / 2.2
            for part in (1.0, 0.62):
                shards = np.maximum(shards, (np.abs(away - gone * part) < 0.13) * fade)
            white = np.maximum(white, (away < 0.42) * np.exp(-b[0] / 0.3))
        rgb[st["fi"]] *= (1 - np.maximum(white, shards))[:, None]
        rgb[st["fi"]] += (c["brass"] * (1.2 * shards)[:, None] + c["blow"] * white[:, None]) * alive

    # The heave itself: a brass wave from the floor to the top of all four sides
    if heaving:
        front_y = -1.35 + 2.9 * (1 - np.exp(-st["heave"] / 0.45))
        below = front_y - st["y"]
        swell = np.where(st["front"], 1.0, 0.5 * (st["at"].z < -0.7) * (st["y"] < 0.95) * (st["y"] > -0.95)) * (below > 0)
        swell *= float(np.clip(1.15 - 0.22 * st["heave"], 0, 1))
        slats = ((st["y"] + 1.35 - 0.3 * st["heave"]) / 0.34 % 1.0) < 0.45
        crest = (np.abs(below) < 0.14) * float(np.exp(-st["heave"] / 0.9))
        some = np.flatnonzero((swell * slats > 0) | (crest > 0))
        rgb[some] = np.maximum(rgb[some], c["brass"] * swell[some, None])
        rgb[some] += c["blow"] * crest[some, None]

    rgb *= s.light * (1 - 0.5 * squeeze)

    # --- the pulse in the magnet, last ---
    st["last"] += beats
    due = (h.note and st["last"] > (0.9 if busy > 0.5 else 1.9)) or st["last"] > (4 if busy > 0.5 else 3)
    if (due and alive > 0.1) or s.drop or f.pad["pulse"].pressed:
        st["pulses"] = st["pulses"][-3:] + [[0.0, 1.0]]
        st["last"] = 0.0
    st["pulses"] = [p for p in st["pulses"] if p[0] < (1.7 if busy > 0.6 else 3)]
    green = np.zeros(len(rgb), np.float32)
    thick = 0.13 + 0.05 * busy + 0.08 * squeeze
    for p in st["pulses"]:
        p[0] += beats * (1.0 if busy > 0.5 else 0.7)
        edge = 0.85 + 1.15 * p[0]
        # It opens in the middle of each front edge and closes in the corners, then goes back down the sides
        green = np.maximum(green, (np.abs(st["reach"] - edge) < thick) * (1 - p[0] / 3))
    power = (0.75 + 0.35 * h.level) * alive * s.hero_light * k["steam"]
    some = np.flatnonzero(green > 0)
    rgb[some] *= (1 - 0.9 * np.minimum(1, 1.5 * green[some]))[:, None]
    rgb[some] += c["pulse"] * (green[some] * power * 1.2)[:, None]
    f.light("pulse", c["pulse"], 0.2 + 0.8 * float(np.exp(-st["last"])))
