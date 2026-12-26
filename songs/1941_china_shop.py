"""The china shop next door to the club. Bone-white plates stand along the top of the frame and on two
small shelves on every post, with a furnace under the floor.

Every kick shuffles the plates a notch towards the brink while their blue rims chatter with the hats, and
once a bar one goes over, falls down a post and bursts. When the weight comes in the shelves let go, one on
every beat, sheets of white dropping down all four posts and shattering in the red. Later the left and right
take turns, and then the film runs backwards: shards leap up off the floor and are plates again. In a
breakdown a single plate rolls to and fro on its rim along the front, refusing to settle.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Destroyer of Speakers", "artist": "F.O.O.L", "bpm": 130, "seconds": 276}
SWATCHES = {"bone": "#fff1da", "rim": "#1c55ff", "furnace": "#ff1500", "coal": "#ff5a10"}
PITCH = 0.44      # metres from plate to plate
SHELVES = (0.42, -0.36)


def setup(cube):
    P = np.array(cube.xyz, np.float32)
    X, Y, Z = P.T
    g = Place(cube)
    axis = np.abs(P).argmin(axis=1)
    along = np.abs(P[np.arange(cube.n), axis])       # from the middle of its edge
    upright = (np.abs(X) > 0.95) & (np.abs(Z) > 0.95)
    posts, top, floor = np.flatnonzero(upright), np.flatnonzero(Y > 0.95), np.flatnonzero(Y < -0.95)
    shelf = np.zeros(cube.n, np.float32)
    lip = np.zeros(cube.n, np.float32)
    for y in SHELVES:
        shelf += np.abs(Y - y) < 0.10
        lip += (np.abs(Y - y) >= 0.10) & (np.abs(Y - y) < 0.155)
    # height above the floor on a post, or the way in from the corner along the floor
    rise = np.where(upright, Y + 1.3, 1.25 - along)
    burst = np.flatnonzero(upright | (Y < -0.95))
    which = (X > 0).astype(int) + 2 * (Z < 0).astype(int)   # 0 and 1 are the front posts
    groups = ((0, 1, 2, 3), (0, 3), (1, 2))
    return {"hero": Hero("bass"), "score": Score(), "X": X, "Y": Y, "Z": Z, "along": along,
            "posts": posts, "top": top, "floor": floor, "burst": burst, "rise": rise.astype(np.float32),
            "shelf": (shelf * upright)[posts], "lip": (lip * upright)[posts], "on_post": {k: np.isin(which[posts], k).astype(np.float32) for k in groups},
            "in_burst": {k: np.isin(which[burst], k).astype(np.float32) for k in groups},
            "speed": (0.35 + 1.0 * cube.rng.random(len(cube.runs))[g.run]).astype(np.float32),
            "grain": g.grain, "lane": (6.28 * g.lane).astype(np.float32),
            "front_top": np.flatnonzero((Y > 0.95) & (Z > 0.95)),
            "creep": 0.0, "goal": 0.0, "falls": [], "hits": [], "turn": 0, "count": 0, "wait": 9.0,
            "loud": 0.0, "most": 1e-3, "rage": 0.0, "raging": False, "hot": 0.0, "roll": 0.0, "clock": 0.0}


def drop_plate(st, posts, size, back=False):
    st["falls"] = st["falls"][-5:] + [[0.0, posts, size, back]]


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    X, Y, along = st["X"], st["Y"], st["along"]
    alive = float(min(1.0, 3 * f.energy))
    bass = float(h.level)
    if f.discontinuity:
        st["falls"], st["hits"], st["raging"], st["rage"] = [], [], False, 0.0
    # How heavy it is for this song. Much of the heaviest of it isn't marked as a chorus.
    if f.audio.wave is not None and len(f.audio.wave) > 32 and dt > 0:
        now = float(np.sqrt(np.square(np.asarray(f.audio.wave)).mean()))
        st["loud"] += (now - st["loud"]) * (1 - np.exp(-dt / 1.0))
        st["most"] = max(st["most"] * np.exp(-dt / 240), st["loud"])
    weight = st["loud"] / st["most"]
    heavy = s.drive > 0.6 and s.opened > 44 and weight > (0.78 if st["raging"] else 0.88)
    st["raging"] = bool((heavy or s.storm > 0.62) and (s.togo > 16 or s.since < 16))
    st["rage"] += (st["raging"] - st["rage"]) * (1 - np.exp(-dt / (0.03 if st["raging"] else 0.5)))
    rage, chorus = float(st["rage"]), s.storm > 0.62
    st["clock"] = (st["clock"] + beats) % 4096
    st["wait"] += beats
    st["hot"] = float(st["hot"] * np.exp(-beats / 0.7))

    # --- what a beat does ---
    if s.drop:
        st["count"], st["hot"] = 0, 1.0
        st["falls"] = [[0.0, (0, 1, 2, 3), 0.62, False]]
        st["hits"] = [[0.0, (0, 1, 2, 3), 1.6]]
        st["wait"] = 0.0
    elif (ear.beat or ear.kick) and st["wait"] > 0.6 and s.drive > 0.35:
        st["wait"] = 0.0
        st["count"] += 1
        n = st["count"]
        st["goal"] += 0.25
        scene = (0, 1, 0, 2)[n // 16 % 4]
        if st["raging"]:
            if scene == 1:
                drop_plate(st, (0, 3) if n % 2 else (1, 2), 0.50)
            else:
                drop_plate(st, (0, 1, 2, 3), 0.42 if chorus else 0.34, scene == 2)
                if scene == 2:  # up off the floor
                    st["hits"] = st["hits"][-3:] + [[0.0, (0, 1, 2, 3), 0.9]]
                    st["hot"] = 0.6
        elif n % 4 == 0:  # one goes early
            st["turn"] += 1
            drop_plate(st, (0, 3) if st["turn"] % 2 else (1, 2), 0.34)
    st["creep"] += (st["goal"] - st["creep"]) * (1 - np.exp(-beats / 0.09))
    if st["goal"] > 64:
        st["goal"] -= 64
        st["creep"] -= 64

    # --- the furnace under the floor ---
    i = st["floor"]
    t = st["clock"]
    coals = np.sin(5.1 * X[i] + 1.9 * t + st["lane"][i]) + np.sin(6.3 * st["Z"][i] - 1.3 * t)
    glow = np.clip(coals * 0.6 - 0.60 + 0.6 * bass * s.drive + 0.5 * st["hot"], 0, 1)
    rgb[i] += c["furnace"] * (glow * (0.35 + 0.65 * s.drive))[:, None]
    i = st["posts"]
    y = Y[i]
    flame = -1.12 + (0.12 + 0.50 * rage) * bass * s.drive + 0.50 * st["hot"] + 0.10 * np.sin(2.6 * t + st["lane"][i])
    up = np.clip((flame - y) * 9, 0, 1)
    rgb[i] += (c["furnace"] + (c["coal"] - c["furnace"]) * np.clip(-0.6 - y, 0, 1)[:, None]) * (0.85 * up)[:, None]

    # --- plates on the top, all creeping out from the middle ---
    i = st["top"]
    shake = 0.030 * ear.air * np.sin(23 * t + st["lane"][i])
    part = ((along[i] + shake) / PITCH - float(st["creep"])) % 1.0
    off = np.abs(part - 0.5)
    here = 1.0 if s.drive > 0.5 else 0.25
    plate = off < 0.15
    rim = (off >= 0.15) & (off < 0.215)
    bright = (0.55 + 0.35 * ear.thump * s.drive) * here * (1 - 0.35 * rage)
    rgb[i] += c["bone"] * (plate * bright)[:, None]
    rgb[i] += c["rim"] * (rim * (0.45 + 0.55 * ear.air) * (0.6 + 0.4 * here))[:, None]
    # and on the two shelves up each post
    i = st["posts"]
    left = 1.0 - 0.8 * rage
    rgb[i] += c["bone"] * (st["shelf"] * bright * left)[:, None]
    rgb[i] += c["rim"] * (st["lip"] * (0.35 + 0.65 * ear.crack) * left)[:, None]

    # --- a breakdown: one plate rolling on its rim ---
    calm = 1 - s.drive
    if calm > 0.3:
        st["roll"] = (st["roll"] + beats / 16) % 1.0
        i = st["front_top"]
        at = 1.05 * np.sin(2 * np.pi * st["roll"])
        gap = np.abs(X[i] - at)
        lean = 0.20 + 0.10 * np.sin(4 * np.pi * st["roll"])
        rgb[i] *= np.clip(gap * 4 - 0.6, 0, 1)[:, None]
        rgb[i] += c["bone"] * ((gap < lean) * calm * 1.1)[:, None]
        rgb[i] += c["rim"] * ((gap >= lean) * (gap < lean + 0.09) * calm * 1.2)[:, None]
        i = st["posts"]  # it sings as it goes: blue rings run up the posts
        ring = np.abs((y * 0.9 - 0.5 * t * 0.5) % 1.0 - 0.5) < 0.05 + 0.10 * bass
        rgb[i] += c["rim"] * (ring * calm * 0.8)[:, None]

    # --- falling ---
    i = st["posts"]
    keep = []
    for fall in st["falls"]:
        fall[0] += beats
        age, posts, size, back = fall
        if age >= 0.92:
            if not back:
                st["hits"] = st["hits"][-3:] + [[0.0, posts, 0.7 + 1.2 * size]]
                st["hot"] = max(st["hot"], 0.45 + size * 0.7)
            continue
        keep.append(fall)
        k = age / 0.92
        at = 1.3 - 2.6 * k * k if not back else -1.3 + 2.6 * (1 - (1 - k) ** 2)
        d = np.abs(y - at)
        mine = st["on_post"][posts]
        half = size * 0.5
        sheet = (d < half) * (np.sin(9 * k + st["lane"][i]) > -0.75)
        rgb[i] *= (1 - (d < half + 0.09) * mine)[:, None]
        rgb[i] += c["bone"] * (sheet * mine * 1.1)[:, None]
        rgb[i] += c["rim"] * ((d >= half) * (d < half + 0.07) * mine)[:, None]
    st["falls"] = keep

    # --- shards ---
    i = st["burst"]
    keep = []
    for hit in st["hits"]:
        hit[0] += beats
        age, posts, force = hit
        if age > 1.5:
            continue
        keep.append(hit)
        mine = st["in_burst"][posts]
        far = st["speed"][i] * force * age * (2.3 - age)
        chip = np.clip(1.7 - np.abs(st["rise"][i] - far) / 0.085, 0, 1) + (np.abs(st["rise"][i] - 0.55 * far) < 0.045)
        fade = min(1.0, 2.2 - 1.4 * age)
        rgb[i] += (c["bone"] * fade + c["coal"] * (1 - fade)) * (np.minimum(chip, 1) * mine * fade * 1.1)[:, None]
    st["hits"] = keep

    rgb *= 0.35 + 0.65 * alive
    if s.togo < 16 and s.since > 16:  # the shop holds its breath
        rgb *= 0.35 + 0.65 * s.togo / 16
    rgb *= 0.4 * s.light + 0.6 * s.hero_light
