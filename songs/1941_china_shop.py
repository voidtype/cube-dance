"""The china shop next door to the club. Bone-white plates stand along the top of the frame and on two
small shelves on every post, with a furnace under the floor.

In the verses every kick shuffles the plates a notch towards the brink while their blue rims chatter with the hats, and
once a bar one goes over, falls down a post and bursts. When the weight comes in there's nothing left up
there: the furnace climbs the front posts and whole stacks fall through it, one on every beat. The drop
itself is one solid sheet of white poured down both front posts, breaking right across the floor on the
second beat. Later the left and right take turns, and then the film runs backwards: shards leap up off the
floor and are plates again. In a breakdown a single plate rolls to and fro on its rim along the front,
refusing to settle. In the outro the plates go one by one until a single one is left.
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
    # the order the plates go in at the end, one from a post and one from the front rail in turn
    leave = np.full(cube.n, 0.0, np.float32)
    leave[(Y > 0.95) & (np.abs(X) > 0.95)] = 0.5
    for j, (post, shelf_y) in enumerate(((2, 1), (0, 1), (3, 1), (1, 0), (2, 0), (0, 0), (3, 0), (1, 1))):
        leave[upright & (which == post) & ((Y > 0.03) == (shelf_y == 0))] = 1 + 2 * j
    groups = ((0, 1, 2, 3), (0, 3), (1, 2))
    return {"hero": Hero("bass"), "score": Score(), "X": X, "Y": Y, "Z": Z, "along": along,
            "posts": posts, "top": top, "floor": floor, "burst": burst, "rise": rise.astype(np.float32),
            "shelf": (shelf * upright)[posts], "lip": (lip * upright)[posts], "on_post": {k: np.isin(which[posts], k).astype(np.float32) for k in groups},
            "in_burst": {k: np.isin(which[burst], k).astype(np.float32) for k in groups},
            "speed": (0.35 + 1.0 * cube.rng.random(len(cube.runs))[g.run]).astype(np.float32),
            "grain": g.grain, "lane": (6.28 * g.lane).astype(np.float32),
            "leave": leave, "gone": 0.0, "pour": 99.0, "near": (Z > 0)[posts], "face": (Z > 0.95)[top],
            "sill": np.flatnonzero((Y < -0.95) & (Z > 0.95)), "front_top": np.flatnonzero((Y > 0.95) & (Z > 0.95)),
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
        st["pour"], st["gone"] = 99.0, 0.0
    # How heavy it is for this song. Much of the heaviest of it isn't marked as a chorus.
    if f.audio.wave is not None and len(f.audio.wave) > 32 and dt > 0:
        now = float(np.sqrt(np.square(np.asarray(f.audio.wave)).mean()))
        st["loud"] += (now - st["loud"]) * (1 - np.exp(-dt / 1.0))
        st["most"] = max(st["most"] * np.exp(-dt / 240), st["loud"])
    weight = st["loud"] / st["most"]
    heavy = s.drive > 0.6 and s.opened > 44 and weight > (0.78 if st["raging"] else 0.88)
    song = f.track if f.track and f.track.phrase else None
    leaving = song.phrase.kind == "outro" if song else s.drops > 0 and s.calm > 24
    st["gone"] = min(16.4, st["gone"] + beats / 2) if leaving else 0.0
    st["raging"] = bool(not leaving and (heavy or s.storm > 0.62) and (s.togo > 16 or s.since < 16))
    st["rage"] += (st["raging"] - st["rage"]) * (1 - np.exp(-dt / (0.03 if st["raging"] else 0.5)))
    if s.drop:
        st["rage"] = 1.0
    rage, chorus = float(st["rage"]), s.storm > 0.62
    st["clock"] = (st["clock"] + beats) % 4096
    st["wait"] += beats
    st["hot"] = float(st["hot"] * np.exp(-beats / 0.7))

    # --- what a beat does ---
    if s.drop:
        st["count"], st["hot"], st["pour"] = 0, 0.6, 0.0
        st["falls"], st["hits"] = [], []
        st["wait"] = -1.4  # nothing else falls until the sheet has broken
    elif (ear.beat or ear.kick) and st["wait"] > 0.6 and s.drive > 0.35:
        st["wait"] = 0.0
        st["count"] += 1
        n = st["count"]
        st["goal"] += 0.0 if leaving else 0.25
        scene = (0, 1, 0, 2)[n // 16 % 4]
        if chorus and n % 16 == 15:  # every four bars the whole sheet goes again
            st["pour"], st["wait"] = 0.0, -1.4
        elif st["raging"]:
            if scene == 1:
                drop_plate(st, (0, 3) if n % 2 else (1, 2), 0.50)
            else:
                drop_plate(st, (0, 1, 2, 3), 0.42 if chorus else 0.34, scene == 2)
                if scene == 2:  # up off the floor
                    st["hits"] = st["hits"][-3:] + [[0.0, (0, 1, 2, 3), 0.9]]
                    st["hot"] = 0.6
        elif n % 4 == 0 and st["gone"] < 13:  # one goes early
            st["turn"] += 1
            drop_plate(st, (0, 3) if st["turn"] % 2 else (1, 2), 0.34)
    st["creep"] += (st["goal"] - st["creep"]) * (1 - np.exp(-beats / 0.09))
    was, st["pour"] = st["pour"], min(99.0, st["pour"] + beats)
    if was < 1 <= st["pour"]:
        st["hits"], st["hot"] = [[0.0, (0, 1, 2, 3), 1.6]], 1.0
    if st["goal"] > 64:
        st["goal"] -= 64
        st["creep"] -= 64

    # --- the furnace under the floor ---
    i = st["floor"]
    t = st["clock"]
    coals = np.sin(5.1 * X[i] + 1.9 * t + st["lane"][i]) + np.sin(6.3 * st["Z"][i] - 1.3 * t)
    glow = np.clip(coals * 0.6 - 0.60 + 0.6 * bass * s.drive + 0.5 * st["hot"], 0, 1)
    rgb[i] += c["furnace"] * (glow * (0.35 + 0.65 * s.drive) * (1 - 0.045 * st["gone"]))[:, None]
    i = st["posts"]
    y = Y[i]
    flame = -1.12 + (0.12 + 0.50 * rage) * bass * s.drive + 0.50 * st["hot"] + 0.10 * np.sin(2.6 * t + st["lane"][i])
    flame = flame + st["near"] * (rage * s.drive * (0.95 + 0.75 * bass))  # right up the front ones when it's heavy
    up = np.clip((flame - y) * 9, 0, 1)
    rgb[i] += (c["furnace"] + (c["coal"] - c["furnace"]) * np.clip(-0.6 - y, 0, 1)[:, None]) * (0.85 * up)[:, None]

    # --- plates on the top, all creeping out from the middle ---
    i = st["top"]
    shake = 0.030 * ear.air * np.sin(23 * t + st["lane"][i])
    part = ((along[i] + shake) / PITCH - float(st["creep"])) % 1.0
    off = np.abs(part - 0.5)
    here = 1.0 if s.drive > 0.5 else 0.25
    plate = off < 0.15
    rim = (off >= 0.15) & (off < 0.205) & st["face"]
    shelved = 1 - rage  # when it's heavy the top is bare
    bright = (0.60 + 0.35 * ear.thump * s.drive) * here
    stays = 1.0
    if leaving:
        k = np.floor((along[i] + shake) / PITCH - float(st["creep"]))
        k -= k.min()
        order = np.where(k == 1, 14.6, np.where(k == 0, 10.0, 14.0 - 4 * np.minimum(k, 3))) + 2 * (X[i] < 0)
        stays = np.where(st["face"], order, st["leave"][i]) > st["gone"]
        plate, rim = plate & stays, rim & stays
    plate = plate * shelved
    rim = rim * shelved
    rgb[i] += c["bone"] * (plate * bright)[:, None]
    rgb[i] += c["rim"] * (rim * (0.45 + 0.55 * ear.air) * (0.6 + 0.4 * here))[:, None]
    # and on the two shelves up each post
    i = st["posts"]
    left = shelved * (st["leave"][i] > st["gone"])
    rgb[i] += c["bone"] * (st["shelf"] * bright * left)[:, None]
    rgb[i] += c["rim"] * (st["lip"] * st["near"] * (0.35 + 0.65 * ear.crack) * left)[:, None]

    # --- a breakdown: one plate rolling on its rim ---
    calm = 0.0 if leaving else 1 - s.drive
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

    # --- the pour: both front posts, top to bottom, solid ---
    if st["pour"] < 2.2:
        age = st["pour"]
        lead = 0.5 - 1.9 * min(1.0, age) ** 2
        tail = 1.5 - 2.9 * max(0.0, age - 1.0) ** 1.5
        sheet = (y > lead) & (y < tail) & st["near"]
        rgb[i] *= (1 - sheet)[:, None]
        rgb[i] += c["bone"] * (sheet * 1.05)[:, None]
        if age >= 1:  # it breaks right across the floor, from the posts to the middle
            j = st["sill"]
            wash = np.clip(2.2 - age, 0, 1) * np.clip((age - 1) * 8 - (1.1 - np.abs(X[j])) * 1.5 + 0.6, 0, 1)
            rgb[j] = np.maximum(rgb[j], c["bone"] * wash[:, None])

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
    if s.since > 0.5:
        rgb *= 0.4 * s.light + 0.6 * s.hero_light
