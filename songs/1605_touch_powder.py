"""A black powder that goes bang if a fly lands on it. Heaps of it dry on the top corners, matt and
harmless, while a white slip of paper rocks down the front between them. When it brushes one: crack, and
a ball of violet smoke. The drop is four bangs in a row, corner by corner round the front, each with a
white-hot rim, then on the snare a green till drawer shoots out along the bottom and the smoke sinks.
In later scenes the bangs go off in crossed pairs, and from the second drop the slip has folded itself
into a plane, a white chevron that swoops over the front through its own smoke.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "7993067_Paper_Planes_Original_Mix", "artist": "", "bpm": 175, "seconds": 228}
SWATCHES = {"smoke": "#7a1cff", "deep": "#2c0a8c", "flash": "#fff2e0", "paper": "#f4f8ff",
            "till": "#19ff5a", "powder": "#4a1f6e", "rim": "#ff5cf0"}
# Corners by number: 4 is right, 2 is top, 1 is front
FRONT = (3, 7, 5, 1)


def setup(cube):
    at = Place(cube)
    heap = np.zeros(cube.n, np.float32)
    for c in (3, 7, 2, 6):  # a little cone hanging off each top corner
        heap = np.maximum(heap, np.clip((0.30 - at.gaps[:, c]) * 9, 0, 1) * (1.0 if c & 1 else 0.6))
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    lump = 0.5 + 0.5 * np.sin(5.1 * x + 3.3 * y) * np.sin(4.3 * y - 5.7 * z + 1.0)
    centre = np.asarray(cube.corner_xyz, np.float32) / 1.3
    gap2 = [(np.square(x - a) + np.square(y - b) + np.square(z - d)).astype(np.float32) for a, b, d in centre]
    return {"hero": Hero("lead", 300, 720), "score": Score(), "x": x, "y": y, "z": z,
            "heap": heap * (0.35 + 0.65 * (at.grain > 0.45)), "grain": at.grain, "lump": lump.astype(np.float32),
            "front": np.where(z > 0.7, 1.0, 0.42).astype(np.float32), "face": (z > 0.7),
            "gap2": gap2, "drop_y": [(y - b).astype(np.float32) for b in centre[:, 1]],
            "bangs": [], "step": 0, "fall": 0.0, "rock": 0.0, "drawer": 0.0, "fly": 0.0, "fog": 0.0, "tap": 0.0}


def render(f, rgb):
    q, c, dt = f.state, f.colour, f.dt
    h = q["hero"]
    s = q["score"].follow(f, h)
    ear, x, y, z = s.ear, q["x"], q["y"], q["z"]
    beats = dt / s.span
    if f.discontinuity:
        q["bangs"].clear()
        q.update(step=0, drawer=0.0, fog=0.0, tap=0.0)
    alive = min(1.0, 3 * f.energy)
    storm, drive = s.storm, s.drive
    if s.drop:
        q["step"] = 0
        q["bangs"].clear()

    def bang(corner, power):
        q["bangs"] = q["bangs"][-5:] + [[0.0, corner, power]]

    # --- what goes off, and when
    if ear.beat and drive > 0.4:
        n = q["step"]
        q["step"] += 1
        if storm > 0.5:
            bang(FRONT[n % 4], 1.0)
            if s.scene % 2 == 1:
                bang(FRONT[(n + 2) % 4], 0.8)  # crossed pairs
            else:
                bang(FRONT[(n + 2) % 4] ^ 1, 0.7)  # its echo, far corner behind
        else:
            bang((3, 7)[n % 2], 0.62)
    if ear.snap and drive > 0.4:
        q["drawer"] = 1.0
    q["drawer"] *= np.exp(-beats / 0.75)

    # --- the slip of paper: rocks from side to side as it sinks, and pops a heap when it's back at the top
    quick = 1.0 if drive > 0.5 else 0.6
    q["rock"] += beats * 0.25 * quick
    before = q["fall"]
    q["fall"] = (q["fall"] + beats * (0.075 if drive > 0.5 else 0.05)) % 1.0
    if q["fall"] < before and drive <= 0.5 and alive > 0.3:
        bang(3 if q["step"] % 2 else 7, 0.7)
        q["step"] += 1
    q["tap"] = 1.0 if h.note else q["tap"] * np.exp(-beats / 0.5)

    # --- the powder, dry and dull
    rgb += c["powder"] * (q["heap"] * alive * (0.75 + 0.5 * q["tap"]) * (1 - 0.7 * storm))[:, None]

    # --- smoke that has already sunk. The bass heaves it up and down
    q["fog"] += ((0.25 + 0.75 * drive) * alive - q["fog"]) * (1 - np.exp(-beats / 4))
    top = -1.05 + q["fog"] * (0.05 + 0.62 * ear.rumble) + 0.16 * np.sin(2.2 * x + 1.3 * q["rock"]) * q["fog"]
    bank = np.clip((top - y) * 5, 0, 1) * np.clip(1.7 * q["lump"] - 0.25, 0, 1) * (z > 0.6)
    rgb += c["deep"] * (bank * q["fog"] * (0.55 + 0.45 * ear.rumble))[:, None]

    # --- the bangs
    hot = np.zeros(len(x), np.float32)
    puff = np.zeros(len(x), np.float32)
    for one in q["bangs"]:
        one[0] += beats
        age, corner, power = one
        sink = 0.16 * age
        far = np.sqrt(np.maximum(q["gap2"][corner] + 2 * sink * q["drop_y"][corner] + sink * sink, 0))
        size = (0.22 + 0.98 * (1 - np.exp(-2.6 * age))) * (0.3 + 0.7 * power)
        ragged = far + 0.22 * q["lump"] * min(1.0, age)
        # a full ball at first, then the middle clears and only a ring of smoke rolls on
        body = np.clip((size - ragged) * 9, 0, 1) * np.clip((ragged - size + 0.75 - 0.22 * age) * 7, 0, 1)
        puff = np.maximum(puff, body * power * np.clip(1.15 - age / 1.9, 0, 1) * np.clip(1.5 * q["lump"], 0.1, 1))
        hot += np.clip(1.5 - np.abs(far - size) * 9, 0, 1) * power * np.exp(-age / 0.28)
        hot += body * power * np.exp(-age / 0.10) * 0.8
    q["bangs"] = [b for b in q["bangs"] if b[0] <= 2.1]
    rgb += c["smoke"] * (puff * (0.85 + 0.35 * storm))[:, None]
    rgb += c["rim"] * (np.clip(puff - 0.62, 0, 1) * 0.8)[:, None]
    rgb *= 1 - 0.6 * np.clip(hot, 0, 1)[:, None]
    rgb += c["flash"] * np.clip(hot, 0, 1.1)[:, None]

    # --- click: the till drawer. It shoots out from the middle of the bottom rail and creeps back
    if q["drawer"] > 0.03:
        d = q["drawer"]
        wide, tall = 1.1 * min(1.0, 1.6 * d), 0.16 + 0.30 * d * (0.4 + 0.6 * max(storm, 0.3))
        drawer = np.clip((wide - np.abs(x)) * 14, 0, 1) * np.clip((tall - (y + 1.05)) * 14, 0, 1) * (z > 0.2 - 0.9 * d)
        rgb *= 1 - 0.85 * drawer[:, None]
        rgb += c["till"] * (drawer * min(1.0, 1.5 * d) * (0.55 + 0.45 * max(drive, storm)))[:, None]

    # The build holds its breath: everything thins out over the last two bars
    if s.togo < 8 and storm < 0.5:
        rgb *= 0.18 + 0.82 * (s.togo / 8) ** 1.3
    rgb *= s.light

    # --- the paper, last, over everything
    lit = alive * s.hero_light * (0.75 + 0.45 * q["tap"])
    tilt = 0.42 * np.sin(2 * np.pi * q["rock"])
    if s.drops >= 2 and storm > 0.4:
        # folded into a plane: a chevron crossing the front in four beats
        q["fly"] = (q["fly"] + beats / 4) % 1.0
        nose = -1.9 + 3.8 * q["fly"]
        line = 0.55 * np.sin(2 * np.pi * q["fly"] + 0.6) + 0.8 - 1.1 * np.abs(x - nose)
        slip = np.clip(1.6 - np.abs(y - line) * 9, 0, 1) * q["face"]
    else:
        line = 1.05 - 2.1 * q["fall"] + tilt * x + 0.10 * np.sin(2 * np.pi * q["rock"] * 2)
        slip = np.clip(1.6 - np.abs(y - line) * 9, 0, 1) * q["front"]
        lit *= 1 - 0.4 * storm
    rgb *= 1 - 0.8 * np.clip(slip * lit, 0, 1)[:, None]
    rgb += c["paper"] * (slip * lit)[:, None]
