"""Cornflour and water on a bass speaker. A flat puddle of thick bubblegum pink lies on a black cone and
does nothing, except shiver when something is played near it. When the sub starts it stands up: stumpy
fingers climb the front posts, wobble, hop, bend over the top corners and grab each other in the middle.
Cut the bass and they slump where they are. A drop punches it: the puddle goes hard as a brick, leaves
the cone in one piece, spins over, hangs under the roof and turns back to liquid on the way down."""
import numpy as np
from cube_dance.songkit import Hero, Score, box, turned

API = 1
SONG = {"title": "Bounce", "artist": "ZEKE BEATS", "bpm": 140, "seconds": 184}
SWATCHES = {"gum": "#ff3d9a", "syrup": "#b3004f", "brick": "#ffd3e4", "cone": "#3a2a55"}


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    # A finger starts at the foot of a post, goes up, bends at the corner and carries on along the beam
    # towards its neighbour. The front pair bend towards each other, the back pair do too.
    post = (np.abs(x) > 1.0) & (np.abs(z) > 1.0)
    beam = (y > 1.0) & (np.abs(z) > 1.0) & ~post
    idx = np.flatnonzero((post | beam) & (z > 0))
    back = np.flatnonzero(post & (z < 0))
    along = np.where(post[idx], y[idx] + 1.3, 2.6 + 1.3 - np.abs(x[idx])).astype(np.float32)
    floor = np.flatnonzero(y < -1.1)
    return {"hero": Hero("bass", 60, 300), "score": Score(fade=False), "xyz": cube.xyz.astype(np.float32),
            "idx": idx, "along": along, "left": x[idx] < 0, "back": back, "by": y[back] + 1.3, "bleft": x[back] < 0,
            "floor": floor, "fx": x[floor], "fz": z[floor], "fy": y[floor] + 1.3,
            "fur": np.sin(23 * along + 9 * z[idx]).astype(np.float32),
            "tall": np.zeros(4), "speed": np.zeros(4), "goal": np.zeros(4), "sub": 0.0, "peak": 0.05,
            "loud": 0.0, "wait": 0.0, "off": 0.0, "since": 99.0, "hits": 0, "wave": 0.0,
            "shake": 0.0, "hop": 0}


def _sub(f, v):
    """How much real sub there is, against the loudest of the song so far, and how full the sound is."""
    wave = f.audio.wave
    if wave is None or len(wave) < 64:
        return min(1.0, f.audio.bass), f.energy
    mono = np.asarray(wave).mean(axis=1)
    spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono)), 1024)) / len(mono)
    low = float(np.sqrt(np.square(spec[3:24]).sum()))
    full = float(np.sqrt(np.square(mono).mean()))
    v["peak"] = max(low, v["peak"] * np.exp(-f.dt / 120), 0.9 * full)
    real = min(1.0, max(0.0, (low / (full + 1e-4) - 0.38) / 0.22))  # a growl on its own isn't sub
    return min(1.0, low / (0.6 * v["peak"])) * real, full


def render(f, rgb):
    v, c, h = f.state, f.colour, f.state["hero"]
    s = v["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        v["tall"][:] = v["speed"][:] = 0
        v.update(since=99.0, wait=0.0, off=0.0, sub=0.0, loud=0.0)
    alive = min(1.0, 5 * f.energy)
    low, full = _sub(f, v)
    v["sub"] += (low - v["sub"]) * (1 - np.exp(-dt / (0.03 if low > v["sub"] else 0.16)))
    sub = v["sub"]
    # The drop is the sub coming back after it has been gone for a while
    v["loud"] += (low - v["loud"]) * (1 - np.exp(-dt / 0.35))
    v["off"] = v["off"] + beats if v["loud"] < 0.35 else v["off"]
    v["since"] += beats
    if v["off"] > 5 and low > 0.6 and alive > 0.3:
        v["since"], v["off"] = 0.0, 0.0
        v["hits"] += 1
        v["wait"] = 16.0
        v["tall"][:], v["speed"][:] = 0.05, 0.0  # it all goes up in one piece
    elif v["loud"] > 0.55:
        v["off"] = 0.0
    # and as long as the bass goes on it's thrown again every eight bars
    v["wait"] -= beats
    if v["wait"] < 0 and ear.beat and ear.kick and sub > 0.6 and v["hits"]:
        v["since"], v["wait"] = 0.0, 32.0
        v["tall"][:], v["speed"][:] = 0.05, 0.0
    air = v["since"]
    thrown = air < 9
    v["wave"] += beats
    v["shake"] = 1.0 if ear.snap or h.note else v["shake"] * np.exp(-beats / 0.35)

    # --- fingers: springs, pulled up by the sub and let go without it -----------------------
    if ear.kick or h.note:
        v["hop"] += 1
        i = v["hop"] % 2
        v["goal"][:2] = (1.5, 3.1) if i else (3.1, 1.5)
        if v["hop"] % 8 in (6, 7):
            v["goal"][:2] = 3.95  # both reach over and hold hands
        v["goal"][2:] = v["goal"][:2][::-1] * 0.5
        v["speed"] += (0.0 if air < 6.5 else 5.0 if sub > 0.4 else 3.0) * np.array([1 - 0.6 * i, 0.4 + 0.6 * i, 0.5, 0.5])
    up = np.clip(1.4 * sub - 0.25, 0, 1) * (0.0 if air < 6.5 else 1.0)
    want = 0.16 + v["goal"] * up
    if v["off"] > 4 and up < 0.2:  # no bass for a while: one side, then the other, oozes up for a look
        look = 0.5 - 0.5 * np.cos(np.pi * v["wave"] / 8)
        want = want + 1.5 * look * (np.array([1, 0, 0, 0]) if v["wave"] % 32 < 16 else np.array([0, 1, 0, 0]))
    stiff = 60.0 if up > 0.2 else 16.0  # quick to stand, slow and heavy to slump
    step = min(dt, 0.04)
    v["speed"] += (stiff * (want - v["tall"]) - (7.0 if up > 0.2 else 6.5) * v["speed"]) * step
    v["tall"] = np.clip(v["tall"] + v["speed"] * step, 0.05, 4.0)
    reach = np.where(v["left"], v["tall"][0], v["tall"][1]).astype(np.float32)
    wob = 0.06 * np.sin(5 * v["along"] + 6 * v["wave"]) * up
    away = reach + wob - v["along"]
    flesh = np.clip(away * 30, 0, 1)
    head = np.clip(1.5 - np.abs(away - 0.15) / 0.17, 0, 1) * flesh
    neck = 0.45 + 0.25 * np.sin(6 * v["along"] - 5 * v["wave"]) + 0.12 * v["fur"] * v["shake"]
    glow = alive * (0.62 + 0.38 * max(up, 0.4 * v["shake"]))
    rgb[v["idx"]] += (c["syrup"] * (flesh * neck * glow)[:, None] + c["gum"] * (head * 1.25 * glow)[:, None])
    small = np.where(v["bleft"], v["tall"][2], v["tall"][3]) - v["by"]
    rgb[v["back"]] += c["syrup"] * (np.clip(small * 30, 0, 1) * 0.5 * glow)[:, None]

    # --- the puddle and the cone it lies on ------------------------------------------------
    ring = np.sin(9 * np.hypot(v["fx"], v["fz"]) - 7 * v["wave"])
    skin = np.clip((0.13 + 0.05 * ring * v["shake"] - v["fy"]) * 40, 0, 1)
    here = 1.0 if not thrown else float(np.clip((air - 6.0) / 2, 0, 1))
    rgb[v["floor"]] += c["gum"] * (skin * (0.16 + 0.34 * v["shake"] * (ring > 0)) * alive * here)[:, None]
    rgb[v["floor"]] += c["cone"] * ((1 - skin) * (0.10 + 0.5 * sub) * alive)[:, None]

    # --- punched: a brick, all in one piece ----------------------------------------------------
    if thrown:
        rise = min(1.0, air / 1.6)
        fall = max(0.0, air - 5.0)
        if air < 5.0:
            mid = -0.95 + 1.85 * (1 - (1 - rise) ** 2.4) + 0.05 * np.sin(3 * air) * (rise == 1)
            side = 1 if v["hits"] % 2 else -1
            roll = side * (0.55 * np.sin(np.pi * rise) + 0.10 * np.sin(np.pi * air / 1.0) * (rise == 1))
            p = turned(v["xyz"], yaw=0.0, pitch=0.35 * np.sin(np.pi * rise), roll=roll, at=(0.0, mid, 0.0))
            d = box(p, 1.9, 0.40, 1.9)
            solid = np.clip(0.5 - d * 30, 0, 1)
            hard = np.clip(1.5 - np.abs(d + 0.05) / 0.05, 0, 1)
            punch = np.exp(-air / 0.8)
            rgb *= (1 - 0.7 * solid)[:, None]
            rgb += c["gum"] * (solid * (0.60 + 0.4 * punch + 0.25 * v["shake"]))[:, None]
            rgb += c["brick"] * (hard * 0.9 + solid * 0.7 * punch)[:, None]
        else:  # it lets go: the roof empties from the middle, and drips run down the posts
            a = v["along"]
            left = np.where(v["left"], 1.0, 0.72)
            tip = 2.6 - 0.95 * (fall * left) ** 1.7
            top = 3.9 - 1.35 * fall
            stream = np.clip((a - tip) * 30, 0, 1) * np.clip((top - a) * 12, 0, 1)
            drop_ = np.clip(1.5 - np.abs(a - tip - 0.1) / 0.17, 0, 1) * (tip > 0)
            rgb[v["idx"]] += c["gum"] * (stream * 0.65 * alive)[:, None] + c["brick"] * (drop_ * 1.1 * alive)[:, None]
