"""A mermaid on the salt pans. Shallow pink water lies along the floor and jumps with every kick, white crystals creep up
its edges, and a green-gold tail is wound round the front left post, drying dull until a guitar note sends a wet
glint down it. The drop is the tail slap: a crescent of flukes crosses the whole frame, the pink sheet leaps up
as brine and comes down as white grit, and the tail goes swimming up one post, along the top and down the other.
"""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Mermaid Of Salinas", "artist": "Basement Jaxx", "bpm": 126.0, "seconds": 351}
SWATCHES = {"pink": "#ff2f7d", "scale": "#00c060", "gold": "#ffb000", "salt": "#fff4ee"}


def cut(d, soft=0.03):
    return np.clip(0.5 - d / (2 * soft), 0, 1)


def swim(x, y, z, side):
    """A way up the left post, over the top rail and down the right one, 0 to 3, and the angle round it."""
    rows, way, angle = [], [], []
    face = z * side > 0.7
    for part in range(3):
        if part == 1:
            idx = np.flatnonzero(face & (y > 0.7) & (np.abs(x) < 0.75))
            s, a = 1 + (x[idx] + 0.75) / 1.5, np.arctan2(z[idx] * side - 0.86, y[idx] - 0.86)
        else:
            sign = -1 if part == 0 else 1
            idx = np.flatnonzero(face & (x * sign > 0.7) & ((y < 0.75) | (np.abs(x) >= 0.75)))
            up = (y[idx] + 1) / 2
            s, a = (up if part == 0 else 3 - up), np.arctan2(z[idx] * side - 0.86, x[idx] * sign - 0.86)
        rows.append(idx), way.append(s), angle.append(a / TAU)
    return np.concatenate(rows), np.concatenate(way).astype(np.float32), np.concatenate(angle).astype(np.float32)


def setup(cube):
    p = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (p.x, p.y, p.z))
    return {"hero": Hero("lead", 320, 1300), "score": Score(), "x": x, "y": y, "z": z, "grain": p.grain,
            "paths": (swim(x, y, z, 1), swim(-x, y, z, -1)), "pillar": ((np.abs(x) > 0.7) & (np.abs(z) > 0.7)),
            "level": -0.9, "speed": 0.0, "crust": 0.1, "burst": 0.0, "slap": 9.0, "way": 1.0, "wind": 0.0,
            "swim": 0.0, "glints": [], "fall": 0.0, "slaps": 0, "wet": 0.0, "began": 0, "out": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, x, y, z = s.ear, st["x"], st["y"], st["z"]
    way = 0 if f.freeze else -1 if f.reverse else 1
    beats = min(0.25, f.dt / s.span)
    alive = min(1.0, 3 * f.energy)
    drive = s.drive
    calm = (1 - drive) * alive
    if f.discontinuity:
        st["glints"], st["level"], st["speed"], st["slap"] = [], -0.9, 0.0, 9.0

    # --- when the tail slaps: on the drop, then every eight bars of it, or four the second time ----------------
    every = 16 if s.drops >= 2 else 32
    st["slap"] += beats
    if s.drop:
        st["began"] = ear.beats
    if s.drop or ear.beat and 8 < s.since < 900 and s.storm > 0.6 and drive > 0.5 and (ear.beats - st["began"]) % every == 0:
        st["slap"] = 0.0
        st["slaps"] += 1
        st["speed"] = 2.6
    if ear.beat and drive > 0.4:
        st["speed"] = max(st["speed"], 1.65 + 0.35 * s.storm)     # every kick makes the sheet jump
    st["speed"] -= 5.2 * beats * (0.45 if st["slap"] < 1.6 else 1.0)
    rest = -0.88 + 0.10 * calm
    st["level"] += st["speed"] * beats
    if st["level"] < rest:
        st["level"], st["speed"] = rest, 0.0
    st["level"] = min(st["level"], 1.0)
    if ear.snap and drive > 0.3:
        st["burst"] = 1.0
    st["burst"] *= np.exp(-beats / 0.35)
    st["wind"] += way * beats
    st["fall"] += way * beats * 0.45

    ink = np.zeros((f.cube.n, 4), np.float32)                      # pink, scale, gold, salt

    # --- the pink water ---------------------------------------------------------------------------------------------
    chop = 0.045 * np.sin(6 * x + 1.57 * st["wind"]) + 0.045 * np.sin(5 * z - 1.1 * st["wind"])
    depth = y - st["level"] - chop
    sheet = cut(np.abs(depth + 0.22) - 0.22, 0.03)                 # a sheet, not a flood: it lifts off the floor
    pan = cut(y + 0.86, 0.03)
    ink[:, 0] += np.maximum(sheet, 0.6 * pan) * alive * (0.55 + 0.25 * ear.rumble + 0.10 * ear.thump * drive)
    ink[:, 3] += cut(np.abs(depth) - 0.03, 0.02) * alive * (0.35 + 0.4 * drive)

    # --- salt: creeps up the posts, and jumps out in splinters on the snare ------------------------------------------------
    crust = min(0.9, 0.16 + 0.10 * min(6, s.opened / 32) + 0.008 * min(60, s.calm))
    st["crust"] += (crust - st["crust"]) * (1 - np.exp(-beats / 4))
    high = -0.86 + st["crust"] * (0.35 + 0.65 * st["grain"]) + 0.55 * st["burst"] * st["grain"] * drive
    salt = (y < high) & (st["grain"] > 0.55) & st["pillar"]
    ink[:, 3] += salt * alive * (0.35 + 0.55 * st["burst"] * drive + 0.15 * calm)

    # --- grit: what the slap threw up comes down -------------------------------------------------------------------------------
    st["out"] = np.exp(-max(0.0, st["slap"] - 1.5) / 3.0) * (st["slap"] > 0.8)
    if st["out"] > 0.03:
        lane = (st["grain"] * 7.0) % 1.0
        near = (y * 0.5 + 1.0 * st["fall"] * (0.8 + 0.4 * lane) + st["grain"] * 3) % 1.0
        ink[:, 3] += (near < 0.12) * st["out"] * 0.7 * drive

    # --- the tail -------------------------------------------------------------------------------------------------------------------
    st["wet"] = max(drive, st["wet"] * np.exp(-beats / 5), h.shine * 0.8)
    loose = s.storm if s.drops else 0.0
    st["swim"] += way * beats * loose * 0.25
    long = 1.05 + 0.75 * loose
    if h.note and (not st["glints"] or st["glints"][-1] > 0.45):   # one glint well clear of the next
        st["glints"] = st["glints"][-3:] + [0.0]
    st["glints"] = [g + beats * 1.9 for g in st["glints"] if g < 2.0]
    body_dim = (1 - 0.35 * h.shine)
    ink *= body_dim * s.light
    for n, (idx, path, angle) in enumerate(st["paths"]):
        if n == 1 and s.opened < 32 and not s.drops:
            continue
        share = 1.0 if n == 0 else 0.6
        # curled on its post it sways; let loose it swims to and fro along the whole way round
        span = 3.0 - long
        there = (0.5 - 0.5 * np.cos(np.pi * st["swim"] + n * np.pi)) * span * loose
        nose, tip = there, there + long + 0.08 * np.sin(1.57 * st["wind"])
        t = (path - nose) / (tip - nose)
        on = cut(np.abs(t - 0.5) - 0.5, 0.02)
        duty = np.clip(0.50 - 0.26 * t + 0.16 * ear.rumble * drive, 0.05, 0.8)
        coil = (angle + 2.6 * path - 0.25 * st["wind"] * (0.35 + drive)) % 1.0
        coil = np.where(np.abs(coil - 0.5) < duty * 0.75, 1.0, 0.0) * on
        plates = ((path * 11 + 0.5 * np.floor(angle * 6)) % 1.0 < 0.5).astype(np.float32)
        lit = coil * share * alive * (0.28 + 0.50 * st["wet"] + 0.16 * ear.thump * drive) * s.light
        # flukes, a broad fan at the end of it, that flick on the beat
        fan = cut(np.abs(path - tip) - 0.13 - 0.07 * ear.thump * drive, 0.02) * share * alive
        ink[idx] *= (1 - 0.85 * np.maximum(coil, fan))[:, None]
        ink[idx, 1] += lit * (0.35 + 0.65 * plates) + fan * (0.45 + 0.4 * drive) * s.light
        ink[idx, 2] += lit * (1 - plates) * 0.8 + fan * 0.25 * s.light
        # the guitar: a wet glint that runs down the scales to the flukes
        for i, g in enumerate(st["glints"]):
            newest = i == len(st["glints"]) - 1
            gleam = cut(np.abs(t - g) - 0.05 - 0.04 * h.level, 0.03) * on
            power = share * alive * s.hero_light * (1.1 if newest else 0.8)
            ink[idx, 2] += gleam * power
            ink[idx, 3] += gleam * power * 0.7

    # --- the slap: a crescent of flukes across everything -----------------------------------------------------------------------------
    if st["slap"] < 2.2:
        go = st["slap"] / 2.0
        side = 1 if st["slaps"] % 2 else -1
        cx, cy = side * (1.9 - 3.8 * go), 1.0 - 1.6 * np.sin(np.pi * min(1.0, go))
        r = np.hypot(x - cx, y - cy)
        r2 = np.hypot(x - cx - side * 0.42, y - cy - 0.27)
        moon = cut(r - 1.05, 0.03) * (1 - cut(r2 - 0.95, 0.03)) * (0.45 + 0.55 * (z > -0.7))
        ink *= (1 - 0.9 * moon)[:, None]
        ink[:, 1] += moon * 1.0
        ink[:, 2] += moon * 0.55
        ink[:, 3] += cut(np.abs(r - 1.05) - 0.06, 0.03) * moon
    rgb += ink @ np.stack([c["pink"], c["scale"], c["gold"], c["salt"]])
