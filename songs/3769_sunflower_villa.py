"""The Italian villa built on rails to follow the sun. A tangerine sun sits on the frame, and a
house of eight tall shuttered windows stands on a track round the floor: the wing that faces it is honey gold, the
other is slate-blue shade. It creeps round a notch a beat on four white wheels, the motor being the strings,
and every chord bangs a pair of shutters open. In a breakdown the sun goes down and the shutters close to slits.
At the drop the whole house swings right about in one go, the shaded wing takes the sun full on, and its shutters
burst open in tangerine one after the other. Then a blade of sunlight steps through the rooms, then the storeys turn against each other.
"""

import numpy as np

from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Lola's Theme (Eric Prydz Mix)", "artist": "Shapeshifters", "bpm": 127.62, "seconds": 484}
SWATCHES = {"honey": "#ffa81e", "tangerine": "#ff4a00", "slate": "#2c52a8", "cream": "#ffe9c4"}
ROOMS = 8  # windows round the house, the first four are one wing


def hard(gap, edge=0.03):
    return np.clip(gap / edge + 0.5, 0, 1)


def apart(a, b):
    """The short way round between two places on the track, a lap is 1."""
    gap = a - float(b)
    return np.abs(gap - np.round(gap))


def setup(cube):
    at = Place(cube)
    q = np.floor(at.around * 4 + 0.5)
    t = np.tan(np.clip(at.around * TAU - q * np.pi / 2, -0.8, 0.8))
    lap = ((q + t / 2) / 4 % 1.0).astype(np.float32)  # even steps along the walls, not even angles
    ground = np.flatnonzero(at.y < -0.7)
    upper = np.flatnonzero((at.y > 0.7) | ((at.y > -0.05) & (at.y < 0.62)))
    return {
        "hero": Hero("stab", 400, 1900), "score": Score(), "at": at, "lap": lap, "ground": ground, "upper": upper,
        "sun": 0.125, "house": 0.125, "half": 0.0, "from": 0.0, "to": 0.0, "height": 1.0, "open": np.full(ROOMS, 0.14),
        "bang": np.zeros(ROOMS), "next": 0, "wait": 9.0, "burst": 0, "twist": 0.0, "blade": 0.0, "blade_to": 0.0, "dark": 0.0,
    }


def windows(v, c, idx, yaw, sunny, hot, gain, rgb):
    """One storey of the house, turned by yaw."""
    room = (v["lap"][idx] - float(yaw % 1.0) + 1.0) * ROOMS
    floor = np.floor(room)
    k = floor.astype(np.int32) & (ROOMS - 1)
    off = np.abs(room - floor - 0.5) * 2  # 0 in the middle of a window, 1 between two
    half = (0.80 * v["open"]).astype(np.float32)[k]
    glass = hard(half - off, 0.05)
    frame = hard(half + 0.10 - off, 0.05) - glass  # the shutters, cream, either side of the opening
    lit = np.where(np.arange(ROOMS) < ROOMS // 2, sunny, 1 - sunny)[:, None]
    bang = v["bang"][:, None]
    warm = c["honey"] + (c["tangerine"] - c["honey"]) * hot
    pane = gain * (c["slate"] * (0.55 * (1 - lit)) + warm * (lit * (0.62 + 0.75 * bang)))
    wood = gain * c["cream"] * ((0.08 + 0.92 * bang) * (0.2 + 0.8 * lit))
    rgb[idx] += (pane.astype(np.float32)[k] * glass[:, None] + wood.astype(np.float32)[k] * frame[:, None])


def render(f, rgb):
    v, c, dt = f.state, f.colour, f.dt
    h, g = v["hero"], v["at"]
    s = v["score"].follow(f, h)
    beats = dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        v["open"][:] = 0.14
        v["bang"][:] = 0.0
        v.update(burst=0, twist=0.0, house=v["sun"])
        v["to"] = v["from"] = v["half"] = 0.0
    storm = float(np.clip((s.storm - 0.45) / 0.35, 0, 1)) if s.drops else 0.0
    scene = s.scene % 3 if storm > 0.3 and s.drops else 0

    # --- the sun, and the house that follows it a notch at a time ------------------
    v["sun"] = (v["sun"] + beats / 160) % 1.0
    if s.ear.beat and s.drive > 0.4:
        v["notch"] = v["sun"]
    behind = (v.get("notch", v["sun"]) - v["house"] + 0.5) % 1.0 - 0.5
    v["house"] = (v["house"] + behind * (1 - np.exp(-beats / 0.12))) % 1.0
    if s.drop:
        v["from"], v["to"] = v["half"], v["to"] + 0.5
        v["burst"] = ROOMS // 2
    # Half a lap in two beats, a little too far, and back
    if s.since < 5:
        u = s.since
        turn = 1 - np.exp(-1.9 * u) * np.cos(2.0 * u)
        v["half"] = v["from"] + (v["to"] - v["from"]) * turn
    else:
        v["half"] = v["from"] = v["to"] = v["to"] % 1.0
    sunny = float(np.clip(0.5 + 0.9 * np.cos(TAU * v["half"]), 0, 1))  # is the first wing in the sun?
    front = 0 if np.cos(TAU * v["to"]) > 0 else ROOMS // 2  # first window of the wing that is
    yaw = v["house"] - 0.25 + v["half"]
    down = np.clip((s.calm - 6) / 24, 0, 1) if s.togo > 16 else 0.0  # sunset in a breakdown
    v["height"] += ((1 - 1.75 * down) - v["height"]) * (1 - np.exp(-beats / (3.0 if s.since > 3 else 0.1)))

    # --- shutters -------------------------------------------------------------------
    v["wait"] += beats
    v["bang"] *= np.exp(-beats / 0.55)
    facing = np.where(np.arange(ROOMS) < ROOMS // 2, sunny, 1 - sunny)
    rest = 0.12 + facing * (0.42 * storm + 0.12 * s.drive * (1 - storm))
    v["open"] += (rest - v["open"]) * (1 - np.exp(-beats / 2.2))
    if v["burst"] and s.since > (ROOMS // 2 - v["burst"]) * 0.5:
        k = front + ROOMS // 2 - v["burst"]
        v["open"][k] = v["bang"][k] = 1.0
        v["burst"] -= 1
    elif h.note and v["wait"] > 0.42 and not v["burst"]:
        # From the middle of the sunny wing outwards, a pair at a time
        v["wait"] = 0.0
        v["next"] = (v["next"] + 1) % 2
        for k in (front + 1 - v["next"], front + 2 + v["next"]):
            v["open"][k] = 0.72 + 0.28 * storm
            v["bang"][k] = 1.0
        v["blade_to"] = (v["blade_to"] + 1) % 6

    glow = alive * s.light
    hot = min(1.0, 0.25 + 0.75 * storm)
    v["twist"] = v["twist"] + beats / 48 if scene == 2 else v["twist"] * np.exp(-beats / 0.6)
    calmer = 1.0 if scene != 1 else 0.38
    # Upstairs is the house. In the drop the ground floor opens too
    windows(v, c, v["upper"], yaw + v["twist"], sunny, hot, alive * s.hero_light * calmer * (0.8 + 0.45 * storm), rgb)
    if storm > 0.02:
        windows(v, c, v["ground"], yaw - v["twist"], sunny, hot, glow * storm * calmer * 1.15, rgb)

    # --- the track --------------------------------------------------------------------
    idx = v["ground"]
    lap = v["lap"][idx]
    wheel = apart(lap * 4, yaw * 4 + 0.5) / 4
    rgb[idx] += c["cream"] * (hard(0.017 - wheel, 0.006) * glow * (0.30 + 0.75 * s.ear.thump * min(1.0, s.drive + 0.2)))[:, None]

    # --- a blade of sun steps from room to room ------------------------------------------
    q = np.round(4 * v["sun"])
    way = q * np.pi / 2 + np.arctan((4 * v["sun"] - q) * 2)
    cx, cz = float(np.cos(way)), float(np.sin(way))
    v["blade"] += ((v["blade_to"] - 2.5) * 0.42 - v["blade"]) * (1 - np.exp(-beats / 0.12))
    if scene == 1:
        side = g.z * cx - g.x * cz
        off = side - float(v["blade"])
        cut = np.flatnonzero(np.abs(off) < 0.15)
        rgb[cut] += c["tangerine"] * float((0.75 + 0.5 * v["bang"].max()) * storm * glow)
        rgb[cut] += c["cream"] * ((off[cut] > 0.09) * float(0.8 * storm * glow))[:, None]

    # --- the sun itself, always there, last to go ------------------------------------------
    r = 1 / max(abs(cx), abs(cz))
    size = 0.52 + 0.12 * h.level + 0.25 * storm * np.exp(-s.since / 3)
    near = np.flatnonzero(apart(v["lap"], v["sun"]) < 0.16)
    far = np.sqrt(np.square(g.x[near] - cx * r) + np.square(g.z[near] - cz * r) + np.square(g.y[near] - float(v["height"])))
    disc = hard(size - far)[:, None]
    fire = c["tangerine"] * (0.85 + 0.35 * h.level) + c["cream"] * (hard(size * 0.5 - far) * 0.7)[:, None]
    halo = 1 - hard(size + 0.14 - far)[:, None]  # a dark rim, so it stands clear of the house
    rgb[near] = rgb[near] * halo + fire * (disc * alive * s.hero_light)
