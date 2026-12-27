"""A fugitive on a freight train.

Long boxcars in oxide red slide across the front with narrow black gaps between them: roof on the top
rail, sill on the bottom rail, ribbed ends flicking past on the posts. One nervous white dot rides the
roof and jumps a gap on each snare. A yellow lamp works its way forward from the caboose, along the
sill, lighting whatever car it passes. At the drop the couplings are pulled: the cars shunt apart, the
gaps yawn, a second train tears past the other way behind, and the dot takes the widest leap yet, right
over the frame. Every eight bars they slam together again. In the breakdown the train has stopped in the
night, and only the lamp is moving.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Wanted - Chords Remix", "artist": "4AM", "bpm": 174.0, "seconds": 317}
SWATCHES = {"oxide": "#d02a10", "rust": "#ff5a1c", "wine": "#8c0a1e", "lamp": "#ffd060", "dot": "#ffffff",
            "steel": "#7f9aa8", "coal": "#ff8a20"}
CAR = 1.55  # from one coupling to the next. The front is 2 wide


def setup(cube):
    at = Place(cube)

    def part(which):                                    # only the lights of one face, to keep it quick
        i = np.flatnonzero(which)
        x, y, z = (v[i].astype(np.float32) for v in (at.x, at.y, at.z))
        post = (at.post | at.corner)[i]
        roof, sill = y > 0.7, y < -0.7
        planks = np.where(((y + 1) * 4.5 % 1.0) < 0.70, 1.0, 0.12).astype(np.float32)
        lap = np.where(roof & ~at.post[i], 2 + (1 - x), np.where(x > 0, 1 + y, 5 - y))  # up, over and down
        return {"i": i, "x": x, "y": y, "z": z, "post": post, "roof": roof, "sill": sill, "planks": planks, "lap": lap}

    return {
        "hero": Hero("voice", 350, 1300), "score": Score(),
        "face": part(at.z > 0.7), "back": part(at.z < -0.7),
        "side": part((np.abs(at.x) > 0.7) & (np.abs(at.z) <= 0.7) & ~at.post),
        "m": {"way": 0.0, "speed": 0.2, "gap": 0.30, "jolt": 0.0, "dot": 0.2, "from": 0.2, "to": 0.2, "jump": 9.0,
              "lamp": -1.2, "storm": 0.0, "clang": 0.0, "scene": 0, "leap": 9.0, "still": 0.0, "hit": 0.0},
    }


def render(f, rgb):
    st = f.state
    h, m, c = st["hero"], st["m"], f.colour
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    if f.discontinuity:
        m.update(jump=9.0, leap=9.0, storm=0.0, clang=0.0, gap=0.30, still=0.0, dot=0.2, lamp=-1.2)

    def ease(name, to, up, down=None):
        m[name] += (to - m[name]) * (1 - np.exp(-step / (up if to > m[name] else down or up)))

    alive = min(1.0, 3 * f.energy)
    pinch = float(np.clip((12 - s.togo) / 9, 0, 1))
    storming = s.storm > 0.6 or s.since < 8
    stopped = s.drive < 0.5 and s.calm > 6
    if s.drop:
        m["storm"], m["leap"], m["scene"] = 1.0, 0.0, 0
        m["gap"] = 0.45
    ease("storm", 1.0 if storming else 0.0, 0.2, 2.0)
    ease("still", 1.0 if stopped else 0.0, 2.5, 0.6)
    storm, still = m["storm"], m["still"]
    m["hit"] = 1.0 if ear.beat and s.drive > 0.3 else m["hit"] * np.exp(-step / 0.4)
    m["clang"] *= np.exp(-step / 0.9)
    if storming and s.scene != m["scene"]:              # slam them together again
        m["scene"], m["gap"], m["clang"] = s.scene, 0.16, 1.0

    # --- the train --------------------------------------------------------------------------------
    m["jolt"] = 1.0 if ear.beat and s.drive > 0.3 else m["jolt"] * np.exp(-step / 0.35)
    pace = (0.20 + 0.16 * s.drive + 0.30 * storm) * (1 - 0.93 * still) * (1 - 0.6 * pinch)
    ease("speed", pace, 0.6)
    move = step * m["speed"] * (0.65 + 0.9 * m["jolt"])
    m["way"] += move
    ease("gap", 0.30 + 0.48 * storm, 7.0 if storm > 0.5 else 1.5)
    gap, way = m["gap"], m["way"]

    def cars(along, travelled):
        """Which car each light is in, how far along it, and whether it's a car at all."""
        q = (along - np.float32(travelled % (CAR * 3))) / CAR
        n = np.floor(q)
        x = (q - n) * CAR
        return n.astype(int), x, (x > gap / 2) & (x < CAR - gap / 2)

    p = st["face"]
    x, y, roof, sill = p["x"], p["y"], p["roof"], p["sill"]
    light = np.zeros((len(x), 3), np.float32)

    def add(mask, colour, gain):
        light[:] += (mask * np.float32(gain)).astype(np.float32)[:, None] * colour

    n, inside, car = cars(x, way)
    paint = np.stack((c["oxide"], c["rust"] * 0.85, c["wine"]))[n % 3]
    ribs = np.where((inside * 7 % 1.0) < 0.62, 1.0, 0.2)
    grain = np.where(p["post"], p["planks"], np.where(roof, ribs, 0.9))
    glow = (0.42 + 0.24 * m["hit"] + 0.25 * ear.rumble * s.drive + 0.35 * m["clang"]) * alive
    glow *= (1 - 0.72 * pinch) * (1 - 0.60 * still)
    light += (paint * (car * grain * glow * 1.25)[:, None]).astype(np.float32)

    # Buffers: the two lips of each gap, struck by the kick
    lip = np.abs(np.minimum(inside, CAR - inside) - gap / 2 - 0.05) < 0.05
    add(lip & car, c["coal"], (0.25 + 0.75 * m["hit"]) * s.drive * (1 - pinch) * alive)
    if storm * m["hit"] > 0.03:                         # sparks from the couplings run out along the posts
        spark = np.clip(1 - np.abs(np.abs(y) - (0.15 + 0.85 * (1 - m["hit"]))) * 8, 0, 1)
        add(p["post"] * spark, c["lamp"], 0.75 * storm * m["hit"])

    # --- the lamp from the caboose ----------------------------------------------------------------
    m["lamp"] += step * (0.030 + 0.035 * still)
    if m["lamp"] > 1.35:
        m["lamp"] = -1.35
    lamp = (1 - storm) * alive * (1 - 0.6 * pinch)
    if lamp > 0.02:
        off = x - np.float32(m["lamp"] + 0.05 * np.sin(f.t / s.span * 1.6))
        beam = np.clip(1.15 - np.hypot(off, (y + 1.0) * 0.55) / (0.38 + 0.40 * still), 0, 1) ** 2
        add(beam, c["lamp"], (0.35 + 0.65 * h.level) * lamp)
        add(np.clip(1.5 - np.abs(off) * 11, 0, 1) * sill, c["lamp"], 0.9 * lamp)
    light *= s.light

    # --- the fugitive --------------------------------------------------------------------------------
    m["jump"] += step
    m["leap"] += step
    if m["jump"] > 0.7:                                 # riding along with the car under him
        m["dot"] += move
        if (ear.snap or m["dot"] > 0.62) and alive > 0.2:
            hop = (0.45 + 0.7 * gap) * (-1 if m["dot"] > -0.1 else 1)   # he doubles back, never settling
            m["from"], m["to"], m["jump"] = m["dot"], float(np.clip(m["dot"] + hop, -0.62, 0.62)), 0.0
            if storming and ear.snap and m["leap"] > 7.5:
                m["leap"] = 0.0
    if m["jump"] <= 0.7:
        k = min(1.0, m["jump"] / 0.45)
        m["dot"] = m["from"] + (m["to"] - m["from"]) * (1 - (1 - k) ** 2)
    air = float(np.exp(-m["jump"] / 0.5))
    gone = np.abs(x - np.float32(m["dot"]))
    hero = s.hero_light * max(alive, 0.15)
    light *= (1 - 0.95 * (roof & (gone < 0.34)))[:, None]   # the roof is dark around him, so he can't hide
    add(np.clip(1.5 - gone * (9 - 2 * storm), 0, 1) * roof, c["dot"], (0.8 + 0.2 * air) * hero)
    path = (x > min(m["dot"], m["from"])) & (x < max(m["dot"], m["from"])) & roof
    add(path, c["dot"], 0.6 * air * hero)
    if m["leap"] < 3.0:                                 # up one front post, over the roof, down the other
        trail = m["leap"] * 3.4 - p["lap"]
        add(np.where((trail > 0) & (trail < 1.3), 1 - trail / 1.3, 0) * (~sill | p["post"]), c["dot"], hero)
    rgb[p["i"]] += light

    # --- the track, coming at the crowd, and the rest of the train curving away ------------------
    p = st["side"]
    lit = np.float32(s.light * (1 - pinch) * alive)
    sleeper = p["sill"] & ((p["z"] * 2.2 - way * 1.4) % 1.0 < 0.34)
    _, deep, other = cars(p["z"], way * 0.8)
    wagon = p["roof"] & other & ((deep * 5 % 1.0) < 0.5)
    rgb[p["i"]] += (sleeper * lit * (0.30 + 0.4 * m["hit"] * s.drive) * (1 - 0.6 * still))[:, None] * c["steel"]
    rgb[p["i"]] += (wagon * lit * 0.55 * s.drive)[:, None] * c["wine"]

    # --- the other train, at the drop: it tears past behind, the other way ------------------------
    if storm > 0.02:
        p = st["back"]
        _, deep, other = cars(p["x"], -1.6 * way)
        rgb[p["i"]] += (other * ((deep * 5 % 1.0) < 0.6) * 0.60 * storm * alive * s.light)[:, None] * c["steel"]
