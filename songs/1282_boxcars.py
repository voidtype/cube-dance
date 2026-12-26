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
CAR = 2.3  # from one coupling to the next. The front is 2 wide


def setup(cube):
    at = Place(cube)
    return {
        "hero": Hero("voice", 350, 1300), "score": Score(), "at": at,
        "upright": at.post | at.corner,
        "face": at.z > 0.7, "back": at.z < -0.7,
        "side": (np.abs(at.x) > 0.7) & (np.abs(at.z) < 0.7),
        "m": {"way": 0.0, "speed": 0.2, "gap": 0.16, "jolt": 0.0, "dot": 0.2, "from": 0.2, "to": 0.2, "jump": 9.0,
              "lamp": -1.2, "storm": 0.0, "clang": 0.0, "scene": 0, "leap": 9.0, "sway": 1.0, "still": 0.0, "hit": 0.0},
    }


def render(f, rgb):
    st = f.state
    h, g, m, c = st["hero"], st["at"], st["m"], f.colour
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    if f.discontinuity:
        m.update(jump=9.0, leap=9.0, storm=0.0, clang=0.0, gap=0.16, still=0.0, dot=0.2, lamp=-1.2)

    def ease(name, to, up, down=None):
        m[name] += (to - m[name]) * (1 - np.exp(-step / (up if to > m[name] else down or up)))

    alive = min(1.0, 3 * f.energy)
    pinch = float(np.clip((12 - s.togo) / 9, 0, 1))
    storming = s.storm > 0.6 or s.since < 8
    stopped = s.drive < 0.5 and s.calm > 6
    if s.drop:
        m["storm"], m["leap"], m["sway"], m["scene"] = 1.0, 0.0, 1.0, 0
        m["gap"] = 0.5
    ease("storm", 1.0 if storming else 0.0, 0.2, 2.0)
    ease("still", 1.0 if stopped else 0.0, 2.5, 0.6)
    storm, still = m["storm"], m["still"]
    m["hit"] = 1.0 if ear.beat and s.drive > 0.3 else m["hit"] * np.exp(-step / 0.4)
    m["clang"] *= np.exp(-step / 0.9)
    if storming and s.scene != m["scene"]:              # slam them together again
        m["scene"], m["gap"], m["clang"] = s.scene, 0.10, 1.0

    # --- the train --------------------------------------------------------------------------------
    m["jolt"] = 1.0 if ear.beat and s.drive > 0.3 else m["jolt"] * np.exp(-step / 0.35)
    pace = (0.20 + 0.16 * s.drive + 0.30 * storm) * (1 - 0.93 * still) * (1 - 0.6 * pinch)
    ease("speed", pace, 0.6)
    m["way"] += step * m["speed"] * (0.65 + 0.9 * m["jolt"])
    ease("gap", (0.16 + 0.80 * storm) * (1 + 0.8 * pinch * (1 - storm)), 7.0 if storm > 0.5 else 1.5)
    gap, way = m["gap"], m["way"]
    front, back, side, upright = st["face"], st["back"], st["side"], st["upright"]
    light = np.zeros((f.cube.n, 3), np.float32)

    def add(mask, colour, gain=1.0):
        light[:] += (mask * gain)[:, None].astype(np.float32) * colour

    def cars(along, travelled):
        """Which car each light is in, how far along it, and whether it's a car at all."""
        q = (along - travelled) / CAR
        n = np.floor(q)
        x = (q - n) * CAR
        return n, x, (x > gap / 2) & (x < CAR - gap / 2)

    x = g.x
    n, inside, car = cars(x, way)
    paint = np.stack((c["oxide"], c["rust"] * 0.85, c["wine"]))[(n.astype(int)) % 3]
    ribs = np.where((inside * 7 % 1.0) < 0.62, 1.0, 0.25)
    roof, sill = g.y > 0.7, g.y < -0.7
    # ribs along the roof, a solid sill, and planks up the posts
    planks = np.where(((g.y + 1) * 4.5 % 1.0) < 0.70, 1.0, 0.12)
    grain = np.where(roof & ~g.post, ribs, np.where(sill & ~g.post, 0.9, planks))
    glow = (0.34 + 0.22 * m["hit"] + 0.25 * ear.rumble * s.drive + 0.35 * m["clang"]) * alive
    glow *= (1 - 0.72 * pinch) * (1 - 0.70 * still)
    light += paint * (front * car * grain * glow * 1.25)[:, None]

    # Buffers: the two lips of each gap, struck by the kick
    lip = np.abs(np.minimum(inside, CAR - inside) - gap / 2 - 0.05) < 0.06
    add(front * lip * car, c["coal"], (0.25 + 0.75 * m["hit"]) * s.drive * (1 - pinch) * alive)

    # The track: sleepers coming at the crowd along the bottom, a dim wall of the next car above
    sleeper = ((g.z * 2.2 - way * 1.4) % 1.0) < 0.34
    add(side * sill * sleeper, c["steel"], (0.30 + 0.4 * m["hit"] * s.drive) * (1 - 0.6 * still) * (1 - pinch) * alive)
    _, deep, other = cars(g.z, way * 0.8)
    add(side * roof * other * ((deep * 5 % 1.0) < 0.5), c["wine"], 0.55 * s.drive * (1 - pinch) * alive)

    # --- the other train, at the drop -----------------------------------------------------------
    if storm > 0.02:
        nb, ib, carb = cars(x, -1.6 * way)
        add(back * carb * np.where((ib * 5 % 1.0) < 0.6, 1.0, 0.2), c["steel"], 0.60 * storm * alive)
        # the open doors: a furnace in the gaps of the front train, growing with them
        furnace = front * ~car * np.where(upright, 1.0, 0.0)
        add(furnace, c["coal"], storm * (0.15 + 0.6 * ear.rumble))
        # every coupling throws sparks along both rails on the beat
        spark = np.clip(1 - np.abs(np.abs(g.y) - (0.15 + 0.85 * (1 - m["hit"]))) * 8, 0, 1)
        add(front * upright * spark, c["lamp"], 0.75 * storm * m["hit"])

    # --- the lamp from the caboose ----------------------------------------------------------------
    m["lamp"] += step * (0.030 + 0.035 * still)
    if m["lamp"] > 1.35:
        m["lamp"] = -1.35
    swing = 0.05 * np.sin(f.t / s.span * 1.6)
    far = np.hypot(x - m["lamp"] - swing, (g.y + 1.0) * 0.55)
    beam = np.clip(1.25 - far / (0.50 + 0.35 * still), 0, 1) ** 1.5 * front
    core = np.clip(1.5 - np.abs(x - m["lamp"] - swing) * 11, 0, 1) * front * sill
    lamp = (1 - 0.75 * storm) * alive * (1 - 0.6 * pinch)
    add(beam, c["lamp"], (0.35 + 0.65 * h.level) * lamp)
    add(core, c["lamp"], 0.9 * lamp)
    light *= s.light

    # --- the fugitive --------------------------------------------------------------------------------
    m["jump"] += step
    m["leap"] += step
    if m["jump"] > 0.7:                                 # riding along with the car under him
        m["dot"] += step * m["speed"] * (0.65 + 0.9 * m["jolt"]) * 0.8
        late = m["dot"] > 0.78
        if (ear.snap or late) and alive > 0.2:
            m["from"], m["to"], m["jump"] = m["dot"], max(-0.82, m["dot"] - 0.45 - gap * 0.9), 0.0
            if storming and ear.snap and m["leap"] > 7.5:
                m["leap"] = 0.0
    if m["jump"] <= 0.7:
        k = min(1.0, m["jump"] / 0.45)
        m["dot"] = m["from"] + (m["to"] - m["from"]) * (1 - (1 - k) ** 2)
    air = float(np.exp(-m["jump"] / 0.5))
    near = np.clip(1.5 - np.abs(x - m["dot"]) * (10 - 2.5 * storm), 0, 1) * front * roof
    path = (x > min(m["dot"], m["from"])) & (x < max(m["dot"], m["from"])) & front & roof
    hero = s.hero_light * max(alive, 0.15)
    light *= (1 - 0.85 * near)[:, None]
    add(near, c["dot"], (0.75 + 0.25 * air) * hero)
    add(path, c["dot"], 0.65 * air * hero)
    if m["leap"] < 3.0:                                 # up one front post, over the roof, down the other
        run = np.where(x > 0, np.where(roof & ~g.post, 2 + (1 - x), 1 + g.y), np.where(roof & ~g.post, 2 + (1 - x), 4 + (1 - g.y)))
        trail = m["leap"] * 3.4 - run
        tail = np.where((trail > 0) & (trail < 1.6), 1 - trail / 1.6, 0) * front * ~(sill & ~upright)
        add(tail, c["dot"], hero)
    rgb += light
