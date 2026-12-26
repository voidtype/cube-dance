"""A spaceship that rides on bombs.

A steel pusher plate sits on four coiled springs. Each big kick sets a bomb off under the floor: a
violet-white flash fills everything below the plate and nothing above it, the plate leaps, the
springs stretch and squash, and an amber cabin glides up slowly after it among a few stars.
Before the drop the plate settles onto the floor and goes dark. At the drop the first fireball
bursts right round the ship, then the bombs come four to the bar: the plate rides high on a column
of violet as a blur, and the stars smear down the posts. Later the ship steers, tilting off each
blast, and from the second drop a second stage fires down from the top, squeezing the dark between.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Impulse", "artist": "Culprate;Au5", "bpm": 170.0, "seconds": 349}
SWATCHES = {"steel": "#d6e2e6", "blast": "#efe2ff", "violet": "#7a1cff", "ash": "#2e0a8c", "coil": "#ff7a3c",
            "cabin": "#ffb03a", "star": "#cfe4ff"}
COILS = 5


def setup(cube):
    at = Place(cube)
    upright = at.post | at.corner
    # A rail is a truss of several strips. They all count as being at the height of the rail.
    tall = np.where(upright, at.y, np.where(np.abs(at.y) > 0.7, np.sign(at.y), at.y)).astype(np.float32)
    along = np.where(np.abs(at.x) > np.abs(at.z), at.z, at.x)
    return {
        "hero": Hero("bass", 45, 300), "tall": tall, "score": Score(), "at": at, "upright": upright,
        "front": np.where(at.z > 0.7, 1.0, 0.42).astype(np.float32),
        "wind": 0.35 * (at.x * np.sign(at.z) - at.z * np.sign(at.x)),    # slants the coils round each post
        "deep": np.sqrt(np.square(cube.xyz[:, 0]) + np.square(cube.xyz[:, 1] + 1.9) + np.square(cube.xyz[:, 2])),
        "windows": (np.abs(along * 4 % 1.0 - 0.5) < 0.3) & (at.y > 0.7) & ~at.post & ~at.corner,
        "stars": (at.grain > 0.93) & (at.y > -0.2),
        "m": {"p": -0.6, "v": 0.0, "cab": 0.3, "rest": -0.6, "bomb": 9.0, "size": 0.0, "tilt": 0.0, "lean": 0.0,
              "storm": 0.0, "stage": 0.0, "smear": 0.0, "n": 0, "first": 9.0, "coast": 0.0, "blur": 0.0},
    }


def render(f, rgb):
    st = f.state
    h, g, m, c = st["hero"], st["at"], st["m"], f.colour
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    if f.discontinuity:
        m.update(p=-0.6, v=0.0, rest=-0.6, bomb=9.0, first=9.0, storm=0.0, stage=0.0, coast=0.0, blur=0.0, lean=0.0)

    def ease(name, to, up, down=None):
        m[name] += (to - m[name]) * (1 - np.exp(-step / (up if to > m[name] else down or up)))

    alive = min(1.0, 3 * f.energy)
    pinch = float(np.clip((12 - s.togo) / 9, 0, 1))
    storming = s.storm > 0.6 or s.since < 8
    coasting = s.drive < 0.5 and s.calm > 6 and s.togo > 14
    if s.drop:
        m["storm"], m["first"], m["v"] = 1.0, 0.0, 3.0
    m["bomb"] += step
    m["first"] += step
    ease("storm", 1.0 if storming else 0.0, 0.2, 2.0)
    ease("coast", 1.0 if coasting else 0.0, 3.0, 0.8)
    scene = s.scene % 4
    ease("stage", 1.0 if storming and (scene == 3 or s.drops >= 2 and scene in (0, 2)) else 0.0, 0.4)
    storm, coast = m["storm"], m["coast"]

    # --- a bomb ---------------------------------------------------------------------------------
    if (ear.beat if storming else ear.kick) and m["bomb"] > 0.8 and alive > 0.3:
        m["n"] += 1
        m["bomb"] = 0.0
        m["size"] = (0.65 + 0.35 * max(storm, s.drive)) * (1 - 0.8 * pinch) * (1 - 0.6 * coast)
        m["v"] += 2.4 * m["size"]
        m["lean"] = (0.34 if m["n"] % 2 else -0.34) * storm * (scene in (1, 2))

    # --- the plate on its springs ------------------------------------------------------------------
    rest = (-0.62 + 0.12 * s.drive) * (1 - storm) + 0.12 * storm
    rest = rest + (0.30 - rest) * coast
    ease("rest", rest + (-0.97 - rest) * pinch * (not storming), 0.8)
    m["v"] += step * (-10.0 * (m["p"] - m["rest"]) - 2.8 * m["v"])
    m["p"] = float(np.clip(m["p"] + step * m["v"], -0.98, 0.86))
    ease("cab", min(0.96, m["p"] + 0.62), 2.2)
    ease("tilt", m["lean"] + 0.22 * coast * np.sin(0.22 * f.t / s.span), 0.35 + 2 * coast)
    ease("blur", storm * min(1.0, abs(m["v"]) / 2.0), 0.1, 0.5)
    y = st["tall"] - m["tilt"] * g.x                          # heights as the ship sees them
    p, front, upright = m["p"], st["front"], st["upright"]
    light = np.zeros((f.cube.n, 3), np.float32)

    def add(mask, colour, gain=1.0):
        light[:] += (mask * gain)[:, None].astype(np.float32) * colour

    thick = 0.10 + 0.09 * m["blur"]
    under = np.clip((p - thick - y) * 25, 0, 1)         # the plate shields all that's above it

    # --- under the plate ----------------------------------------------------------------------------
    age, size = m["bomb"], m["size"]
    reach = 0.75 + 5.0 * age
    hot = np.exp(-age / 0.16) * size
    glow = np.exp(-age / 0.75) * size
    ball = np.clip((reach - st["deep"]) * 6, 0, 1)
    ember = (0.16 * s.drive + 0.20 * storm) * (1 - coast) * (1 - pinch) * alive
    fire = c["violet"] * (0.75 * glow) + c["blast"] * (0.95 * hot)
    light += (under * ball * front)[:, None] * fire
    add(under * front, c["ash"], ember * 1.5)

    # Coils: always the same number, so they spread and bunch as the plate moves
    tall = max(0.06, p + 1.0)
    turn = ((y + 1.0) / tall * COILS + st["wind"]) % 1.0
    coil = (turn < 0.40 + 0.18 * h.level) & upright
    add(coil * under * front, c["coil"], (0.32 + 0.60 * h.level) * alive * (1 - 0.75 * hot) * (1 - 0.55 * pinch))

    # --- the plate --------------------------------------------------------------------------------------
    add((np.abs(y - p) < thick) * front, c["steel"], (0.62 + 0.38 * np.exp(-age / 0.4)) * (1 - 0.65 * pinch) * max(alive, 0.2))

    # --- the second stage, the same thing upside down ------------------------------------------------------
    if m["stage"] > 0.02:
        top = 1.0 - (p + 1.0) * 0.42
        over = np.clip((y - top - thick) * 25, 0, 1)
        light += (over * front * m["stage"])[:, None] * (c["violet"] * (0.30 + 0.70 * glow) + c["blast"] * (0.6 * hot))
        add((np.abs(y - top) < thick * 0.8) * front, c["steel"], 0.8 * m["stage"])

    # --- the cabin and the stars, untouched by any of it ---------------------------------------------------
    above = np.clip((y - p - thick) * 25, 0, 1)
    quiet = (1 - m["stage"]) * alive
    lit = 0.35 + 0.45 * ear.voice + 0.2 * coast
    add((np.abs(y - m["cab"]) < 0.085) * upright * above * front, c["cabin"], lit * quiet)
    add(st["windows"] * front, c["cabin"], lit * quiet * (0.75 - 0.35 * storm) * (1 - 0.7 * pinch))
    ease("smear", storm, 0.5, 1.0)
    if m["smear"] < 0.98:
        twinkle = np.square(np.sin(f.t * (0.5 + g.lane) + 60 * g.grain))
        add(st["stars"] * above * twinkle, c["star"], (0.55 + 0.45 * coast) * (1 - m["smear"]) * alive)
    if m["smear"] > 0.02:                               # at speed the stars are long lines falling
        fall = (g.y * 0.55 + g.lane * 3.0 + f.t / s.span * 0.55) % 1.0
        add((fall < 0.34) * upright * above * front, c["star"], (0.25 + 0.75 * np.clip(fall / 0.34, 0, 1)) * m["smear"] * quiet * 0.7)

    light *= s.light

    # --- the first fireball of a drop goes right round the ship --------------------------------------------
    if m["first"] < 2.0:
        shell = 0.6 + 2.6 * m["first"]
        wave = np.clip(1 - np.abs(st["deep"] - shell) / 0.38, 0, 1)
        add(wave, c["blast"], 1.0 - 0.45 * m["first"])
    rgb += light
