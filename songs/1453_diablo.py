"""A diabolo, the juggler's hourglass, on a string. One fine white string hangs between two sticks
(the front posts, down and along the floor) and a glossy red hourglass lies on its side in the sag,
rocking to and fro as the sticks saw against each other. Every growl of the bass spins it harder.

In a breakdown the string goes slack and the red thing only just rolls. At the drop the string snaps
from a deep U to a dead straight line across the roof, and the diabolo is flung up under it, where it tumbles
like a slow propeller, two red cups with burning rims, opposite each other. After four bars it falls and
is caught a finger above the floor, and the string saws again until the next throw. In the second drop
there are two of them, crossing in the air."""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score, inside, skin

API = 1
SONG = {"title": "Diablo", "artist": "Culprate", "bpm": 170, "seconds": 368}
SWATCHES = {"red": "#ff0a12", "ember": "#ff5a10", "string": "#f4f7ff", "oxblood": "#5a0010"}
FLOOR, ROOF = -1.12, 0.72


def setup(cube):
    p = np.asarray(cube.xyz, np.float32)
    x, y, z = p.T
    front = z > 1.24
    return {"hero": Hero("bass"), "score": Score(), "at": Place(cube), "p": p,
            # one strip out of each truss, so the string is a fine line
            "stick": front & (np.abs(x) > 1.24), "line": front, "rail": np.abs(x) < 1.36,
            "saw": 0.0, "turn": 0.0, "whirl": 0.0, "x": 0.0, "tight": 0.0, "burn": 0.0, "pluck": 0.0, "way": 1.0,
            "spin": 0.3}


def throw(q, saw):
    """Where a diabolo is, ``q`` beats after it's thrown: height, how far along, how flat it whirls, tautness."""
    along = 0.85 * np.sin(saw)
    if q < 1:                                    # flung
        up = 1 - (1 - q) ** 3
        return FLOOR + (ROOF - FLOOR) * up, 0.0, up, 1.0
    if q < 16:                                   # hanging at the roof
        return ROOF, 0.0, 1.0, 1.0
    if q < 18:                                   # falling, slowly and then not
        down = ((q - 16) / 2) ** 2.6
        return ROOF + (FLOOR - ROOF) * down, 0.0, 1 - down, 1.0 - down
    if q < 19.5:                                 # caught. It gives a little.
        return FLOOR + 0.42 * np.sin(np.pi * (q - 18) / 1.5) ** 2, 0.0, 0.0, 0.0
    ease = min(1.0, (q - 19.5) / 3) * min(1.0, max(0.0, 32 - q) / 2)
    return FLOOR, along * ease, 0.0, 0.0


def diabolo(p, at, yaw, lean, phase, wide, up):
    """Its body and its burning outline. The axis points along ``yaw``, tipped up by ``lean``."""
    ax, az, cl, sl = np.sin(yaw), np.cos(yaw), np.cos(lean), np.sin(lean)
    dx, dy, dz = p[:, 0] - at[0], p[:, 1] - at[1], p[:, 2]
    flat = dx * ax + dz * az
    along = flat * cl + dy * sl
    side, rise = dx * az - dz * ax, dy * cl - flat * sl
    long = np.abs(along)
    cone = np.hypot(side, rise) - 0.07 - wide * long
    on = np.flatnonzero(cone < 0.15)              # only the lights it reaches
    side, rise, cone, long = side[on], rise[on], cone[on], long[on]
    solid = inside(cone, 0.02)
    # the gloss: three hard highlights that go round with it
    gloss = np.sin(3 * np.arctan2(rise, side) - phase) > 0.2
    # its edges burn, and so do the far ends of the cups once it's up there
    rim = np.maximum(skin(cone, 0.085 + 0.05 * up), solid * (long > 1.72) * up)
    return on, solid * (0.22 + 0.78 * gloss), rim


def render(f, rgb):
    s_, c = f.state, f.colour
    h, g, p = s_["hero"], s_["at"], s_["p"]
    s = s_["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        s_.update(x=0.0, tight=0.0, burn=0.0, pluck=0.0)
    alive = min(1.0, 4 * f.energy)
    way = 0 if f.freeze else -1 if f.reverse else 1
    dropped = s.since < 900 and s.storm > 0.3
    second = s.drops >= 2

    if ear.beat:
        s_["pluck"] = 1.0
    s_["pluck"] *= np.exp(-beats / 0.45)
    s_["burn"] = max(s_["burn"] * np.exp(-beats / 0.5), h.level if h.note else 0.0)
    build = float(np.clip(1 - s.togo / 32, 0, 1)) if s.togo < 32 else 0.0
    # sawing: a stroke every four beats, twice as fast as the drop gets near
    s_["saw"] += way * beats * TAU / 8 * (0.35 + 0.65 * s.drive + 1.4 * build) * min(1.0, 2 * alive)
    s_["spin"] += ((0.25 + 1.2 * h.level * (0.4 + 0.6 * s.drive) + build) - s_["spin"]) * (1 - np.exp(-beats / 0.6))
    s_["turn"] += way * beats * s_["spin"] * 2.6
    s_["whirl"] += way * beats * TAU / 12 * (1 + 0.8 * h.level)

    # --- the string: posts down from each tip, then along whatever height it's at
    x, y = p[:, 0], p[:, 1]
    q = s.since % 32 if dropped else 99.0
    if dropped:
        high, along, flat, taut = throw(q, s_["saw"])
    else:
        # a breath of a hop at each stroke; the first bars only have the string and a slow roll
        high, along, flat, taut = FLOOR + 0.10 * s_["pluck"] * s.drive, 0.95 * np.sin(s_["saw"]), 0.0, 0.0
    k = 1 - np.exp(-beats / (0.12 if taut > s_["tight"] else 0.5))
    s_["tight"] += (taut - s_["tight"]) * k
    t = s_["tight"]
    saw = np.cos(s_["saw"]) * (1 - t)
    sag = -1.33 + 2.66 * t
    tip = np.where(x < 0, 0.35 + 0.75 * saw, 0.35 - 0.75 * saw) * (1 - t) + 1.36 * t
    thread = s_["stick"] & (y > sag - 0.03) & (y < tip)
    thread = thread | (s_["line"] & (np.abs(y - sag) < 0.09))
    ends = (s_["stick"] | (p[:, 2] > 0.95) & (np.abs(x) > 0.95)) & (np.abs(y - tip) < 0.085)
    # a pluck runs out along it from under the diabolo
    wave = np.abs(np.abs(x - along) - 2.4 * (1 - s_["pluck"])) < 0.22
    rgb += c["string"] * (thread * (0.30 + 0.55 * t + 0.6 * wave * s_["pluck"] * s.drive) * alive).astype(np.float32)[:, None]
    rgb += c["string"] * (ends * 0.9 * alive * (1 - 0.6 * t))[:, None]
    rgb *= s.light

    # --- the diabolo, which is the bass
    glow = (0.35 + 0.65 * h.level) * alive * s.hero_light
    hot = min(1.0, 0.25 + 0.9 * s_["burn"] + 0.5 * h.level)
    wide = 0.40 + 0.12 * h.pitch + 0.12 * s_["burn"]
    todo = [(high, along, s_["whirl"] * flat, 1.0)]
    if second and dropped:                       # its twin is half a throw behind
        b_high, b_along, b_flat, _ = throw((q + 16) % 32, -s_["saw"])
        todo.append((b_high, -b_along, -s_["whirl"] * b_flat, -1.0))
    for i, (hy, hx, yaw, spin) in enumerate(todo):
        up = float(np.clip((hy - FLOOR) / (ROOF - FLOOR), 0, 1))
        on, body, rim = diabolo(p, (hx, hy), yaw, 0.42 * up * np.sin(0.5 * s_["whirl"] + 2 * i),
                            spin * s_["turn"] * 2.2, wide + 0.22 * up, up)
        tone = c["red"] * (1 - 0.25 * i) + c["oxblood"] * 0.25 * i
        flame = 0.55 + 0.45 * np.sin(TAU * (g.grain[on] + s_["turn"] * (0.5 + g.grain[on])))
        shine = tone * (body * glow * (0.8 + 0.5 * up))[:, None]
        shine += (c["ember"] * (1 - 0.35 * hot) + c["string"] * 0.35 * hot) * (rim * glow * hot * (0.55 + 0.65 * up * flame))[:, None]
        rgb[on] += shine

    # the catch: the string burns white for a moment, and only the string
    if dropped and 18 <= q < 19.5:
        rgb += c["string"] * (thread * (1 - (q - 18) / 1.5) * 0.9)[:, None]
