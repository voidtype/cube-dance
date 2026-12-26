"""A hand reaching through a wall. Five thin rose lines climb out of the back of the cube and stretch
along the rails towards the front, and never quite get there. Every phrase they start over and come
a little closer, trembling, and every sung word sends a pale pulse down to the fingertips.

At the drop the fingers curl over the front edge and close. The whole front face lights where it's
gripped, tears loose and is dragged backwards through the cube, top first, leaving violet streaks on
the rails. Then the hand comes back for more. After the second drop it pulls twice as fast, each time
by another corner, and the wall comes away crooked.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
CROWD_TURN = 2  # its best side faces the crowd
SONG = {"title": "I Want You - 1991 Remix", "artist": "Chris Lake/1991", "bpm": 174, "seconds": 211}
SWATCHES = {"rose": "#ff2a6d", "pale": "#ffd0dc", "violet": "#7a18ff", "bruise": "#3a0a90"}
# how much further or shorter than the hand each finger is: little, ring, middle, index, thumb
LENGTH = np.array([-0.16, 0.0, 0.07, -0.02, -0.30])


def setup(cube):
    x, y, z = cube.xyz.T
    finger = np.full(cube.n, -1)
    u = np.zeros(cube.n, np.float32)
    top = y > 1.2
    for i, at in enumerate((-1.305, -0.995, 0.995, 1.305)):
        line = np.abs(x - at) < 0.045
        for part, how in ((line & (z < -1.2), (y + 1.35) / 2.7),            # the arm, up the back wall: 0 to 1
                          (line & top, 1 + (z + 1.35) / 2.7),               # over the roof: 1 to 2
                          (line & (z > 1.2) & (y < 1.3), 2 + (1.35 - y) / 2.7)):  # curled down in front
            finger[part], u[part] = i, how[part]
    thumb = (np.abs(x - 1.305) < 0.045) & (y < -0.93) & (y > -1.09)
    finger[thumb], u[thumb] = 4, (1 + (z + 1.35) / 2.7)[thumb]
    thumb = (np.abs(x - 1.305) < 0.045) & (z > 1.2) & (y < 0) & (finger != 3)
    finger[thumb], u[thumb] = 4, (2 + (y + 1.35) / 2.7)[thumb]
    on = np.flatnonzero(finger >= 0)
    p = Place(cube)
    edge = np.flatnonzero((z > 1.3) & ((np.abs(np.abs(x) - 1.02) < 0.03) | (np.abs(np.abs(y) - 1.02) < 0.03)))
    return {"edge": edge, "at": p, "hero": Hero("voice", 280, 1500), "score": Score(), "on": on, "finger": finger[on], "u": u[on],
            "streaky": p.lane < 0.42, "fade": 0.5 + 2.2 * (p.lane / 0.42),
            "trail": np.zeros(cube.n, np.float32), "reach": 1.0, "clock": 0.0, "words": [], "tug": 0.0,
            "last": 9.0, "phrase": 0.0}


def render(f, rgb):
    g, c, dt = f.state, f.colour, f.dt
    p, h = g["at"], g["hero"]
    s = g["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    fast = lambda t: 1 - np.exp(-beats / t)
    if f.discontinuity:
        g["trail"][:] = 0
        g["words"].clear()
        g.update(reach=1.0, phrase=0.0, last=9.0)
    running = s.storm > 0.5
    g["clock"] += beats
    if ear.beat:
        g["clock"] += (np.round(g["clock"]) - g["clock"]) * 0.4
    if s.drop:
        g["clock"] = 0.0
    if h.note:
        g["tug"] = 1.0
        g["words"] = g["words"][-3:] + [0.7]
    g["tug"] *= np.exp(-beats / 0.8)
    g["trail"] *= np.exp(-beats / g["fade"])
    hot = 0.0

    if running:
        # --- grip, drag, reach again -------------------------------------------
        g["phrase"] = 0.0
        second = s.drops >= 2
        cycle = 4.0 if second else 8.0
        go = (g["clock"] % cycle) / cycle                       # 0 as the fingers close
        turn = int(g["clock"] // cycle)
        pull = np.clip((go - 0.06) / 0.56, 0, 1)
        pull = pull**1.6 * (1 + 0.05 * g["tug"])
        crook = (0.55 if turn % 2 else -0.55) if second else 0.22 * (-1) ** turn
        wall = (p.z + 0.42 * p.y + crook * p.x) / (1.42 + abs(crook))  # top first, one side ahead
        spot = 1.08 - 2.2 * pull
        if go < 0.10:                                           # gripped: the whole front face, for a moment
            held = p.z > 0.94
            rgb[held] = c["rose"] * 0.55 + c["pale"] * 0.4 * (1 - go / 0.10)
            g["last"] = spot
        elif pull < 1:
            here = np.abs(wall - spot) < 0.085
            passed = (wall > spot) & (wall < g["last"] + 0.02) & g["streaky"]
            g["trail"][passed] = 1.0
            g["last"] = spot
        else:
            here = p.z < -0.94                                  # and into the back wall
        rgb += (g["trail"][:, None] * c["violet"]) * (0.95 * (g["trail"][:, None] > 0.10))
        if go >= 0.10:
            bump = 1.0 if pull < 1 else max(0.0, 1 - (go - 0.62) / 0.16)
            rgb[here] = np.maximum(rgb[here], (c["rose"] * 0.75 + c["violet"] * 0.35 + c["pale"] * 0.25 * ear.thump) * bump)
        goal = 2.42 if go < 0.10 or go > 0.93 else 2.42 - 1.25 * np.clip(pull * 1.05, 0, 1) if pull < 1 else 1.2 + 1.2 * (go - 0.62) / 0.31
        g["reach"] += (goal - g["reach"]) * fast(0.10)
        hot = 1.0 if go < 0.12 else 0.0
    else:
        # --- reaching, a little closer each phrase ------------------------------
        g["phrase"] += beats
        n, along = divmod(g["phrase"], 32.0)
        along /= 32.0
        near = min(1.93, 1.68 + 0.08 * n)                        # never the front edge, which is 2
        goal = 1.22 + (near - 1.22) * np.sin(np.pi * min(along / 0.94, 1.0) ** 1.5 * 0.5) if along < 0.94 else 1.22
        strain = 0.015 * np.sin(g["phrase"] * 9.0) * along
        close = np.clip((g["reach"] - 1.35) / 0.5, 0, 1)
        rgb[g["edge"]] = c["bruise"] * (close * (0.7 + 0.3 * g["tug"]))  # the edge it wants, waking up
        g["reach"] += (goal + strain + 0.07 * g["tug"] - g["reach"]) * fast(0.35)
    rgb *= s.light

    # --- the hand, last -----------------------------------------------------------
    u, tips = g["u"], (g["reach"] + LENGTH + 0.02 * np.sin(g["clock"] * 1.7 + np.arange(5) * 1.3))[g["finger"]]
    flesh = u < tips
    arm = np.where(u < 1, 0.14 + 0.24 * u, 0.62 + 0.25 * h.level) * flesh
    nail = np.clip(1.6 - np.abs(tips - 0.035 - u) / 0.025, 0, 1) * flesh * (0.6 + 0.4 * g["tug"])
    pulse = np.zeros(len(u), np.float32)
    for w in g["words"]:
        pulse = np.maximum(pulse, np.clip(2 - np.abs(u - w) / 0.05, 0, 1) * flesh)
    g["words"] = [w + 1.1 * beats for w in g["words"] if w < 2.6]
    hand = c["rose"] * (arm + 0.6 * hot * flesh)[:, None] + c["pale"] * np.maximum(nail, 0.8 * pulse)[:, None]
    rgb[g["on"]] = np.where(flesh[:, None], hand * s.hero_light, rgb[g["on"]])
    np.clip(rgb, 0, 1, out=rgb)
