"""Pneumatic rams. Four steel pistons, one bolted to each post, lie along four of the rails.
Every growl of the bass throws the next one out to a new length or snaps it home: a fat barrel, a
thinner rod, a hard white head, an oily yellow ring at the seal and a hiss of white air when it moves.
With the beat gone they creep out together under pressure, leaking.

The drop fires rams at each other from both ends of the same bar, so the heads clash off centre and
knock it out of true: every other edge of the cube is drawn as a line with a kink where it was last
hit. After the second drop opposite bars are shoved opposite ways, so the whole frame shears.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Pneumatics", "artist": "Current Value", "bpm": 175, "seconds": 290}
SWATCHES = {"steel": "#7f97ad", "head": "#f2f7ff", "oil": "#f0b400", "rust": "#ff5a00"}
HOME, SEAL = 0.27, 0.23  # how far out a ram at rest is, and where the barrel ends
# the four of the intro as (bar, end). Bars are axis * 4 + side * 2 + side, each of these starts from its own post
RAMS = ((3, 0), (10, 1), (11, 0), (8, 0))
THROWS = (0.92, 0.55, 0.74, 0.42, 0.84, 0.63)


def setup(cube):
    p = Place(cube)
    axis = np.abs(cube.xyz).argmin(axis=1)
    side = cube.xyz > 0
    bar = np.choose(axis, [side[:, 1] * 2 + side[:, 2], 4 + side[:, 0] * 2 + side[:, 2], 8 + side[:, 0] * 2 + side[:, 1]])
    t = np.take_along_axis(cube.xyz01, axis[:, None], 1)[:, 0]
    a, b = np.sort(np.abs(cube.xyz), axis=1)[:, 1:].T
    outer, inner = (a > 1.15), (b < 1.15)                       # the bar's outside line and its inside one
    rod = outer | inner
    corner = p.corner
    return {"hero": Hero("bass", 45, 260), "score": Score(), "rng": cube.rng, "grain": p.grain,
            "bar": bar, "t": t, "rod": rod & ~corner, "outer": outer & ~corner, "inner": inner & ~corner, "corner": corner,
            "len": np.full((2, 12), 0.0), "goal": np.full((2, 12), 0.0), "air": np.full((2, 12), 9.0),
            "kink": np.linspace(0.3, 0.7, 12), "clash": np.full(12, 9.0), "next": 0, "throw": 0, "wait": 0.0, "mode": -1, "home": np.full((2, 12), 9.0)}


def _fire(g, end, bar, to):
    if abs(g["goal"][end, bar] - to) > 0.02:
        g["air"][end, bar] = 0.0
    g["goal"][end, bar] = to


def render(f, rgb):
    g, c, dt = f.state, f.colour, f.dt
    h = g["hero"]
    s = g["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    running = s.storm > 0.5
    length, goal, air = g["len"], g["goal"], g["air"]
    mode = min(s.drops, 2) if running else 0
    if running:
        mode = max(mode, 1)
    if mode != g["mode"] or f.discontinuity or s.drop:
        goal[:], air[:] = 0.0, 9.0
        length[:] = 0.0
        g["clash"][:], g["home"][:] = 9.0, 9.0
        if not running:
            for bar, end in RAMS:
                goal[end, bar] = length[end, bar] = HOME
        g["mode"], g["throw"] = mode, 0
    g["wait"] -= beats
    air += beats
    g["clash"] += beats
    g["home"] -= beats

    if not running:
        if (h.note or ear.kick) and g["wait"] <= 0:
            g["wait"] = 0.45
            bar, end = RAMS[g["next"] % 4]
            out = goal[end, bar] > HOME + 0.05
            _fire(g, end, bar, HOME if out else THROWS[g["throw"] % 6])
            g["throw"] += not out
            g["next"] += 1
        if s.calm > 8:                                          # pressure building, all four creep
            for bar, end in RAMS:
                goal[end, bar] = min(0.90, goal[end, bar] + 0.010 * beats)
    elif ear.beat:
        n = ear.beats - s._began
        axis = (1, 0, 2)[s.scene % 3]                           # posts, then across, then front to back
        pair = ((0, 3), (1, 2))[n % 2]
        g["throw"] += 1
        meet = (0.36, 0.62, 0.55, 0.40, 0.66)[g["throw"] % 5]
        for j, k in enumerate(pair):
            bar = axis * 4 + k
            if mode == 1:                                       # head on
                _fire(g, 0, bar, meet if j else 1 - meet)
                _fire(g, 1, bar, 1 - goal[0, bar])
                g["home"][:, bar] = 1.45
                g["kink"][bar], g["clash"][bar] = goal[0, bar], 0.0
            else:                                               # shear: one goes, its opposite comes
                for q in (axis, (axis + 1) % 3):
                    bar = q * 4 + k
                    end = (j + n // 2) % 2
                    _fire(g, end, bar, 0.93)
                    g["home"][end, bar] = 1.45
                    g["kink"][bar], g["clash"][bar] = (0.80 if end == 0 else 0.20), 0.0
        idle = np.arange(12) // 4 != axis
        g["kink"][idle] = np.clip(g["kink"][idle] + g["rng"].uniform(-0.12, 0.12, int(idle.sum())), 0.2, 0.8)
    if running:
        back = (g["home"] <= 0) & (goal > HOME)
        goal[back], air[back] = HOME, 0.4
        goal[(g["home"] < -3) & (goal > 0)] = 0.0
    speed = np.where(goal > length, 0.055, 0.13)                 # out like a shot, home a bit slower
    length += (goal - length) * (1 - np.exp(-beats / speed))

    bar, t = g["bar"], g["t"]
    # --- the frame knocked out of true --------------------------------------------
    if running:
        at = g["kink"][bar]
        line = np.where(t < at, g["outer"], g["inner"])
        rgb[line] += c["steel"] * (0.26 + 0.12 * ear.thump)
        bolt = (np.abs(t - at) < 0.022) & ~g["corner"]
        rgb[bolt] = c["oil"] * 0.75
    # --- the rams -------------------------------------------------------------------
    grip = 0.55 + 0.45 * h.level
    for end in range(2):
        far = length[end][bar]
        d = t if end == 0 else 1 - t
        out = far > 0.10
        if not out.any():
            continue
        i = np.flatnonzero(out & (d < np.maximum(far, SEAL) + 0.30))
        d, far, blow = d[i], far[i], air[end][bar[i]]
        barrel = d < np.minimum(SEAL, far)
        shaft = (d >= SEAL) & (d < far) & g["rod"][i]
        rgb[i[barrel | shaft]] = 0
        rgb[i[barrel & ~g["rod"][i]]] = c["steel"] * 0.20
        rgb[i[barrel & g["rod"][i]]] = c["steel"] * (0.42 if running else 0.62)
        rgb[i[shaft]] = c["steel"] * grip
        puff = np.clip(1 - blow / 0.9, 0, 1)                    # air from the seal, back over the barrel and along
        hiss = (np.abs(d - SEAL) < 0.05 + 0.20 * np.minimum(1, blow / 0.5)) & (g["grain"][i] < 0.75 * puff)
        rgb[i[hiss]] = c["head"] * 0.85
        ring = (np.abs(d - SEAL - 0.012) < 0.020) & (far > SEAL - 0.03)
        rgb[i[ring]] = c["oil"] * 0.95
        nose = (np.abs(d - far + 0.028) < 0.030) & ~g["corner"][i]
        rgb[i[nose]] = c["head"]
    if running:                                                  # sparks where two heads met
        when = g["clash"][bar]
        gap = np.abs(t - g["kink"][bar])
        hit = (when < 0.8) & (np.abs(gap - 0.02 - 0.16 * when) < 0.022) & (when > 0.08) & ~g["corner"]
        rgb[hit] = c["rust"]
    rgb *= max(s.light, 0.0) if running else 0.4 * s.light + 0.6 * s.hero_light
    np.clip(rgb, 0, 1, out=rgb)
