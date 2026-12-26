"""The sword in the lake. The whole front face is one blade: the two front posts are its edges and they
close to a point in the middle of the top rail. It pushes up out of a flat silver lake a hand's width a
phrase, and every note of the lead is a gleam that runs to its own height on the steel. Kicks slap rings
across the water and claps throw drops off it. At the drop the sword is out and swung: each beat one
clean stroke turns through the frame, white at the cutting side, gold behind it, cooling to bronze.
Later strokes fall level through all four posts, cross in an X, or whirl round. Then it sinks again."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Avalon - F*** Me I'm Famous Remix by David Guetta & Joachim Garraud",
        "artist": "Juliet/Joachim Garraud/David Guetta", "bpm": 130, "seconds": 515}
SWATCHES = {"mist": "#1d4a40", "water": "#8fb8ae", "steel": "#e6f2ff", "gold": "#ffae1c", "bronze": "#6b3206"}


def setup(cube):
    g = Place(cube)
    front = g.z > 0.80
    # the way along the blade, from the water to the point
    q = np.where(g.post, 0.72 * g.up, np.where(g.y > 0.8, 0.72 + 0.28 * (1 - np.abs(g.x)), 9.0))
    q = np.where(g.corner, np.where(g.y > 0.86, 0.72 + 0.28 * (1 - np.abs(g.x)), 0.72 * g.up), q)
    q = np.where(front, q, 9.0).astype(np.float32)
    floor = np.sqrt(np.square(np.abs(g.x) - 1) + np.square(g.z - 1)) + 0.9 * (g.y + 1)
    return {"hero": Hero("lead", 420, 1300), "score": Score(), "at": g, "q": q, "ring_way": floor.astype(np.float32),
            "heat": np.zeros(cube.n, np.float32), "strokes": [], "rings": [], "n": 0, "rise": 0.12, "drift": 0.0,
            "fall": 0.0, "spray": 0.0, "swell": 0.0, "gleam": [], "side": 1,
            "pace": (0.7 + 0.6 * g.lane).astype(np.float32)}


def stroke(st, kind, way):
    """How far each light is along this stroke, from 0 to 1. Below 0 or above 1 it's missed."""
    g = st["at"]
    lag = 0.10 * (1 - g.z)  # the front is cut first
    if kind == 0:  # from the hilt in a bottom corner, a quarter turn
        a = np.arctan2(g.y + 1.04, 1.04 - way * g.x) / (TAU / 4)
        return a * 0.85 + lag * 0.7
    if kind == 1:  # level, leaning, down through all four posts
        return 0.5 - 0.36 * (g.y + 0.35 * way * g.x) + lag * 0.3
    if kind == 2:  # from the middle of the floor, both ways at once: an X
        a = np.arctan2(g.y + 1.04, np.abs(g.x) + 1e-3) / (TAU / 4)
        return (a if way > 0 else 1 - a) * 0.85 + lag * 0.7
    a = (way * (g.around - 0.25) + 0.05 * g.y) % 0.5 * 2  # a two-ended whirl about the upright
    return a


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["heat"][:] = 0
        st["strokes"], st["rings"], st["gleam"] = [], [], []
    alive = min(1.0, 3 * f.energy)
    drive, storm = max(s.drive, 1.0 if s.since < 4 else 0.0), float(np.clip(s.storm * 1.6 - 0.45, 0, 1))
    swinging = s.drops > 0 and storm > 0.3
    hold = 1.0 if s.togo > 8 or s.since < 2 else 0.30 + 0.70 * s.togo / 8  # hush before the drop

    # --- the lake -------------------------------------------------------------------
    st["drift"] += beats * (0.10 + 0.25 * ear.rumble)
    st["swell"] += (ear.rumble * drive - st["swell"]) * (1 - np.exp(-beats / 0.25))
    d = st["drift"]
    wave = np.sin(5 * g.x + 3 * g.z + 5 * d) + np.sin(4 * g.z - 6 * g.x - 7 * d) + 0.7 * np.sin(9 * g.z + 11 * d)
    level = -0.80 + 0.42 * st["swell"] * (1 - 0.4 * storm) + 0.05 * wave
    under = g.y < level
    glint = np.where(wave > 0.35, 1.0, 0.0) * under
    skin = (np.abs(g.y - level) < 0.045)
    wet = alive * (0.75 - 0.25 * storm)
    rgb += c["mist"] * (under * wet * 0.46)[:, None]
    rgb += c["water"] * ((glint * 0.55 + skin * 0.8) * wet)[:, None]
    # mist: slow banks lying on the water, only when the drums are gone
    if drive < 0.6:
        bank = np.sin(2.2 * g.x + 1.7 * d * 3) * np.sin(1.6 * g.z - 4 * d) - 1.1 * (g.y + 0.35)
        rgb += c["mist"] * ((bank > 0.1) * (1 - drive) * alive * 0.42)[:, None]

    # kicks send a ring out from the foot of the blade, over the floor and up the frame
    if ear.beat and drive > 0.4:
        st["rings"] = st["rings"][-3:] + [0.0]
    if not swinging:
        for i in range(len(st["rings"])):
            r = 0.1 + 2.1 * st["rings"][i]
            off = st["ring_way"] - r
            lit = (off < 0) & (off > -0.60)
            rgb += c["water"] * (lit * max(0.0, 1.15 - 0.62 * st["rings"][i]) * drive * alive)[:, None]
    st["rings"] = [r + beats for r in st["rings"] if r + beats < 1.8]

    # claps throw drops up off the water, and they fall back
    st["spray"] = 1.0 if ear.snap and drive > 0.3 else st["spray"] * np.exp(-beats / 0.7)
    st["fall"] += beats * (0.55 if st["spray"] < 0.4 else -1.3)
    drop = (g.up * 2.2 + st["fall"] * st["pace"] + 3 * g.lane) % 1.0 < 0.16
    top = 0.25 + 0.75 * st["spray"]
    rgb += c["steel"] * (drop & g.post & (g.up < top)).astype(np.float32)[:, None] * (0.75 * st["spray"] * drive * alive * (1 - 0.6 * storm))

    # --- the sword comes up ------------------------------------------------------------
    if swinging:
        goal = 1.0
    elif drive > 0.5:
        goal = min(0.9, 0.16 + 0.12 * (s.opened // 32))
    else:
        goal = 0.14 + 0.05 * min(s.calm / 16, 4)
    if s.togo < 32 and not swinging:
        goal = max(goal, 0.96 - 0.55 * s.togo / 32)
    st["rise"] += (goal - st["rise"]) * (1 - np.exp(-beats / (0.2 if swinging else 3.0)))
    rise = st["rise"] + 0.02 * ear.thump * drive
    blade = st["q"] < rise
    tip = (st["q"] > rise - 0.055) & blade
    steel = blade * (0.42 - 0.31 * storm) + tip * (0.7 * (1 - storm))
    rgb += c["steel"] * (steel * (0.35 + 0.65 * alive))[:, None]

    # --- the strokes -------------------------------------------------------------------
    order = ((0, 1, 2, 3), (3, 2, 0, 1), (2, 0, 3, 1))[(max(1, s.drops) - 1) % 3]
    kind = order[s.scene % 4]
    if s.drop:
        st["n"] = 0
    go = swinging and (ear.beat or s.drop)
    if go and drive > 0.3:
        st["n"] += 1
        st["strokes"] = st["strokes"][-2:] + [[0.0, kind, 1 if st["n"] % 2 else -1]]
    heat = st["heat"]
    heat -= beats / (0.40 if s.drops % 2 else 0.48)
    np.maximum(heat, 0, out=heat)
    for one in st["strokes"]:
        was = 1 - (1 - min(1, one[0] / 0.95)) ** 1.5
        one[0] += beats
        now = 1 - (1 - min(1, one[0] / 0.95)) ** 1.5
        p = stroke(st, one[1], one[2])
        heat[(p >= was * 1.25 - 0.05) & (p < now * 1.25)] = 1.0
    st["strokes"] = [o for o in st["strokes"] if o[0] < 0.95]
    # white where it cuts, gold behind, bronze, out
    at = [0, 0.02, 0.42, 0.44, 0.80, 0.86, 1.0]
    bz, gd, wh = c["bronze"], c["gold"], c["steel"]
    ramp = np.stack([bz * 0, bz * 0.8, bz * 1.0, gd * 0.85, gd * 1.1, wh * 1.1, wh * 1.2])
    hot = np.flatnonzero(heat > 0)
    if len(hot):
        slash = np.stack([np.interp(heat[hot], at, ramp[:, k]) for k in range(3)], 1).astype(np.float32)
        rgb[hot] = rgb[hot] * 0.3 + slash

    rgb *= (1 - 0.35 * h.shine * (1 - storm)) * hold * s.light

    # --- the lead: gleams on the steel ---------------------------------------------------
    if h.note:
        st["side"] = -st["side"]
        st["gleam"] = st["gleam"][-3:] + [[0.0, float(np.clip(h.pitch, 0, 1)), st["side"]]]
    for one in st["gleam"]:
        new = one is st["gleam"][-1]
        one[0] += beats * (0.25 if new and h.on else 1.0)
        b = max(0.0, 1 - one[0] / 0.8)
        spot = 0.08 + 0.86 * one[1] * (1 if storm > 0.3 else min(1.0, rise + 0.1))
        lit = np.abs(st["q"] - spot) < 0.085
        if storm > 0.3:  # one side at a time, so it flicks across the swinging blade
            lit = lit & (g.x * one[2] > 0)
        rgb += c["steel"] * (lit * b * 1.3 * alive * s.hero_light * (0.4 + 0.6 * hold))[:, None]
    np.clip(rgb, 0, 1, out=rgb)
