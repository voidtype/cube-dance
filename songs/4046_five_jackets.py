"""Five men in one-button jackets. Each is a slim powder-blue column across the front of the cube: the outer two are the
front posts, the middle three stand as blocks on the top and bottom rails. Every note of the climbing guitar passes one
move down the line: lean, dip, turn on the heel, with a white cuff drawing the same small circle round the beam. Whoever
sings steps up, broad and butter yellow, while the other four sway behind him. When the strings come in all five spin at
once and stop dead on the clap, and five long blue shadows on the back finish the spin half a beat late. Each time the
strings return more of the jackets turn to sunshine and a bow draws long gold strokes over their heads.
In the verses the four who wait stand side-on, slim as a pinstripe, and only the singer faces the crowd. In the last
bar before the strings all of them hold still and dim; then five broad jackets open at once."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "My Girl", "artist": "The Temptations", "bpm": 104.94, "seconds": 164}
SWATCHES = {"powder": "#5f9dff", "butter": "#ffc53a", "cuff": "#fff6e6", "shadow": "#2234c8", "lining": "#ff6a4a"}
KNOBS = {"sway": Knob(1.0, 0.0, 1.8), "shadows": Knob(1.0, 0.0, 1.4)}
PADS = {"spin": Pad("fire", "powder"), "step up": Pad("fire", "butter")}
STAND = np.array([-1.15, -0.60, 0.0, 0.60, 1.15], np.float32)
TAU = 2 * np.pi


def crowd(p, idx):
    """What the five need to know about a group of lights: place, height, depth in the beam, angle round the beam."""
    q = p[idx]
    x, y, z = q[:, 0], q[:, 1], np.abs(q[:, 2])
    post = (np.abs(x) > 0.94) & (np.abs(y) < 0.98)
    ring = np.where(post, np.arctan2(z - 1.15, np.abs(x) - 1.15), np.arctan2(np.abs(y) - 1.15, z - 1.15))
    return {"i": idx, "x": x, "y": y, "up": (y + 1.34) / 2.68, "deep": z - 1.15, "ring": ring.astype(np.float32),
            "post": post, "top": y > 0.94, "foot": y < -0.94}


def setup(cube):
    p = cube.xyz.astype(np.float32)
    side = np.flatnonzero((np.abs(p[:, 2]) <= 0.94) & (p[:, 1] < -0.9))
    return {"voice": Hero("voice", 280, 900), "guitar": Hero("lead", 330, 1100), "score": Score(fade=False),
            "front": crowd(p, np.flatnonzero(p[:, 2] > 0.94)), "back": crowd(p, np.flatnonzero(p[:, 2] < -0.94)),
            "side": side, "sx": p[side, 0], "sz": p[side, 2],
            "bow": np.flatnonzero((p[:, 2] > 0.94) & (p[:, 1] > 1.25)), "bx": p[(p[:, 2] > 0.94) & (p[:, 1] > 1.25), 0],
            "turn": np.zeros(5), "goal": np.zeros(5), "dip": np.zeros(5), "up": np.zeros(5), "hand": np.full(5, 9.0),
            "next": 0, "singer": 2, "sung": 0.0, "rest": 0.0, "clock": 0.0, "beat": 0, "clap": 0.0, "spun": 9.0,
            "past": [], "since": 9.0, "open": 0.0, "hold": 0.0, "sun": np.zeros(5)}


def bodies(g, turn, lean, dip, wide):
    """Light of every man on this group, and which side of his jacket shows."""
    out = []
    for k in range(5):
        c, s, low = float(np.cos(turn[k])), float(np.sin(turn[k])), float(dip[k])  # plain numbers keep the arrays small
        off = g["x"] - (float(STAND[k]) + float(lean[k]) * (g["up"] - 0.35)) + 0.8 * s * g["deep"]
        body = np.clip((0.05 + float(wide[k]) * abs(c) - np.abs(off)) * 45, 0, 1)
        if low > 0.01:
            body *= np.clip((1.36 - low - g["y"]) * 25, 0, 1)
        out.append((body, off, c < 0))
    return out


def render(f, rgb):
    s, c, guitar, voice = f.state, f.colour, f.state["guitar"], f.state["voice"]
    sc = s["score"].follow(f, guitar)
    ear, beats, dt = sc.ear, f.dt / sc.span, f.dt
    voice.hear(f.audio, ear, dt, sc.span)
    if f.discontinuity:
        s["past"], s["beat"] = [], 0
        s["turn"][:] = s["goal"][:] = 0
    s["clock"] += beats
    s["since"] += beats
    s["spun"] += beats
    s["beat"] += ear.beat
    strings = sc.storm > 0.7 and sc.drops > 0 or sc.since < 16
    s["open"] += (strings - s["open"]) * (1 - np.exp(-beats / (0.12 if strings else 1.5)))
    hold = float(np.clip((9 - sc.togo) / 4, 0, 1)) if not strings else 0.0
    s["hold"] += (hold - s["hold"]) * (1 - np.exp(-beats / (0.8 if hold else 0.1)))
    open_, calm = s["open"], 1 - 0.5 * s["hold"]                   # broad and bright, or slim and waiting

    # --- who sings ------------------------------------------------------------------------
    s["sung"] += beats
    rest, s["rest"] = s["rest"], 0.0 if voice.on else s["rest"] + beats
    if voice.note and (rest > 0.6 or s["sung"] > 12) and s["sung"] > 7 or f.pad["step up"].pressed:
        s["singer"], s["sung"] = (s["singer"] + int(f.cube.rng.integers(1, 5))) % 5, 0.0
    who = np.arange(5) == s["singer"]
    s["up"] += (who * (0.55 + 0.45 * voice.shine) - s["up"]) * (1 - np.exp(-beats / 0.4))

    # --- the moves ---------------------------------------------------------------------------
    if guitar.note and s["since"] > 0.22:                          # down the line, one after another
        k = s["next"] = (s["next"] + 1) % 5
        s["since"], s["hand"][k], s["dip"][k] = 0.0, 0.0, 1.0
        if not strings:
            s["goal"][k] += np.pi
    if sc.drop or f.pad["spin"].pressed or strings and ear.beat and s["beat"] % 4 == 0 and s["spun"] > 2.5:
        s["goal"] = np.ceil(s["goal"] / np.pi - 0.01) * np.pi + TAU * (2 if sc.drop else 1)
        s["spun"], s["hand"][:] = 0.0, 0.0
    if ear.snap:
        s["clap"] = 1.0
        if s["spun"] > 0.7:                                        # dead stop on the clap
            s["turn"][:] = s["goal"]
    quick = 5.5 if s["spun"] < 3 else 3.0
    s["turn"] += np.clip(s["goal"] - s["turn"], 0, quick * beats * 1.5)
    if s["turn"].min() > 40 * TAU:
        s["turn"] -= 40 * TAU
        s["goal"] -= 40 * TAU
        s["past"] = []
    s["clap"] *= np.exp(-beats / 0.30)
    s["dip"] *= np.exp(-beats / 0.45)
    s["hand"] += beats
    sway = np.sin(s["clock"] * np.pi / 2) * f.knob["sway"]
    lean = 0.24 * sway * (1 - 0.7 * s["up"]) * (0.5 + 0.5 * sc.drive) + 0.22 * s["dip"]
    wide = 0.02 + 0.10 * open_ + 0.03 * ear.thump + (0.13 - 0.04 * open_) * s["up"] * calm
    s["past"].append((s["clock"], s["turn"].copy(), lean.copy()))
    while len(s["past"]) > 2 and s["past"][1][0] < s["clock"] - 0.5:
        s["past"].pop(0)

    # --- the shadows: the same five on the back, half a beat late ---------------------------
    _, late, lent = s["past"][0]
    g = s["back"]
    dark = np.zeros(len(g["i"]), np.float32)
    for body, _, _ in bodies(g, late, -lent, np.zeros(5), 0.02 + 0.09 * open_ + 0.06 * s["up"]):
        np.maximum(dark, body, out=dark)
    shade = f.knob["shadows"] * (0.30 + 0.35 * open_ + 0.25 * ear.thump) * calm
    rgb[g["i"]] += c["shadow"] * (dark * shade)[:, None]
    for sign, k in ((-1, 0), (1, 4)):                              # and along the floor from the two at the ends
        reach = 0.95 - 1.9 * (0.25 + 0.45 * abs(np.sin(late[k])) if strings else 0.12 + 0.2 * abs(sway))
        rgb[s["side"]] += c["shadow"] * ((s["sx"] * sign > 0) * (s["sz"] > reach) * shade)[:, None]

    # --- the five --------------------------------------------------------------------------------
    sunny = np.zeros(5) if not strings else np.arange(5) % 2 * (sc.drops >= 2) + (np.arange(5) % 2 == 0) * (sc.drops >= 3)
    s["sun"] += (sunny - s["sun"]) * (1 - np.exp(-beats / 0.5))
    g = s["front"]
    light = np.zeros((len(g["i"]), 3), np.float32)
    white = np.zeros(len(g["i"]), np.float32)
    for k, (body, off, inner) in enumerate(bodies(g, s["turn"], lean, 0.30 * s["dip"], wide)):
        warm = max(s["up"][k], s["sun"][k])
        coat = c["powder"] * (1 - warm) + c["butter"] * warm
        if inner and s["spun"] < 3:                                # the lining shows while he spins
            coat = c["lining"]
        step = (0.45 + 0.30 * open_ + 0.40 * s["up"][k] + 0.14 * ear.thump) * calm
        feet = 1 + 0.5 * ear.thump * g["foot"]                     # they stamp on the kick
        np.maximum(light, coat * np.minimum(body * step * feet, 1)[:, None], out=light)
        button = body * g["post"] * (np.abs(g["y"] - 0.05) < 0.05)
        t = s["hand"][k]                                           # the cuff goes once round the beam
        if t < 1.6:
            to = np.abs((g["ring"] - TAU * min(t, 1.0) + np.pi) % TAU - np.pi)
            hold = g["post"] * (np.abs(g["y"] - 0.45) < 0.17) + ~g["post"] * 1.0
            np.maximum(white, (np.abs(off) < 0.22) * hold * np.clip((1.0 - to) * 5, 0, 1) * min(1, (1.6 - t) * 3), out=white)
        np.maximum(white, button, out=white)
        if s["clap"] > 0.05:                                       # five pairs of hands
            hands = (np.abs(g["y"] - 0.45) < 0.13) * g["post"] + g["top"] * (g["y"] < 1.05)
            np.maximum(white, (np.abs(off) < 0.27) * hands * s["clap"], out=white)
    # --- the bow, over their heads -----------------------------------------------------------------
    rgb[g["i"]] += light * (1 - white)[:, None] + c["cuff"] * white[:, None]
    if strings:
        at = 0.85 * np.sin(s["clock"] * np.pi / 4)
        bow = np.clip((0.38 + 0.25 * voice.level - np.abs(s["bx"] - at)) * 25, 0, 1) * min(1, 0.5 + 0.25 * sc.drops)
        rgb[s["bow"]] = np.maximum(rgb[s["bow"]], c["butter"] * bow[:, None])
    np.clip(rgb, 0, 1, out=rgb)
    f.light("spin", c["powder"], 0.4 + 0.6 * abs(np.cos(s["turn"][2])))
    f.light("step up", c["butter"], 0.3 + 0.7 * voice.level)
