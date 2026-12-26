"""The long ruffled train of a flamenco dress, and it has opinions. Tomato-red frills edged in white lie
along the floor of the front face and climb one post, with a rose pinned at the top corner opposite. A flick
of the heel and they roll over, scallop after scallop, to the other side: low voices send them left, high ones
answer to the right, and every syllable runs along the hem as a bright ruffle. At the chorus she kicks the
train off the ground and it stands upright in the frame, a turning wheel of scallops, while she stamps under
it. Later the wheel splits into two trains that turn against each other, then swings like a skirt."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Señorita", "artist": "Justin Timberlake", "bpm": 98.0, "seconds": 294}
SWATCHES = {"tomato": "#f01804", "wine": "#6e0014", "lace": "#fff0e4", "rose": "#ff1f5c", "heel": "#ffb040"}
FRILLS = 16


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    # once round the square: 0 at the middle of the floor, 1/4 the right post, 1/2 the top, 3/4 the left post
    level = np.abs(y) >= np.abs(x)
    p = np.where(level, np.where(y < 0, x / 8, (4 - x) / 8), np.where(x > 0, (2 + y) / 8, (6 - y) / 8)) % 1.0
    reach = np.clip((np.maximum(np.abs(x), np.abs(y)) - 0.71) / 0.27, 0, 1)   # inner edge to outer
    deep = (1 - z) / 2
    front = z > 0.68
    return {"hero": Hero("voice", 180, 1200), "score": Score(), "at": g, "p": (p + 0.10 * deep).astype(np.float32),
            "out": reach.astype(np.float32), "front": front, "deep": deep.astype(np.float32),
            "coat": np.where(front, 1.0, 0.27).astype(np.float32),
            "roses": [front & (y > 0.62) & (x * k > 0.62) for k in (-1, 1)],
            "heels": [front & (y < -0.68) & (np.abs(x - k * 0.30) < 0.20) for k in (-1, 1)],
            "floor": (y < -0.68) & ~front,
            "mid": 0.0, "side": -1, "wait": 0.0, "span": 0.2, "roll": 0.0, "turn": 0.0, "up": 0.0, "foot": 0,
            "stamp": 0.0, "clap": 0.0, "voice": 0.5, "runs": [], "power": 0.0, "swell": 0.6}


def train(p, middle, half):
    """How far inside a train each light is, in turns of the frame. Its ends are cut hard."""
    return half - np.abs((p - middle + 0.5) % 1.0 - 0.5)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt, beats = s.ear, f.dt, f.dt / s.span
    if f.discontinuity:
        st["runs"].clear()
        st.update(up=0.0, power=0.0, wait=0.0)
    alive = min(1.0, 3 * f.energy)

    def ease(name, to, slow):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / slow))

    ease("power", max(s.drive, s.storm), 0.5)
    ease("up", float(s.storm > 0.6), 0.12 if s.since < 2 else 1.0)
    power, up = st["power"], st["up"]
    st["stamp"] *= np.exp(-beats / 0.28)
    st["clap"] *= np.exp(-beats / 0.30)
    if ear.kick:
        st["stamp"], st["foot"] = 1.0, 1 - st["foot"]
    if ear.snap:
        st["clap"] = 1.0

    # --- who is singing? low goes left, high answers right, and she never waits longer than two bars
    if h.on:
        ease("voice", h.pitch, 1.5)
    st["wait"] += beats
    wants = -1 if st["voice"] < 0.40 else 1 if st["voice"] > 0.52 else 0
    if st["wait"] > 4 and wants == -st["side"] or st["wait"] > 8 and (ear.beat or st["wait"] > 9):
        st["side"], st["wait"] = -st["side"], 0.0
    before = st["mid"]
    ease("mid", 0.135 * st["side"] + 0.02 * np.sin(np.pi * ear.beats) * power, 0.55)
    moved = st["mid"] - before

    # --- the shape: lying on the floor, or standing up as a wheel
    kind = s.scene % 3
    st["turn"] += beats * (0.085 + 0.10 * st["stamp"])
    st["roll"] += moved * FRILLS * 1.6 + beats * (0.10 + 0.25 * power)
    ease("span", (0.15 + 0.06 * power + 0.04 * h.level) * (0.55 if s.togo < 4 else 1.0), 0.8)
    ease("swell", 0.45 + 0.45 * h.level + 0.25 * st["stamp"] * power, 0.15)
    p = st["p"]
    lie = train(p, st["mid"], st["span"])
    roll = st["roll"]
    if up > 0.02:
        if kind == 1:      # two trains, turning against each other
            a, b = train(p, st["turn"], 0.18), train(p, 0.5 - st["turn"], 0.18)
            stand = np.maximum(a, b)
        elif kind == 2:    # a skirt swinging: up one side, over, and back
            stand = train(p, 0.27 * np.sin(np.pi * st["turn"] / 0.35), 0.30)
        else:              # the wheel, with one gap so you see it turn
            stand = train(p, st["turn"], 0.35)
        inside = stand if up > 0.5 else np.where(p % 0.5 < up, stand, lie)
    else:
        inside = lie
    cloth = (inside > 0).astype(np.float32)

    # --- the frills: scallops along the hem, red inside and white at the edge
    w = p * FRILLS - (roll if up < 0.5 else st["turn"] * FRILLS)
    tier = np.floor(w).astype(int) % 2
    lobe = np.abs(np.sin(np.pi * w))
    hem = 0.12 + (0.65 + 0.5 * st["swell"]) * lobe - st["out"]
    red = (hem > 0) * (lobe > 0.24) * cloth
    lace = (np.abs(hem - 0.06) < 0.09 + 0.07 * h.level) * cloth
    lace = np.maximum(lace, (inside > 0) * (inside < 0.012))        # and round its two ends
    shade = np.where(tier == 0, 1.0, 0.55) * (0.42 + 0.28 * power + 0.30 * up) * (0.75 + 0.25 * st["stamp"])
    coat = st["coat"] * alive
    rgb += c["tomato"] * (red * shade * coat)[:, None]
    rgb += c["wine"] * (cloth * coat * (0.16 + 0.10 * st["clap"]))[:, None]

    # --- the rose, at the top corner away from the train, opens with the claps
    for k, rose in enumerate(st["roses"]):
        on = (1 - up) * float((k * 2 - 1) != st["side"]) + 0.8 * up * st["clap"]
        rgb[rose] += c["rose"] * (alive * on * (0.40 + 0.6 * st["clap"]))
    # --- heels: left, right, on the floor, and the boards behind them shake
    if power > 0.2:
        rgb[st["heels"][st["foot"]]] = c["heel"] * (alive * power * st["stamp"]) + rgb[st["heels"][st["foot"]]] * (1 - st["stamp"])
        rgb[st["floor"]] += c["heel"] * (0.42 * alive * power * st["stamp"])
    rgb *= s.light

    # --- the voice: white lace, and a bright ruffle for every syllable that runs along the hem
    glow = (0.22 + 0.78 * h.level) * alive * s.hero_light
    rgb += c["lace"] * (lace * glow * st["coat"])[:, None]
    if h.note:
        st["runs"] = st["runs"][-4:] + [[0.0, st["side"]]]
    crest = np.zeros(f.cube.n, np.float32)
    for run in st["runs"]:
        run[0] += beats
        start = st["turn"] - 0.34 if up > 0.5 else st["mid"] - run[1] * st["span"]
        way = 1 if up > 0.5 else run[1]
        near = 0.034 - np.abs((p - start - way * 0.24 * run[0] + 0.5) % 1.0 - 0.5)
        crest[near > 0] = max(0.0, min(1.0, 1.2 - run[0] / 2.2))
    lit = np.flatnonzero((crest > 0) & (inside > 0) & st["front"])
    if len(lit):
        k = (crest[lit] * alive * s.hero_light)[:, None]
        rgb[lit] = rgb[lit] * (1 - 0.8 * k) + c["lace"] * (0.9 * k)
    st["runs"] = [r for r in st["runs"] if r[0] < 2.6]
    np.clip(rgb, 0, 1, out=rgb)
