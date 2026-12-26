"""Woolly hats in the boil wash, seen through the washer's door. Four big knitted heads, mustard, bottle green,
rust and plum, sit shoulder to shoulder round the front square, ribs and all, and slosh in slow half turns through
steamy grey water. Each phrase they come round a size tighter: the ribs close up and black gaps open between them.
Each bass note squeezes the next head, the kick makes all four bulge, the snare pops their cream pom-poms. The
drop is the spin: four hard little felt knobs hurtle round the frame dragging wool behind them, and one pings off
a corner on every beat. Later spins run the other way, with the back of the drum against the front.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "08. Shrunken Heads (Extended Mix)", "artist": "", "bpm": 128.0, "seconds": 356}
SWATCHES = {"mustard": "#f2a900", "green": "#008a45", "rust": "#e03a10", "plum": "#8a1fa8", "steam": "#7f95a8",
            "cream": "#fff0cf"}
SIZES = (0.92, 0.76, 0.60, 0.46)  # how much of its quarter a head fills, phrase by phrase


def setup(cube):
    g = Place(cube)
    # Distance round the square seen from the front, so a head is as long on a post as along the top.
    x, y = g.x, g.y
    side = np.maximum(np.maximum(np.abs(x), np.abs(y)), 1e-3)
    u, v = x / side, y / side
    lap = np.where(v >= 0.999, u, np.where(u >= 0.999, 2 - v, np.where(v <= -0.999, 4 - u, 6 + v)))
    lap = (lap + 1) / 8 % 1.0  # 0 at the top left corner, a quarter for each side
    corner_lap = np.array([0.0, 0.25, 0.5, 0.75])  # top left, top right, bottom right, bottom left
    near = np.argmin(np.abs((lap[:, None] - corner_lap + 0.5) % 1 - 0.5), axis=1)
    return {"hero": Hero("bass", 50, 260), "score": Score(), "at": g, "lap": lap.astype(np.float32),
            "deep": ((1 - g.z) / 2).astype(np.float32), "y": g.y.astype(np.float32), "x": g.x.astype(np.float32),
            "corner": [np.flatnonzero((near == k) & g.corner & (g.z > 0)) for k in range(4)],
            "fuzz": (0.72 + 0.28 * g.grain).astype(np.float32), "grain": g.grain,
            "near": (0.58 + 0.42 * np.clip(2 * g.z + 0.6, 0, 1)).astype(np.float32),
            "turn": 0.125, "speed": 0.0, "size": 0.94, "jerk": 0.0, "squeeze": np.zeros(4, np.float32), "who": 0,
            "ping": np.zeros(4), "spot": 0, "pop": 0.0, "clock": 0.0, "spin": 0.0, "bubble": 0.0}


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["squeeze"][:], st["ping"][:], st["spin"] = 0, 0, 0.0
    alive = min(1.0, 4 * f.energy)
    wool = np.stack([c["mustard"], c["green"], c["rust"], c["plum"]])
    st["clock"] += beats

    # A wash until the first drop and in every quiet stretch, otherwise mostly the spin
    spinning = s.drops > 0 and s.drive > 0.5 and (s.since < 64 or s.scene % 4 != 3)
    st["spin"] += (float(spinning) - st["spin"]) * (1 - np.exp(-beats / (0.15 if spinning else 1.5)))
    if s.drop:
        st["spin"] = 1.0
    spin = st["spin"]
    quiet = 1 - s.drive
    tight = min(3, int(s.calm // 8)) if quiet > 0.5 else ear.beats // 32 % 4
    goal = (SIZES[tight] if tight < 4 else 0.5) * (1 - spin) + 0.42 * spin
    st["size"] += (goal - st["size"]) * (1 - np.exp(-beats / (0.1 if spin > 0.9 else 1.2)))

    # Slosh one way and back, or hurtle round
    way = -1.0 if s.drops % 2 == 0 else 1.0
    slosh = 0.10 * np.cos(st["clock"] * np.pi / 8) * (0.5 + 0.5 * s.drive)
    st["speed"] += ((way * 0.19 * spin if spinning else slosh) - st["speed"]) * (1 - np.exp(-beats / 0.4))
    if h.note:
        st["who"] = (st["who"] + 1) % 4
        st["squeeze"][st["who"]] = 1.0
        st["jerk"] = 1.0
    st["squeeze"] *= np.exp(-beats / 0.7)
    st["jerk"] *= np.exp(-beats / 0.2)
    st["turn"] = (st["turn"] + beats * st["speed"] * (1 + 0.5 * st["jerk"])) % 1.0
    if ear.snap:
        st["pop"] = 1.0
    st["pop"] *= np.exp(-beats / 0.3)

    # Steamy grey water in the bottom of the drum, tipping with the slosh
    level = -0.62 + 0.18 * ear.rumble + 0.30 * quiet
    tilt = 0.42 * np.sin(st["clock"] * np.pi / 8)
    under = level + tilt * st["x"] + 0.05 * np.sin(st["x"] * 7 + st["clock"] * 1.7) - st["y"]
    water = np.clip(under * 14, 0, 1) * (1 - 0.92 * spin)
    st["bubble"] += beats * 0.10
    froth = (st["grain"] + st["bubble"]) % 1.0 > 0.88
    rgb += c["steam"] * (water * (0.06 + 0.42 * froth) * alive * st["near"])[:, None]
    rim = np.clip(1.5 - np.abs(under) / 0.05, 0, 1) * (1 - spin)
    rgb += c["steam"] * (rim * 0.5 * alive * st["near"])[:, None]

    # The four heads. The back of the drum lags a little, or runs against the front in later spins.
    lap = st["lap"]
    if s.drops >= 2 and spin > 0.5:
        place = np.where(st["deep"] < 0.5, lap - st["turn"], lap + st["turn"])
        ahead = np.where(st["deep"] < 0.5, way, -way)
    else:
        place = lap - st["turn"] + 0.06 * st["deep"] * spin * way
        ahead = way
    place = (place % 1.0) * 4
    who = np.minimum(place.astype(np.int32), 3)
    off = place - who - 0.5  # -0.5 to 0.5 across a head's quarter
    grip = st["squeeze"][who]
    half = 0.5 * st["size"] * (1 + 0.14 * ear.thump * s.drive - 0.10 * grip * (1 - spin))
    body = np.clip((half - np.abs(off)) * 40, 0, 1)
    ribs = 5.0
    rib = np.abs((off / np.maximum(half, 0.05) * ribs * 0.5) % 1.0 - 0.5) * 2  # the same ribs, squeezed closer
    knit = 0.04 + 0.96 * np.clip((rib - 0.38) * 6, 0, 1)
    knit = knit * (1 - spin) + spin
    glow = (0.24 + 0.16 * s.drive + 0.36 * grip + 0.14 * ear.thump * s.drive) * (1 - spin) + (1.0 + 0.2 * grip) * spin
    shine = body * knit * glow
    if spin > 0.02:  # wool dragged out behind each knob
        behind = -off * ahead
        behind = np.where(behind < 0, behind + 1, behind) - half
        thread = np.clip(1 - behind / (0.36 + 0.30 * np.exp(-s.since / 6)), 0, 1) * (behind > 0)
        shine = shine + thread * (0.62 * spin)
    rgb += wool[who] * (shine * st["fuzz"] * st["near"] * alive)[:, None]

    # Pom-poms on the snare
    middle = np.flatnonzero(np.abs(off) < 0.11)
    pom = np.clip((0.055 * (1 + 0.6 * st["pop"]) - np.abs(off[middle])) * 60, 0, 1)
    shown = pom * (0.25 * (1 - spin) + (0.35 + 0.35 * s.drive) * st["pop"]) * st["near"][middle] * alive
    rgb[middle] = rgb[middle] * (1 - 0.8 * np.clip(shown, 0, 1))[:, None] + c["cream"] * shown[:, None]
    rgb *= s.light

    # Ping! A knob off a corner on each beat of the spin
    if ear.beat and spin > 0.5 or s.drop:
        st["spot"] = (st["spot"] + (1 if way > 0 else 3)) % 4
        st["ping"][st["spot"]] = 1.0
    st["ping"] *= np.exp(-beats / 0.35)
    for k in range(4):
        if st["ping"][k] > 0.03:
            rgb[st["corner"][k]] += c["cream"] * (st["ping"][k] * spin * alive * s.hero_light)
