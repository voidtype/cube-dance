"""A basilica at night. Round arches of candle-gold spring from the foot of two posts, climb, turn over and
meet at a bright keystone; then the bay behind, then the next, with deep indigo in the gaps. A thurible
swings on a long chain through the front arch, down one post, across the floor and up the other, and
leaves grey smoke hanging. The drop takes the roof off:
the vault splits along its ridge and slides away, and a column of hard white noon stands in the
nave: a pool on the floor, the open sky above it and one whole post blazing, which walks round the room
opposite its own shadow, while the snare throws gold arches against the walls. After the
second drop the sun leans over, and two thuribles cross."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU
from cube_dance.program import Knob

API = 1
SONG = {"title": "Basilica", "artist": "Dimension", "bpm": 174, "seconds": 319}
SWATCHES = {"candle": "#ff8a14", "flame": "#ffc860", "indigo": "#2408a8", "smoke": "#8c90a8", "noon": "#ffffff"}
KNOBS = {"smoke": Knob(1.0, 0, 2), "noon": Knob(1.0, 0.2, 1.4)}


def setup(cube):
    g = Place(cube)
    p = np.stack((g.x, g.y, g.z), 1)
    q = np.abs(p)
    thin = g.corner | (np.abs(q - 0.95) < 0.02).any(axis=1)  # half the strips, one on every side
    arches, spans = [], []
    # front, right, back, left. How far along the arch each light is: 0 at the foot, 1 at the keystone
    for axis, sign in ((2, 1), (0, 1), (2, -1), (0, -1)):
        side = 2 - axis
        wall = thin & (p[:, axis] * sign > 0.7) & ((q[:, side] > 0.7) | (p[:, 1] > 0.7))
        path = np.where(p[:, 1] > 0.7, 1.75 + (1 - q[:, side]), np.minimum(p[:, 1] + 1, 1.75)) / 2.75
        arches.append(wall)
        spans.append(path.astype(np.float32))
    return {"hero": Hero("lead", 320, 1300), "score": Score(), "at": g, "thin": thin, "xyz": np.asarray(cube.xyz, np.float32),
            "arches": arches, "spans": spans, "smoke": np.zeros(cube.n, np.float32), "swing": 0.0,
            "bays": [], "next": 0, "hit": 0.0, "sun": 0.0, "bass": 0.0, "candles": np.zeros(4), "lit": 0,
            "rail": ~g.post & ~g.corner}


def render(f, rgb):
    st, c, g, k = f.state, f.colour, f.state["at"], f.knob
    h, xyz, thin = st["hero"], st["xyz"], st["thin"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st["smoke"][:] = 0
        st["bays"].clear()
    if s.drop:
        st["bays"].clear()
        st["sun"] = 0.0
    st["hit"] = 1.0 if ear.beat else st["hit"] * np.exp(-step / 0.5)
    noon = s.storm if s.drops else 0.0
    if s.since < 40:
        noon = 1.0
    act = s.scene % 4
    second = s.drops > 1

    # --- the arches. Quiet: a new bay every eight beats. In the drop: with the snare
    since = min((b[1] for b in st["bays"]), default=99.0)
    call = ear.snap and since > 1.4 if noon > 0.5 else ear.beat and since > 7.5 or h.note and since > 3.5 or since > 12
    if call and alive > 0.3:
        st["bays"] = st["bays"][-1:] + [[st["next"] % 4, 0.0, noon > 0.5]]
        st["next"] += 2 if st["next"] % 2 == 0 else -1 if noon < 0.5 else 1
        st["next"] %= 4
    for bay in st["bays"]:
        bay[1] += step
        face, age, fast = bay
        rise = age / (0.8 if fast else 4.0)
        fade = np.exp(-max(0.0, rise - 1) * (1.6 if fast else 1.5))
        if fade < 0.04:
            continue
        wall, path = st["arches"][face], st["spans"][face]
        behind = min(1.0, rise) - path
        gold = wall * (behind > 0) * fade
        if fast:
            gold = gold * (g.y < 0.7)  # there's no roof to carry any more
        tip = wall * (np.abs(behind) < 0.07) * (rise < 1.05)
        rgb += c["candle"] * (gold * (0.50 + 0.25 * h.shine) * alive)[:, None]
        rgb += c["flame"] * (tip * 1.2 * alive)[:, None]
        key = wall * (path > 0.90) * (rise >= 1) * (not fast)
        rgb += c["flame"] * (key * fade * (0.45 + 0.75 * h.level) * alive)[:, None]
    # indigo in the gaps: only the inner edges of the back of the nave
    if noon < 0.9:
        gap = ~thin & g.post & (g.y > -0.2) & (g.z < 0) & (np.abs(g.z) < 0.9)
        rgb += c["indigo"] * (gap * (0.30 + 0.25 * h.held) * (1 - noon) * alive)[:, None]

    # --- the drop
    if noon > 0.02:
        # the roof: two halves slide off the ridge and are gone in two bars
        if s.since < 8:
            shift = 2.0 * (s.since / 7) ** 1.5
            slab = (g.y > 0.7) & thin & (np.abs(g.x) > shift * 0.6) & (np.abs(g.x) < shift * 0.6 + 1.0 - s.since / 9)
            rgb += c["candle"] * (slab * 1.0)[:, None]
        # the column: a shaft of noon standing in the middle, cut by the floor and by the open roof
        st["sun"] += step * (0.25 if act % 2 else 0.125)
        lean = 0.0 if not second else 0.55 * np.sin(st["sun"] * TAU / 16)
        wide = 0.36 + 0.10 * ear.rumble
        cx = lean * g.y
        shaft = (np.minimum(np.abs(g.x - cx), np.abs(g.z - cx * 0.6)) < wide) & st["rail"] & thin
        grow = np.clip(s.since * 3, 0, 1)
        push = (0.55 + 0.65 * st["hit"]) * k["noon"] * noon * grow
        # its shadow: a hard black wedge that turns like a clock's hand
        dark = np.abs((g.around - st["sun"] / 4 - 0.125) % 1.0 - 0.5) < 0.10
        rgb += c["noon"] * (shaft * ~dark * push)[:, None]
        # and one post at a time takes the full sun, opposite the shadow
        post = g.post & (g.quarter == int(st["sun"]) % 4)
        rgb += c["noon"] * (post * push * 0.95)[:, None]
        if act >= 2:
            # the clerestory: indigo panes stepping round the top of the posts on the off beat
            pane = g.post & (np.abs(g.y - 0.42) < 0.2) & ((g.quarter + ear.beats // 2) % 2 == 0)
            rgb += c["indigo"] * (pane * (1.2 - 0.6 * st["hit"]))[:, None]
    # --- the thurible, on a chain from the crown of the front arch
    st["swing"] += step / (16 if noon < 0.5 else 8)
    puff = np.zeros(f.cube.n, bool)
    for turn, front in ((st["swing"], 1.0), (st["swing"] + 0.5, -1.0)):
        if front < 0 and not (second and noon > 0.5):
            continue
        a = 0.62 * np.sin(TAU * turn)
        spot = np.array([2.35 * np.sin(a) * 0.93, 1.35 - 2.5 * np.cos(a), 1.12 * front], np.float32)
        gap = np.square(xyz - spot).sum(axis=1)
        pot = gap < 0.30 ** 2
        puff |= gap < 0.46 ** 2
        rgb[pot] = c["flame"] * (1.15 * alive * s.hero_light)
    st["smoke"] *= np.exp(-step / 3)
    st["smoke"] = np.maximum(st["smoke"], puff * (0.35 + 0.65 * g.grain))
    drift = st["smoke"] * (g.grain * 0.9 < st["smoke"]) * (g.grain > 0.65)
    rgb += c["smoke"] * (drift * 0.5 * k["smoke"] * (1 - 0.6 * noon) * alive)[:, None]
    rgb[rgb.max(axis=1) < 0.025] = 0
    rgb *= s.light

    # --- the lead: a candle flares at the foot of a post for each note, higher for higher notes
    if h.note:
        st["lit"] = (st["lit"] + 1) % 4
        st["candles"][st["lit"]] = 1.0
    hold = np.exp(-step / 0.9)
    st["candles"] *= hold
    if h.on:
        st["candles"][st["lit"]] = max(st["candles"][st["lit"]], 0.8)
    if st["candles"].max() > 0.04:
        glow = st["candles"][g.quarter]
        top = -0.75 + 0.35 + 0.9 * h.pitch * glow
        stick = g.post & thin & (g.y < top)
        flame = g.post & (np.abs(g.y - top) < 0.12)
        rgb += c["candle"] * (stick * glow * 0.35 * s.hero_light)[:, None]
        rgb += c["flame"] * (flame * glow * 1.3 * s.hero_light)[:, None]
