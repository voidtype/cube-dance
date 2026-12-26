"""The clear liquid that turns all at once. Four tall glasses of plain water, one on each post, stand still
while a steel stirrer ticks round the floor like a second hand. Kicks send rings up through the water and
the lead sends bubbles, but nothing ever tints: the build gives no hint. On the exact beat of the drop the
front glass goes solid ink blue, then the next, the next, the next, and from each one a hard edge of gold
races along the frame. After that the reaction won't settle. It runs in gold fronts from glass to glass,
becomes a huge clock face on the front that ticks round and turns inside out on the snare, and pours
itself from one pair of glasses to the other. In the next breakdown it is water again."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Culture Shock - The Time Is Now", "artist": "", "bpm": 174, "seconds": 264}
SWATCHES = {"water": "#c9dbe6", "steel": "#ffffff", "ink": "#0a14d8", "gold": "#ffa800"}
POSTS = (1, 5, 4, 0)  # bottom corner of each glass: the two in front, then the back ones
FULL = 0.86


def setup(cube):
    g = Place(cube)
    glass = np.stack([np.hypot(cube.xyz[:, 0] - cube.corner_xyz[c][0], cube.xyz[:, 2] - cube.corner_xyz[c][2])
                      for c in POSTS]).argmin(axis=0)
    is_glass = (np.abs(g.x) > 0.62) & (np.abs(g.z) > 0.62)
    mid = cube.corner_xyz[list(POSTS)] * np.array([1, 0, 1], np.float32)
    # From half way up each glass, so an edge of gold leaves both ends of it together
    away = np.stack([np.hypot(cube.xyz[:, 0] - p[0], cube.xyz[:, 2] - p[2]) + 0.35 * np.abs(cube.xyz[:, 1]) for p in mid])
    return {"hero": Hero("lead", 300, 1300), "score": Score(), "at": g, "glass": glass, "in": is_glass,
            "away": away.astype(np.float32), "floor": (g.y < -0.80), "dial": (np.arctan2(g.x, g.y) / (2 * np.pi) % 1).astype(np.float32),
            "face": np.where(g.z > 0.6, 1.0, np.where(g.z > -0.6, 0.55, 0.0)).astype(np.float32),
            "near": np.where(g.z > 0, 1.0, 0.33).astype(np.float32),
            "ink": np.zeros(4), "due": 0, "count": 9.0, "fronts": [], "rings": [], "bubbles": [], "tick": 0,
            "arm": 0.0, "hand": 0.0, "goal": 0, "flip": False, "pour": 0.0, "side": 0, "n": 0, "swirl": 0.0}


def gap(a, b):
    """How far apart two places on a dial are, 0 to 0.5."""
    return np.abs((a - b + 0.5) % 1.0 - 0.5)


def render(f, rgb):
    m, c, dt = f.state, f.colour, f.dt
    h, g = m["hero"], m["at"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        m["fronts"].clear(), m["rings"].clear(), m["bubbles"].clear()
        m["ink"][:] = 0
        m["count"] = 9.0
    alive = min(1.0, 3 * f.energy)
    on = bool(s.drops and s.storm > 0.3)
    scene = (s.scene + s.drops - 1) % 3 if on else 0
    order = (0, 1, 2, 3) if s.drops % 2 else (1, 0, 3, 2)

    # --- one glass a beat, then never still --------------------------------------------
    if s.drop:
        m["count"], m["due"] = 0.0, 0
        m["ink"][:] = 0
        m["fronts"].clear(), m["bubbles"].clear()
    m["count"] = min(99.0, m["count"] + beats)
    while on and m["due"] < 4 and (m["count"] >= m["due"] or s.since > 5):
        m["ink"][order[m["due"]]] = 1.0
        m["fronts"].append([0.0, order[m["due"]], 1.7])
        m["due"] += 1
    if not on:
        m["due"] = 0 if m["ink"].max() < 0.02 else m["due"]
        m["ink"] *= np.exp(-beats / np.array([2.0, 3.0, 1.0, 1.5]))
    hit = ear.beat or ear.snap
    if on and s.since > 3.7 and hit and (not m["fronts"] or m["fronts"][-1][0] > 0.7):
        m["n"] += 1
        m["fronts"].append([0.0, (0, 1, 2, 0, 1, 3)[m["n"] % 6], 1.25])
    m["fronts"] = [w for w in m["fronts"][-5:] if w[0] < 2.8]
    if ear.beat:
        m["tick"] += 1
        m["goal"] += 1
        m["side"] ^= 1
        m["pour"] = 0.0
        m["rings"] = m["rings"][-3:] + [0.0]
    if h.note:
        m["bubbles"] = m["bubbles"][-4:] + [[0.0, len(m["bubbles"]) % 2 if not m["bubbles"] else 1 - m["bubbles"][-1][1]]]
    if ear.snap and scene == 1:
        m["flip"] = not m["flip"]
    m["pour"] += beats
    m["arm"] += (m["tick"] / 16 - m["arm"]) * (1 - np.exp(-dt / 0.03))
    m["hand"] += (m["goal"] / 8 - m["hand"]) * (1 - np.exp(-dt / 0.035))
    m["swirl"] += beats * (0.35 + 0.5 * ear.rumble)

    up, inside = g.up, m["in"]
    ink = m["ink"][m["glass"]].astype(np.float32)
    n = f.cube.n
    water, gold, blue, steel = (np.zeros(n, np.float32) for _ in range(4))

    # --- plain water ----------------------------------------------------------------------
    clear = inside * (1 - ink)
    body = clear * (up < FULL)
    water += body * 0.20
    steel += clear * (np.abs(up - FULL) < 0.022) * 0.7
    for i, r in enumerate(m["rings"]):
        m["rings"][i] = r + beats
        water += body * (np.abs(up - 0.9 * r) < 0.05) * (0.75 * s.drive * np.exp(-r / 1.0))
    # The stirrer: a steel bar across the floor, seen where it meets the frame, and its glint above
    sweep = gap(2 * g.around, 2 * m["arm"])
    steel += m["floor"] * (sweep < 0.12) * (1.0 if not on else 0.0)
    if not on and s.drive > 0.5:
        water += (g.y > 0.8) * (gap(2 * g.around, -2 * m["arm"]) < 0.11) * 0.55

    # --- the reaction ------------------------------------------------------------------------
    if ink.max() > 0.02:
        swirl = ((up * 2.6 + 0.8 * g.around - m["swirl"]) % 1.0) < 0.22 + 0.34 * ear.rumble
        blue += inside * ink * (0.08 + 0.92 * swirl) * (0.80 + 0.35 * ear.thump)
    if on:
        first = s.since < 7
        for w in m["fronts"]:
            w[0] += beats
            if scene and not first:
                continue
            behind = 2.5 * w[0] - m["away"][w[1]]
            band = np.clip(behind * 16, 0, 1) * np.clip((w[2] - behind) * 5, 0, 1)
            gold = np.maximum(gold, band * np.exp(-w[0] / 2.6))
            steel += np.clip(1 - np.abs(behind) / 0.07, 0, 1) * 0.6 * np.exp(-w[0] / 1.2)
        if first or scene == 0:
            gold *= 1 - 0.9 * inside * ink  # the glasses stay solid ink while the frame turns
        if scene == 1 and not first:  # NOW: a clock face, extruded back through the cube
            wedge = gap(m["dial"], m["hand"]) < 0.13
            wedge |= gap(m["dial"], m["hand"] + 0.5) < 0.045
            shown = wedge if not m["flip"] else gap(m["dial"], m["hand"]) > 0.27
            gold += shown * m["face"] * (0.70 + 0.35 * ear.thump)
            blue += ~shown * ~inside * m["face"] * 0.35 * ear.rumble
            blue *= 1 - shown * m["face"]
            steel += (gap(m["dial"], m["hand"] + 0.13) < 0.012) * m["face"]
        elif scene == 2 and not first:  # poured from pair to pair, a front one and a back one
            level = min(1.0, m["pour"] / 0.45) ** 0.7
            mine = (m["glass"] % 2) == m["side"]
            high = np.where(mine, level, 1 - level)
            rise = inside * np.clip((high - up) * 25, 0, 1)
            gold += rise * (0.75 + 0.3 * ear.thump)
            steel += inside * (np.abs(high - up) < 0.03) * 0.8
            # and across the roof as it goes
            across = (g.x + 1) / 2 if m["side"] else (1 - g.x) / 2
            gold += (g.y > 0.8) * ~inside * (np.abs(across - 1.3 * m["pour"] + 0.12) < 0.17) * m["near"]
            blue += m["floor"] * ~inside * 0.65 * ear.rumble
            blue *= 1 - rise

    for b in m["bubbles"]:
        b[0] += beats
        lift = 0.06 + 0.85 * b[0]
        if lift < 1.0:
            steel += inside * (m["glass"] == b[1]) * (np.abs(up - lift) < 0.055) * (0.95 * s.hero_light)
    if s.togo < 1 and s.since > 8:  # it holds its breath
        alive *= 0.35
    blue *= 1 - 0.7 * np.clip(gold, 0, 1)
    light = alive * s.light
    rgb += c["water"] * (water * m["near"] * light)[:, None]
    rgb += c["ink"] * (blue * light)[:, None]
    rgb += c["gold"] * (gold * light)[:, None]
    rgb += c["steel"] * (np.clip(steel, 0, 1) * m["near"] * light)[:, None]
