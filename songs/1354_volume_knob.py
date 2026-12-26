"""The cube is a volume knob facing the crowd. A hot-white pointer clicks round the frame a stop at a time
and leaves lime ticks lit behind it, up to the end stop at five o'clock, where it strains and is whipped back.
The bottom rail is past the end of the scale and stays black, until the drop: the stop bursts in the
bottom right corner and the pointer goes round and round through the red, a quarter turn a hit, scorching the
ticks it passes, while the kick makes the posts bulge like speaker cones and the snare splits the top open.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "DJ Turn It Up", "artist": "Dimension", "bpm": 174.0, "seconds": 177}
SWATCHES = {"hot": "#fffbe8", "lime": "#a4ff00", "moss": "#1f5200", "red": "#ff1230", "orange": "#ff5a00"}
SLOTS, STOPS = 16, 12  # ticks in a whole turn, and how many are on the scale


def setup(cube):
    g = Place(cube)
    u = ((np.arctan2(g.x, g.y) / (2 * np.pi) + 0.375) % 1.0 * SLOTS).astype(np.float32)  # 0 at seven o'clock, clockwise
    slot = np.minimum(u.astype(int), SLOTS - 1)
    front = np.clip(0.30 + 0.70 * (g.z + 1) / 2, 0, 1).astype(np.float32)
    front[g.z > 0.7] = 1.0
    stop = np.sqrt((g.x - 1) ** 2 + (g.y + 1) ** 2 + 0.6 * (g.z - 1) ** 2).astype(np.float32)
    return {"hero": Hero("bass"), "score": Score(), "at": g, "u": u, "slot": slot, "front": front, "stop": stop,
            "tick": (np.abs(u - slot - 0.5) < 0.36).astype(np.float32),
            "near": (g.z > 0.7).astype(np.float32), "flat": (~g.post & ~g.corner & (np.abs(g.y) > 0.75)), "heat": np.zeros(SLOTS, np.float32),
            "aim": 0.0, "turn": 0.0, "clicks": 0, "busy": 0.0, "quiet": 9.0, "kick": 0.0, "snap": 0.0,
            "beats": 0.0, "strain": 0.0, "loose": False}


def render(f, rgb):
    m, c = f.state, f.colour
    g, h = m["at"], m["hero"]
    s = m["score"].follow(f, h)
    ear, front, slot = s.ear, m["front"], m["slot"]
    step = f.dt / s.span
    if f.discontinuity:
        m["heat"][:] = 0
        m.update(aim=0.0, turn=0.0, clicks=0, kick=0.0, snap=0.0, strain=0.0, loose=False)
    alive = min(1.0, 3 * f.energy)
    m["beats"] += step
    m["quiet"] = 0.0 if ear.kick else m["quiet"] + step
    want = max(s.drive, 0.75 * (m["quiet"] < 3)) * alive
    m["busy"] += (want - m["busy"]) * (1 - np.exp(-step / 1.5))
    busy, storm = m["busy"], s.storm
    m["kick"] = 1.0 if ear.kick else m["kick"] * np.exp(-step / 0.55)
    m["snap"] = 1.0 if ear.snap else m["snap"] * np.exp(-step / 0.45)

    # --- turning the knob -----------------------------------------------------------
    loose = s.since < 16 or storm > (0.4 if m["loose"] else 0.6)
    if loose != m["loose"]:
        m["loose"] = loose
        if not loose:  # somebody fits a new stop
            m["turn"] %= SLOTS
            m["clicks"] = 0
    way = 1 if s.scene % 4 < 2 else -1
    if s.drop:
        m["aim"] = m["turn"] + SLOTS
    if loose:
        if ear.beat:
            m["aim"] += 4 * way
        elif h.note:
            m["aim"] += 2 * way
        m["strain"] = 0.0
    else:
        m["clicks"] += ear.beat
        n = m["clicks"] % 32
        if s.togo < 16:
            n = (16 - s.togo) * 1.7  # right up to the stop just before the drop
        m["aim"] = min(STOPS - 0.6, 0.5 + n // 2)
        m["strain"] = float(n >= 23)
    m["turn"] += (m["aim"] - m["turn"]) * (1 - np.exp(-f.dt / (0.045 if not loose else 0.075)))
    shake = 0.22 * m["strain"] * np.sin(m["beats"] * 2 * np.pi * 4) * alive
    hand = m["turn"] + shake
    # one hand on the knob, then two, then four
    hands = (1, 2, 4, 2)[(s.scene + (s.drops > 1)) % 4] if loose else 1

    # --- the scale --------------------------------------------------------------------
    m["heat"] *= np.exp(-step / (1.5 if loose else 1.0))
    for i in range(hands):
        m["heat"][int(hand + i * SLOTS / hands) % SLOTS] = 1.0
    heat = (np.clip(m["heat"] - 0.18, 0, 1) * 1.22)[slot]
    past = slot >= STOPS
    tick = m["tick"] * (front if loose else m["near"])
    if not loose:
        filled = (slot + 0.5 < hand) * 1.0
        glow = filled * (0.34 + 0.30 * m["kick"] * busy + 0.25 * m["strain"] * ear.rumble)
        rgb += c["lime"] * (tick * (glow + 0.5 * heat) * alive * ~past)[:, None]
        rgb += c["moss"] * (tick * (1 - filled) * ~past * 0.30 * alive)[:, None]
        if m["strain"]:  # the last ticks go red under the load
            rgb[:, 0] += tick * (slot > STOPS - 4) * ~past * (0.4 + 0.5 * m["kick"]) * alive
    else:
        burn = np.where(past, 1.0, 0.0)[:, None] * c["red"] + np.where(past, 0.0, 1.0)[:, None] * c["lime"]
        if s.drops > 1:  # the second time the whole scale is in the red but the last quarter
            burn = np.where((past | (slot % 4 < 2))[:, None], c["red"], c["lime"])
        rgb += burn * (tick * heat * (0.75 + 0.35 * ear.rumble))[:, None]

    # --- the posts bulge, and the snare splits the top and bottom rails ----------------------
    k = m["kick"]
    size = (0.10 + 0.62 * k * (0.55 + 0.45 * storm)) * (k > 0.08)
    cone = (np.abs(g.y) < size) & g.post
    edge = cone & (np.abs(g.y) > size - 0.16)
    tone = c["orange"] if loose else c["lime"]
    rgb += tone * (cone * front * busy * (0.45 + 0.4 * k))[:, None]
    rgb += c["hot"] * (edge * front * busy * k * 0.7)[:, None]
    p = m["snap"]
    split = np.abs(np.abs(g.x) - (1 - p) * 1.1) < 0.17
    rows = m["flat"] & (g.y > 0 if not loose else True)
    rgb += c["hot"] * (split * rows * front * busy * p ** 0.5 * (p > 0.1) * (0.8 if loose else 0.5))[:, None]

    # --- the stop breaks -----------------------------------------------------------------
    if s.since < 4:
        d = m["stop"] - s.since * 1.1
        blast = np.clip(1 - np.abs(d) / 0.22, 0, 1) * (1 - s.since / 4)
        rgb += (c["red"] * 1.2 + c["hot"] * 0.5 * (s.since < 1)) * blast[:, None]
    rgb *= s.light

    # --- the pointer, with black either side so it reads --------------------------------------
    gap = SLOTS / hands
    off = np.abs((m["u"] - hand + gap / 2) % gap - gap / 2)
    rgb *= np.where(off < 1.05, 0.12, 1.0)[:, None]
    beam = np.clip((0.62 - off) * 8, 0, 1) * front
    rgb += c["hot"] * (beam * alive * s.hero_light * (0.75 + 0.45 * max(h.level, k)))[:, None]
