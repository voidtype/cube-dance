"""Inside a grand piano with the lid up. Every edge of the cube is one string. A cream felt hammer knocks it,
two hard gold blocks fly away from that spot, bounce off the ends and pass through each other, and the
string is left trembling in loops until it dies. The piano chords have the top edge and the front posts,
the kick has the thick copper strings along the floor, the snare has the ones that run to the back.

At first a dark blue bar, the damper, lies across the posts and chokes every note. On the drop it rises to
the roof and everything struck is allowed to ring on. In the breakdown the frame goes quiet and the strings
fan out from the top left corner instead, one long slow note at a time. Later a fingernail runs down the fan.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Pjanoo - High Contrast Remix", "artist": "Eric Prydz", "bpm": 173.02, "seconds": 424}
SWATCHES = {"brass": "#ffc21f", "copper": "#ff6a14", "felt": "#fff0d2", "damper": "#1230ff"}
FAN = 9
# Edges: 0 and 2 the front posts, 10 and 1 the front's top and bottom, 4 and 6 the back posts,
# 5 and 8 the back's top and bottom, 3 and 11 the top sides, 9 and 7 the bottom sides
CHORDS = ((10, 5), (2, 4), (10, 0), (0, 6), (10, 2), (0, 4), (10, 5), (2, 0))
LOOPS = np.array([3, 2, 3, 2, 2, 4, 2, 3, 2, 3, 5, 2], np.float32)


def setup(cube):
    at = Place(cube)
    edge = at.edge
    u = np.where(np.isin(edge, (0, 2, 4, 6)), at.y, np.where(np.isin(edge, (1, 10, 5, 8)), at.x, -at.z))
    u = np.clip((u + 1) / 2, 0, 1).astype(np.float32)
    turn = np.arctan2(1 - at.y, at.x + 1.001) / (np.pi / 2)
    place = np.clip(turn, 0, 0.999) * FAN
    front = np.isin(edge, (0, 1, 2, 10))
    warm = np.isin(edge, (1, 7, 8, 9))
    return {"hero": Hero("stab", 280, 1800), "score": Score(), "at": at, "edge": edge, "u": u,
            "loops": np.abs(np.sin(np.pi * u * LOOPS[edge])) ** 3,
            "odd": np.where((u * LOOPS[edge]).astype(int) % 2 == 0, 1.0, -1.0).astype(np.float32),
            "weight": np.where(front, 1.0, 0.75).astype(np.float32), "warm": warm,
            "turn": turn.astype(np.float32), "which": place.astype(int),
            "line": np.clip(2.2 - np.abs(place % 1 - 0.5) / 0.14, 0, 1).astype(np.float32),
            "near": np.where(at.z > 0.6, 1.0, 0.45).astype(np.float32),
            "age": np.full(12, 99.0), "amp": np.zeros(12), "spot": np.full(12, 0.5), "fan": np.zeros(FAN),
            "count": 0, "snaps": 0, "lift": 0.0, "nail": 0.0, "hum": 0.0}


def strike(m, edge, spot, amp=1.0):
    m["age"][edge], m["spot"][edge], m["amp"][edge] = 0.0, spot, amp


def render(f, rgb):
    m, c = f.state, f.colour
    h, at = m["hero"], m["at"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        m["age"][:] = 99.0
        m["fan"][:] = 0.0
        m["lift"] = 0.0
    alive = min(1.0, 3 * f.energy)
    drive, storm, edge, u = s.drive, s.storm, m["edge"], m["u"]
    calm = float(np.clip((0.5 - drive) * 4, 0, 1))
    scene = s.scene % 3 if storm > 0.5 else 0
    raking = storm > 0.5 and scene == 1

    # The damper: down in the verses, up at the drop
    up = 1.0 if storm > 0.5 else 0.0
    m["lift"] += (up - m["lift"]) * (1 - np.exp(-beats / (0.35 if up else 3.0)))
    lift = m["lift"]
    ring = 1.1 + 2.6 * lift

    # --- hammers ----------------------------------------------------------------------
    m["age"] += beats
    m["hum"] += beats
    m["fan"] *= np.exp(-beats / (3.5 if calm > 0.5 else 1.5))
    if h.note:
        k = m["count"]
        m["count"] += 1
        if calm > 0.5:
            m["fan"][(k * 4) % FAN] = 1.0          # wide leaps, like the chord's own
        else:
            for e in CHORDS[k % 8]:
                strike(m, e, (0.5, 0.2, 0.3, 0.2, 0.7, 0.35, 0.5, 0.15)[k % 8])
    if ear.kick and drive > 0.3:
        strike(m, 1, 0.5)
        strike(m, 7, 0.1, 0.8)
        strike(m, 9, 0.1, 0.8)
    if ear.snap and drive > 0.3 and m["age"][3] > 0.7:
        m["snaps"] += 1
        strike(m, 3, 0.05, 0.9)
        strike(m, 11, 0.05, 0.9)
        strike(m, 8 if m["snaps"] % 2 else 5, 0.5, 0.7)

    # --- strings ------------------------------------------------------------------------
    age, amp = m["age"], m["amp"] * np.exp(-m["age"] / ring)
    go = 0.62 * age                                  # edges travelled since the knock
    a = (m["spot"] + go) % 2
    b = (m["spot"] - go) % 2
    a, b = np.where(a > 1, 2 - a, a)[edge], np.where(b > 1, 2 - b, b)[edge]
    loud = (amp * (0.75 + 0.25 * storm))[edge] * m["weight"]
    gap = np.minimum(np.abs(u - a), np.abs(u - b))
    block = np.clip(2.0 - gap / 0.055, 0, 1)
    # Trembling: the loops of the string swap over twice a beat, never quite out
    shake = 0.70 + 0.30 * m["odd"] * np.sin(2 * np.pi * m["hum"])
    tremble = np.clip(m["loops"] * 1.8 - 0.75, 0, 1) * shake * (0.28 + 0.42 * lift)
    part = 1 - 0.5 * raking
    tone = np.where(m["warm"][:, None], c["copper"], c["brass"])
    rgb += tone * (loud * np.maximum(block, tremble) * alive * part)[:, None]

    # --- the damper ----------------------------------------------------------------------
    high = -0.15 + 1.15 * lift
    felted = np.clip(1.5 - np.abs(at.y - high) / 0.13, 0, 1)
    dull = felted * (1 - 0.75 * lift)
    rgb *= (1 - 0.85 * dull)[:, None]
    rgb += c["damper"] * (felted * (0.55 - 0.15 * lift) * (1 - 0.6 * calm) * alive * (1 - 0.7 * np.minimum(1, rgb.max(axis=1))))[:, None]

    # --- the fan ---------------------------------------------------------------------------
    if calm > 0.01 or raking or m["fan"].max() > 0.03:
        if raking:                                   # a fingernail, once through every four beats
            was = m["nail"]
            m["nail"] = (was + beats / 4) % 1.0
            j = int(m["nail"] * FAN)
            if j != int(was * FAN):
                m["fan"][j] = 1.0
        slow = 0.85 + 0.15 * np.sin(0.8 * f.t + m["which"])
        glow = m["fan"][m["which"]]
        rgb += c["brass"] * (m["line"] * m["near"] * (0.95 * glow + 0.16 * calm) * slow * alive)[:, None]
        # The two strings the fan opens between stay lit, deep blue, like the edge of the case
        case = np.clip(1.6 - np.minimum(m["turn"], 1 - m["turn"]) / 0.05, 0, 1)
        rgb += c["damper"] * (case * calm * 0.45 * m["near"] * (0.6 + 0.4 * h.level) * alive)[:, None]
    rgb *= s.light

    # --- felt: the knock itself, on top of everything -----------------------------------------
    knock = (m["amp"] * np.clip(1 - age / 0.45, 0, 1))[edge]
    hammer = np.clip(2.0 - np.abs(u - m["spot"][edge]) / 0.075, 0, 1) * knock * m["weight"]
    rgb *= (1 - 0.6 * hammer)[:, None]
    rgb += c["felt"] * (hammer * alive * s.hero_light)[:, None]
