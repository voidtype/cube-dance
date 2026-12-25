"""A lone diver follows an anchor chain down into green water, toward something alive on the bottom.

The lamp: a hard cone of warm light from one point on the chain. Each clear note swings it to a new
heading, so it picks out one bit of wreck at a time. The chain: one post of separate links that slips
a link a beat, with a jolt running down it on the kick. The water: thin tilted sheets of green that
rise past as the diver sinks, paler near the surface and nearly gone at depth. The thing: a coral
glow under the floor that breathes out shells of light with the bass.

Intro: chain, lamp and one sheet drifting up. Breakdown: no chain, near dark. One side of the thing
glimmers and each note lets a bubble go up a post. When a verse or a long breakdown stirs, an eel swims
round the frame, faster and longer as the bass growls. Later a second comes the other way. First drop: the anchor hits the bottom and the floor
lights from that corner outwards, then the thing wakes and reaches up with twisting limbs. Second drop:
the chain is torn upward, the ceiling lights instead, and the thing rises in a turning cage. Third drop:
two jaws close from opposite corners, then limbs, cage and a halo take turns.
Where parts of it cross each other, or the lamp touches it, it burns white-gold.
"""
import numpy as np
from cube_dance.program import Knob
from cube_dance.songkit import Hero, Place, Score, ball, box, donut, inside, turned

API = 1
SONG = {"title": "Anchorite", "artist": "KOAN Sound", "bpm": 155, "seconds": 315}
SWATCHES = {"lamp": "#ffe9a8", "shallow": "#52ffb0", "deep": "#007a3c", "chain": "#9fe0b8",
            "coral": "#ff2f5c", "gold": "#ffab1f"}
KNOBS = {"lamp": Knob(1.0, 0, 1.4), "water": Knob(1.0, 0, 1.6), "creature": Knob(1.0, 0, 1.4)}
POSTS = np.array([[-1.25, -1.25], [1.25, -1.25], [1.25, 1.25], [-1.25, 1.25]], np.float32)
# Where the lamp looks, as a turn from the middle of the cube and a dip. One for each note in turn.
LOOKS = ((0.75, -0.1), (-0.72, -0.5), (0.0, -0.75), (-0.78, 0.12), (0.35, -0.55), (0.78, -0.8), (-0.3, 0.3))


def setup(cube):
    p = np.array(cube.xyz, np.float32)
    tilts = [turned(p, yaw=i * 2.1 + 0.4, pitch=0.30 + 0.08 * i)[:, 1] for i in range(3)]
    # The way the eels swim: once through all eight corners. Each light's place on it, 0 to 8.
    corners = 1.25 * np.array([(-1, -1, -1), (1, -1, -1), (1, -1, 1), (1, 1, 1), (1, 1, -1), (-1, 1, -1), (-1, 1, 1),
                               (-1, -1, 1)], np.float32)
    path, best = np.full(len(p), -99, np.float32), np.full(len(p), 0.3, np.float32)
    for i, a in enumerate(corners):
        way = (corners[(i + 1) % 8] - a) / 2.5
        along = np.clip((p - a) @ way, 0, 2.5)
        gap = np.linalg.norm(p - a - along[:, None] * way, axis=1)
        near = gap < best
        path[near], best[near] = i + along[near] / 2.5, gap[near]
    return {
        "path": path, "hunt": 0.0, "swim": 0.0, "stretch": 0.0, "tilts": tilts, "hero": Hero("lead", 300, 900), "growl": Hero("bass"), "score": Score(), "at": Place(cube), "p": p,
        "own": [np.hypot(p[:, 0] - x, p[:, 2] - z) < 0.24 for x, z in POSTS],
        "theta": np.arctan2(p[:, 2], p[:, 0]).astype(np.float32),
        "depth": 0.0, "sheets": 0.0, "slip": 0.0, "jolt": 9.0, "look": 0, "yaw": 0.7, "dip": -0.2, "flash": 0.0,
        "shells": [], "breath": 0.0, "spin": 0.0, "reach": 0.0, "rise": 0.0, "home": 0, "act": (0, 0), "bob": 0.0, "dives": 0, "landed": 999.0,
        "bubbles": [], "vent": 0, "second_sheet": 0.0, "third_sheet": 0.0, "note_dip": -0.3,
    }


def render(f, rgb):
    m, k, c = f.state, f.knob, f.colour
    h, g, p = m["hero"], m["growl"], m["p"]
    s = m["score"].follow(f, h)
    ear, y = s.ear, p[:, 1]
    g.hear(f.audio, ear, f.dt, s.span)
    beats = f.dt / s.span
    if f.discontinuity:
        m["shells"].clear()
        m["bubbles"].clear()
        m["depth"], m["rise"], m["jolt"] = 0.0, 0.0, 9.0
        m["dives"], m["landed"] = 0, 999.0
    alive = min(1.0, 4 * f.energy)
    # One dive for each real drop. A gap in the bass halfway through one doesn't start another.
    m["landed"] = min(999.0, m["landed"] + beats)
    if s.drop and (m["dives"] == 0 or m["landed"] > 96):
        m["dives"], m["landed"] = m["dives"] + 1, 0.0
    second = m["dives"] >= 2
    storm, float_ = float(np.clip((s.storm - 0.57) / 0.2, 0, 1)), 1 - s.drive  # it sleeps outside the choruses
    if m["act"] != (s.drops, s.scene):  # a new chain to follow
        m["act"], m["home"] = (s.drops, s.scene), (m["home"] + 1) % 4

    def ease(name, to, beats_long):
        m[name] += (to - m[name]) * (1 - np.exp(-beats / beats_long))

    # --- the dive ---
    m["bob"] += beats
    deep = 1.0 if storm > 0.5 and not second else 0.35 if storm > 0.5 else min(1.0, s.opened / 80) if m["dives"] == 0 else 0.55
    ease("depth", deep, 6)
    lamp_y = 1.05 - 1.75 * m["depth"] + 0.12 * np.sin(m["bob"] * np.pi / 8)
    way = -1 if second and storm > 0.4 else 1
    m["sheets"] += beats * (0.035 + 0.05 * storm) * way
    m["slip"] += beats * way * (3.0 if m["landed"] < 4 else 0.0)
    m["jolt"] += beats
    if ear.beat and s.drive > 0.4:
        m["slip"] += way
        m["jolt"] = 0.0

    lum = np.zeros((len(p), 3), np.float32)
    # --- layers of green ---
    ease("second_sheet", 1.0 if s.drive > 0.5 and s.opened > 32 else 0.0, 4)
    ease("third_sheet", 1.0 if s.drive > 0.5 and s.opened > 64 and not m["dives"] else 0.0, 4)
    for i, there in enumerate((1.0, m["second_sheet"], m["third_sheet"])):
        there *= 1 - storm  # the water clears for the thing
        if there < 0.02:
            continue
        at = (m["sheets"] + i / 3) % 1.0
        gap = np.abs(m["tilts"][i] - (4.2 * at - 2.1) * np.cos(0.30 + 0.08 * i)) - 0.08
        pale = np.clip(at * (1.1 - 0.6 * m["depth"]), 0, 1)
        col = c["deep"] + (c["shallow"] - c["deep"]) * pale
        lum += inside(gap, 0.015)[:, None] * col * (0.2 + 0.6 * pale) * there * k["water"]

    # --- the chain: long links, thin gaps, every other one turned on its side ---
    x0, z0 = POSTS[m["home"]]
    link = (y + m["slip"] * 0.36 / 2) / 0.36
    part = link % 1.0
    links = (part < 0.62) * np.where(np.floor(link) % 2 > 0, 1.0, 0.4)
    wave = np.clip(1 - np.abs(y - (1.3 - 2.6 * m["jolt"] / 0.9 if way > 0 else -1.3 + 2.6 * m["jolt"] / 0.9)) / 0.4, 0, 1)
    lum += (m["own"][m["home"]] * links * (0.55 + 0.9 * wave) * (0.25 + 0.75 * s.drive))[:, None] * c["chain"]

    # --- the thing on the bottom ---
    ease("rise", 1.0 if second and storm > 0.4 else 0.0, 14)
    heart = -1.55 + 1.5 * m["rise"] + 0.15 * m["rise"] * np.sin(m["bob"] * np.pi / 4)
    m["breath"] += beats
    slow = 0.5 - 0.5 * np.cos(m["breath"] * np.pi / 8)
    thing = np.zeros(len(p), np.float32)
    cross = np.zeros(len(p), np.float32)  # where two parts of it meet
    act = int(m["landed"] // 32) if m["landed"] < 900 else 0
    if g.note and storm > 0.3 and (not m["shells"] or m["shells"][-1] > 1.1):
        m["shells"] = (m["shells"] + [0.25])[-4:]
    m["shells"] = [r + beats * 0.85 for r in m["shells"] if r < 3.1]
    away = ball(p - np.array([0, heart, 0], np.float32), 0.0)
    for r in m["shells"]:
        thing = np.maximum(thing, inside(np.abs(away - r) - 0.08, 0.015) * (1 - 0.15 * r))
    if storm < 0.98:  # asleep: a slow ring creeps out from under the floor and back, seen from one side
        size = 1.40 + 0.75 * slow + 0.12 * ear.rumble
        side = np.cos(m["theta"] - m["breath"] * np.pi / 32) > 0.25
        thing = np.maximum(thing, side * inside(np.abs(away - size) - 0.13, 0.02) * (0.45 + 0.35 * slow) * (0.25 + 0.75 * float_ if m["dives"] else 0.5 * m["depth"]) * (1 - storm))
    m["spin"] += beats * (0.05 + 0.10 * g.level) * (1 if s.scene % 2 else -1)
    ease("reach", g.level, 0.35)
    if storm > 0.05 and (m["dives"] < 2 or m["dives"] > 2 and act % 3 != 1):  # limbs, as long as the growl is loud
        twist = m["theta"] + 0.9 * y * np.sin(m["bob"] * np.pi / 16) - 2 * np.pi * m["spin"]
        limb = (np.cos((2 + act % 2) * twist) > 0.6) & (y < -1.0 + 2.6 * m["reach"])
        cross += limb * (thing > 0.3)
        thing = np.maximum(thing, limb * 0.95 * storm)
    if storm > 0.05 and second:  # its cage, turning, rises with it
        size = 1.02 + 0.18 * m["reach"]
        q = turned(p, yaw=6.28 * m["spin"], pitch=0.62, roll=4 * m["spin"], at=(0, 0.6 * heart, 0))
        cage = inside(np.abs(box(q, size, size, size)) - 0.08, 0.015)
        cross += cage * (thing > 0.3)
        thing = np.maximum(thing, cage * 0.95 * storm)
    if storm > 0.05 and m["dives"] > 2 and act % 3:  # and a halo that turns against it
        q = turned(p, yaw=-4 * m["spin"], pitch=0.9 + 0.3 * np.sin(m["bob"] * np.pi / 16))
        halo = inside(donut(q, 1.55, 0.20 + 0.08 * m["reach"]), 0.015)
        cross += halo * (thing > 0.3)
        thing = np.maximum(thing, halo * 0.95 * storm)
    hot = np.clip(1.25 - 0.5 * away + 0.3 * g.pitch, 0, 1)[:, None]
    lum += thing[:, None] * (c["coral"] + (c["gold"] - c["coral"]) * hot) * k["creature"]
    lum += (np.minimum(cross, 1) * storm * k["creature"])[:, None] * c["lamp"]

    # --- the eels, between drops: with the beat in a verse, or once a breakdown has been still for long ---
    stir = max(np.clip((ear.drive - 0.25) / 0.3, 0, 1), np.clip((s.calm - 56) / 16, 0, 1))
    if m["dives"] > 2:
        stir *= np.clip((160 - s.calm) / 24, 0, 1)  # the last one swims away
    ease("hunt", float(stir) * (1 - storm) if m["dives"] else 0.0, 1.0)
    hunt = m["hunt"]
    m["swim"] += beats * (0.10 + 0.35 * g.level)
    ease("stretch", g.level, 0.5)
    if hunt > 0.02:
        both = np.zeros(len(p), np.float32)
        for way_round, there, col in ((1, 1.0, c["coral"]), (-1, second and 120 < s.calm or m["dives"] == 2 and ear.drive > 0.5, c["gold"])):
            if there:
                behind = (way_round * (m["swim"] - m["path"])) % 8.0  # edges behind its nose
                body = (behind < 0.7 + 0.9 * m["stretch"]) & (m["path"] >= 0)
                body = body & ((behind < 0.3) | (behind * 5 % 1.0 < 0.66))  # a solid head, then ribs
                lum += (body * hunt * k["creature"])[:, None] * np.where((behind < 0.3)[:, None], c["lamp"], col)
                both += body
        lum += ((both > 1) * hunt)[:, None] * c["lamp"]

    # --- bubbles: one leaves the bottom for each clear note while the thing sleeps ---
    if h.note and storm < 0.3 and s.drive < 0.5 and m["hunt"] < 0.5 and m["dives"] and len(m["bubbles"]) < 6:
        m["vent"] += 1
        m["bubbles"].append([(m["home"] + (1, 3, 2)[m["vent"] % 3]) % 4, -1.2])
    for b in m["bubbles"]:
        b[1] += beats * (0.22 + 0.08 * (b[1] + 1.3))  # faster as it nears the surface
        lum += (m["own"][b[0]] & (np.abs(y - b[1]) < 0.06 + 0.02 * (b[1] + 1.3)))[:, None] * c["shallow"] * (1 - storm)
    m["bubbles"] = [b for b in m["bubbles"] if b[1] < 1.4]

    # --- the hit: a hard front from one corner, held for a beat, then eaten away from behind ---
    t = m["landed"]
    if t < 4:
        lum *= min(1.0, 0.15 + 0.85 * max(0.0, t - 1.5) / 2)  # everything else waits in the dark
        front, tail = 1.2 + 7.0 * t, 2.2 * max(0.0, t - 1.25)
        which = (m["dives"] - 1) % 3
        if which < 2:  # the anchor on the floor, then the chain torn out through the ceiling
            up = -1.0 if which == 0 else 1.0
            far = np.abs(p - np.array([x0, 1.25 * up, z0], np.float32)).sum(axis=1)
            struck = (far < front) & (far > tail) & (y * up > 0.92)
            posts = m["own"][m["home"]] | m["own"][(m["home"] + 2) % 4] if which else m["own"][m["home"]]
            lum += (struck * 1.0)[:, None] * (c["lamp"] if t < 1.25 or which == 0 else c["gold"])
            lum += (posts & (far > 1.1 * tail))[:, None] * (c["coral"] if which else c["gold"])
        else:  # jaws from two opposite corners, white at the lips
            bite = min(2.4, 1.3 + 2.0 * t) - 1.1 * max(0.0, t - 1.25)
            for v, col in ((1.0, c["coral"]), (-1.0, c["gold"])):
                jaw = ball(p - np.array([v * x0, 1.25 * v, v * z0], np.float32), bite)
                lum += (jaw < 0)[:, None] * np.where((jaw > -0.6)[:, None], c["lamp"], col)

    lum *= 1 - 0.35 * h.shine * (t > 4)
    hush = 0.0 if s.togo < 1 and s.since > 19 else 1.0  # a black beat before it lands
    rgb += lum * (s.light * alive * hush)

    # --- the lamp ---
    if h.note:
        m["look"] = (m["look"] + 1) % len(LOOKS)
        m["flash"] = 1.0
    m["flash"] *= np.exp(-beats / 0.5)
    turn, dip = LOOKS[m["look"]]
    if h.since < 0.35 * s.span:  # high notes look up, low ones down
        m["note_dip"] = 0.4 * dip - 0.75 + 1.1 * h.pitch
    dip = m["note_dip"]
    ease("yaw", turn, 0.12)
    ease("dip", dip, 0.12)
    aim = np.arctan2(-z0, -x0) + m["yaw"]
    way_to = np.array([np.cos(aim) * np.cos(m["dip"]), np.sin(m["dip"]), np.sin(aim) * np.cos(m["dip"])], np.float32)
    q = p - np.array([x0, lamp_y, z0], np.float32)
    ahead = q @ way_to
    off = np.sqrt(np.maximum(np.square(q).sum(axis=1) - ahead**2, 0))
    beam = inside(off - (0.05 + 0.23 * ahead), 0.015) * (ahead > 0.05)
    shine = (0.04 + 0.96 * h.level * (0.5 + 0.5 * m["flash"])) * s.hero_light * hush * alive * k["lamp"]
    rgb += (beam * shine * (1 + 1.2 * thing))[:, None] * c["lamp"]
    rgb += (inside(ball(q, 0.13 + 0.07 * m["flash"]), 0.02) * (0.55 + 0.45 * h.level) * s.hero_light * hush * alive * k["lamp"])[:, None] * c["lamp"]
