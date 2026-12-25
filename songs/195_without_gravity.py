"""A gymnast with nothing to hold her down. Every note of the lead flings her along the frame, and
the somersault stays behind her in the air as a long blue arc that takes beats to fade.

Intro: one white point tumbling, one arc, darkness. Breakdown: she lets go of her coral ribbon, and it
hangs and uncurls by itself while she drifts. Before the drop she tucks into one corner.
Drop: she springs out of it in two, fling, fling, fling, and the halves meet in the far corner and HANG
there for the fourth beat, the light hanging with them and a gold ring slipping off the
corner they left, then fling back. The routine moves on every eight bars: bare giants, the
ribbon whipped into a coil, a gold hoop tumbling a quarter turn a beat. From the second drop on it's a
team of three, splitting three ways, and the ribbon has a twin that curls against it.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score, donut, skin, turned

API = 1
SONG = {"title": "Without Gravity", "artist": "Feed Me", "bpm": 128, "seconds": 359}
SWATCHES = {"chalk": "#f4f8ff", "arc": "#0a5cff", "deep": "#2a10d0", "ribbon": "#ff2448", "hem": "#ff9a70",
            "hoop": "#ffb000"}
KNOBS = {"hang time": Knob(1.0, 0.4, 2.0), "ribbon": Knob(1.0, 0, 1.4)}
PADS = {"fling": Pad("fire", "chalk"), "ribbon": Pad("hold", "ribbon")}
ORDERS = ((4, 2, 1), (1, 2, 4), (2, 1, 4))  # three ways between far corners
TEAM = ((4, 2, 1), (2, 1, 4), (1, 4, 2))    # three ways that never share an edge


def setup(cube):
    return {"hero": Hero("lead", 330, 900), "score": Score(), "at": Place(cube),
            "age": np.full(cube.n, 99.0, np.float32), "who": np.zeros(cube.n, np.float32),
            "home": 0, "leg": 0, "go": 0.0, "goal": 0.0, "count": 0, "way": 0,
            "curl": 0.0, "whip": 0.0, "flip": 0.0, "flips": 0, "glint": 9.0, "land": 9.0, "show": 0.0,
            "raging": False}


def tumblers(way, pair):
    """The way she goes when nothing's raging, and her mirror once the beat has built."""
    return (ORDERS[way % 3], ORDERS[(way + 1) % 3]) if pair else (ORDERS[way % 3],)


def ribbon(at, turn, twist, lean, wide):
    """A sheet wound about a leaning axis: 1 on the cloth, and how near its hem."""
    x, z = at.x + lean * at.y, at.z - 0.6 * lean * at.y
    round_ = np.arctan2(z, x) / TAU
    bend = twist * at.y + 0.07 * np.sin(3.1 * at.y + TAU * turn)
    off = np.abs((round_ - bend - turn + 0.5) % 1.0 - 0.5) / wide
    return np.clip((1 - off) * 9, 0, 1), np.clip((off - 0.72) * 9, 0, 1)


def render(f, rgb):
    st, c = f.state, f.colour
    h, at = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    storm, team = s.storm, s.drops >= 2
    raging = s.since < 20 or storm > 0.6
    alive = min(1.0, 3 * f.energy)
    burst = float(np.exp(-max(0.0, s.since - 1.2) / 0.8))  # the spring out of the tuck burns white, then cools
    pair = s.drive > 0.5 and s.opened >= 72
    age = st["age"]
    if f.discontinuity:
        age[:] = 99
    # On the fourth beat of a routine even the light stops falling
    hanging = raging and st["count"] % 4 == 3
    age += beats * (0.15 if hanging else 1.0)

    # --- what makes her move
    note = h.note or f.pad["fling"].pressed
    if s.drop:  # out of the tuck
        st["leg"], st["go"], st["goal"], st["count"] = 0, 0.0, 2.0, 0  # two edges in one leap
        age[:] = 99
        st["whip"] += 1
        st["flips"] += 1
    elif raging and ear.beat and s.since > 0.5:
        st["count"] += 1
        if st["count"] == 1 and s.since < 3:
            st["goal"] = 2.0  # still flying on the first leap
        elif st["count"] % 4 < 3:
            st["goal"] = np.floor(st["goal"] + 0.01) + 1
        else:
            st["goal"] = np.ceil(st["goal"] - 0.01)
        st["whip"] += 0.5
        st["flips"] += 1
    elif not raging:
        if note:
            st["goal"] += 0.5
        elif ear.beat and s.drive > 0.5:
            st["goal"] += 0.25
        st["goal"] += beats * 0.07  # she never quite stops
    if note:
        st["glint"] = 0.0
    st["goal"] = min(st["goal"], st["go"] + 2.5)
    st["glint"] += beats
    st["land"] += beats
    was = st["go"]
    st["go"] += (st["goal"] - was) * (1 - np.exp(-beats / (0.2 if raging else 0.55)))
    if raging and st["goal"] - st["go"] < 0.02:
        st["go"] = st["goal"]

    # --- arcs: each light remembers when she went past
    ways = (TEAM if team else ORDERS[:2]) if raging else tumblers(st["way"], pair)
    heads = []
    while True:
        leg = st["leg"]
        end = min(st["go"], leg + 1.0)
        for k, way in enumerate(ways):
            start = st["home"]
            for axis in way[:leg]:
                start ^= axis
            idx, along = f.cube.route(start, start ^ way[leg])
            past = (along >= was - leg - 0.02) & (along <= end - leg)
            age[idx[past]] = 0
            st["who"][idx[past]] = k
            if st["go"] < leg + 1:
                heads.append((idx, along, end - leg))
        if st["go"] < leg + 1:
            break
        st["leg"] += 1
        if st["leg"] == 3:  # at the far corner, everybody together
            st["home"] ^= 7
            st["leg"], st["land"] = 0, 0.0
            st["way"] += 1
            st["go"] -= 3
            st["goal"] -= 3
            was = 0.0
            if not raging:
                ways = tumblers(st["way"], pair)
        else:
            was = end

    # --- the ribbon
    scene = s.scene % 4 if raging else -1
    want = f.pad["ribbon"].held or (scene in (1, 3) if raging else s.drive < 0.5 and s.calm > 3)
    st["show"] += (float(want) - st["show"]) * (1 - np.exp(-beats / (0.3 if raging else 2.0)))
    st["curl"] += (st["whip"] - st["curl"]) * (1 - np.exp(-beats / 0.22)) if raging else 0.0
    if not raging:
        st["curl"] += beats * 0.035
        st["whip"] = st["curl"]
    show = st["show"] * f.knob["ribbon"] * alive
    if show > 0.01:
        twist = 0.55 if raging else 0.24 + 0.16 * np.sin(TAU * st["curl"] * 1.7)
        lean = 0.15 if raging else 0.45 * np.sin(TAU * st["curl"])
        for k in range(2 if team else 1):
            sign = 1 - 2 * k
            cloth, hem = ribbon(at, sign * st["curl"] * 0.5 + 0.5 * k, sign * twist, lean, 0.075 if team or not raging else 0.10)
            glint = np.clip(1.6 - np.abs(at.y + 1.2 - 2.0 * st["glint"]) * 6, 0, 1) * cloth
            rgb += (cloth * show * (0.75 + 0.25 * ear.thump * raging))[:, None] * c["ribbon"]
            rgb += (cloth * hem * show * 0.5)[:, None] * c["hem"]
            rgb += (glint * show * 0.9)[:, None] * c["chalk"]

    # --- the hoop, a quarter turn a beat
    st["flip"] += (st["flips"] - st["flip"]) * (1 - np.exp(-beats / 0.2))
    if raging and scene in (2, 3):
        a = st["flip"] * np.pi / 4
        for k in range(2 if team and scene == 2 else 1):
            p = turned(f.cube.xyz, 0.5 + 0.3 * a + k * np.pi / 2, a, 0.4)
            rgb += (skin(donut(p, 1.45, 0.24), 0.07) * storm * (0.65 + 0.5 * ear.thump))[:, None] * c["hoop"]

    rgb *= s.light

    # --- the arcs and the gymnast, on top
    last = ((1.5 if team else 2.3) if raging else 3.5 if s.drive > 0.5 else 4.0) * f.knob["hang time"] * (1 + burst)
    fade = np.clip(1 - age / last, 0, 1)
    hot = np.exp(-age / (0.22 + 1.6 * burst))
    body = fade ** (0.8 if raging else 1.3)
    paint = c["deep"] + (c["arc"] - c["deep"]) * np.clip(1.5 * fade, 0, 1)[:, None]
    lit = alive * s.hero_light
    keep = 1 - 0.85 * np.clip(3 * fade, 0, 1) * lit
    rgb *= keep[:, None]
    rgb += paint * (body * lit * (1.0 if raging else 0.85))[:, None]
    rgb += c["chalk"] * (hot * lit * (0.6 if raging else 0.3))[:, None]
    for idx, along, there in heads:
        size = (0.055 + 0.05 * h.shine) * f.size
        dot = np.clip(1.6 - np.abs(along - there) / size, 0, 1)
        rgb[idx] = np.maximum(rgb[idx], (dot * lit * (0.7 + 0.3 * h.shine))[:, None] * c["chalk"])
    # The pose: she hangs in the corner where they all met. Before a drop it's a tuck.
    tuck = float(not raging and s.togo < 8 and s.calm > 4)
    pose = max(raging * np.exp(-st["land"] / 0.7), 0.0)
    if pose > 0.02:
        near = np.clip((0.30 + 0.12 * pose - at.gaps[:, st["home"]]) * 12, 0, 1)
        rgb += (near * pose * lit)[:, None] * c["chalk"]
        # and the corner she sprang from answers: a gold ring slips off it along its three edges
        slip = np.clip(1.5 - np.abs(at.gaps[:, st["home"] ^ 7] - 0.12 - 0.42 * (1 - pose)) * 14, 0, 1)
        rgb += (slip * np.sqrt(pose) * lit)[:, None] * c["hoop"]
    if tuck:
        ball = np.clip((0.10 + 0.022 * s.togo - at.gaps[:, st["home"]]) * 14, 0, 1)
        rgb += (ball * lit * 0.9)[:, None] * c["arc"]
    f.light("fling", c["chalk"], 0.2 + 0.8 * h.shine)
