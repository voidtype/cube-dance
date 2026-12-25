"""A flooded attic. Black water has a hard bright skin that slops across the frame, and a cream paper
boat rides it: along the floor in the intro, up a post as the water rises, round the rafters once it's full.
The hero notes are drips. Each one rings out from the boat as a thin shell that only shows where it cuts the frame.
A torch lies lit under the water, and an old trunk and a hoop roll over down there in lamp amber.
What is dry glows amber and turns cyan where the water covers it. Leaks fall down the posts from the rafters.
Before a drop the water is sucked out of the room. First drop: it comes back as one steep wall with a paper-white
crest, and from then on it slops, swirls and winds round the frame in two running crests. Second drop: the house
capsizes. There is blue water below and amber water above with a dark gap between them, turning end over end,
and a second boat hangs upside down as the first one's reflection.
A breakdown drains to a still line, the boat, its ripples and the leaks. Once the house has flooded, what's left
stands in the posts like pipes: two solid columns in opposite corners empty while the other two corners fill."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU, box, cone, donut, inside, skin, turned

API = 1
SONG = {"title": "Waterlogged", "artist": "Random Movement", "bpm": 173, "seconds": 416}
SWATCHES = {"deep": "#0018A8", "water": "#0070E8", "skin": "#30E0F0", "paper": "#FFE2B0", "lamp": "#FF7A10"}


def setup(cube):
    p = np.array(cube.xyz, np.float32)
    return {"hero": Hero("lead", 330, 1100), "score": Score(), "at": Place(cube), "p": p,
            "s2": np.sin(2 * np.arctan2(p[:, 2], p[:, 0])), "c2": np.cos(2 * np.arctan2(p[:, 2], p[:, 0])),
            "swell": p @ np.array((3.1, 1.7, 2.2), np.float32), "arms": 0.0, "pipes": 0.0,
            "posts": [np.flatnonzero((np.abs(p[:, 0]) > 0.85) & (np.abs(p[:, 2]) > 0.85) & (p[:, 0] * p[:, 2] * d > 0)) for d in (1, -1)],
            "sinks": [], "clock": 0.0, "bulk": 0.0,
            "level": -1.1, "tilt": 0.05, "way": 0.6, "roll": 0.0, "boat": 0.3, "flow": 0.0, "drips": [],
            "kick": 0.0, "side": 1.0, "slop": 0.0, "slopv": 0.0, "sheen": 0.0, "last": np.zeros(3)}


def rim(u):
    """A point on the square seen from above, a side for each whole number."""
    side, along = int(u % 4), 2.6 * (u % 1) - 1.3
    return ((along, 1.3), (1.3, -along), (-along, -1.3), (-1.3, along))[side]


def render(f, rgb):
    st, h, c, g, p = f.state, f.state["hero"], f.colour, f.state["at"], f.state["p"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    go = 0 if f.freeze else -beats if f.reverse else beats
    if f.discontinuity:
        st["drips"].clear()
        st["sinks"].clear()
    alive = min(1.0, 4 * f.energy)
    storm, drive = float(s.storm) if s.drops else 0.0, float(s.drive)
    wild = storm > 0.4
    capsized = wild and s.drops % 2 == 0
    act = s.scene % 6 if s.drops else min(1, s.opened // 32) + max(0, s.opened // 32 - 1) % 4

    hit = float(np.exp(-s.since / 1.6)) if s.since < 12 else 0.0
    tide = float(np.clip((8 - s.togo) / 6, 0, 1)) if s.since > 20 else 0.0  # sucked out before the wave
    st["clock"] += go

    def ease(name, to, slow):
        st[name] = float(st[name] + (to - st[name]) * (1 - np.exp(-beats / slow)))

    # --- the water: how high, how steep, and which way it leans
    still = drive < 0.4
    if still:
        level, tilt = -1.12, 0.04
    elif wild:
        level, tilt = (0.25, 0.0, 0.1, 0.95, 0.0, 0.45)[act], (0.7, 0.95, 0.35, 0.12, 0.1, 0.6)[act]
    else:
        level, tilt = ((-0.45, 0.2, 0.95, 0.4, 0.0, 0.6)[act] if s.drops else (-1.0, -0.55, 0.1, 1.0, 0.45)[act]), (0.12, 0.3, 0.45, 0.22, 0.6, 0.3)[act]
    winding = (act in (4, 5) if s.drops else act == 4) and not still
    if s.drop:
        st["level"], st["tilt"], st["slop"], st["slopv"] = -0.35, 1.3, 0.0, 0.7
        st["way"], st["roll"], st["arms"] = TAU / 8, 0.0, 0.0
        st["sinks"].clear()
    ease("level", level + (-1.25 - level) * tide, 1.1 if s.since < 8 or tide else 6.0)
    ease("tilt", tilt * (1 - tide), 1.5 if tide else 5.0)
    ease("bulk", 1.0 if s.drops else min(1.0, s.opened / 96) ** 2, 1.0)  # the intro is only a line, a boat and leaks
    ease("arms", 0.55 * winding * (1 - tide), 3.0)
    if ear.beat:
        st["kick"], st["side"] = 1.0, -st["side"]
        st["slopv"] += 0.30 * st["side"] * drive
        if drive > 0.4:
            st["sinks"] = st["sinks"][-2:] + [0.0]
    st["kick"] *= float(np.exp(-beats / 0.5))
    st["slopv"] += beats * (-2.2 * st["slop"] - 0.7 * st["slopv"])  # it slops back, like a full bath
    st["slop"] = float(np.clip(st["slop"] + beats * st["slopv"], -0.6, 0.6))
    st["way"] += go * TAU / (16 if wild else 48)
    st["flow"] += go * (0.10 + 0.22 * drive)
    if capsized:
        st["roll"] += go * TAU / 32 * (1 + 3 * np.exp(-s.since / 5))
    else:
        st["roll"] += (np.round(st["roll"] / TAU) * TAU - st["roll"]) * (1 - np.exp(-beats / 4))
    lean = np.arctan(st["tilt"] + 0.6 * st["slop"])
    up = np.array([np.sin(lean) * np.cos(st["way"]), np.cos(lean), np.sin(lean) * np.sin(st["way"])])
    a, b = np.cos(st["roll"]), np.sin(st["roll"])
    up = np.array([a * up[0] - b * up[1], b * up[0] + a * up[1], up[2]], np.float32)
    height = -0.42 - 0.38 * hit + 0.12 * st["slop"] if capsized else st["level"]
    along = p @ up
    w = TAU * st["flow"]
    turn = TAU * st["clock"] / 16
    flat = height - along
    deep = flat + 0.03 * np.sin(st["swell"] + w)  # metres under the surface
    if st["arms"] > 0.02:  # two crests running round the walls
        deep += st["arms"] * (st["s2"] * float(np.cos(turn)) - st["c2"] * float(np.sin(turn)))
    wet = np.clip(deep * 25, 0, 1)

    # --- the body of the water: one solid layer with a hard top and a hard bottom, black beneath
    thick = 0.12 + 0.36 * drive + 0.20 * storm + 1.4 * hit
    body = inside(np.abs(deep - thick / 2) - thick / 2, 0.015)
    tone = c["water"] + (c["skin"] - c["water"]) * min(1.0, 1.3 * hit)
    swing = 0.62 + 0.38 * st["kick"] * drive
    rgb += tone * (body * alive * drive * st["bulk"] * max(hit, swing * (0.72 + 0.25 * storm)))[:, None]
    if capsized:  # the ceiling's water, amber, hangs over it
        other = height + along
        above = inside(np.abs(other - thick / 2) - thick / 2, 0.015)
        rgb += c["lamp"] * (above * alive * drive * max(hit, swing * (0.5 + 0.45 * storm)))[:, None]
        rgb += c["paper"] * (skin(other, 0.10 + 0.15 * hit) * alive)[:, None]
    # Each beat a thin sheet lets go of the surface and sinks into the black
    st["sinks"] = [d + beats * 0.38 for d in st["sinks"] if d < 1.9]
    for d in st["sinks"]:
        if d > thick:
            rgb += c["water"] * (skin(flat - d, 0.09) * alive * drive * st["bulk"] * (1 - d / 2.1))[:, None]

    # Leaks: a drop lets go of the rafters, falls down one post and is gone when it meets the water
    if (still or not s.drops and act < 2) and alive > 0.3:
        for k in range(3):
            t = st["clock"] / 8 + k * 0.37
            post, fall = (int(t) * 3 + k) % 4, t % 1.0
            x, z = ((1.2, 1.2), (-1.2, -1.2), (1.2, -1.2), (-1.2, 1.2))[post]
            y = 1.3 - 2.7 * max(0.0, fall - 0.25) ** 2 / 0.5625
            here = (np.abs(p[:, 0] - x) < 0.3) & (np.abs(p[:, 2] - z) < 0.3) & (deep < 0)
            rgb += c["skin"] * (here * (np.abs(p[:, 1] - y) < 0.09 + 0.10 * fall) * alive)[:, None]

    # Drained, the water stands in the posts: two opposite ones empty as the other two fill
    ease("pipes", float(still and s.drops > 0) * (1 - tide), 1.5)
    if st["pipes"] > 0.02:
        step = int(np.floor(st["clock"] / 8))
        full = st["clock"] / 8 - step
        full = full * full * (3 - 2 * full)
        for k, much in ((step, 1 - full), (step + 1, full)):
            on = st["posts"][k % 2]
            under = -1.35 + 2.7 * much - p[on, 1]
            column = (under > 0)[:, None] * c["water"] + ((under > 0) & (under < 0.22))[:, None] * (c["skin"] - c["water"])
            rgb[on] = np.maximum(rgb[on], column * (alive * st["pipes"]))

    # The torch, lying on the floor and swinging with the current
    torch = act in (1, 5) if s.drops else act in (2, 4)
    if torch and not still:
        turn = 1.1 * np.sin(st["flow"] * 2.4)
        beam = cone(turned(p, yaw=st["flow"] * 2, pitch=turn, at=(0, -1.5, 0)), 0.30)
        glow = inside(beam, 0.03) * wet
        rgb += c["skin"] * (glow * alive * (0.6 + 0.5 * st["kick"]))[:, None]

    # What was stored up here: a trunk and a hoop, rolling over
    if not still and not tide and (act in (2, 5) if s.drops else act in (1, 3)):
        trunk = turned(p, yaw=st["flow"] * 2.1, pitch=st["flow"] * 3.0, roll=0.5, at=(0.35, 0.1 * st["slop"], 0))
        hoop = turned(p, yaw=-st["flow"] * 1.7, pitch=1.0 + st["flow"] * 2.2, at=(-0.2, 0, 0.2))
        both = np.maximum(skin(box(trunk, 1.35, 0.85, 0.95), 0.18), skin(donut(hoop, 1.55, 0.22), 0.10))
        rgb *= (1 - 0.8 * both)[:, None]
        drowned = (wet > 0.5)[:, None]  # amber in the dry, cyan where the water has it
        rgb += np.where(drowned, c["skin"], c["lamp"]) * (both * alive * (0.75 + 0.35 * st["kick"]))[:, None]

    # The skin of the water, a hard line, thicker as it's thrown about
    ease("sheen", 0.55 + 0.45 * drive, 2.0)
    line = skin(deep, 0.045 + 0.05 * drive + 0.16 * storm + 0.05 * st["kick"] * drive)
    rgb += c["skin"] * (line * alive * st["sheen"] * (0.55 + 0.45 * st["kick"] * drive))[:, None]
    if hit > 0.02:  # the crest breaks white
        rgb += c["paper"] * (skin(deep, 0.30) * hit * alive * 1.2)[:, None]
    rgb *= s.light

    # --- the hero: the paper boat and its drips. Everything makes way.
    rgb *= 1 - 0.45 * h.shine * (1 - hit) * (0.5 + 0.5 * (not wild))
    boats = []
    x, z = rim(st["boat"])
    top = (height - up[0] * x - up[2] * z) / (up[1] if abs(up[1]) > 0.25 else 0.25)
    y = float(np.clip(top, -1.25, 1.25))
    aground = abs(y) > 1.0  # there are only rails to sail on at the floor and the rafters
    if aground:
        st["boat"] += go * (0.25 if wild else 0.07)
    else:
        near = np.round(st["boat"])  # so between them it climbs a post
        st["boat"] += (near - st["boat"]) * (1 - np.exp(-beats / 0.8))
    want = np.array([x, y, z])
    st["last"] += (want - st["last"]) * (1 - np.exp(-beats / 0.35))
    boats.append(st["last"])
    if capsized:
        boats.append(-st["last"])
    if h.note and alive > 0.3:
        st["drips"] = st["drips"][-1:] + [[0.0, st["last"].astype(np.float32).copy(), 0.6 + 0.4 * h.level]]
    for drip in st["drips"]:
        drip[0] += beats
    st["drips"] = [d for d in st["drips"] if d[0] < 5]
    for age, at, loud in st["drips"]:
        far = np.sqrt(np.square(p - at).sum(axis=1))
        ring = skin(far - 0.35 - 0.85 * age, 0.13 + 0.04 * storm)
        tone = c["skin"] + (c["paper"] - c["skin"]) * np.exp(-age)
        rgb += tone * (ring * loud * (1 - age / 5) * 1.1 * s.hero_light)[:, None]
    for at in boats:
        off = np.abs(p - at.astype(np.float32))
        hull = np.clip(1.5 - np.maximum(off[:, 0], np.maximum(off[:, 1], off[:, 2])) / (0.27 + 0.10 * h.shine), 0, 1)
        hull = (hull > 0.5) * hull
        rgb *= (1 - 0.95 * (hull > 0))[:, None]
        rgb += c["paper"] * (hull * max(alive, 0.12) * (0.65 + 0.55 * h.shine) * s.hero_light)[:, None]
