"""A flat too small for two. The room is a box of butter-yellow light in one corner of the frame. Every four bars
another of its walls shoves in by a hand's width, the furniture gets pushed along the skirting, and the same light is
packed into less space, so it burns denser. The voice is whoever lives there: a cream block that jumps to a new spot
for each syllable and never has further to go than the walls allow.
The drop knocks a wall through: a lilac room of the same size unfolds from its side, and two people now shove the one
party wall back and forth, side by side, then upstairs and downstairs, then front and back. After every other drop they
each get a corner of their own, one growing as the other gives way.
"""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob

API = 1
SONG = {"title": "Little Space", "artist": "Feed Me/YOSIE", "bpm": 128.12, "seconds": 357}
SWATCHES = {"butter": "#ffb01c", "lilac": "#8a3cff", "cream": "#fff0c8", "timber": "#e04a08", "plaster": "#ffd9f2"}
KNOBS = {"voice": Knob(1.0, 0, 1.4), "rooms": Knob(1.0, 0.2, 1.4)}
SHOVE = (0.5, 0.30, 0.62, 0.38, 0.70, 0.45, 0.34, 0.66)  # where the party wall is pushed to, two beats each
SPOT = (0.55, 0.85, 0.30, 0.70, 0.95, 0.42)


def setup(cube):
    u = cube.xyz01.astype(np.float32)
    mid = np.minimum(u, 1 - u)
    along = np.stack([(np.delete(mid, a, 1) < 0.13).all(axis=1) for a in range(3)], 1)  # the four edges each way
    return {"hero": Hero("voice", 300, 1300), "score": Score(), "u": u, "along": along,
            "size": np.ones(3), "beats": 0.0, "step": 0, "thud": np.zeros(3), "home": 5, "wall": 0.5, "count": 0,
            "stuff": np.array([0.55, 0.80, 0.36]), "who": 0, "axis": 0, "spot": 0.5, "seen": np.zeros(2),
            "place": [(0, 0.5), (1, 0.5)], "hit": np.zeros(2)}


def block(gap, half, edge=0.012):
    return np.clip((half - np.abs(gap)) / edge + 0.5, 0, 1)


def seen_from(u, home):
    """Distance from the corner a room is built into, 0 to 1 each way."""
    flip = np.array([home >> 2 & 1, home >> 1 & 1, home & 1], bool)
    return np.where(flip, 1 - u, u)


def room(v, size):
    """How far inside a room every light is (its own light), and the marks its walls leave on the frame."""
    into = (size - v) / 0.015
    return np.clip(into.min(axis=1) + 0.5, 0, 1), np.clip(into + 0.5, 0, 1)


def render(f, rgb):
    st, k, c = f.state, f.knob, f.colour
    h, s = st["hero"], st["score"].follow(f, st["hero"])
    ear, u, along = s.ear, st["u"], st["along"]
    alive, tick = min(1.0, 3 * f.energy), 0.0 if f.freeze else f.dt / s.span
    if f.discontinuity:
        st.update(beats=0.0, step=0, count=0)
        st["size"][:], st["seen"][:], st["hit"][:] = 1.0, 0, 0
    if s.drop:
        st.update(beats=0.0, step=0, count=0, home=(5, 7, 4, 1)[s.drops % 4])
        st["hit"][:] = 1.0
    st["thud"] *= np.exp(-tick / 0.7)
    st["hit"] *= np.exp(-tick / 0.55)
    both = s.storm > 0.45 and s.drops > 0

    if ear.beat:
        st["count"] += 1
        st["hit"][st["count"] % 2] = 1.0
    if h.note:
        st["who"] = 1 - st["who"] if both else 0
        st["axis"] = (st["axis"] + 1) % 3
        st["spot"] = SPOT[(st["axis"] + int(6 * h.pitch) + st["count"]) % 6]
        st["place"][st["who"]] = (st["axis"], st["spot"])
        st["seen"][st["who"]] = 1.0
    singing = np.array([h.shine * (i == st["who"]) for i in range(2)])
    st["seen"] = np.maximum(st["seen"] * np.exp(-tick / 0.9), singing)
    quiet = 1 - 0.45 * h.shine

    if not both:
        # --- the room that keeps getting smaller ------------------------------------------------
        st["beats"] += tick
        step = int(st["beats"] // 16)
        if step != st["step"]:
            st["thud"][(step - 1) % 3] = 1.0
            st["step"] = step
        goal = np.array([max(0.26, 0.86 - 0.12 * ((step + 2 - a) // 3)) for a in range(3)])
        st["size"] += (goal - st["size"]) * (1 - np.exp(-tick / 0.22))
        size = st["size"] * (1 + 0.05 * st["thud"] * np.sin(9 * st["thud"]))
        v = seen_from(u, st["home"])
        body, each = room(v, size)
        packed = float(np.clip((0.86 - size.mean()) / 0.55, 0, 1))
        rgb += c["butter"] * (body * (0.15 + 0.45 * packed) * (0.75 + 0.35 * ear.thump) * quiet * k["rooms"] * alive)[:, None]
        # its three moving walls: hard bars where they cut the frame, and a skirting line back to the corner
        for a in range(3):
            others = each[:, (a + 1) % 3] * each[:, (a + 2) % 3]
            mark = block(v[:, a] - size[a], 0.028 + 0.05 * st["thud"][a]) * others
            rgb += c["butter"] * (mark * (0.95 + 0.6 * st["thud"][a]) * quiet * k["rooms"] * alive)[:, None]
            # furniture: pushed along by the wall, and left there
            here = st["stuff"][a] = min(0.55 + 0.12 * a, size[a] - 0.10)
            edge = along[:, a] * (np.delete(v, a, 1) < 0.13).all(axis=1)
            hop = 0.025 * st["hit"][a % 2]
            rgb += c["timber"] * (edge * block(v[:, a] - here - hop, 0.055) * (0.35 + 0.65 * st["hit"][a % 2]) * alive)[:, None]
        rgb *= s.light
        axis, spot = st["place"][0]
        edge = along[:, axis] * (np.delete(v, axis, 1) < 0.13).all(axis=1)
        me = edge * block(v[:, axis] - spot * size[axis], 0.07 + 0.05 * h.level)
        rgb *= (1 - me * min(1, st["seen"][0]))[:, None]
        rgb += c["cream"] * (me * st["seen"][0] ** 1.3 * 1.3 * k["voice"] * alive * s.hero_light)[:, None]
        return

    # --- two rooms ----------------------------------------------------------------------------------
    st["beats"], st["step"] = 0.0, 0
    st["size"][:] = 0.86
    scene = int(s.scene) % 4
    kind = (0, 1, 2, 3)[scene] if s.drops % 2 else (3, 1, 3, 0)[scene]
    goal = SHOVE[(int(st["count"]) // 2) % 8] if s.since > 4 else 0.5
    st["wall"] += (goal - st["wall"]) * (1 - np.exp(-tick / 0.16))
    w, open_ = st["wall"], float(np.clip(s.since / 0.9, 0, 1)) ** 0.6
    colours = (c["butter"], c["lilac"])
    if kind < 3:
        a = kind
        x = u[:, a] if s.drops % 2 else 1 - u[:, a]
        bars = along[:, a]
        b0 = bars * np.clip((w - x) / 0.012, 0, 1)
        b1 = bars * np.clip((x - w) / 0.012, 0, 1) * np.clip((w + (1.03 - w) * open_ - x) / 0.012, 0, 1)
        # the end wall of each room, lit by its own person's beat. The lilac one is hinged up into place.
        rise = u[:, (a + 1) % 3]
        end0 = (x < 0.05) * ~bars
        end1 = (x > 0.95) * ~bars * (rise < np.clip(s.since - 0.9, 0, 1) * 1.02)
        rgb += colours[0] * ((b0 * (0.42 + 0.3 * st["hit"][0]) + end0 * 0.85 * st["hit"][0] ** 1.5) * quiet * k["rooms"])[:, None]
        rgb += colours[1] * ((b1 * (0.50 + 0.2 * st["hit"][1]) + end1 * 0.68 * st["hit"][1] ** 1.5) * quiet * k["rooms"])[:, None]
        party = bars * block(x - w, 0.022 + 0.05 * np.exp(-s.since / 0.8))
        rgb += c["plaster"] * (party * 0.95 * quiet)[:, None]
    # each with a corner of their own, one breathing in as the other breathes out
    corner = (st["home"], st["home"] ^ 7)
    views = [seen_from(u, corner[i]) for i in range(2)]
    sizes = (w * 1.25, (1 - w) * 1.25 * open_)
    if kind == 3:
        for i in range(2):
            body, each = room(views[i], np.full(3, sizes[i]))
            rgb += colours[i] * (body * (0.5 + 0.4 * st["hit"][i]) * quiet * k["rooms"])[:, None]
            tip = sum(block(views[i][:, a] - sizes[i], 0.03) * each[:, (a + 1) % 3] * each[:, (a + 2) % 3] for a in range(3))
            rgb += c["plaster"] * (np.clip(tip, 0, 1) * 0.9 * quiet)[:, None]
    rgb *= alive * s.light
    # the two of them, singing across the party wall
    for i in range(2):
        axis, spot = st["place"][i]
        if kind < 3:
            v, axis = views[0] * 1.0, kind
            x = u[:, kind] if s.drops % 2 else 1 - u[:, kind]
            here = spot * w if i == 0 else 1 - spot * (1 - w)
            one = np.delete(u, kind, 1)
            turn = int(6 * spot) % 4
            edge = along[:, kind] * ((one[:, 0] > 0.5) == (turn & 1)) * ((one[:, 1] > 0.5) == (turn >> 1))
            gap = x - here
        else:
            v = views[i]
            edge = along[:, axis] * (np.delete(v, axis, 1) < 0.13).all(axis=1)
            gap = v[:, axis] - spot * sizes[i]
        me = edge * block(gap, 0.075 + 0.05 * h.level)
        rgb *= (1 - me * min(1, st["seen"][i]))[:, None]
        rgb += c["cream"] * (me * st["seen"][i] ** 1.3 * 1.3 * k["voice"] * alive * s.hero_light)[:, None]
