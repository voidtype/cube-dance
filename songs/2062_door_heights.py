"""Heights pencilled on a kitchen door. One front post is the door frame, chalky yellow, with a small blue
child in front of it who hops at every sung note. Each phrase rules a new line a bit higher and the old
lines stay, faint, taking turns to answer the kick. In the breakdown the door itself swings on that post:
a sheet of hall light that only shows where it cuts the frame. At the drop the child outgrows the house.
The mark shoots off the top of the post, has to bend along the ceiling both ways and comes down the other
posts, dragging a tape measure behind it. Later it grows a step a beat, and then a second child, in peach,
grows up from the opposite corner and the two race.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Child", "artist": "George FitzGerald", "bpm": 123.0, "seconds": 396}
SWATCHES = {"chalk": "#ffd24a", "pencil": "#c98a2c", "child": "#3f8cff", "pale": "#cfe4ff", "peach": "#ff7a4a",
            "hall": "#5a62c8"}
REACH = (3.7, 2.1, 3.0, 1.5)  # how far the tape shoots, in edges, bar by bar


def growth(cube, sx, sz):
    """Edges travelled from the foot of one post: up it, both ways round the ceiling, down the others."""
    x, _, z = (cube.xyz / 1.35).T
    y = cube.xyz01[:, 1]
    a, b = (1 - x * sx) / 2, (1 - z * sz) / 2
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    over = np.where(lo < 0.2, hi, 1 + lo)
    u = np.where(y > 0.86, 0.9 + over, 0.9 + np.round(a) + np.round(b) + 1 - y)
    home = hi < 0.2
    u = np.where(home, y, u)
    floor = (y < 0.14) & ~cube.corners
    return np.where(floor, 9.0, u).astype(np.float32), home, a, b, hi


def setup(cube):
    u, home, a, b, hi = growth(cube, 1, 1)
    u2 = growth(cube, -1, -1)[0]
    turn = np.arctan2(b - 0.066, a - 0.066) / (2 * np.pi) % 1.0  # round the door post, for ruling a line
    return {"hero": Hero("voice", 330, 1000), "score": Score(), "u": u, "u2": u2, "home": home, "a": a, "b": b,
            "far": hi > 0.2, "rim": home & (hi < 0.035), "turn": turn, "y": cube.xyz01[:, 1],
            "fine": (u * 12 % 1 < 0.45) & (u < 8), "bold": (u * 3 % 1 < 0.16) & (u < 8),
            "fine2": (u2 * 12 % 1 < 0.45) & (u2 < 8), "bold2": (u2 * 3 % 1 < 0.16) & (u2 < 8),
            "marks": [[0.20, 9.0]], "count": 0, "turnof": 0, "hop": 0.0, "speed": 0.0, "stand": 0.24,
            "head": 0.2, "head2": 0.2, "rules": [], "door": 0.0, "thump": 0.0, "step": 0.0}


def bar(d, half):
    """A band with hard sides."""
    return np.clip((half - np.abs(d)) * 60 + 0.5, 0, 1)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    u, y, home = st["u"], st["y"], st["home"]
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["rules"].clear()
        st.update(marks=[[0.20, 9.0]], count=0, hop=0.0, speed=0.0, stand=0.24, head=0.2, head2=0.2)
    st["thump"] = 1.0 if ear.beat else st["thump"] * np.exp(-beats / 0.35)
    thump = st["thump"]
    big = min(1.0, s.storm * 1.6) if s.drops else 0.0
    big = 0.0 if big < 0.5 else (big - 0.5) * 2
    small = 1 - big

    # The child hops at each note, a little on the beat, and falls back
    if h.note:
        st["speed"] = 0.75 + 0.5 * h.level
    elif ear.beat and st["hop"] < 0.02:
        st["speed"] = 0.38
    st["speed"] -= 2.6 * beats
    st["hop"] = max(0.0, st["hop"] + st["speed"] * beats)
    if st["hop"] == 0.0:
        st["speed"] = max(0.0, st["speed"])

    # A line is ruled every two bars, always a bit higher, until the post is full
    if ear.beat and s.drive > 0.4:
        st["count"] += 1
        st["turnof"] += 1
        if st["count"] % 8 == 0 and small > 0.5:
            top = st["marks"][-1][0]
            if top > 0.88:
                st["marks"] = [[0.20, 9.0]]
            else:
                st["marks"].append([top + 0.085 + 0.02 * (st["count"] % 3), 0.0])
    marks = st["marks"]
    for m in marks:
        m[1] += beats
    st["stand"] += (marks[-1][0] + 0.05 - st["stand"]) * (1 - np.exp(-beats / 0.8))

    # --- the door post ---
    if small > 0.01:
        rgb += c["pencil"] * (st["rim"] * (0.34 + 0.22 * thump * s.drive) * alive * small)[:, None]
        for i, (at, age) in enumerate(marks):
            drawn = home & (st["turn"] < age / 1.5)
            turn = (i == st["turnof"] % len(marks)) * thump * s.drive
            glow = 0.30 + 0.85 * turn + 0.9 * np.exp(-age / 2.5)
            rgb += c["chalk"] * (bar(y - at, 0.016) * drawn * glow * alive * small)[:, None]

    # --- the breakdown: the door swings on that post, a sheet of light from the hall ---
    rest = (1 - s.drive) * np.clip((s.calm - 2) / 6, 0, 1) * small
    if rest > 0.01:
        st["door"] += beats / 32
        way = np.pi / 4 * (1 - 0.92 * np.cos(2 * np.pi * st["door"]))
        off = st["b"] * np.cos(way) - st["a"] * np.sin(way)
        sheet = np.clip(1.5 - np.abs(off) / 0.045, 0, 1) * st["far"]
        rgb += np.outer(sheet * rest * alive * (0.75 + 0.45 * ear.air), c["hall"])
    else:
        st["door"] = 0.0

    # --- the drop: the tape measure ---
    heads = []
    if s.drop:
        st["head"] = st["head2"] = 0.2
        st["rules"].clear()
    if big > 0:
        part = (s.scene + (2 if s.drops % 2 == 0 else 0)) % 4
        bars, inbar = int(s.since // 4), s.since % 4
        if part == 1:  # a step taller every beat, and back to the floor after four bars
            goal, pace = 0.25 + (int(s.since) % 16) * 0.235, 0.10
        else:  # it snaps out, hangs there, and reels back in for the last beat
            goal, pace = REACH[bars % 4] if inbar < 3 else 0.7, 0.42
        st["head"] += (goal - st["head"]) * (1 - np.exp(-beats / pace))
        goal2 = REACH[(bars + 2) % 4] if 2 <= (s.since + 1) % 4 else 0.6
        st["head2"] += (goal2 - st["head2"]) * (1 - np.exp(-beats / 0.42))
        heads = [(u, st["fine"], st["bold"], st["head"], "child", "chalk")]
        if part in (2, 3):
            heads.append((st["u2"], st["fine2"], st["bold2"], st["head2"], "peach", "chalk"))
        beat = s.since % 1.0
        for way, fine, bold, head, _, tone in heads:
            out = way < head
            wave = np.clip(1 - np.abs(way - 4 * beat) / 0.45, 0, 1)  # each kick runs out along the tape
            rgb += np.outer(out * (fine * (0.32 + 0.6 * wave) + bold * (0.45 + 0.75 * wave)) * big * alive, c[tone])

    for rule in st["rules"]:
        rule[1] += beats
    st["rules"] = [r for r in st["rules"] if r[1] < 4]
    rgb *= (1 - 0.35 * h.shine) * s.light

    # --- the hero: the child, or the mark at the end of the tape ---
    lit = alive * s.hero_light
    if small > 0.01:
        at = min(0.95, st["stand"] + 0.42 * st["hop"])
        block = home * bar(y - at, 0.05)
        rgb *= (1 - 0.9 * block * small)[:, None]
        rgb += np.outer(block * lit * small * (0.55 + 0.6 * h.shine), c["child"])
        rgb += np.outer(home * bar(y - at, 0.016) * lit * small * h.shine, c["pale"])
    if heads:
        if h.note:
            st["rules"] = st["rules"][-5:] + [[heads[0][3], 0.0]]
        for at, age in st["rules"]:
            rgb += np.outer(bar(u - at, 0.035) * lit * big * 0.8 * np.exp(-age / 1.4), c["child"])
        for way, _, _, head, tone, _ in heads:
            block = bar(way - head + 0.05, 0.11 + 0.05 * h.shine)
            rgb *= (1 - 0.9 * block * big)[:, None]
            rgb += np.outer(block * lit * big * (0.85 + 0.4 * h.shine), c[tone])
            rgb += np.outer(bar(way - head, 0.03) * lit * big, c["pale"])
