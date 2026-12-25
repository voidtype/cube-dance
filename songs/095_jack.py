"""A clockwork jack-in-the-box. Four ideas:
CRANK - a brass handle ratchets round one side of the cube, a notch for each hat. The intro is only that.
LID - a tilting sheet, hinged at the back, that rattles harder and harder and leaks light at its lip.
SPRING - turquoise coils climb the frame, with real weight: the kick squashes them, the bass throws them.
JACK - the hero, a big two-colour harlequin head on the spring, hopping to a new corner on bass notes and snares.
The breakdown lets the head off its spring, to drift like a balloon while the crank slowly winds back.
First drop: the lid flies over and Jack shoots up. Later he's stuffed back and pops again, then the box is
kicked onto its side and its head. Second drop: two boxes face to face, and two Jacks
hopping opposite ways round, who butt heads each time they meet.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Breach - Jack (Hoax Rework)", "artist": "", "bpm": 174, "seconds": 218}
SWATCHES = {"tin": "#D00818", "spring": "#00B8B0", "brass": "#FF9808", "motley": "#FF1070", "ivory": "#FFE8B0"}

# The posts in the order Jack hops round them, as (v, w)
RIM = np.array([(1, -1), (1, 1), (-1, 1), (-1, -1)], np.float32)


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1).astype(np.float32)
    views = []
    # out of the box, away from the hinge, sideways: standing, on its side, on its head, on the other side
    for u, v, w in ((p[:, 1], p[:, 2], p[:, 0]), (p[:, 0], p[:, 2], p[:, 1]),
                    (-p[:, 1], p[:, 2], p[:, 0]), (-p[:, 0], p[:, 2], p[:, 1])):
        views.append((u, v, w, np.arctan2(w, v) / (2 * np.pi) % 1.0))
    # Distance round the crank's face, 0-1, evenly along its four edges
    y, z = p[:, 1], p[:, 2]
    big = np.maximum(np.maximum(np.abs(y), np.abs(z)), 1e-3)
    y, z = y / big, z / big
    lap = np.where(y > 0.999, 1 + z, np.where(z > 0.999, 3 - y, np.where(y < -0.999, 5 - z, 7 + y))) / 8 % 1.0
    return {"hero": Hero("bass", 55, 260), "score": Score(), "views": views, "lap": lap,
            "face": p[:, 0] > 0.88, "crank": 0.0, "goal": 0.0, "jolt": 0.0, "air": 0.0, "drift": 0.0,
            "h": np.zeros(2), "v": np.zeros(2), "post": 0.0, "to": 0, "lid": 0.0, "bell": 0.0, "hop": 0.0, "wait": 9.0}


def head(view, h, post, size):
    """Jack: a block of motley, cut into diamonds by two hard diagonals."""
    u, v, w, _ = view
    k = int(np.floor(post)) % 4
    c = RIM[k] + (RIM[(k + 1) % 4] - RIM[k]) * (post % 1)
    du, dv, dw = u - (2 * h - 1), v - c[0], w - c[1]
    # An octahedron, so its tips run out along the edges like a jester's hat
    body = np.abs(du) + np.abs(dv) + np.abs(dw) < size
    return body, (du + dv * c[0] + dw * c[1]) * 1.9 % 1.0 < 0.5


def render(f, rgb):
    st, col = f.state, f.colour
    hero = st["hero"]
    s = st["score"].follow(f, hero)
    ear, beats = s.ear, min(f.dt / s.span, 0.25)
    if f.discontinuity:
        st["h"][:] = st["v"][:] = 0.0
        st["jolt"] = 0.0
    out = s.storm > 0.5
    floating = not out and s.calm > 3 and s.opened > 8
    two = out and s.drops > 1 and s.scene % 3 != 1
    act = s.scene % 4 if out else 0
    first = 0 if not out else (0, 0, 1, 2)[act]
    if two:
        first = 1 if s.scene % 2 == 0 else 0
    # -- The clockwork. Hats turn the crank a notch; left alone it runs down slowly
    rise = ear.air > 0.45 and st["air"] <= 0.45
    st["air"] = ear.air
    st["wait"] += beats
    if (rise or ear.beat) and st["wait"] > 0.2:
        st["goal"] += 1 / 16
        st["wait"] = 0.0
    st["goal"] += beats / (32 if floating else 96)
    st["crank"] += (st["goal"] - st["crank"]) * (1 - np.exp(-beats / 0.07))
    st["jolt"] *= np.exp(-beats / 0.3)
    wound = min(1.0, s.opened / 80) if not s.drops else 0.8
    if ear.snap or ear.kick and s.opened > 32:
        st["jolt"] = 1.0
    st["bell"] = 1.0 if ear.snap else st["bell"] * np.exp(-beats / 0.45)
    # -- The spring: a real weight on a real spring, in beats
    stuffed = out and act == 1 and s.since % 8 > 6.4
    rest = 0.22 if stuffed else 0.84 if out else 0.1
    if s.drop:
        st["h"][:], st["v"][:] = 0.0, 5.0
    for j in range(2):
        push = 0.0
        if out and not stuffed:
            push = (1.5 if hero.note else 0.0) - (1.7 if ear.kick else 0.0)
            push *= 1 if j == 0 else -1  # the second Jack answers the first
        st["v"][j] += push
        for _ in range(3):
            st["v"][j] += (-32 * (st["h"][j] - rest) - 4.2 * st["v"][j]) * beats / 3
            st["h"][j] += st["v"][j] * beats / 3
        st["h"][j] = np.clip(st["h"][j], 0.02, 1.04)
    st["hop"] += beats
    if (hero.note or ear.snap) and out and s.since > 1.5 and st["hop"] > 0.8:
        st["to"] += 1
        st["hop"] = 0.0
    st["post"] += (st["to"] - st["post"]) * (1 - np.exp(-beats / 0.14))
    # The lid: rattles shut, flies right over when he's out
    shut = stuffed or not out
    goal = (0.32 * wound * st["jolt"] if not floating else 0.0) if shut else 1.95
    st["lid"] += (goal - st["lid"]) * (1 - np.exp(-beats / (0.06 if shut else 0.25)))

    # -- Boxes and springs
    rim = -0.55 if out else 0.38
    for j in range(2 if two else 1):
        view = st["views"][(first + 2 * j) % 4]
        u, v, w, turn = view
        h = st["h"][j] * (0.56 if two else 1.0)
        if out:
            squash = rim - 0.22 * ear.thump
            floor = u < -0.93
            if two:  # only the side of the box behind this Jack
                floor &= (turn * 4 + 0.5 - (st["to"] if j == 0 else -st["to"])) % 4 < 1
            rgb[floor] += col["tin"] * 0.5
            rgb[np.abs(u - squash) < 0.07] += col["tin"]
            coil = (u > squash) & (u < 2 * h - 1)
            phase = (u + 1) / max(2 * h, 0.2) * (3 if two else 5) + turn - 0.5 * s.since % 1.0
            rgb[coil & (phase % 1.0 < 0.32)] += col["spring"] * (0.38 + 0.4 * ear.thump)
        elif not floating and s.opened > 16:
            # The box is built edge by edge through the intro
            built = min(4, 1 + (s.opened - 16) // 12) if not s.drops else 4
            side = (turn * 4).astype(int)
            rgb[(u < -0.93) & (side < built)] += col["tin"] * 0.5
            leak = (u > rim) & (u < rim + np.tan(st["lid"]) * (v + 1)) & (v > -0.8)
            rgb[leak] += col["motley"] * 0.9
        if not floating and (out or s.opened > 32):
            a = st["lid"]
            deep = (v + 1) * np.cos(a) + (u - rim) * np.sin(a)
            sheet = np.abs((u - rim) * np.cos(a) - (v + 1) * np.sin(a)) < 0.075
            if not out or s.since < 4 or act == 1:
                rgb[sheet & (deep > -0.05)] += col["ivory"] * (0.55 + 0.45 * st["jolt"])

    # -- The crank: one brass handle, the notches it has just passed, and its opposite weight
    if not out or act == 1:
        behind = (st["crank"] - st["lap"]) % 1.0
        near = np.minimum(behind, 1 - behind)
        rgb[st["face"] & (near < 0.034)] += col["brass"] * 1.0
        notch = (st["lap"] * 16 % 1.0 < 0.3) & (behind < 0.32)
        rgb[st["face"] & notch] += col["brass"] * 0.32
        if s.opened > 8:
            rgb[st["face"] & (np.abs(near - 0.5) < 0.012)] += col["ivory"] * 0.6
    np.minimum(rgb, 1.0, out=rgb)
    rgb *= s.light

    # -- Jack himself, on top of it all
    if out:
        for j in range(2 if two else 1):
            view = st["views"][(first + 2 * j) % 4]
            h = st["h"][j] * (0.52 if two else 1.0)
            size = (0.74 if two else 0.95) + 0.25 * hero.level
            if two:
                size *= 1.0 + 0.2 * j * ear.thump
            body, pied = head(view, h, st["post"] if j == 0 else -st["post"], size)
            glow = 0.7 + 0.3 * hero.level
            a, b = ("motley", "brass") if j == 0 else ("ivory", "tin")
            rgb[body & pied] = col[a] * glow
            rgb[body & ~pied] = col[b] * glow
        if st["bell"] > 0.05:  # bells on the snare, at the far end from his face
            u, v, w, _ = st["views"][first]
            c = RIM[(st["to"] + 2) % 4]
            rgb[(np.abs(u - 0.98) < 0.2) & (np.abs(v - c[0]) + np.abs(w - c[1]) < 0.55)] += col["ivory"] * st["bell"]
    elif floating:
        st["drift"] += beats / 12
        d = st["drift"]
        view = st["views"][0]
        body, pied = head(view, 0.72 + 0.26 * np.sin(d * 2.1), d, 0.7 + 0.15 * hero.level)
        rgb[body & pied] = col["motley"] * (0.5 + 0.4 * hero.level) * s.hero_light
        rgb[body & ~pied] = col["spring"] * 0.45 * s.hero_light
        # the slack spring sways far below him
        u, v, w, turn = view
        slack = (u < -0.2 + 0.3 * np.sin(d * 2.1)) & (((u + 1) * 3 + turn - d * 0.7) % 1.0 < 0.16)
        rgb[slack] += col["spring"] * 0.4 * s.light
    np.clip(rgb, 0, 1, out=rgb)
