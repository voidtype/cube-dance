"""Peek-a-boo. Something bright is hiding in the cube, and black shutters cover every side.

Four ideas. The voice begs "show me", and each call swings one shutter open on its hinge: a sliver,
then a slot, then a half, then nearly all of a side, before it slams and starts again elsewhere.
A pair of eyes peeks from behind single edges, looks left and right, blinks and hides somewhere new;
they own the intro and, alone with the seams of light round the shutters, the breakdown.
The drop is the BOO: four walls fling open like a pinwheel, wider on every beat. Then the doors play:
sliding pairs, a revolving door, slats, and a light that ducks behind the opposite corner.
The second drop shows the other face of the panels, mint for pink, and the revolving door comes first.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball, inside

API = 1
SONG = {"title": "Show Me", "artist": "Zinc, Sneaky Sound System", "bpm": 123, "seconds": 313}
SWATCHES = {"lamp": "#ffc928", "blush": "#ff1f5a", "mint": "#10f0a8", "seam": "#4a16e8", "eye": "#fff2dc"}
KNOBS = {"peek": Knob(1.0, 0, 1.4), "doors": Knob(0.8, 0, 1.2)}
PADS = {"boo": Pad("fire", "lamp"), "show": Pad("hold", "eye")}
WIDER = (0.14, 0.30, 0.52, 0.85)
# Where the eyes hide next: a corner and the one beside it
HIDES = ((2, 6), (1, 5), (3, 7), (0, 2), (3, 2), (5, 7), (0, 4), (6, 7), (1, 3), (4, 6))
FACES = (5, 0, 3, 4, 1, 2)  # no shutter follows its neighbour


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1)
    sides = []
    for face in range(6):
        axis, sign = face // 2, 1 if face % 2 else -1
        idx = np.flatnonzero(p[:, axis] * sign > 0.9)
        sides.append((idx, [(p[idx, b] + 1) / 2 for b in range(3) if b != axis]))
    wall = np.where(np.abs(at.x) > np.abs(at.z), at.x > 0, 2 + (at.z > 0)).astype(int)
    swing = np.choose(wall, (at.z, -at.z, -at.x, at.x)) / 2 + 0.5  # from each wall's own hinge, going round
    return {"hero": Hero("voice", 300, 1250), "score": Score(), "at": at, "sides": sides,
            "wall": wall, "swing": swing, "slot": np.abs(swing - 0.5) * 2,
            "slat": np.minimum(4, (at.up * 5).astype(int)), "slaty": np.abs(at.up * 5 % 1 - 0.5) * 2,
            "peeks": [], "count": 0, "beat": 9.0, "quiet": 0.0, "boo": 99.0}


def bar(v, wide):
    """Hard-sided light from the hinge to the lip."""
    return np.clip((wide - v) * 40, 0, 1)


def eyes(f, rgb, st, power):
    """Two eyes on one edge. They open, look about, blink and are gone after eight beats."""
    q = st["quiet"]
    turn, b = int(q // 8), q % 8
    lid = np.clip(b * 4, 0, 1) * np.clip((7.4 - b) * 6, 0, 1)
    lid *= 1 - np.clip(1 - abs(b - 3.5) * 5, 0, 1)
    idx, v = f.cube.route(*HIDES[turn % len(HIDES)])
    look = 0.055 * np.clip(np.sin(b * np.pi / 2) * 4, -1, 1)
    for mid in (0.31, 0.69):
        white = np.clip((0.125 * lid - np.abs(v - mid)) * 60, 0, 1)
        pupil = np.clip((0.035 - np.abs(v - mid - look)) * 60, 0, 1)
        rgb[idx] += f.colour["eye"] * (white * (1 - pupil) * power)[:, None]
        rgb[idx] += f.colour["blush"] * (white * pupil * power * 0.35)[:, None]


def render(f, rgb):
    st, c = f.state, f.colour
    g, h = st["at"], st["hero"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(peeks=[], beat=9.0, boo=99.0)
    alive = min(1.0, 3 * f.energy)
    st["beat"] = 0.0 if ear.beat else st["beat"] + step
    st["quiet"] += step
    st["boo"] = 0.0 if s.drop or f.pad["boo"].pressed else st["boo"] + step
    p = min(1.0, st["beat"] / 0.28)
    p = p * p * (3 - 2 * p)
    n, boo = ear.beats, st["boo"]
    storm = float(np.clip((s.storm - 0.4) / 0.35, 0, 1))  # no doors until the first BOO
    pulse = np.exp(-st["beat"] / 0.7)
    second = s.drops >= 2
    front, back = (c["mint"], c["lamp"]) if second else (c["blush"], c["lamp"])

    # --- shut: seams of light leak round one shutter, further with the bass ---
    calm = 1 - storm
    if calm > 0.02 and boo > 5:
        idx, vs = st["sides"][FACES[(n // 4 if s.drive > 0.5 else int(st["quiet"] // 8)) % 6]]
        v = vs[n // 2 % 2 if s.drive > 0.5 else 0]
        if n // 1 % 2 and s.drive > 0.5:
            v = 1 - v
        leak = 0.045 + 0.10 * ear.rumble
        rgb[idx] += c["seam"] * (bar(v, leak) * calm * alive * (0.35 + 0.65 * pulse * s.drive))[:, None]
        if s.opened > 32 and s.drive > 0.5:  # the song fills up: the side across leaks too
            idx, vs = st["sides"][FACES[(n // 4) % 6] ^ 1]
            rgb[idx] += front * (bar(1 - vs[n // 2 % 2], leak) * calm * alive * pulse * 0.7)[:, None]

    # --- the drop and the doors ---
    if boo < 8:
        k = int(boo) % 4
        q = min(1.0, boo % 1 / 0.25)
        wide = (WIDER[k - 1] if k else 0.0) + (WIDER[k] - (WIDER[k - 1] if k else 0.0)) * q * (2 - q)
        wide = 0.10 + 0.72 * wide
        v = st["swing"] if boo < 4 else 1 - st["swing"]  # the second bar swings from the other hinge
        lit = bar(v, wide)
        lip = np.clip(1.5 - np.abs(v - wide) * 28, 0, 1)
        odd = (st["wall"] // 2 == int(boo) // 4 % 2)[:, None]
        rgb += np.where(odd, back, front) * (lit * 0.95)[:, None] + c["eye"] * (lip * 0.8)[:, None]
    elif storm > 0.02:
        part = ((1, 3, 0, 2) if second else (0, 1, 2, 3))[s.scene % 4]
        power = storm * alive * f.knob["doors"] * (0.8 + 0.5 * pulse)
        if part == 0:  # sliding pairs: two walls open from the middle, then the other two
            wide = WIDER[n % 4] * p
            mine = st["wall"] // 2 == n % 2
            lit = bar(st["slot"], wide) * mine
            lip = np.clip(1.5 - np.abs(st["slot"] - wide) * 16, 0, 1) * mine
            tone = front if n % 2 else back
        elif part == 1:  # a revolving door: an eighth of a turn, then it waits
            turn = (n + p) / 8 * (-1 if second else 1)
            v = (g.around - turn) * 2 % 1.0
            wide = 0.20 + 0.20 * (n % 4) / 3
            lit = bar(v, wide)
            lip = np.clip(1.5 - np.minimum(np.abs(v - wide), np.minimum(v, 1 - v)) * 45, 0, 1)
            tone = np.where(((g.around - turn) % 1.0 < 0.5)[:, None], front, back)
        elif part == 2:  # slats: every other one flips edge on, then the rest
            mine = (st["slat"] + n) % 2 == 0
            lit = bar(st["slaty"], 0.8 * p) * mine + bar(st["slaty"], 0.8 * (1 - p)) * ~mine
            lip = np.zeros(g.n)
            side = np.where(g.x + g.z > 0, 1, -1) * (1 if n // 4 % 2 else -1) > 0
            lit = lit * side
            tone = np.where((st["slat"] % 2 == 0)[:, None], front, back)
        else:  # the lamp ducks behind the opposite corner, and grows each time it's found
            spot = f.cube.corner_xyz[(1, 6, 3, 4)[n % 4]]
            d = ball(f.cube.xyz - spot, (0.7 + 0.32 * (n % 4)) * p)
            lit, lip = inside(d), np.clip(1.5 - np.abs(d) * 20, 0, 1)
            tone = front if n // 4 % 2 else back
        rgb += tone * (lit * power * 0.9)[:, None]
        rgb += c["eye"] * (lip * power * 0.55)[:, None]

    hush = np.clip(s.calm / 6, 0, 1)
    rgb *= (1 - (0.6 - 0.35 * storm if boo > 8 else 0.15) * h.shine) * s.light

    # --- the eyes, on their own when nothing else is going on ---
    shy = alive * np.clip(1 - 1.6 * storm, 0, 1) * (1 - 0.6 * h.shine * (1 - hush))
    if shy > 0.02 and boo > 8:
        eyes(f, rgb, st, shy * s.light)

    # --- "show me": the voice swings a shutter ---
    if (h.note and (not st["peeks"] or st["peeks"][-1][0] > 0.45)) or f.pad["show"].pressed:
        st["peeks"] = st["peeks"][-2:] + [[0.0, st["count"], 0.0, 0.0]]
        st["count"] += 1
    stage = 0.0 if boo < 4 else 1.0  # the BOO has the cube to itself for a bar
    for one in st["peeks"]:
        one[0] += step
        newest = one is st["peeks"][-1]
        held = newest and (h.on and one[0] < 3 or one[0] < 0.4 or f.pad["show"].held)
        one[2] += ((1.0 if held else 0.0) - one[2]) * (1 - np.exp(-step / (0.09 if held else 0.16)))
        if one[2] < 0.02:
            continue
        k = one[1]
        idx, vs = st["sides"][FACES[k % 6]]
        v = vs[k // 2 % 2]
        v = 1 - v if k % 2 else v
        wide = WIDER[k % 4] * one[2] * f.size
        power = stage * f.knob["peek"] * s.hero_light * alive * (0.55 + 0.45 * h.level)
        lip = np.clip(1.5 - np.abs(v - wide) * 22, 0, 1)
        tone = c["lamp"] * 0.95 if not second or k % 2 else c["mint"]
        rgb[idx] *= (1 - 0.9 * one[2] * stage)  # the shutter hides whatever else is on its side
        rgb[idx] += tone * (bar(v, wide) * power)[:, None] + c["eye"] * (lip * power * 0.9)[:, None]
    st["peeks"] = [o for o in st["peeks"] if o[2] > 0.02 or o[0] < 0.5]
    f.light("boo", c["lamp"], 0.3 + 0.7 * pulse)
