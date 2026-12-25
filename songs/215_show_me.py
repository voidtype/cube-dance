"""Peek-a-boo. Something bright is hiding in the cube, and black shutters cover every side.

Four ideas. The voice begs "show me", and each call swings one shutter open on its hinge: a sliver,
then a slot, then a half, then nearly all of a side, before it slams and starts again elsewhere.
A pair of eyes peeks from behind single edges, looks left and right, blinks and hides somewhere new;
a twin pair does the same on the edge right across.
They own the intro. In the breakdown a second pair, mint-eyed, watches from the far side of the dark,
the voice turns pink, and one thin violet sheet goes slowly round the frame, looking for them.
The drop is the BOO: four walls fling open like a pinwheel and the lamp behind them jumps from corner to
corner, cream where it hits a door. Then the doors play: sliding pairs, a revolving door, slats, a lamp cut
by a turning sheet, and the eyes break cover and run for it along the frame, doors at their heels.
The second drop is mint for pink and rolls up and down instead of swinging, blushing where lamp meets door.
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
CHORUS = (0.28, 0.42, 0.58, 0.82)  # the shutters are bolder once the drop has been
BOO = (0.70, 0.26, 0.44, 0.60)  # flung open, slammed, and wider again
TOUR = (0, 1, 3, 2, 6, 7, 5, 4, 0)  # the way the eyes run, eight edges and home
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
    parts = [cube.route(a, b) for a, b in zip(TOUR, TOUR[1:])]
    tour = np.concatenate([i for i, _ in parts]), np.concatenate([k + v for k, (_, v) in enumerate(parts)])
    return {"tour": tour, "hero": Hero("voice", 300, 1250), "score": Score(), "at": at, "sides": sides,
            "wall": wall, "swing": swing, "slot": np.abs(swing - 0.5) * 2,
            "slat": np.minimum(4, (at.up * 5).astype(int)), "slaty": np.abs(at.up * 5 % 1 - 0.5) * 2,
            "post": np.minimum(np.abs(at.x), np.abs(at.z)) > 0.72, "peeks": [], "count": 0, "beat": 9.0, "quiet": 0.0, "boo": 99.0}


def bar(v, wide):
    """Hard-sided light from the hinge to the lip."""
    return np.clip((wide - v) * 40, 0, 1)


def lamp(f, k, r):
    """The light behind the doors, in metres from its skin. It's always in the opposite corner."""
    return ball(f.cube.xyz - f.cube.corner_xyz[(1, 6, 3, 4)[k % 4]], r)


def paint(where_door, where_lamp, door, light, cross):
    """Doors in their own colour, the lamp in its own, and a third where they meet."""
    both = where_door * where_lamp
    return (door * (where_door - both)[:, None] + light * (where_lamp - both)[:, None] + cross * both[:, None])


def runaways(f, st, go, way, front, back):
    """Four pairs of eyes running round the frame, each with a hard-cut door behind it."""
    idx, u = st["tour"]
    behind = (go - u) * way % 4  # edges behind a leader; two colours take turns
    v = behind % 2
    eye = np.minimum(np.abs(v - 0.13), np.abs(v - 0.43))
    white = np.clip((0.115 - eye) * 60, 0, 1)
    pupil = np.clip((0.034 - eye) * 60, 0, 1)
    door = np.clip((v - 0.72) * 40, 0, 1) * np.clip((1.20 - v) * 40, 0, 1)
    out = np.zeros((f.cube.n, 3))
    out[idx] = np.where((behind < 2)[:, None], front, back) * door[:, None]
    out[idx] += f.colour["eye"] * (white * (1 - pupil))[:, None] + f.colour["blush"] * (white * pupil * 0.4)[:, None]
    return out


def eyes(f, rgb, st, power, late=0, iris="blush", across=False):
    """Two eyes on one edge. They open, look about, blink and are gone after eight beats."""
    q = st["quiet"] + late
    turn, b = int(q // 8), q % 8
    lid = np.clip(b * 4, 0, 1) * np.clip((7.4 - b) * 6, 0, 1)
    lid *= 1 - np.clip(1 - abs(b - 3.5) * 5, 0, 1)
    a, b2 = HIDES[turn % len(HIDES)]
    idx, v = f.cube.route(7 - a, 7 - b2) if across else f.cube.route(a, b2)
    look = 0.055 * np.clip(np.sin(b * np.pi / 2) * 4, -1, 1)
    for mid in (0.31, 0.69):
        white = np.clip((0.125 * lid - np.abs(v - mid)) * 60, 0, 1)
        pupil = np.clip((0.035 - np.abs(v - mid - look)) * 60, 0, 1)
        rgb[idx] += f.colour["eye"] * (white * (1 - pupil) * power)[:, None]
        rgb[idx] += f.colour[iris] * (white * pupil * power * 0.35)[:, None]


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
        leak = 0.14 + 0.10 * ear.rumble  # wide enough to fill a post
        rgb[idx] += c["seam"] * (bar(v, leak) * calm * alive * (0.5 + 0.5 * pulse * s.drive))[:, None]
        if s.opened > 32 and s.drive > 0.5:  # the song fills up: the side across leaks too
            idx, vs = st["sides"][FACES[(n // 4) % 6] ^ 1]
            rgb[idx] += front * (bar(1 - vs[n // 2 % 2], leak) * calm * alive * pulse * 0.7)[:, None]

    # --- the drop and the doors ---
    cross = c["blush"] if second else c["eye"]
    if boo < 8:
        k = int(boo)
        q = min(1.0, boo % 1 / 0.16)
        was = BOO[(k - 1) % 4] if k else 0.0
        wide = was + (BOO[k % 4] + (0.10 if second and k == 0 else 0.0) - was) * q * (2 - q)
        odd = st["wall"] // 2 == k // 4 % 2
        if second:  # roller shutters: two walls fall while the other two rise, and change over
            v = np.where((st["wall"] // 2 + k // 2) % 2 == 0, g.up, 1 - g.up)
        else:  # the pinwheel, from the other hinge in the second bar
            v = st["swing"] if k < 4 else 1 - st["swing"]
        lit, lip = bar(v, wide), np.clip(1.5 - np.abs(v - wide) * 28, 0, 1)
        near = inside(lamp(f, k, (1.45 if k % 4 == 0 else 1.1) * q))
        rgb += paint(lit, near, np.where(odd[:, None], back, front), back, cross) * (0.8 + 0.25 * pulse)
        rgb += c["eye"] * (lip * 0.8)[:, None]
    elif storm > 0.02:
        order = (3, 4, 1, 0, 4, 2, 3) if second else (0, 1, 2, 3, 4, 1, 3)
        part = order[s.scene % len(order)]
        late = second or s.scene > 3  # the same doors come back doubled
        power = storm * alive * f.knob["doors"] * (0.8 + 0.5 * pulse)
        lip = np.zeros(g.n)
        if part == 0:  # sliding pairs: two walls open from the middle while the other two close to their posts
            mine = st["wall"] // 2 == n % 2
            wide = CHORUS[n % 4] * p
            left = 0.26 + 0.24 * (1 - p)  # shut, they still fill their posts
            slot = st["slot"]
            lit = np.where(mine, bar(slot, wide), bar(1 - slot, left))
            lip = np.clip(1.5 - np.abs(slot - wide) * 16, 0, 1) * mine
            out = np.where((mine == (n % 2 == 1))[:, None], front, back) * lit[:, None]
            # and the two posts they shut against, corner to corner, solid
            out[st["post"] & ((g.x * g.z > 0) == (n % 2 == 0))] = back if n % 2 else front
        elif part == 1:  # a revolving door: an eighth of a turn, then it waits
            turn = (n + p) / 8 * (-1 if second else 1)
            v = (g.around - turn) * 2 % 1.0
            wide = 0.30 + 0.16 * (n % 4) / 3
            lip = np.clip(1.5 - np.minimum(np.abs(v - wide), np.minimum(v, 1 - v)) * 45, 0, 1)
            out = np.where(((g.around - turn) % 1.0 < 0.5)[:, None], front, back) * bar(v, wide)[:, None]
            if late:  # and a band that rides up and down through it
                band = inside(np.abs(g.y - (-0.75, -0.25, 0.25, 0.75, 0.25, -0.25)[n % 6]) - 0.13 * p)
                out = paint(bar(v, wide), band, out, c["seam"], c["eye"])
        elif part == 2:  # slats: every other one flips edge on, then the rest
            mine = (st["slat"] + n) % 2 == 0
            lit = bar(st["slaty"], 0.65 * p) * mine + bar(st["slaty"], 0.65 * (1 - p)) * ~mine
            side = (g.x + g.z > 0) == (n // 4 % 2 == 1)
            tone = np.where((st["slat"] % 2 == 0)[:, None], front, back)
            if late:  # the other half flips against it
                flip = bar(st["slaty"], 0.4 * p) * ~mine + bar(st["slaty"], 0.4 * (1 - p)) * mine
                out = np.where(side[:, None], tone, c["seam"]) * np.where(side, lit, flip)[:, None]
            else:
                out = tone * (lit * side)[:, None]
            hinge = 1 if n // 4 % 2 else -1  # the post they hang from, solid, in the middle of the other half
            out[(g.x * hinge < -0.72) & (g.z * hinge < -0.72)] = c["seam"]
        elif part == 3:  # the lamp ducks behind the opposite corner, and a sheet turns through its light
            d = lamp(f, n, (1.0 + 0.28 * (n % 4)) * p)
            a = (n + p) * np.pi / 8 * (-1 if second else 1)
            sheet = np.abs(g.x * np.cos(a) + g.z * np.sin(a)) - (0.20 if late else 0.18)
            out = paint(inside(sheet), inside(d), front, back, cross)
            lip = np.clip(1.5 - np.abs(d) * 20, 0, 1)
        else:  # the eyes break cover, half an edge a beat, a whole one after the second drop
            way = -1.0 if s.scene % 2 else 1.0
            out = runaways(f, st, (n + p) * way * (1.0 if second else 0.5) % 8, way, front, back)
        rgb += out * (power * 0.95)
        rgb += c["eye"] * (lip * power * 0.55)[:, None]

    hush = np.clip(s.calm / 6, 0, 1)
    rgb *= (1 - (0.6 - 0.35 * storm if boo > 8 else 0.15) * h.shine) * s.light

    # --- the breakdown: something is looking for them, a full turn in 32 beats ---
    search = float(np.clip(s.calm / 4 - 0.5, 0, 1)) * calm if s.drops else 0.0
    if search > 0.02 and boo > 8:
        a = st["quiet"] * np.pi / 16
        sheet = inside(np.abs(g.x * np.cos(a) + g.z * np.sin(a)) - 0.045 - 0.05 * ear.rumble)
        rgb += c["seam"] * (sheet * search * alive * s.light)[:, None]

    # --- the eyes, on their own when nothing else is going on ---
    shy = alive * np.clip(1 - 1.6 * storm, 0, 1) * (1 - 0.6 * h.shine * (1 - hush))
    if shy > 0.02 and boo > 8:
        eyes(f, rgb, st, shy * s.light)
        if search > 0.5:  # someone else has been watching, from another edge and out of step
            eyes(f, rgb, st, shy * s.light * 0.8, 44.0, "mint")
        else:  # and a pair on the edge right across, so every side of the crowd is being looked at
            eyes(f, rgb, st, shy * s.light, across=True)

    # --- "show me": the voice swings a shutter ---
    if (h.note and not f.pad["show"].held and (not st["peeks"] or st["peeks"][-1][0] > 0.45)) or f.pad["show"].pressed:
        st["peeks"] = st["peeks"][-2:] + [[0.0, st["count"], 0.0, f.pad["show"].pressed]]
        st["count"] += 1
    stage = 0.0 if boo < 4 or s.togo < 1 else 1.0  # shut just before the BOO, which has a bar to itself
    for one in st["peeks"]:
        one[0] += step
        newest = one is st["peeks"][-1]
        held = newest and (h.on and one[0] < 3 or one[0] < 0.4 or f.pad["show"].held)
        one[2] += ((1.0 if held else 0.0) - one[2]) * (1 - np.exp(-step / (0.09 if held else 0.16)))
        if one[2] < 0.02:
            continue
        k, mine = one[1], one[3]  # one the pad opened shows through everything, even the dark before a BOO
        there = 1.0 if mine else stage
        idx, vs = st["sides"][FACES[k % 6]]
        v = vs[k // 2 % 2]
        v = 1 - v if k % 2 else v
        wide = WIDER[k % 4] + (CHORUS[k % 4] - WIDER[k % 4]) * storm
        wide *= one[2] * f.size * (0.7 + 0.3 * h.level if newest else 1.0)  # the gap trembles with the voice
        if mine:
            wide = max(wide, 0.6 * one[2])
            power = f.knob["peek"] * 0.9
        else:
            power = stage * f.knob["peek"] * s.hero_light * alive * (0.55 + 0.45 * h.level)
        lip = np.clip(1.5 - np.abs(v - wide) * 22, 0, 1)
        tone = c["lamp"] * 0.95 if not second or k % 2 else c["mint"]
        tone = tone + (c["blush"] - tone) * search
        rgb[idx] *= (1 - 0.9 * one[2] * there)  # the shutter hides whatever else is on its side
        rgb[idx] += tone * (bar(v, wide) * power)[:, None] + c["eye"] * (lip * power * 0.9)[:, None]
    st["peeks"] = [o for o in st["peeks"] if o[2] > 0.02 or o[0] < 0.5]
    f.light("boo", c["lamp"], 0.3 + 0.7 * pulse)
