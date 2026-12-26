"""A drip stand by a dark bed. A clear bag hangs from one top edge and single ice-blue drops fall down one
post, each landing with a tiny ring on the floor, and nothing else moves. The drop squeezes the bag: the drops
join into one hard line and cold blue veins fork out over the whole floor, each bass growl a pulse of fluid
pushed along them. Later they climb the other posts, then all four posts drip in turn, then the circuit closes
at the bag. In the second drop the line backs up: dark red is drawn from the far corner to the needle and up.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Nil By Mouth - Original Mix", "artist": "Audio", "bpm": 174, "seconds": 331}
SWATCHES = {"ice": "#8fe6ff", "vein": "#0a4dff", "deep": "#06127a", "white": "#eefcff", "blood": "#e00822"}
SIDE = 2.7
# floor corners (x, z signs) in the order the four posts drip, the stand first
STANDS = ((-1, 1), (1, -1), (1, 1), (-1, -1))


def setup(cube):
    at, rng = Place(cube), cube.rng
    x, y, z = cube.xyz.T.astype(np.float32)
    ground = y < -0.95
    out = (x + 1.35) + (1.35 - z)  # metres along the floor from the needle, either way round
    # How far fluid has to go to get here: over the floor, then up the other three posts
    foot = np.where(x > 0, SIDE, 0) + np.where(z < 0, SIDE, 0)
    upright = (np.abs(x) > 0.95) & (np.abs(z) > 0.95)
    stand = upright & (x < 0) & (z > 0)
    reach = np.where(ground, out, np.where(upright, foot + y + 1.35, 99.0)).astype(np.float32)
    reach[stand & ~ground] = 99.0
    # Veins wander between the strips of an edge and fork, so they're thin and crooked
    vein = np.zeros(cube.n, np.float32)
    lanes = {}
    for i, part in enumerate(cube.runs):
        if cube.edges[part.start]:
            lanes.setdefault(int(at.edge[part.start]), []).append(part)
        else:
            vein[part] = 1.0 if cube.diagonals[part.start] else 0.25 * (rng.random() < 0.4)
    for parts in lanes.values():
        n = parts[0].stop - parts[0].start
        for kind, bright in ((0, 1.0), (1, 0.8), (2, 0.5)):
            lane, a = int(rng.integers(8)), 0 if kind == 0 else int(rng.integers(10, 50))
            stop = n if kind < 2 else a + 40
            while a < min(n, stop):
                b = a + int(rng.integers(20, 44))
                part = parts[lane % len(parts)]
                vein[part.start + a:min(part.start + b, part.stop)] = bright
                lane += int(rng.choice((-1, 1)))
                a = b - 3
    corner = [upright & (np.sign(x) == a) & (np.sign(z) == b) for a, b in STANDS]
    away = [np.where(ground, np.abs(x - a * 1.3) + np.abs(z - b * 1.3), 9.0).astype(np.float32) for a, b in STANDS]
    rim = ground & (y < -1.25) & ~cube.corners
    return {"hero": Hero("bass"), "score": Score(), "x": x, "y": y, "reach": reach, "vein": vein,
            "posts": [np.flatnonzero(c) for c in corner], "away": away, "rim": rim,
            "bag": np.flatnonzero((z > 0.95) & (y > 0.95)), "drops": [], "rings": [], "pulses": [],
            "grown": 0.0, "wait": 0.0, "gap": 9.0, "count": 0, "squeeze": 0.0, "fill": 1.0, "red": 0.0, "line": 0.0}


def render(f, rgb):
    m, c = f.state, f.colour
    h = m["hero"]
    s = m["score"].follow(f, h)
    ear, beats, y, x = s.ear, f.dt / s.span, m["y"], m["x"]
    if f.discontinuity:
        m["drops"].clear(), m["rings"].clear(), m["pulses"].clear()
        m["grown"], m["line"], m["red"] = 0.0, 0.0, 0.0
    alive = min(1.0, 4 * f.energy)
    storm = s.storm if s.drops else 0.0
    raging = storm > 0.45
    scene = s.scene % 4 if raging else 0
    dripping = not raging or scene == 2

    song = f.track  # a deck that says we're past halfway counts as the second drop too
    backed = s.drops > 1 or bool(song and song.duration and song.elapsed > 0.5 * song.duration)
    if s.drop:
        m["squeeze"], m["grown"], m["pulses"], m["fill"] = 1.0, 0.0, [[0.0, 1.0]], 1.0
    m["squeeze"] = max(m["squeeze"] * np.exp(-beats / 1.2), 0.45 * ear.thump * storm)
    m["red"] += ((1.0 if raging and backed else 0.0) - m["red"]) * (1 - np.exp(-beats / 3))
    m["line"] += ((raging and not dripping) - m["line"]) * (1 - np.exp(-beats / 0.25))
    red = m["red"]
    ice, blue = c["ice"] * (1 - red) + c["blood"] * red, c["vein"] * (1 - red) + c["blood"] * 0.75 * red

    # --- the veins ---------------------------------------------------------------
    far = (5.4, 8.1, 5.4, 8.1)[scene] if raging else 0.0
    m["grown"] += np.clip(far - m["grown"], -1.2 * beats, 1.7 * beats)
    m["gap"] += beats
    if raging and h.note and m["gap"] > 0.45:
        m["pulses"] = m["pulses"][-6:] + [[0.0, 0.6 + 0.4 * h.level]]
        m["gap"] = 0.0
    if m["grown"] > 0.05:
        reach, grown = m["reach"], m["grown"]
        open_ = reach < grown
        glow = open_ * (0.34 + 0.22 * ear.rumble * storm)
        push = np.zeros_like(y)
        for p in m["pulses"]:
            p[0] += 1.9 * beats
            place = p[0] if red < 0.5 else 8.1 - p[0]  # in the second drop it's drawn back
            tail = (place - reach) if red < 0.5 else (reach - place)
            push = np.maximum(push, p[1] * np.clip(1 - tail / 0.75, 0, 1) * (tail > 0))
        m["pulses"] = [p for p in m["pulses"] if p[0] < 9]
        tip = open_ & (reach > grown - 0.16) & (grown < far - 0.02)
        dim = 0.45 if scene == 2 else 1.0
        lit = m["vein"] * open_ * dim
        rgb += blue * (lit * (glow + 0.9 * push))[:, None]
        rgb += c["white"] * (1 - 0.6 * red) * (lit * (0.35 * push**3 + tip))[:, None]

    # --- a faint puddle, all there is of the bed in a breakdown ----------------------
    hush = (1 - s.drive) * alive * (1 - storm)
    rgb[m["rim"]] += c["deep"] * (0.55 * hush * (0.4 + 0.6 * ear.voice))

    # --- the bag -------------------------------------------------------------------
    m["fill"] = max(0.25, m["fill"] - beats / 220)
    if not raging and s.calm > 4:
        m["fill"] = min(1.0, m["fill"] + beats / 40)
    bag, grip = m["bag"], m["squeeze"]
    bx, by = x[bag], y[bag]
    end = 0.75 - 0.95 * grip  # squeezed from the far side towards the spout
    held = (bx < end) & (by > 0.97 + 0.12 * (bx + 1.3) * 0.5)
    level = -1.35 + (end + 1.35) * m["fill"] + 0.05 * np.sin(1.3 * f.t + 9 * by)
    skin = held & (np.abs(bx - end) < 0.06)
    amount = held * (0.12 + (bx < level) * (0.26 + 0.12 * ear.voice + 0.55 * grip)) + 0.8 * skin * (0.5 + grip)
    rgb[bag] += ice * (amount * alive * (0.55 + 0.45 * max(storm, 1 - s.drive)))[:, None]
    rgb *= s.light

    # --- the hero: single drops, or one hard line --------------------------------------
    m["wait"] += beats
    every = 0.9 if raging else (1.8 if s.drive > 0.4 else 3.8)
    fall = m["wait"] > every and (ear.beat or h.note or m["wait"] > every + 2.2) and alive > 0.2
    if dripping and fall:
        m["count"] += 1
        m["wait"] = 0.0
        m["drops"] = m["drops"][-5:] + [[0.0, m["count"] % 4 if raging else 0]]
    show = s.hero_light * alive
    for d in m["drops"]:
        d[0] += beats
        age, which = d
        post = m["posts"][which]
        py = y[post]
        if age < 0.35 and not raging:  # it swells at the spout first
            rgb[post] += c["white"] * ((py > 1.32 - 0.75 * age) * show)[:, None]
            continue
        gone = age - (0 if raging else 0.35)
        head = 1.2 - 2.5 * (gone / 0.85) ** 2
        body = (py > head - 0.02) & (py < head + 0.20 + 0.10 * gone)
        trail = np.clip(1 - (py - head) / (0.25 + 0.9 * gone), 0, 1) * (py > head)
        rgb[post] += c["white"] * (body * show)[:, None] + ice * (0.30 * trail**2 * show)[:, None]
        if head < -1.3:
            m["rings"].append([0.0, which])
    m["drops"] = [d for d in m["drops"] if 1.2 - 2.5 * (max(0, d[0] - (0 if raging else 0.35)) / 0.85) ** 2 >= -1.3]
    for r in m["rings"]:
        r[0] += beats
        size = 1.0 * (1 - np.exp(-r[0] / 0.5))
        ring = np.abs(m["away"][r[1]] - size) < 0.075
        rgb += (c["white"] * 0.4 + ice * 0.6) * (ring * np.exp(-r[0] / 0.55) * 1.2 * show)[:, None]
    m["rings"] = [r for r in m["rings"][-6:] if r[0] < 2]
    if m["line"] > 0.02:
        post = m["posts"][0]
        py = y[post]
        flow = 0.0 if not m["pulses"] else m["pulses"][-1][0] * 1.6
        clot = np.abs((py if red < 0.5 else -py) - (1.35 - flow * 1.5)) < 0.16  # the squeeze travelling down it
        hard = 0.45 + 0.45 * h.level
        tone = (0.5 * c["white"] + 0.5 * c["ice"]) * (1 - red) + c["blood"] * red
        rgb[post] += tone * (hard * (1 - 0.9 * clot) * m["line"] * show)[:, None]
