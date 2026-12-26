"""Five partners, five colours: tangerine, turquoise, lemon, scarlet and plum. Four of them hold the sides of the front
and the fifth waits down the sides of the cube. One white dot does a quick mambo step with one of them, forward, together,
back, together, while the others shuffle in time. Every eight beats the next one reaches round the corner, cuts in and
pulls him over to her side, and the one who was waiting takes the empty place.
Before a chorus they all shrink away and leave him dancing nearly alone. Then the trumpets bring all five at once: each
blast throws their skirts wide open from the middle and flings him from corner to corner. Later in the chorus they
link up into a conga line that marches round it while he runs the other way, and answer each other in pairs across it.
"""
import numpy as np
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Mambo No.5", "artist": "Lou Bega", "bpm": 174.07, "seconds": 220}
SWATCHES = {"tangerine": "#ff6a00", "turquoise": "#00d2b4", "lemon": "#ffe000", "scarlet": "#ff0a1e",
            "plum": "#9a18d8", "him": "#fffaf0"}
GIRLS = ("tangerine", "turquoise", "lemon", "scarlet", "plum")
RING = ((10, 5), (0, 4), (1, 8), (2, 6))  # top, right, bottom, left: the front edge and the one behind it


def setup(cube):
    g = Place(cube)
    x, y, z = cube.xyz01.T
    along = (x, 1 - y, 1 - x, y)  # clockwise as the crowd sees it
    faces = []
    for side in (0, 1):  # front, back
        idx = [np.flatnonzero(g.edge == RING[k][side]) for k in range(4)]
        u = np.concatenate([k + np.clip(along[k][i], 0, 0.9999) for k, i in enumerate(idx)])
        faces.append((np.concatenate(idx), u.astype(np.float32)))
    deep = np.flatnonzero(np.isin(g.edge, (3, 7, 9, 11)))
    return {"hero": Hero("stab", 350, 1900), "score": Score(), "faces": faces,
            "deep": (deep, z[deep].astype(np.float32), y[deep] > 0.5), "clock": 0.0,
            "open": np.zeros(5), "legs": [], "corner": 7, "wait": 0.0, "blast": 0.0, "bump": 0.0,
            "corners": [np.asarray(i) for i in cube.corner]}


def smooth(v):
    v = min(1.0, max(0.0, v))
    return v * v * (3 - 2 * v)


def step(p):
    """Forward, together, back, together. Quick moves with the weight settling between them."""
    p = p % 4
    spots = (0.0, 0.25, 0.0, -0.25)
    i = int(p)
    return spots[i] + (spots[(i + 1) % 4] - spots[i]) * smooth((p % 1) / 0.42)


def gap(u, at):
    """How far round the frame, in edges, the short way."""
    return np.abs((u - at + 2) % 4 - 2)


def render(f, rgb):
    m, c, a = f.state, f.colour, f.audio
    h = m["hero"]
    s = m["score"].follow(f, h)
    beats = f.dt / s.span
    if f.discontinuity:
        m["legs"].clear()
        m["open"][:] = 0
        m["wait"] = 0.0
    m["clock"] += beats
    if a.bpm:
        m["clock"] += ((a.beat - m["clock"] + 0.5) % 1 - 0.5) * min(1, 8 * f.dt)
    if s.drop:
        m["clock"] = 0.0
    clock = max(0.0, m["clock"])
    alive = min(1.0, 3 * f.energy)
    party = s.storm > 0.75 and (f.track is not None or s.since < 96)
    girls = np.array([c[name] for name in GIRLS], np.float32)
    m["blast"] = 1.0 if h.note else m["blast"] * np.exp(-beats / 0.6)
    m["bump"] = 1.0 if s.ear.kick or s.ear.snap else m["bump"] * np.exp(-beats / 0.5)
    m["wait"] -= beats
    if party:
        chorus(f, rgb, m, s, h, girls, clock, beats, alive)
    else:
        m["open"] *= np.exp(-beats / 0.5)
        m["legs"].clear()
        verse(rgb, m, s, h, girls, clock, alive, c["him"])


def verse(rgb, m, s, h, girls, clock, alive, white):
    turn, p = int(clock // 8), clock % 8
    leave = smooth((p - 6.7) / 1.1)  # she's cut in on
    hush = 0.25 + 0.75 * np.clip((s.togo - 1) / 5, 0, 1)  # they all shrink away before a chorus
    busy = s.drive * hush
    him = turn + 0.5 + step(p) * (1 - leave) + leave
    bump, sway = m["bump"], step(p + 2)
    for side, (idx, u) in enumerate(m["faces"]):
        dim = 1.0 if side == 0 else 0.45
        for k in range(4):
            centre, power = turn + k + 0.5, 0.5 + 0.35 * bump
            if k == 0:  # his partner, stepping back as he steps forward
                centre -= 0.5 * step(p - 0.12)
                wide = (0.19 + 0.12 * h.level) * (0.55 + 0.45 * hush) * (1 - 0.5 * leave)
                power = 0.8 + 0.3 * m["blast"]
            else:
                centre += 0.7 * sway * (1 if k % 2 else -1) * s.drive
                wide = 0.04 + (0.11 + 0.09 * bump) * busy
                power *= 0.45 + 0.55 * busy
            on = gap(u, centre) < wide * (1.0 if side == 0 else 0.45)
            if k == 1 and leave > 0:  # the next one reaches round the corner for him
                back = (centre - u + 2) % 4 - 2
                on |= (back > 0) & (back < 0.95 * np.sin(np.pi * leave))
                power = max(power, 0.95)
            rgb[idx[on]] = girls[(turn + k) % 5] * (power * dim * alive)
    idx, t, upper = m["deep"]  # the fifth, waiting
    way = np.where(upper, 1, -1) * 0.7 * sway * s.drive
    on = np.abs(t - 0.5 - way) < 0.03 + (0.06 + 0.08 * bump) * busy
    rgb[idx[on]] = girls[(turn + 4) % 5] * ((0.45 + 0.4 * bump) * (0.4 + 0.6 * busy) * alive)
    rgb *= s.light
    idx, u = m["faces"][0]
    near = gap(u, him)
    rgb[idx[near < 0.15]] = 0  # a little dark round him, so he's never lost in her colour
    rgb[idx[near < 0.095]] = white * (1.15 * alive * s.hero_light)


def chorus(f, rgb, m, s, h, girls, clock, beats, alive):
    if s.drops % 2 == 0 and s.since > 16:  # the short chorus goes straight to the pairs
        scene = (1, 1, 2, 0)[int(s.since // 32) % 4]
    else:
        scene = (0, 2, 1)[int(s.since // 32) % 3]
    hit = h.note or s.drop
    opened = m["open"]
    white = f.colour["him"]
    if scene == 0:  # all five at once
        if hit:
            opened[:] = 1.0 if s.since < 4 else np.maximum(opened, 0.8)
        elif s.ear.beat:
            opened[:] = np.maximum(opened, 0.3)
    elif scene == 1:  # they answer each other in pairs
        if s.ear.beat or hit:
            pair = int(clock + 0.5) % 2
            opened[pair:4:2] = 1.0
            opened[4] = max(opened[4], 0.5 + 0.5 * pair)
    elif hit or s.ear.beat:
        opened[:] = 1.0
    if scene == 2:  # the conga line
        march = int(clock) + smooth((clock % 1) / 0.5)
        for side, (idx, u) in enumerate(m["faces"]):
            place = ((u - 0.4 * march) % 4) / 0.8
            who = np.minimum(place.astype(int), 4)
            on = np.abs(place % 1 - 0.5) < (0.17 + 0.13 * opened[0]) * (1.0 if side == 0 else 0.35)
            rgb[idx[on]] = girls[who[on]] * ((0.7 + 0.35 * opened[0]) * (1.0 if side == 0 else 0.5) * alive)
        who = int(march) % 5
    else:
        shift = int(clock // 16)
        for side, (idx, u) in enumerate(m["faces"]):
            for k in range(4):
                far = gap(u, k + 0.5)
                swing = 0.08 + 0.23 * opened[k] if s.since < 4 else 0.06 + 0.19 * opened[k]
                wide = swing * (1.0 if side == 0 else 0.32)
                tone = girls[(k + shift) % 5] * ((1.0 if side == 0 else 0.5) * alive)
                # her skirt: a solid middle and a hem that flicks past it
                # and while one pair answers, the other all but goes out
                rgb[idx[far < wide]] = tone * (0.5 + 0.6 * opened[k] if scene == 0 else 0.04 + 1.06 * opened[k])
                rgb[idx[(far > wide + 0.03) & (far < wide + 0.065)]] = tone * (0.9 if scene == 0 else 0.9 * opened[k])
        who = (4 + shift) % 5
    idx, t, _ = m["deep"]
    rgb[idx[np.abs(t - 0.5) < 0.06 + 0.14 * opened[4]]] = girls[who] * ((0.45 + 0.55 * opened[4]) * alive)
    opened *= np.exp(-beats / 0.9)

    if scene == 2:  # he runs the other way, straight through them
        rgb *= s.light
        idx, u = m["faces"][0]
        ahead = (u + 0.5 * clock) % 4
        rgb[idx[(ahead < 0.62) | (ahead > 3.94)]] = 0
        tail = ahead < 0.55
        rgb[idx[tail]] = white * (np.clip(1.1 - 1.7 * ahead[tail], 0.12, 1) * 1.1 * alive * s.hero_light)[:, None]
        m["legs"].clear()
        return
    # him, flung across the front on every blast
    if hit and m["wait"] <= 0 or m["wait"] < -2:
        at = m["corner"]
        ways = [int(w) for w in f.cube.rng.permutation([4, 2])][: 1 + int(f.cube.rng.random() < 0.6)]
        for i, w in enumerate(ways):
            idx, along = f.cube.route(at, at ^ w)
            m["legs"].append([-0.45 * i, idx, along])
            at ^= w
        m["corner"], m["wait"] = at, 1.9
    m["legs"] = [leg for leg in m["legs"] if leg[0] < 1.3]
    rgb *= s.light
    moving = False
    for leg in m["legs"]:
        leg[0] += beats
        head = leg[0] / 0.45
        moving = moving or head < 1
        if head < 0:
            continue
        behind = head - leg[2]
        tail = (behind > 0) & (behind < 0.7)
        fade = np.exp(-max(0.0, head - 1) / 0.6)
        glow = np.where(behind[tail] < 0.2, 1.1, 0.75 * fade * (1 - behind[tail]))
        rgb[leg[1][tail]] = white * (glow * alive * s.hero_light)[:, None]
    if not moving:
        rgb[m["corners"][m["corner"]]] = white * ((0.8 + 0.35 * m["blast"]) * alive * s.hero_light)
