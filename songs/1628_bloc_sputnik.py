"""Sputnik over the bloc at night. One polished ball with four long swept-back needles crosses above rows of
identical grey slabs, and sends out a red beep on the off-beat. The needles are straight in the air, so they cut
the frame as four marks that close up as the ball goes by.
When the drums hit, every slab has picked up the signal: each kick makes every other slab throw a comb of four
needles, all raked the same way, the snare answers in red from the rest, and the bass lights the flats floor by
floor. The drop is four giant needles raking over the whole estate. Later a second satellite goes round against
the first and the rake turns the other way.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "01. Culture Shock - East Block", "artist": "", "bpm": 174, "seconds": 281}
SWATCHES = {"concrete": "#6f86a0", "chrome": "#f2f8ff", "red": "#ff1408", "sodium": "#ff6a00"}
TALL = 0.675  # metres from one slab to the next, four to an edge
BODY = 0.19


def add(rgb, tone, much):
    """Add a colour, touching only the lights that are on."""
    on = np.flatnonzero(much)
    rgb[on] += np.asarray(tone, np.float32) * much[on].astype(np.float32)[:, None]


def setup(cube):
    at = Place(cube)
    x, y, z = np.asarray(cube.xyz, np.float32).T
    unit = np.stack((at.x, at.y, at.z))
    axis = np.abs(unit).argmin(axis=0)
    along = np.choose(axis, (x, y, z)) + 1.35
    front = np.where(z > 1.0, 1.0, np.where(axis == 2, 0.26, 0.17)).astype(np.float32)
    rakes = []
    for flip in (False, True):  # which way the needles are swept
        c = np.clip(2.7 - along if flip else along, 0, 2.699)
        cell = (c / TALL).astype(int)
        rakes.append((cell, (c - cell * TALL).astype(np.float32)))
    side = (at.x > 0).astype(int) + (at.y > 0)
    return {"hero": Hero("bass", 45, 260), "score": Score(fade=False), "x": x, "y": y, "z": z, "front": front,
            "rakes": rakes, "side": side, "post": axis == 1, "floor": np.clip((y + 1.35) / (TALL / 2), 0, 7).astype(int),
            "window": ((y + 1.35) % (TALL / 2) < 0.22), "fly": 0.0, "kick": 9.0, "snare": 9.0, "n": 0,
            "rings": [], "rake": 9.0, "rake_way": 1, "phase": 0.0, "busy": 0.0, "bass": 0.0, "bar": 0}


def place(u, busy, way):
    """Where the satellite is, and which way it's going: over the roofs, or round the front."""
    if not busy:
        return -1.75 + 3.5 * (u / 8 % 1.0), 1.27, 1.0, 0.0
    u = u * way / 2.5 % 4
    leg, t = int(u), u % 1.0
    t = -1.27 + 2.54 * t
    px, py, vx, vy = ((-1.27, t, 0, 1), (t, 1.27, 1, 0), (1.27, -t, 0, -1), (-t, -1.27, -1, 0))[leg]
    return px, py, vx * way, vy * way


def render(f, rgb):
    s, c, a = f.state, f.colour, f.audio
    x, y, front = s["x"], s["y"], s["front"]
    m = s["score"].follow(f, s["hero"])
    ear, dt = m.ear, f.dt
    if f.discontinuity:
        s["rings"].clear()
        s.update(kick=9.0, snare=9.0, rake=9.0, busy=0.0)
    span = m.span / 2 if m.span > 0.55 else m.span
    beats = float(dt / span)
    alive = min(1.0, 3 * f.energy)
    grown = 1.0 if m.drops else 0.45 + 0.55 * min(1.0, m.opened / 96)  # the first signals are faint
    want = grown * max(m.drive, 0.95 if m.since < 32 else 0.0)
    s["busy"] = 1.0 if m.drop else float(s["busy"] + (want - s["busy"]) * (1 - np.exp(-beats / 1.5)))
    busy = s["busy"]
    on = busy > 0.3
    act = int(m.scene) % 4 if on else 0
    late = m.drops >= 2
    for name in ("kick", "snare", "rake"):
        s[name] += beats
    s["fly"] += beats * (1 if on else 0.8)

    if ear.kick:
        s["kick"], s["n"] = 0.0, s["n"] + 1
    if ear.snap and s["snare"] > 0.7:
        s["snare"] = 0.0
    if ear.beat:
        s["bar"] += 1
        if m.drop or on and s["bar"] % 16 == 0:
            s["rake"], s["rake_way"] = 0.0, -s["rake_way"]
    if m.drop:
        s["rake"] = 0.0
    phase = float(a.beat) % 1.0
    blip = s["phase"] < 0.5 <= phase and alive > 0.2 and (on or s["bar"] % 2 == 0)
    s["phase"] = phase

    # The estate: the same slab again and again
    cell, within = s["rakes"][act % 2]
    behind = (TALL - BODY) - within
    slab = behind < 0
    odd = (cell + s["side"]) % 2
    glow = slab * (0.20 + 0.10 * ear.voice)
    kick, snare = s["kick"], s["snare"]
    k, r = float(np.exp(-kick / 0.7)), float(np.exp(-snare / 0.75))
    k *= 1 - 0.6 * r  # one voice at a time
    if act == 2:  # the parade: rows step past instead
        mine = (cell + s["n"]) % 4 < 2
    else:
        mine = odd == s["n"] % 2
    add(rgb, c["concrete"], glow * front * alive)
    if busy > 0.05:
        def comb(age, reach):
            gap = float(reach * (1 - np.exp(-age / 0.22)) + 1e-3)
            q = behind / gap
            near = np.abs(q - np.rint(q)) * gap
            return (near < 0.026) & (q > 0.5) & (q < 4.5)
        power = busy * front * (1.5 if act != 3 else 1.3)
        silver = (slab * 0.75 + comb(kick, 0.112) * 1.1) * mine * k
        add(rgb, c["chrome"], silver * power)
        other = ~mine if act != 3 else np.ones_like(mine)
        signal = (slab * 0.8 + comb(snare, 0.112) * 1.2) * other * r
        add(rgb, c["red"], signal * power)
        # The bass goes up the stairs, floor by floor
        s["bass"] += (ear.rumble - s["bass"]) * float(1 - np.exp(-beats / 0.25))
        floors = s["post"] & s["window"] & (s["floor"] < 7.5 * s["bass"])
        add(rgb, c["sodium"], floors * ~slab * 0.55 * power)
        street = ~s["post"] & (y < -1.1) & ~slab
        add(rgb, c["sodium"], street * max(0.0, s["bass"] - 0.35) * 0.55 * power)

    # Four giant needles rake over everything
    if s["rake"] < 3.2:
        u = (0.8 * x * s["rake_way"] + 0.6 * y) + 0.15 * s["z"]
        head = -2.0 + 2.6 * s["rake"]
        d = head - u
        q = np.rint(d / 0.42)
        hit = (np.abs(d - q * 0.42) < 0.075) & (q >= 0) & (q < 4)
        rgb *= 0.65 + 0.35 * min(1.0, s["rake"] / 3.2)
        add(rgb, c["chrome"], hit * (1.0 - 0.16 * q) * (0.35 + 0.65 * front) * max(busy, 0.5))

    # The satellites, and their beep
    ways = (1, -1) if late and on else (1,)
    for i, way in enumerate(ways):
        px, py, vx, vy = place(s["fly"] + 3 * i, on, way if act % 2 == 0 else -way)
        dx, dy = x - px, y - py
        back, off = -(dx * vx + dy * vy), dx * vy - dy * vx
        far = np.sqrt(dx * dx + dy * dy)
        needles = np.zeros_like(x)
        for slope in (-0.95, -0.42, 0.42, 0.95):
            needles = np.maximum(needles, np.abs(off - slope * back) < 0.055)
        needles = needles * (back > 0.08) * np.clip(1.25 - back / 3.0, 0, 1)
        tail = (np.abs(off) < 0.16) * (back > 0) * np.clip(1 - back / 1.0, 0, 1)
        ball = far < 0.20
        dark = (far < 0.42) & (front > 0.9)
        rgb[dark] *= 0.15
        lit = np.maximum(np.maximum(needles * 0.95, tail * 0.6), ball * 1.3) * (0.15 + 0.85 * front) * alive
        rgb += c["chrome"] * lit[:, None]
        if blip and i == 0:
            s["rings"] = s["rings"][-2:] + [[0.0, px, py]]
    for ring in s["rings"]:
        ring[0] += beats
    s["rings"] = [q for q in s["rings"] if q[0] < 2.6]
    for age, px, py in s["rings"]:
        far = np.sqrt(np.square(x - px) + np.square(y - py))
        shell = np.abs(far - 0.2 - 1.35 * age) < 0.09
        add(rgb, c["red"], shell * (1 - age / 2.6) * front * alive * (1.0 - 0.45 * busy))
