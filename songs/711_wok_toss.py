"""A wok nobody can hold. A row of blue gas jets burns along the floor, a black bowl of chilli oil rocks
over it on every kick, and each jolt throws red and green dots up one front post, over the roof and down the
other side, where the rim catches them. The snare is the knife: hard slices of spring onion along the top.
At the drop the oil catches. A ragged flame with a blue root climbs one side, licks over the roof as far as
the bass pushes it, and eats the dots it meets. Every eight bars it changes sides or comes up both at once.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Wild Thing", "artist": "Phace/Current Value", "bpm": 172, "seconds": 292}
SWATCHES = {"gas": "#1846ff", "chilli": "#ff1408", "onion": "#4dff1e", "flame": "#ff6a00",
            "steel": "#ffe9c8"}


def setup(cube):
    at = Place(cube)
    front = at.z > 0
    # The way a flame goes: 0-1 up a side, 1-2 over the roof, 2-3 down the far side. The floor has none.
    post = (np.abs(at.x) > 0.7) & (np.abs(at.z) > 0.7)
    ramp = np.linspace(0, 1, 64)[:, None]  # up a flame: gas blue, orange, then chilli red
    low = (at.y < -0.6) & ~post
    left = np.where(post & (at.x < 0), at.up, np.where(post, 3 - at.up, 1.5 + at.x / 2)).astype(np.float32)
    right = np.where(post & (at.x > 0), at.up, np.where(post, 3 - at.up, 1.5 - at.x / 2)).astype(np.float32)
    left[low] = right[low] = 9.0
    hues = [np.array(v) for v in ((0.09, 0.27, 1.0), (1.0, 0.42, 0.0), (1.0, 0.08, 0.03))]
    ramps = []
    for root in (0.16, 0.42):
        first, last = np.clip((ramp - root * 0.6) / (root * 0.6), 0, 1), np.clip((ramp - 0.62) * 4, 0, 1)
        col = hues[0] + (hues[1] - hues[0]) * first
        ramps.append((col + (hues[2] - col) * last).astype(np.float32))
    sides = np.flatnonzero(np.abs(at.x) > 0.75)
    along = np.where(np.abs(at.z) > 0.8, at.x, at.z)
    return {"hero": Hero("bass", 45, 260), "score": Score(), "at": at,
            "path": [(k, u[k], at.lane[k].astype(np.float32)) for u in (left, right) for k in (np.flatnonzero(u < 4),)],
            "ramps": ramps, "sides": sides, "sx": at.x[sides].astype(np.float32), "sy": at.y[sides].astype(np.float32),
            "weight": np.where(front, 1.0, 0.5).astype(np.float32),
            "face": np.flatnonzero(at.z > 0.7), "fx": at.x[at.z > 0.7].astype(np.float32), "fy": at.y[at.z > 0.7].astype(np.float32), "floor": np.flatnonzero(at.y < -0.7), "roof": np.flatnonzero(at.y > 0.8),
            "jet": along.astype(np.float32), 
            "tilt": 0.35, "speed": 0.0, "side": 1, "dots": [], "caught": np.zeros(2), "kick": 9.0, "snap": 9.0, "chop": 0,
            "jolt": 0.0, "cut": 0.0, "burn": 0.0, "clock": 0.0, "length": 0.0, "tosses": 0}


def spot(q, rims):
    """A point on the way up one front post, across the roof and down the other, q from 0 to 1."""
    a, b = 1 - rims[0], 1 - rims[1]
    d = q * (a + 2 + b)
    if d < a:
        return -0.95, rims[0] + d
    if d < a + 2:
        return -1 + (d - a), 0.95
    return 0.95, 1 - (d - a - 2)


def render(f, rgb):
    st, c = f.state, f.colour
    h, at = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["dots"].clear()
        st["burn"] = st["length"] = 0.0
    alive = min(1.0, 3 * f.energy)
    drive = s.drive
    st["clock"] += beats
    st["kick"] += beats
    st["snap"] += beats
    st["jolt"] *= np.exp(-beats / 0.45)
    st["cut"] *= np.exp(-beats / 0.5)
    st["caught"] *= np.exp(-beats / 0.35)

    # --- what the drums do ---------------------------------------------------------
    calm = drive < 0.45
    toss = ear.kick and st["kick"] > 0.8 and not calm
    if calm and st["kick"] > (2 if s.togo < 17 else 4) and alive > 0.1:
        toss = True  # nobody hurries it in a breakdown
    if toss:
        st["kick"], st["jolt"] = 0.0, 0.35 if calm else 1.0
        st["side"] = -st["side"]
        st["tosses"] += 1
        many = 1 if calm else 4 if s.drops == 0 else 5
        for j in range(many):
            st["dots"].append([-0.13 * j, st["side"], (st["tosses"] + j) % 2, 3.2 if calm else 1.75])
        st["dots"] = st["dots"][-15:]
    if ear.snap and st["snap"] > 0.9 and not calm:
        st["snap"], st["cut"] = 0.0, 1.0
        st["chop"] += 1
    # The bowl swings to the other side on a spring
    pull = 60.0 if not calm else 9.0
    for _ in range(2):
        st["speed"] += (pull * (0.42 * st["side"] - st["tilt"]) - (7 if not calm else 2.5) * st["speed"]) * min(beats, 0.25) / 2
        st["tilt"] += st["speed"] * min(beats, 0.25) / 2
    tilt = float(np.clip(st["tilt"], -0.7, 0.7))
    base = -0.22 + 0.16 * st["jolt"]
    rims = (base - tilt, base + tilt)

    # --- gas along the floor ---------------------------------------------------------
    fl = st["floor"]
    lit = min(1.0, 0.3 + s.opened / 32) if s.drops == 0 else 1.0
    shape = np.abs((st["jet"][fl] * 4.5 + 0.5) % 1.0 - 0.5)
    push = 0.10 + 0.10 * ear.rumble + 0.14 * st["jolt"]
    teeth = np.clip((push * 1.2 - shape) * 14, 0, 1) * (np.abs(st["jet"][fl]) < lit)
    teeth *= (0.35 + 0.65 * ear.rumble) * alive * st["weight"][fl]
    rgb[fl] += (c["gas"] + (np.array([0.25, 0.62, 1.0], np.float32) - c["gas"]) * 0.8 * st["jolt"]) * teeth[:, None]

    # --- the bowl: chilli oil with a hard steel rim, black iron under it -----------------
    si = st["sides"]
    under = base + tilt * st["sx"] - st["sy"]
    near = st["weight"][si] * alive
    deep = 0.34 + 0.16 * ear.rumble
    oil = np.clip(under * 25, 0, 1) * np.clip((deep - under) * 25, 0, 1)
    rgb[si] += c["chilli"] * (oil * near * (0.35 + 0.4 * ear.rumble + 0.25 * st["jolt"]))[:, None]
    caught = np.where(st["sx"] < 0, st["caught"][0], st["caught"][1])
    rim = np.clip(1.6 - np.abs(under) / (0.045 + 0.05 * caught), 0, 1) * near
    rgb[si] += c["steel"] * (rim * (0.55 + 0.45 * caught))[:, None]

    # --- the knife -----------------------------------------------------------------------
    if st["cut"] > 0.03:
        ro = st["roof"]
        slices = np.abs((at.x[ro] * 2.5 + 0.5 * (st["chop"] % 2)) % 1.0 - 0.5) < 0.10 + 0.16 * st["cut"]
        rgb[ro] += c["onion"] * (slices * st["weight"][ro] * st["cut"] * alive * 0.95)[:, None]

    # --- the oil catches -------------------------------------------------------------------
    if s.drop:
        st["burn"], st["length"] = 1.0, 0.0
    want = float(s.drops > 0 and drive > 0.5)
    st["burn"] += (want - st["burn"]) * (1 - np.exp(-beats / (1.0 if want else 2.0)))
    burn, both = st["burn"], False
    scene = (s.scene + 2 * (s.drops > 1) + (s.drops > 2)) % 4
    if burn > 0.02:
        goal = 0.55 + 0.95 * h.level + 0.7 * st["jolt"] + 0.35 * s.storm
        if s.since < 4:
            goal = max(goal, 2.8 * np.sin(np.pi * min(1.0, (s.since + 0.3) / 4.3)) ** 0.7)  # right over and back
        both = scene in (2, 3)
        if both and s.since >= 4:
            goal = 0.35 + 0.65 * goal
        st["length"] += (goal * burn - st["length"]) * (1 - np.exp(-beats / 0.12))
        length = max(0.05, st["length"])
        sides = (0, 1) if both else (scene % 2,)
        for side in sides:
            where, u, lane = st["path"][side]
            reach = length
            if scene == 3 and s.since >= 4:  # they push each other back and forth
                reach = length * (1.25 if (ear.beats // 2 + side) % 2 else 0.6)
            some = np.flatnonzero(u < 1.15 * reach)
            where, u, lane, t = where[some], u[some], lane[some], st["clock"]
            edge = reach * (0.80 + 0.34 * np.sin(6.283 * (lane * 5 + 0.45 * t % 1.0)) * (0.5 + 0.5 * lane)) - u
            tongue = np.sin(9.0 * u - 6.0 * t + 40 * lane) + 0.6 * np.sin(17.0 * u - 9.5 * t + 71 * lane)
            body = np.clip(edge * 14, 0, 1) * np.clip(0.55 + 1.6 * tongue + 1.1 * (1 - u / reach), 0, 1)
            col = st["ramps"][int(s.drops > 1)][np.clip(u / reach * 63, 0, 63).astype(int)]
            glow = body * st["weight"][where] * burn * (0.66 + 0.34 * st["jolt"])
            rgb[where] = rgb[where] * (1 - 0.85 * body * min(1.0, burn))[:, None] + col * glow[:, None]

    rgb *= s.light

    # --- what's in the air -----------------------------------------------------------------
    fa, keep = st["face"], []
    fx, fy = st["fx"], st["fy"]
    for dot in st["dots"]:
        dot[0] += beats
        p = dot[0] / dot[3]
        if p >= 1:
            st["caught"][1 if dot[1] > 0 else 0] = 1.0
            continue
        if p < 0:
            keep.append(dot)
            continue
        v = 2 * p - 1
        q = 0.5 + 0.5 * np.sign(v) * abs(v) ** 1.5  # quick off the rim, slow at the top
        if dot[1] < 0:
            q = 1 - q
        px, py = spot(q, rims)
        if burn > 0.5 and not both:  # the flame eats it
            way = (py + 1) / 2 if abs(px) > 0.9 else None
            near = px if scene % 2 == 0 else -px
            u = 1.5 + near / 2 if way is None else way if near < 0 else 3 - way
            if u < st["length"] * 0.7 and p > 0.35:
                continue
        keep.append(dot)
        size = (0.17 if dot[3] < 3 else 0.22) * f.size
        block = np.clip((size - np.maximum(np.abs(fx - px), np.abs(fy - py))) * 20, 0, 1)
        on = np.flatnonzero(block)
        tone = c["onion"] if dot[2] else c["chilli"] + 0.12 * c["steel"]
        k = block[on, None] * alive * s.hero_light
        rgb[fa[on]] = rgb[fa[on]] * (1 - k) + tone * k
    st["dots"] = keep
