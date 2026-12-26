"""A trapeze act, for a track called Catch You. A mint flyer swings down one front post, along the
floor and up the other, slow at the top and quick at the bottom, while a tangerine catcher does the
same upside down from the roof. They meet halfway up a post, exactly on the beat, catch and swap
places, and white hands flash up and down that post. Under them an ultramarine net bounces on the
kick, a follow spot opens on the snare and the lead makes the ribbons glitter. In the quiet part one
pair swings at half the speed. Before the drop they hang apart, trembling, out of reach. The drop is
the catch, on both posts at once, and then two pairs cross both ways trailing long streamers.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Catch You", "artist": "Kill Paris", "bpm": 109.95, "seconds": 214}
SWATCHES = {"flyer": "#12ffb0", "catcher": "#ff6a00", "net": "#1226ff", "hands": "#fff4dc"}
RING = 10.4  # metres round one face


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    big = np.maximum(np.maximum(np.abs(x), np.abs(y)), 0.05)
    a, b = x / big, y / big
    # Metres round the face from the middle of the floor, going right: floor, post, roof, post
    r = np.where(-b >= np.abs(a), a, np.where(a >= np.abs(b), 2 + b, np.where(b >= np.abs(a), 4 - a, 6 - b))) * 1.3 % RING
    front, back = z > 0.98, z < -0.98
    side = ~front & ~back
    return {
        "hero": Hero("lead", 330, 1100), "score": Score(), "at": Place(cube),
        "x": x, "y": y, "z": z, "r": r.astype(np.float32),
        "stage": np.where(front, 1.0, np.where(back, 0.40, 0.0)).astype(np.float32),
        "lag": np.where(back, 0.9, 0.0).astype(np.float32),
        "ring": np.flatnonzero(~side), "sides": np.flatnonzero(side),
        "side": side, "front": front, "grain": cube.rng.random(cube.n).astype(np.float32),
        "floor": np.flatnonzero((y < -1.0) & ~front), "roof": np.flatnonzero((y > 1.0) & side),
        "swing": 0.0, "catch": 0.0, "where": 0, "pace": 0.25, "bounce": 0.0, "spot": 0.0,
        "glit": 0.0, "twink": 0.0, "hang": 0.0, "crowd": 0.0,
    }


def place(phase):
    """Metres round the ring: a swing takes one unit, slowest as it reaches each post."""
    n = np.floor(phase)
    return 5.2 * n - 2.6 * np.cos(np.pi * (phase - n))


def cut(v, hard=14.0):
    return np.clip(v * hard + 0.5, 0, 1)


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["swing"], st["catch"], st["hang"], st["crowd"] = np.floor(st["swing"]), 0.0, 0.0, 0.0
    heard = min(1.0, 2.5 * f.energy)
    drive = s.drive * heard
    act = s.scene % 2
    fresh = s.drops > 0 and s.since < 32

    # Swings: one every two beats with the drums, four without. The catch is pulled onto the beat
    hang = s.togo < 8 and s.since > 8
    st["hang"] += (hang - st["hang"]) * (1 - np.exp(-f.dt / (0.35 if hang else 0.03)))
    long = 2.0 if drive > 0.4 else 4.0
    st["pace"] += (1 / long - st["pace"]) * (1 - np.exp(-beats / 0.8))
    was = np.floor(st["swing"])
    if hang:  # swing out as far as the post, not quite touching, and stay there
        goal = was + 0.84 + 0.03 * np.sin(5 * f.t)
        st["swing"] += (goal - st["swing"]) * (1 - np.exp(-beats / 1.2))
    else:
        st["swing"] += st["pace"] * beats * (1 if heard > 0.05 else 0.4)
        if ear.beat:
            off = st["swing"] * long
            st["swing"] += 0.35 * (round(off) - off) / long
    if s.drop:
        st["swing"] = np.floor(st["swing"]) + 1.0
        st["pace"] = 0.5
    if np.floor(st["swing"]) != was:
        st["catch"], st["where"] = 1.0, 1 if np.floor(st["swing"]) % 2 else -1
    st["swing"] %= 64.0
    st["catch"] *= float(np.exp(-beats / 0.55))
    if ear.kick:
        st["bounce"] = 1.0
    st["bounce"] *= float(np.exp(-beats / 0.45))
    if ear.snap:
        st["spot"] = 1.0
    st["spot"] *= float(np.exp(-beats / 0.6))
    if h.note:
        st["glit"] = 1.0
        st["twink"] = (st["twink"] + 0.381966) % 1.0
    st["glit"] *= float(np.exp(-beats / 0.7))

    both = fresh or drive >= 0.4 and (s.opened >= 24 or s.drops > 0)
    st["crowd"] += ((1.0 if fresh or s.storm > 0.6 and act else 0.0) - st["crowd"]) * (1 - np.exp(-f.dt / 0.15))

    # The net: diamonds across the floor behind, deeper on a kick
    y, x, z, stage = st["y"], st["x"], st["z"], st["stage"]
    dip = 0.9 * st["bounce"] * drive
    low, high = st["floor"], st["roof"]
    nx, nz = x[low], z[low]
    wave = np.abs(((nx + nz) * 1.9 + 0.8 * dip) % 1.0 - 0.5) + np.abs(((nx - nz) * 1.9 - 0.8 * dip) % 1.0 - 0.5)
    mesh = cut(0.46 + 0.35 * dip - wave, 6)
    rgb[low] += (mesh * (0.22 + 0.10 * drive + 0.6 * dip) * heard)[:, None] * c["net"]
    # and the canvas roof ropes, tightening towards each catch
    rope = cut(np.sin(5.5 * z[high] + 6.28 * st["swing"]) - 0.35, 3)
    rgb[high] += (rope * (0.25 + 0.5 * st["catch"]) * heard * (0.3 + 0.7 * drive))[:, None] * c["net"]

    # The flyers. Odd ones go the other way round, so each two meet at the posts
    on, sides = st["ring"], st["sides"]
    round_, stage_, lag = st["r"][on], stage[on] * heard, st["lag"][on]
    air = np.zeros((len(on), 3), np.float32)
    spot = np.zeros((len(sides), 3), np.float32)
    sx, sy, sz = x[sides], y[sides], 0.35 * np.abs(z[sides] - 1.3)
    ribbon = (1.3 + 0.9 * drive + 1.3 * st["crowd"]) * (1 - 0.75 * st["hang"])
    glitter = np.where((st["grain"][on] + st["twink"]) % 1.0 > 0.55, 1.0, 1.0 - 0.75 * st["glit"]).astype(np.float32)
    cast = [(0.0, 1), (0.0, -1)] + ([(1.0, 1), (1.0, -1)] if both else [])
    size = 0.34 + 0.10 * ear.thump * drive + 0.12 * st["crowd"]
    for k, (ahead, way) in enumerate(cast):
        extra = 1.0 if k < 2 else 0.85
        here = place(st["swing"] + ahead)
        here = here if way > 0 else 5.2 - here
        gap = (round_ - np.float32(here % RING)) * way + lag  # metres in front of the flyer
        gap -= RING * np.round(gap / RING)
        body = cut(size - np.abs(gap))
        tail = np.clip(1 + gap / ribbon, 0, 1) * (gap < 0) * (1 - body)
        if st["crowd"] > 0.05:  # after the drop the ribbons are cut into streamers
            tail = tail ** 0.5 * (1 - st["crowd"] * cut(np.sin(8.5 * gap) - 0.1, 4))
        ink = c["flyer"] if way > 0 else c["catcher"]
        air *= 1 - (body * (0.9 * extra))[:, None]
        air += (body * stage_ * (extra * (0.75 + 0.25 * drive)))[:, None] * (0.82 * ink + 0.18 * c["hands"])
        air += (tail * stage_ * glitter * (extra * (0.28 + 0.34 * drive + 0.25 * st["crowd"])))[:, None] * ink
        if k < 2:  # a follow spot on the first two, wider on the snare
            r = here % RING
            px, py = ((r, -1.3) if r < 1.3 else (1.3, r - 2.6) if r < 3.9 else (5.2 - r, 1.3) if r < 6.5
                      else (-1.3, 7.8 - r) if r < 9.1 else (r - 10.4, -1.3))
            d = np.sqrt(np.square(sx - np.float32(px)) + np.square(sy - np.float32(py))) + sz
            pool = cut(0.45 + 0.55 * st["spot"] * drive - d, 8)
            spot += (pool * ((0.25 + 0.4 * st["spot"]) * heard))[:, None] * ink
    rgb[on] += air
    rgb[sides] += spot

    # Hands: white, running up and down the post from the catch
    if st["catch"] > 0.03:
        far = 1.35 * (1 - st["catch"])
        grip = cut(0.16 + 0.30 * st["catch"] - np.abs(np.abs(y) - far)) * (np.abs(x) > 1.0)
        grip = grip * (1.0 if both else (x * st["where"] > 0)) * np.where(st["side"], 0.0, stage)
        rgb += (grip * min(1.0, 1.5 * st["catch"]) * heard * (0.5 + 0.5 * drive))[:, None] * c["hands"]

    rgb *= max(s.light, 0.35 * s.hero_light)
