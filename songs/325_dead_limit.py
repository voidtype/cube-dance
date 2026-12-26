"""A hydraulic press. A dead black slab bears down from the ceiling one ratchet at a time, and the
only light is what is trapped underneath: grey pellets that pack closer and glow harder as the gap
closes, above a thin red line that must not be crossed. It stops a hair above it, shaking. On the drop
it goes through, and the crushed light squirts out sideways along the floor and up the posts.
From then on the bass is the squirt: pressurised jets, as long as the growl is loud, while the press
hammers on the kicks and is bolted to another wall every eight bars. After the second drop there are two slabs
closing from both sides, and the light bursts out of the middle of the beams instead.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Dead Limit", "artist": "Noisia/The Upbeats", "bpm": 172, "seconds": 361}
SWATCHES = {"grey": "#8fa3ad", "hot": "#fff4e4", "limit": "#ff0f0a", "steel": "#c9dbe4"}

LINE = -0.72  # the inner lip of the wall that is pressed against, where the red line runs
WALLS = ((1, 1), (0, 1), (1, -1), (2, -1))  # axis, and the side the press comes from


def _press(p, axis, side, grain, both=False):
    """Everything about one way of bolting the press in."""
    others = [p[:, k] for k in range(3) if k != axis]
    if both:  # two slabs, meeting in the middle of the beams they slide along
        u = 2 * np.abs(p[:, axis]) - 1
        out = u + 1 + 2.0 * (np.minimum(np.abs(others[0]), np.abs(others[1])) < 0.70) * (np.abs(p[:, axis]) > 0.7)
    else:
        u = side * p[:, axis]
        out = np.minimum(np.abs(others[0]), np.abs(others[1])) + np.maximum(u - LINE, 0)
        out = out + 2.0 * (u > 0.70)  # never squirt over the far wall
    beam = np.minimum(np.abs(others[0]), np.abs(others[1])) > 0.70  # what the slab slides along
    return {"u": u.astype(np.float32), "out": out.astype(np.float32), "beam": beam,
            "line": np.abs(u - LINE) < 0.045 if not both else np.abs(u + 0.96) < 0.045}


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1)
    return {"hero": Hero("bass"), "score": Score(), "at": at,
            "single": [_press(p, a, b, at.grain) for a, b in WALLS],
            "double": [_press(p, a, 1, at.grain, True) for a in (0, 2, 1)],
            "outer": (at.y < -0.9) & (np.maximum(np.abs(at.x), np.abs(at.z)) > 0.95),
            "rim": np.maximum(np.abs(at.x), np.abs(at.z)) > 0.95,
            "dice": cube.rng.random((257,)).astype(np.float32),
            "strip": (at.lane * 251).astype(int),
            "h": 0.9, "hit": 9.0, "jet": 0.0, "flow": 0.0, "blobs": [], "warm": 0.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    hero, score = st["hero"], st["score"]
    s = score.follow(f, hero)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["blobs"].clear()
        st.update(h=0.9, hit=9.0, jet=0.0, warm=0.0)
    alive = min(1.0, 3 * f.energy)
    broken = s.drops > 0 and (s.storm > 0.5 or s.since < 20)  # the line has been crossed
    if s.drop:
        st["blobs"].clear()

    # --- which wall the press is bolted to ----------------------------------------------
    if not broken:
        way = st["single"][0]
    elif s.drops >= 2:
        way = st["double"][s.scene % 3]
    else:
        way = st["single"][s.scene % 4]
    u, out = way["u"], way["out"]

    # --- where the slab is ----------------------------------------------------------------
    st["hit"] += beats
    if broken:
        if s.drop or ear.kick and st["hit"] > 0.9:
            st["hit"] = 0.0
        goal = -1.0 if st["hit"] < 0.18 else -1.0 + 1.75 * (1 - np.exp(-(st["hit"] - 0.18) / 0.8))
        quick = 0.05 if goal < st["h"] else 0.12
    else:
        down = max(s.calm / 32, 1 - s.togo / 32 if s.togo < 32 else 0.0, 0.72 * (s.opened % 32) / 31)
        down = np.floor(min(1.0, down) * 16) / 16  # a ratchet, one tooth at a time
        goal = 0.9 + (LINE + 0.09 - 0.9) * down
        quick = 0.10 if goal < st["h"] else 0.7  # let up slowly
    st["h"] += (goal - st["h"]) * (1 - np.exp(-beats / quick))
    squeeze = float(np.clip((0.9 - st["h"]) / 1.6, 0, 1))
    shake = 0.012 * squeeze**3 * np.sin(f.t * 61) if not broken else 0.0
    h = st["h"] + shake

    # --- the light trapped in front of it ---------------------------------------------------
    gap = max(h + 1, 0.04)
    deep = (u + 1) / gap
    cell = np.clip(deep * 15, 0, 14.99).astype(int)
    pellet = st["dice"][(cell * 37 + st["strip"]) % 257]
    many = 0.30 if broken else 0.36
    trapped = (u < h) & way["beam"] & (pellet < many)
    glow = (0.55 + 0.75 * squeeze**2) * (0.75 + 0.25 * ear.thump) * alive
    st["warm"] += (squeeze**4 - st["warm"]) * (1 - np.exp(-beats / 0.3))
    rgb += (c["grey"] + (c["hot"] - c["grey"]) * st["warm"]) * (trapped * glow * (0.55 + 1.5 * pellet))[:, None]
    # The slab is black. All that shows is the edge of its face.
    face = np.abs(u - max(h, -0.96) - 0.03) < 0.04
    rgb += c["steel"] * (face * (0.35 + 0.5 * squeeze) * (0.4 + 0.6 * alive))[:, None]

    # --- the line -----------------------------------------------------------------------------
    if not broken:
        fear = 0.30 + 0.75 * squeeze**2 + 0.25 * ear.thump * s.drive
        rgb += c["limit"] * (way["line"] * st["rim"] * fear * 1.2)[:, None]
    rgb *= (1 - 0.35 * hero.shine * broken) * s.light

    # --- what gets out: the bass ----------------------------------------------------------------
    reach = (0.5 + 1.15 * hero.level * (0.55 + 0.6 * hero.pitch)) if broken else 0.55 * hero.level
    to = reach * (hero.on or hero.level > 0.35)
    st["jet"] += (to - st["jet"]) * (1 - np.exp(-beats / (0.07 if to > st["jet"] else 0.22)))
    st["flow"] = (st["flow"] + beats * (1.6 + 1.5 * hero.level)) % 1.0
    if s.drop:
        st["blobs"].append([0.0, 1.0])
    elif hero.note and broken:
        st["blobs"] = st["blobs"][-3:] + [[0.0, 0.55]]
    low = u < (-0.66 if broken and s.drops < 2 else -0.70)
    where = np.ones_like(low) if broken else low
    if st["jet"] > 0.03:
        stream = (out < st["jet"]) & where & ((out * 3.2 - st["flow"]) % 1.0 < 0.68)
        tip = (np.abs(out - st["jet"]) < 0.06) & where
        power = (1.0 if broken else 0.55) * s.hero_light * alive
        if not broken:  # only a leak: a grey spurt along the outside edge of the floor
            stream, tip = stream & st["outer"], tip & st["outer"]
        rgb += c["limit" if broken else "grey"] * (stream * power * (0.65 + 0.35 * hero.level))[:, None]
        rgb += c["hot"] * (tip * power * 0.9)[:, None]
    for blob in st["blobs"]:
        blob[0] += beats
        head = 1.95 * (1 - np.exp(-blob[0] / 0.55))
        tail = head - blob[1] * np.exp(-blob[0] / 0.9)
        left = np.exp(-max(0.0, blob[0] - 0.4) / (1.1 if blob[1] > 0.9 else 0.45))
        body = (out < head) & (out > tail)
        front = np.clip((out - tail) / max(head - tail, 0.05), 0, 1) ** 2
        rgb += (c["limit"] + (c["hot"] - c["limit"]) * front[:, None]) * (body * left * s.hero_light)[:, None]
    st["blobs"] = [b for b in st["blobs"] if b[0] < (4 if b[1] > 0.9 else 1.8)]
