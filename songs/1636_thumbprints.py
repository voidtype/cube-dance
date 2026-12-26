"""A beatmaker's rubber pads, four by four, stood up to face the crowd so the front of the cube is the
machine. Two invisible fingers play the break: tangerine for the kick, mint for the snare. Each punch
squashes a square, which springs back and cools through raspberry like a warm thumbprint. In the bridge one
slow thumb leaves long prints. The drop is a four-finger roll racing round the pads, so hard that they jump
off the machine, fly up over the gap and are hit again in the air against the top.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "FABAPAD", "artist": "", "bpm": 174.0, "seconds": 96}
SWATCHES = {"tangerine": "#ff7800", "mint": "#2cffa0", "berry": "#e0104c", "rubber": "#3c1cc0"}
# The twelve pads round the outside of the grid, clockwise from the bottom left: column and row
RIM = np.array([(0, 0), (0, 1), (0, 2), (0, 3), (1, 3), (2, 3), (3, 3), (3, 2), (3, 1), (3, 0), (2, 0), (1, 0)])
KICKS = (11, 1, 10, 8, 0, 10, 2, 9)   # where the first finger likes to land, mostly low
SNARES = (4, 6, 3, 5, 7, 4, 2, 5)     # and the second, mostly high


def setup(cube):
    at = Place(cube)
    front, back = at.z > 0.74, at.z < -0.74
    wall = np.where(front | back, at.x, at.z)
    col = np.clip(((wall + 1) * 2).astype(int), 0, 3)
    row = np.clip(((at.y + 1) * 2).astype(int), 0, 3)
    pad = np.zeros((4, 4), int)
    pad[RIM[:, 0], RIM[:, 1]] = np.arange(12)
    pad[1:3, 1:3] = [[1, 2], [8, 7]]      # the inner strips of a post belong to the pad beside them
    u, v = (wall + 1) * 2 % 1.0 - 0.5, (at.y + 1) * 2 % 1.0 - 0.5
    idx = np.flatnonzero(front)
    return {"hero": Hero("drums"), "score": Score(), "at": at, "pad": pad[col, row], "front": idx,
            "in_pad": np.maximum(np.abs(u), np.abs(v)).astype(np.float32),
            "face": np.where(front, 1.0, np.where(back, 0.14, 0.30)).astype(np.float32),
            "fx": at.x[idx].astype(np.float32), "fy": at.y[idx].astype(np.float32),
            "heat": np.zeros(12), "mint": np.zeros(12), "age": np.full(12, 9.0), "hop": np.full(12, 9.0),
            "one": 0, "two": 0, "roll": 0.0, "step": 0, "wild": 0.0, "calm": 0.0, "bed": 0.0}


def render(f, rgb):
    s_, c, dt = f.state, f.colour, f.dt
    h, g = s_["hero"], s_["at"]
    s = s_["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    heat, mint, age, hop = s_["heat"], s_["mint"], s_["age"], s_["hop"]
    if f.discontinuity:
        heat[:], age[:], hop[:] = 0.0, 9.0, 9.0
        s_.update(wild=0.0, calm=0.0)
    alive, drive = min(1.0, 3 * f.energy), s.drive

    def ease(name, to, up, down=None):
        s_[name] += (to - s_[name]) * (1 - np.exp(-beats / (up if to > s_[name] else down or up)))

    ease("calm", float(s.calm > 3), 2.0, 0.4)
    ease("wild", float(s.drops > 0) * drive * (1 if s.storm > 0.6 else 0), 0.05, 3.0)
    ease("bed", ear.rumble * drive, 0.08, 0.5)
    wild, calm = s_["wild"], s_["calm"]
    quiet = s.togo < 4  # the fingers lift off just before the drop

    def hit(p, green, force=1.0):
        p = p % 12
        heat[p], mint[p], age[p] = max(heat[p], force), green, 0.0
        if wild > 0.4 and hop[p] > 1.9:
            hop[p] = 0.0

    # --- the fingers
    cool = 1.7 + 2.6 * calm - 0.9 * wild
    heat *= np.exp(-beats / cool)
    age += beats
    hop += beats
    if s.drop:  # all four fingers land at once, on the corners
        s_["wild"] = wild = 1.0
        for k in range(4):
            hit(3 * k, float(k % 2))
    if not quiet:
        if ear.kick:
            p = KICKS[s_["one"] % 8]
            s_["one"] += 1
            hit(p, 0.0)
            if drive > 0.4 and calm < 0.5:  # a fat thumb covers the pad next door as well
                hit(p + 1, 0.0, 0.9)
                hit(p + 6, 0.0, 0.75)  # and the same finger on the other hand
        if ear.snap and calm < 0.6:
            p = SNARES[s_["two"] % 8]
            s_["two"] += 1
            hit(p, 1.0)
            if drive > 0.4:
                hit(p + 1, 1.0, 0.9)
                hit(p + 6, 1.0, 0.75)
        # The roll: four fingers a quarter of the way round from each other, a pad every half beat
        if wild > 0.4:
            s_["roll"] += beats * 2
            if s_["roll"] >= 1:
                s_["roll"] %= 1.0
                s_["step"] += -1 if s.scene % 2 else 1
                spread = (3, 4, 6)[s.scene % 3]
                for k in range(0, 12, spread):
                    hit(s_["step"] + k, float((k // spread) % 2), 0.85)

    # --- the machine: dark rubber tiles with hard gaps, the low ones lit from under by the bass
    tile = s_["in_pad"] < 0.42
    low = np.clip(-g.y * 1.4 - 0.1, 0, 1)
    rgb += c["rubber"] * (tile * s_["face"] * alive * (0.21 + 0.75 * low * s_["bed"]) * (1 - 0.5 * calm)
                         * (1 - np.clip(1.5 * heat, 0, 1))[s_["pad"]])[:, None]

    # --- prints: a square squashes when it's hit, springs back a bit too far, then cools
    squash = 0.44 - 0.16 * np.exp(-age / 0.10) + 0.05 * np.exp(-age / 0.5) * np.sin(9 * age)
    home = 1 - np.clip(1 - np.abs(hop - 1.0), 0, 1) * wild  # 0 while a pad is up in the air
    warm = np.clip(heat, 0, 1)
    glow = warm ** 1.3
    finger = c["tangerine"] * (1 - mint[:, None]) + c["mint"] * mint[:, None]
    fresh = np.clip(warm * 1.7 - 0.55, 0, 1)[:, None]
    tint = (finger * fresh + c["berry"] * (1 - fresh)) * (glow * alive)[:, None]
    pad = s_["pad"]
    on = s_["in_pad"] < squash[pad]
    rgb += tint[pad] * (on * s_["face"] * np.where(g.z > 0.74, home[pad], 1.0))[:, None]

    # --- pads knocked off the machine, up over the gap and back down
    if wild > 0.05:
        idx, fx, fy = s_["front"], s_["fx"], s_["fy"]
        for p in np.flatnonzero(hop < 2.0):
            t = hop[p]
            cx, cy = (RIM[p] + 0.5) / 2 - 1
            lift = t * (2 - t)                       # up for a beat, down for a beat
            cy = cy + (1.0 - cy) * lift              # the low ones fly furthest
            cx = cx * (1 - 0.35 * lift) if abs(cx) < 0.5 else cx
            size = 0.21 + 0.08 * lift
            block = (np.abs(fx - cx) < size) & (np.abs(fy - cy) < size)
            struck = np.exp(-abs(t - 1.0) / 0.12)    # hit again at the top of the flight
            tone = finger[p] * (0.55 + 0.45 * fresh[p]) + 0.5 * struck
            rgb[idx] += (block * wild * lift ** 0.5 * alive)[:, None] * tone
    if quiet:
        rgb *= 0.25 + 0.75 * s.togo / 4 if s.drops or s.togo > 0 else 1.0
    rgb *= max(s.light, 0.0)
