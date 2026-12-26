"""A scrapyard crusher. Two rust-orange slabs, striped like machinery, close in from the left and the right.

Verses: a heap of odd bright bits lies along the front. Every kick shoves the slabs a notch closer, they stop,
groan and shudder with the bass, squeeze again, and on the last beat of two bars they let go. The bits are pushed
together as the slabs come, and hop on the snare. The drop: the slabs meet in the middle, and out rolls one dense
cube with every colour of the heap jammed in it, printing its colours on the frame it rolls over. Then the machine
runs flat out: jaws chomping from the sides and from above in turn, and cubes bursting out of the corners.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score, box, turned

API = 1
SONG = {"title": "Junk", "artist": "Skope", "bpm": 100.0, "seconds": 271}
SWATCHES = {"rust": "#ff4a08", "hot": "#ffd08a", "lime": "#a8ff10", "pink": "#ff1a8c", "cyan": "#00d8ff",
            "yellow": "#ffd000", "violet": "#7a28ff"}
PAINT = ("lime", "pink", "cyan", "yellow", "violet")
BITS = 11


def setup(cube):
    g, rng = Place(cube), cube.rng
    x, y, z = (v.astype(np.float32) for v in (g.x, g.y, g.z))
    # Every colour of the heap, jammed together in lumps a hand wide
    lump = np.floor((np.asarray(cube.xyz) + 1.4) / 0.19).astype(int)
    paint = (lump[:, 0] * 7 + lump[:, 1] * 11 + lump[:, 2] * 5 + (lump[:, 0] * lump[:, 1]) % 3) % 5
    faces = [np.flatnonzero(z > 0.5), np.flatnonzero(z < -0.5)]
    xyz = np.stack((x, y, z), 1)
    return {"hero": Hero("bass", 45, 260), "score": Score(), "face": faces, "near": [xyz[k] for k in faces], "x": x, "y": y, "z": z,
            "ax": np.abs(x), "ay": np.abs(y), "paint": paint, "arm": g.arm.astype(np.float32),
            "look": np.where(z > 0.6, 1.0, 0.5).astype(np.float32), "fore": (z > 0.6).astype(np.float32),
            "stripe": x * np.sign(x) * 1.0 + y + 0.6 * z,
            "home": np.linspace(-0.9, 0.9, BITS) + rng.uniform(-0.05, 0.05, BITS),
            "size": rng.uniform(0.05, 0.105, BITS), "tall": rng.uniform(0.25, 0.75, BITS), "tint": np.arange(BITS) * 2 % 5,
            "wall": 0.95, "b": 0.0, "go": 0.0, "roll": 0.0, "groan": 0.0, "trail": np.zeros(cube.n, np.float32), "way": 1}


def _spot(pos):
    """A place on the front square, clockwise from the middle of the top. One edge is 2."""
    p = pos % 8
    if p < 1 or p >= 7:
        return (p if p < 1 else p - 8), 1.0
    if p < 3:
        return 1.0, 2 - p
    if p < 5:
        return 4 - p, -1.0
    return -1.0, p - 6


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt, span = s.ear, f.dt, s.span
    if f.discontinuity:
        st.update(wall=0.95, b=0.0, go=0.0)
        st["trail"][:] = 0
    x, y, ax, ay = st["x"], st["y"], st["ax"], st["ay"]
    beats = dt / span
    st["b"] = 0.0 if ear.beat else st["b"] + beats
    b = min(1.0, st["b"])
    n = ear.beats - s._began if s.drops else ear.beats
    alive = min(1.0, 4 * f.energy)
    rust, hot, junk = (np.zeros(len(x), np.float32) for _ in range(3))
    lay = np.zeros((5, len(x)), np.float32)                 # single bits, by colour

    near = float(np.clip((s.togo - 0.5) / 7.5, 0, 1)) if s.togo < 8 else 1.0
    goal = max(float(np.clip((s.storm - 0.4) / 0.4, 0, 1)), s.drive if s.drops else 0.0)
    goal *= 0.0 if near < 1 and s.since > 4 else 1.0
    st["go"] += (goal - st["go"]) * (1 - np.exp(-dt / (0.03 if s.since < 1 else 0.4)))
    go = float(st["go"])
    scene = s.scene % 4 if s.drops % 2 or not s.drops else (s.scene + 2) % 4
    if s.since < 8:
        scene = 0
    press = 1 - go if scene != 3 else 1.0                   # every fourth scene the first machine comes back, harder

    # The stripes crawl along the slabs, and shudder with the bass
    st["groan"] += beats * (0.15 + 1.3 * h.level)
    shake = 0.05 * h.level * float(np.sin(TAU_8 * st["b"]))
    stripe = ((st["stripe"] * 2.6 - st["groan"]) % 1.0) < 0.5

    # --- the press and the heap ---------------------------------------------------------------
    step = n % 8
    if near < 1:
        want = 0.10 + 0.55 * near                           # the last squeeze before the drop
    elif step == 7:
        want = 0.95
    else:
        want = 0.84 - 0.10 * step - 0.05 * go
    st["wall"] += (want - st["wall"]) * (1 - np.exp(-dt / (span * (0.10 if want < st["wall"] else 0.25))))
    if press > 0.02:
        wall = st["wall"] + shake
        dim = press * alive * (0.25 + 0.75 * near) * (0.6 + 0.4 * s.drive)
        gap = ax - wall
        slab = (gap > 0) & (gap < 0.34)
        rust += slab * stripe * st["look"] * (dim * (0.55 + 0.5 * ear.thump + 0.35 * h.level))
        hot += (np.abs(gap - 0.02) < 0.05) * st["look"] * (dim * (0.45 + 0.75 * ear.thump))
        hop = 0.30 * ear.crack
        bright = st["look"] * (dim * (0.6 + 0.5 * ear.crack))
        low = float(np.clip(st["wall"] / 0.95, 0.08, 1))
        for k in range(BITS):
            at = st["home"][k] * low
            tall = -0.98 + (0.35 + st["tall"][k]) * (1.5 - low) + hop * (k % 3) / 2
            wide = st["size"][k] * (0.75 + 0.25 * low)
            near_x = np.abs(x - at) < wide
            lit = near_x & (y < tall)
            if k % 2 == n % 2 and ear.crack > 0.15:         # some get thrown at the roof
                lit |= near_x & (y > 0.9)
            lay[st["tint"][k]] += lit * bright
        # the biggest pieces of junk are piled against the posts
        heap = (ax > 0.7) & (y < -0.55 + 0.30 * ear.thump + 0.25 * h.level)
        junk += heap * ~slab * st["fore"] * (dim * 0.75)

    # --- the machine flat out -------------------------------------------------------------------
    trail = st["trail"]
    trail *= float(np.exp(-beats / 1.6))
    if go > 0.02 and scene != 3:
        power = go * alive
        if scene == 0:
            # One dense cube rolls round the front, an edge every two beats, with a thump at each turn
            st["roll"] += beats * (0.55 + 0.9 * float(np.exp(-2.5 * b)))
            for j, (sign, depth) in enumerate(((1, 0.92), (-1, -0.92))):
                px, py = _spot(st["roll"] + 4 * j)
                at = st["face"][j]
                p = turned(st["near"][j], roll=-sign * st["roll"] * np.pi / 2, at=(sign * px * 0.92, py * 0.92, depth))
                r = 0.27 + 0.07 * h.level + 0.05 * ear.thump
                solid = box(p, r, r, r)
                trail[at] = np.maximum(trail[at], (solid < 0) * (1.0 if j == 0 else 0.7))
                hot[at] += (np.abs(solid) < 0.035) * power
            # behind it the empty slabs stamp on every kick
            rust += (ax > 0.86) * stripe * (1 - st["fore"]) * (power * 0.9 * ear.thump)
            hot += (y > 0.9) * stripe * (power * 0.5 * ear.crack)
        elif scene == 1:
            # Jaws: from the sides on one beat, from above and below on the next
            shut = 0.10 + 0.95 * min(1.0, 1.15 * b) ** 1.6
            d = (ax if n % 2 == 0 else ay) - shut
            jaw = (d > 0) & (d < 0.42)
            rust += jaw * stripe * st["look"] * (power * (0.75 + 0.4 * h.level))
            hot += (np.abs(d - 0.02) < 0.06) * st["look"] * power
            other = ay if n % 2 == 0 else ax
            np.maximum(trail, ((d < 0) & (other > 0.6) & (d > -0.30)) * (0.9 * float(np.exp(-1.5 * b))), out=trail)
        else:
            # Cubes burst in the corners: out along the edges on the kick, packed back in on the snare
            out = 1 - (1 - b) ** 3 if n % 2 == 0 else (1 - b) ** 2
            arm = st["arm"]
            shell = np.abs(arm - out) < 0.14
            np.maximum(trail, shell * st["look"], out=trail)
            hot += (np.abs(arm - out) < 0.04) * st["look"] * power
            rust += (arm < 0.24) * stripe * (power * (0.4 + 0.8 * ear.thump))
        junk += np.clip(1.35 * trail - 0.35, 0, 1) * st["look"] * (power * (0.95 + 0.4 * h.level))

    # --- the slabs meet ---------------------------------------------------------------------------
    if s.since < 4:
        t = s.since
        left = max(0.0, 1 - t / 4) ** 1.3
        edge = 1.1 * min(1.0, t * 0.9)                      # colours squirt out from where they met
        junk += (ax < edge) * (left * 0.95) * st["look"]
        hot += (np.abs(ax - edge) < 0.09) * left

    light = s.light if near == 1 else max(s.light, 0.35 * (s.togo > 0.4))
    turn = n // 2 if go > 0.5 else 0
    colours = np.stack([c[PAINT[(k + turn) % 5]] for k in range(5)]).astype(np.float32)
    rgb += (junk * light)[:, None] * colours[st["paint"]]
    mix = np.vstack((lay, rust[None], hot[None])) * light
    rgb += mix.T @ np.vstack((colours, c["rust"][None], c["hot"][None])).astype(np.float32)


TAU_8 = 8 * np.pi
