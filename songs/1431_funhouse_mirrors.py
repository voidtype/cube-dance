"""A row of bendy fairground mirrors. A plain mint stick figure steps on the spot on one post: two legs with a
foot out along the floor, a body and a bright head. The other posts are mirrors in coloured glass and each shows
it wrong: squat with huge feet, stretched to the roof with its arms along the ceiling, pinched to a thread at the
waist. In a breakdown it's alone, walking from mirror to mirror while the melody stretches it. The drop squashes
all four flat on the floor, they spring back up, and from then on they swap bodies mid-step: fat legs under a
needle neck, heads on the ceiling, one's legs under another's head. In the last drop the real one joins in, and
everybody ends up mint.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "It's A Funny World", "artist": "B-complex", "bpm": 174, "seconds": 372}
SWATCHES = {"mint": "#3cffb0", "coral": "#ff4d3d", "lilac": "#8a4dff", "butter": "#ffc02e", "glint": "#f2fff9"}
GLASS = ("mint", "coral", "lilac", "butter")
POSTS = ((-1, 1), (1, 1), (1, -1), (-1, -1))
#          height legs waist head foot  arms  : widths 0.3 is a needle, 0.5 a stick, 1.4 as fat as the post
BODIES = np.array([
    [0.74, 0.5, 0.5, 0.6, 0.42, 0.0],   # plain
    [0.40, 1.4, 1.4, 1.4, 1.05, 0.0],   # squat
    [1.02, 0.4, 0.3, 0.5, 0.25, 1.0],   # stretched to the roof
    [0.90, 1.4, 0.22, 1.4, 0.70, 0.0],  # pinched at the waist
    [1.02, 1.4, 1.2, 0.22, 1.20, 0.45],  # fat legs, needle neck
    [0.80, 0.3, 0.3, 1.4, 0.15, 0.0],   # all head
])


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    parts = []
    for a, b in POSTS:
        post = np.flatnonzero((np.abs(x - a * 1.17) < 0.23) & (np.abs(z - b * 1.17) < 0.23))
        dx, dz = x[post] - a * 1.17, z[post] - b * 1.17
        across = (dx * b - dz * a) / 0.31
        inner = (dx * a + dz * b) < 0
        flat = {}
        for name, level in (("floor", y < -0.95), ("roof", y > 0.95)):
            gap = np.where(np.abs(z - b * 1.17) < 0.23, np.abs(x - a * 1.17), np.where(np.abs(x - a * 1.17) < 0.23, np.abs(z - b * 1.17), 9.0))
            left = np.abs(z - b * 1.17) < 0.23
            on = np.flatnonzero(level & (gap < 1.4) & (gap > 0.15))
            flat[name] = (on, gap[on] - 0.15, left[on])
        parts.append((post, np.clip((y[post] + 1.35) / 2.7, 0, 1), across, np.where(inner, 0.28, 0.0), flat["floor"], flat["roof"]))
    return {"hero": Hero("lead", 350, 1100), "score": Score(), "parts": parts,
            "body": BODIES[[0, 1, 2, 3]].copy(), "speed": np.zeros((4, 6)), "shown": np.zeros(4), "flip": np.zeros(4),
            "steps": 0, "step": 9.0, "sway": 0.0, "walk": 0.0, "bob": 9.0, "mint": 0.0, "cut": 0.0, "lift": 0.0}


def render(f, rgb):
    m, c = f.state, f.colour
    h = m["hero"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        m["speed"][:] = 0
        m["body"][:] = BODIES[:4]
    alive = min(1.0, 5 * f.energy)
    raging = bool(s.drops) and s.storm > 0.45
    song = f.track
    late = s.drops > 2 or bool(song and song.duration and song.elapsed > 0.55 * song.duration)
    scene = (s.scene + late) % 4 if raging else -1
    calm = not raging and s.calm > 4 and s.opened > 8
    m["step"] += beats
    m["bob"] = 0.0 if h.note else m["bob"] + beats
    if ear.beat or m["step"] > 2.2 and alive > 0.2:
        m["steps"] += 1
        m["step"] = 0.0
    n = m["steps"]
    m["sway"] += beats * 0.11
    m["lift"] += (h.level - m["lift"]) * (1 - np.exp(-beats / 0.35))
    m["mint"] += ((late and raging and s.scene >= 1) - m["mint"]) * (1 - np.exp(-beats / 1.2))
    m["cut"] += ((scene == 3) - m["cut"]) * (1 - np.exp(-beats / 0.2))

    # --- which body each mirror shows ------------------------------------------------------
    goal = BODIES[[0, 1, 2, 3]].copy()
    flip, shown = np.zeros(4), np.zeros(4)
    if raging:
        shown[:] = 1
        turn = n // (2 if not late else 1 + (n // 16) % 2)
        if scene == 2:  # a wave of stretching goes round, everyone in turn
            phase = 0.5 + 0.5 * np.cos(2 * np.pi * (n % 8 / 8 - np.arange(4) / 4))
            goal = BODIES[1] + (BODIES[2] - BODIES[1]) * phase[:, None]
        else:
            goal = BODIES[[(turn + k * (1 if scene == 0 else 2) + k // 2) % 5 + 1 for k in range(4)]].copy()
            if not late:
                goal[0] = BODIES[0] if n % 8 < 4 and scene == 0 else goal[0]  # the real one still tries to stay straight
        if scene == 1:
            flip[(n // 8) % 2::2] = 1.0  # two of them stand on the ceiling
    elif calm:  # alone, walking from mirror to mirror, stretched by the melody
        m["walk"] += beats / 8
        k = int(m["walk"]) % 4
        shown[k] = 1
        goal[k] = goal[k] + (BODIES[2] - goal[k]) * m["lift"] * 0.8 if k != 2 else BODIES[2] * [0.55 + 0.47 * m["lift"], 1, 1, 1, 1, m["lift"]]
    else:
        count = 4 if s.drops else 1 + min(3, s.opened // 24)
        shown[0] = 1
        shown[1:count] = 0.85
        goal[1:, 0] += 0.10 * m["lift"]
    # Rubber: a spring that overshoots
    dt = min(beats, 0.2)
    for _ in range(2):
        m["speed"] += ((goal - m["body"]) * 46 - m["speed"] * 6.0) * dt / 2
        m["body"] += m["speed"] * dt / 2
    if s.drop:
        m["body"][:] = [0.10, 1.4, 1.4, 1.4, 1.35, 0.0]
        m["speed"][:] = 0.0
        m["speed"][:, 4] = 1.0
    np.clip(m["body"], [0.08, 0.2, 0.2, 0.2, 0, 0], [1.05, 1.6, 1.6, 1.6, 1.35, 1.35], out=m["body"])
    m["shown"] += (shown - m["shown"]) * (1 - np.exp(-beats / 0.25))
    m["flip"] = np.where(np.abs(m["flip"] - flip) > 0.01, m["flip"] + np.sign(flip - m["flip"]) * np.minimum(beats * 4, np.abs(flip - m["flip"])), flip)

    # --- draw them ---------------------------------------------------------------------------
    dim = (0.60 if raging else 0.5) * s.light
    for k, (post, up, across, inner, floor, roof) in enumerate(m["parts"]):
        on = m["shown"][k] * alive
        if on < 0.03:
            continue
        tall, legs, waist, head, foot, arms = m["body"][k]
        over = m["flip"][k]
        tone = c[GLASS[k]] * (1 - m["mint"]) + c["mint"] * m["mint"]
        other = c[GLASS[(k + 1 + n // 4) % 4]] if m["cut"] > 0.5 else tone  # someone else's legs
        # a flip shrinks it to nothing and grows it from the other end
        squeeze = abs(1 - 2 * over)
        y = 1 - up if over > 0.5 else up
        u = y / max(0.05, tall * squeeze)
        bend = 0.35 * (0.3 + m["lift"]) * np.sin(2 * np.pi * (1.1 * u - m["sway"] * 4 + 0.25 * k)) * (0 if k == 0 and not raging else 1)
        off = np.abs(across - bend) + inner
        leg = (u < 0.42) & ((np.abs(across) > 0.5) if legs < 0.9 else (off < legs)) & (across * (1 if n % 2 else -1) > (-2 if m["step"] > 0.5 else 0.2 if legs < 0.9 else -2))
        side = np.where(u < 0.58, waist, 0.5 * (waist + head))
        trunk = (u >= 0.42) & (u < 0.76) & (off < side)
        nod = 0.03 + 0.05 * np.exp(-m["bob"] / 0.4)
        skull = (u >= 0.78 + nod) & (u <= 1.0 + nod) & (off < max(head, 0.35))
        rgb[post] += (other * (leg * dim * on)[:, None] + tone * (trunk * dim * on)[:, None])
        glow = (0.65 + 0.35 * m["lift"]) * on * s.hero_light
        face = 0.35 * np.exp(-m["bob"] / 0.5)
        rgb[post] += (tone * (1 - face) + c["glint"] * face) * (skull * glow)[:, None]
        # feet on the ground, one forward and then the other, and arms along the ceiling
        ground, sky = (roof, floor) if over > 0.5 else (floor, roof)
        idx, gap, left = ground
        stride = np.exp(-m["step"] / 0.8)
        long = foot * squeeze * (1 + np.where(left == bool(n % 2), 0.45, -0.55) * (0.4 + 0.6 * stride) * (tall > 0.2))
        rgb[idx] += other * ((gap < long) * dim * 1.15 * on)[:, None]
        if arms > 0.06 and tall * squeeze > 0.9:
            idx, gap, left = sky
            wave = arms * (0.75 + 0.35 * m["lift"] * np.where(left, 1, -1))
            rgb[idx] += tone * ((gap < wave) * dim * on)[:, None]
            rgb[idx] += c["glint"] * ((np.abs(gap - wave + 0.06) < 0.06) * 0.7 * on * s.hero_light)[:, None]  # hands
