"""A sun cult in leg warmers. Four hot-coral bodies, each bent round one post: knees on the floor
rail, back up the post, head thrown over along the top rail. They kneel and thrust on every kick.
One is white and always first, the others copy it a moment late, one after another, and as the
filter opens they all bend further back. The turquoise stripes are the leg warmers.

Intro: the leader alone, then a pupil every eight bars. Breakdown: they stay down and stretch while
a gold sun comes up behind the frame and the singer pulls the leader's arm along the top. Drop: the
copying stops, all four snap up in perfect unison. Then the routine changes every eight bars: half
of them hang from the ceiling, star jumps, the lead passing round. The second drop starts upside down.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score, ball, skin

API = 1
SONG = {"title": "Call on Me - Radio Mix", "artist": "Eric Prydz", "bpm": 126.31, "seconds": 171}
SWATCHES = {"coral": "#ff3a2e", "chalk": "#fff4e6", "teal": "#00d8c8", "sun": "#ffae1a", "plum": "#4a0a3c"}


def setup(cube):
    at = Place(cube)
    # Every light gets one dancer and a place along its body: floor rail 0-1, post 1-2, top rail 2-3
    x, y, z = cube.xyz.T / 1.3
    axis = np.abs(cube.xyz).argmin(axis=1)
    who, along = np.zeros(cube.n, int), np.zeros(cube.n)
    posts = [(1, 1), (-1, 1), (-1, -1), (1, -1)]
    for i, (px, pz) in enumerate(posts):
        nx, nz = posts[(i + 1) % 4]
        here = (axis == 1) & (x * px > 0) & (z * pz > 0)
        who[here], along[here] = i, 1.5 + y[here] / 2
        # the rail between this post and the next: this one's head on top, the next one's knees below
        rail = (axis == 0) & (z * pz > 0) if pz == nz else (axis == 2) & (x * px > 0)
        go = (0.5 + x * (nx - px) / 4) if pz == nz else (0.5 + z * (nz - pz) / 4)
        top, low = rail & (y > 0), rail & (y <= 0)
        who[top], along[top] = i, 2 + go[top]
        who[low], along[low] = (i + 1) % 4, go[low]
    return {"at": at, "who": who, "u": along.astype(np.float32), "hero": Hero("voice", 300, 1300), "score": Score(),
            "beat": 9.0, "last": 9.0, "open": 0.3, "top": 1e-3, "beats": 0, "sun": 0.0, "arm": 0.0, "slow": 0.0,
            "pop": 0.0}


def thrust(t):
    """Beats since the kick to how far up: a hard push, a hold, back down on the knees."""
    up = np.clip(t / 0.16, 0, 1)
    down = np.clip((t - 0.42) / 0.45, 0, 1)
    return np.where(t < 0, 0, up * up * (3 - 2 * up) * (1 - down * down * (3 - 2 * down)))


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st.update(beat=9.0, last=9.0, sun=0.0, beats=0, arm=0.0)

    def ease(name, to, up, down):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / (up if to > st[name] else down)))

    st["beat"] += beats
    st["last"] += beats
    if (ear.beat or s.drop) and s.drive > 0.35:
        st["last"], st["beat"] = st["beat"], 0.0
        st["beats"] += 1
    alive = min(1.0, 3 * f.energy)
    ease("open", float(np.clip(0.25 + 0.5 * ear.air + 0.5 * f.audio.treble, 0, 1)), 3.0, 5.0)
    ease("arm", h.level * h.shine, 0.12, 0.7)
    calm = float(np.clip(1 - 1.6 * s.drive, 0, 1)) * alive
    ease("sun", calm * min(1.0, s.calm / 28), 4.0, 0.5)
    st["slow"] += beats / 8
    st["pop"] = 1.0 if h.note else st["pop"] * np.exp(-beats / 0.3)
    storm = s.storm > 0.5
    move = (s.scene + 1 * (s.drops >= 2)) % 4 if storm else 0

    # --- the class ---------------------------------------------------------------
    lead = (st["beats"] // 4) % 4 if storm and move == 3 else 0
    order = (np.arange(4) - lead) % 4  # 0 is the leader
    late = order * (0.0 if storm and move != 3 else 0.17)
    t = st["beat"] - late
    t = np.where(t < 0, st["last"] + t, t)
    up = thrust(t) * min(1.0, 1.5 * s.drive)
    if calm > 0.02:  # a long slow stretch on the floor, one after another
        up = up + (0.5 - 0.5 * np.cos(2 * np.pi * (st["slow"] - 0.12 * order))) * calm * 0.55
    # A pupil joins every eight bars
    here = np.ones(4) if s.drops else np.clip(1 + s.opened / 32 - order, 0, 1) >= 1
    here = here * np.where(order == 0, 1.0, 1 - 0.75 * calm)
    bend = 0.12 + 0.75 * st["open"] + 0.15 * storm
    tail = 0.62 + 0.70 * up
    head = 1.20 + (0.72 + bend) * up
    who, u = st["who"], st["u"]
    if move == 1:  # every other one hangs from the ceiling
        u = np.where(who % 2 == 1, 3 - u, u)
    if move == 2:  # star jumps: out from the hips both ways
        tail, head = 1.40 - 0.62 * up, 1.60 + 0.62 * up
    lo, hi = tail[who], head[who]
    body = np.clip((u - lo) * 30, 0, 1) * np.clip((hi - u) * 30, 0, 1)
    first = order[who] == 0
    power = here[who] * alive * (0.62 + 0.38 * up[who])
    back = (u - lo) / np.maximum(hi - lo, 0.1)
    sock = (back < 0.30) & ((u * 14) % 1.0 < 0.55)
    band = back < 0.30
    skinny = np.where(band, 0.0, 1.0)
    rgb += c["coral"] * (body * power * skinny * ~first)[:, None]
    rgb += c["teal"] * (body * power * sock * 0.95)[:, None]
    tip = np.clip(1 - (hi - u) / 0.09, 0, 1) * body * ~first
    rgb += c["sun"] * (tip * power * 0.8)[:, None]

    # --- the sun they do it for -----------------------------------------------------
    if st["sun"] > 0.02:
        v = st["sun"]
        p = f.cube.xyz - np.array([0, -1.9 + 1.9 * v, -1.3], np.float32)
        r = 0.35 + 0.85 * v
        rays = skin(ball(p, r), 0.10) + 0.55 * skin(ball(p, r + 0.35 + 0.05 * st["pop"]), 0.05)
        rgb += c["sun"] * (rays * v * 0.85)[:, None]
    rgb *= 1 - 0.35 * h.shine * (~first)[:, None] * (not storm)
    rgb *= s.light

    # --- the leader, and the singer's arm --------------------------------------------
    white = body * first * power * skinny * (0.75 + 0.35 * st["pop"])
    rgb += c["chalk"] * (white * s.hero_light)[:, None]
    reach = hi + 0.95 * st["arm"]
    arm = np.clip((u - hi) * 30, 0, 1) * np.clip((reach - u) * 30, 0, 1) * first
    rgb += c["sun"] * (arm * (0.6 + 0.5 * st["pop"]) * alive * s.hero_light)[:, None]
    if s.since < 2:  # the snap: all four posts dead straight and white for a moment
        snap = np.exp(-s.since / 0.35)
        rgb += c["chalk"] * (((u > 1.04) & (u < 1.96)) * snap)[:, None]
