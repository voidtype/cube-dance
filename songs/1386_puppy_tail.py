"""A puppy finds its own tail. A stubby caramel dash with a cream tail just out of reach races round
the front of the cube, trips at a corner, sits, wags, and sets off the other way. As the music builds
the gap closes. On the drop it bites: the dash becomes one unbroken caramel hoop that wobbles up the
posts and bounces back down, while two floppy ears flap from the top corners, down the posts on one
beat and out along the top rail on the next. Later the hoop stands on its edge and spins, splits into
two hoops, and lets the puppy out again with a friend. In the breakdown it sleeps on the front rail,
breathing, and the singer is the dream going round above it. Paw prints land on the lawn with the kicks.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, turned

API = 1
SONG = {"title": "We Can Only Live Today (Puppy) - Camo & Krooked Remix", "artist": "Netsky, Billie", "bpm": 174.0, "seconds": 250}
SWATCHES = {"caramel": "#ff6208", "toffee": "#a82a00", "cream": "#ffe2a8", "tongue": "#ff2f68", "lawn": "#0c7a2c"}


def setup(cube):
    at = Place(cube)
    x, y = at.x, at.y
    # How far round the front square each light is: floor, right post, top, left post
    side = np.abs(x) > np.abs(y)
    u = np.where(side, np.where(x > 0, 0.375 + y / 8, 0.875 - y / 8), np.where(y < 0, 0.125 + x / 8, 0.625 - x / 8)) % 1.0
    front = np.clip((at.z + 1) / 2, 0, 1)
    depth = np.where(at.z > 0.75, 1.0, np.where(at.z > -0.75, 0.4 * front, 0.07)).astype(np.float32)
    # An ear hangs from each top corner. It is either down the post or out along the rail.
    ear_down = np.clip((y + 0.15) * 12, 0, 1) * (np.abs(x) > 0.8) * (at.z > 0.6)
    ear_out = np.clip((np.abs(x) - 0.35) * 12, 0, 1) * (y > 0.8) * (at.z > 0.6)
    return {"hero": Hero("voice", 280, 1100), "score": Score(), "at": at, "u": u.astype(np.float32), "depth": depth,
            "down": ear_down.astype(np.float32), "out": ear_out.astype(np.float32), "xyz": np.asarray(cube.xyz, np.float32),
            "lawn": (np.clip((-0.72 - y) * 8, 0, 1) * (at.z > 0.6)).astype(np.float32),
            "head": 0.0, "way": 1.0, "speed": 0.0, "sit": 0.0, "lap": 0.0, "spin": 0.0, "climb": 0.0, "flap": 0.0,
            "side": 0, "paws": [], "words": [], "wag": 0.0, "bite": 0.0, "thump": 0.0, "n": 0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    g, h = st["at"], st["hero"]
    s = st["score"].follow(f, h)
    ear, u, depth = s.ear, st["u"], st["depth"]
    b = dt / s.span
    if f.discontinuity:
        st["paws"].clear(), st["words"].clear()
        st.update(bite=0.0, sit=0.0, climb=0.0)
    alive = min(1.0, 3.5 * f.energy)
    drive, storm = s.drive, s.storm

    def ease(name, to, beats):
        st[name] += (to - st[name]) * (1 - np.exp(-b / beats))

    def arc(start, length, soft=0.012):
        """A piece of the front square with hard ends, from start forwards."""
        p = (u - start) % 1.0
        return np.clip(p / soft, 0, 1) * np.clip((length - p) / soft, 0, 1)

    st["thump"] = 1.0 if ear.beat else st["thump"] * np.exp(-b / 0.5)
    if ear.beat:
        st["n"] += 1
        st["side"] ^= 1
        if drive > 0.4:
            st["paws"] = st["paws"][-3:] + [[0.0, (-0.62, 0.22, -0.22, 0.62)[st["n"] % 4]]]
    if s.drop:
        st["climb"], st["n"] = 0.0, 0
    ease("bite", 1.0 if s.since < 24 or storm > 0.6 else 0.0, 0.08 if s.since < 2 else 1.5)
    ease("flap", st["side"], 0.16)
    bite = st["bite"]
    scene = int(s.scene) % 4 if bite > 0.5 else -1
    near = float(np.clip(1 - s.togo / 16, 0, 1)) if s.togo < 90 else 0.0
    hush = 1 - 0.55 * near * (1 - bite)     # the chase narrows and dims before the bite
    asleep = float(np.clip((0.45 - drive) * 4, 0, 1)) * (1 - bite)

    # --- the lawn, and paw prints on it ---------------------------------------
    rgb += c["lawn"] * (st["lawn"] * alive * hush * (1 - 0.8 * bite) * (0.16 + 0.22 * ear.rumble))[:, None]
    for p in st["paws"]:
        p[0] += b
        print_ = np.clip((0.2 - np.abs(g.x - p[1])) * 12, 0, 1) * (g.y < -0.75) * (g.z > 0.6)
        rgb += c["cream"] * (print_ * np.exp(-p[0] / 1.1) * 0.6 * hush * alive)[:, None]

    # --- the chase ---------------------------------------------------------------
    turn = st["n"] % 8
    sits = turn >= 6 and drive > 0.4
    if ear.beat and turn == 0:
        st["way"] *= -1                      # up again, and off the other way
    ease("sit", float(sits), 0.12)
    st["wag"] += b * (2.0 if sits else 0.5)
    pace = (0.5 + 0.25 * near) * drive * (1 - st["sit"])
    if scene == 3:
        pace = 0.75
    st["head"] = (st["head"] + st["way"] * b * pace) % 1.0
    chase = (1 - asleep) * (1 - bite) if scene != 3 else 1.0
    if chase > 0.02:
        long = 0.30 + 0.28 * near - 0.08 * st["sit"]
        tail = 0.07
        gap = 0.10 * (1 - near) + 0.015
        pups = (0.0, 0.5) if scene == 3 else (0.0,)
        trail = np.zeros(g.n, np.float32)
        for k in pups:
            p = ((st["head"] + k - u) * st["way"]) % 1.0      # 0 at the nose, growing towards the tail
            size = long if len(pups) == 1 else 0.27
            body = np.clip(p / 0.012, 0, 1) * np.clip((size - p) / 0.012, 0, 1)
            wag = 0.02 * np.sin(np.pi * 2 * st["wag"]) * (0.4 + st["sit"])
            q = (p - size - gap * 0.3 - wag) % 1.0
            tip = np.clip(q / 0.01, 0, 1) * np.clip((tail - q) / 0.01, 0, 1)
            nose = np.clip((0.035 - p) / 0.01, 0, 1)
            trail = np.maximum(trail, np.exp(-np.maximum(p - size, 0) / 0.09))
            k_ = chase * alive * hush * 0.8
            rgb += c["caramel"] * ((body - 0.8 * nose) * depth * k_ * (0.72 + 0.28 * st["thump"]))[:, None]
            rgb += c["cream"] * (tip * depth * k_ * 1.1)[:, None]
            rgb += c["tongue"] * (nose * depth * k_)[:, None]
        rgb += c["toffee"] * (trail * (depth > 0.9) * chase * alive * hush * 0.4)[:, None]   # the track it has worn
        # An ear pricks up on each snare
        flick = ear.crack * drive * chase * hush * (scene != 3)
        rgb += c["toffee"] * (st["out"] * flick * 0.9)[:, None]

    # --- asleep ---------------------------------------------------------------------
    if asleep > 0.02:
        breath = 0.5 + 0.5 * np.sin(np.pi / 4 * f.t / s.span)
        curl = np.clip((0.42 + 0.16 * breath - np.abs(g.x)) * 14, 0, 1) * (g.y < -0.72) * depth
        rgb += c["caramel"] * (curl * asleep * alive * (0.45 + 0.35 * breath))[:, None]
        dream = 0.12 + 0.5 * h.level * h.shine
        p = (u - f.t / s.span / 16) % 1.0
        rgb += c["toffee"] * ((g.y > 0.75) * depth * asleep * alive * 0.3)[:, None]
        rgb += c["cream"] * (np.clip((0.33 - np.abs(p * 2 % 1.0 - 0.5)) * 9, 0, 1) * (g.y > -0.6) * depth * asleep * alive * dream)[:, None]

    # --- got it: the hoop -----------------------------------------------------------
    if bite > 0.02:
        st["spin"] += b * (0.5 + 0.2 * ear.rumble)
        st["climb"] += b
        k_ = bite * alive
        if scene == 1:                      # on its edge, spinning, three bites out of it
            ring = depth * np.clip((np.abs((3 * (u - 0.25 * st["spin"])) % 1.0 - 0.5) - 0.07) * 26, 0, 1)
            seam = depth * arc((0.5 * st["spin"]) % 1.0, 0.06)
            hot = np.zeros(g.n, np.float32)
        else:
            m = st["climb"] % 8 / 8          # up the posts for six beats, then down with a bounce
            up = m / 0.72 if m < 0.72 else abs(np.cos((m - 0.72) / 0.28 * np.pi * 1.5)) * (1 - (m - 0.72) / 0.28)
            level = -0.95 + 1.9 * up
            lean = 0.34 * np.sin(np.pi * min(1.0, m / 0.72))
            levels = (level, -level) if scene == 2 else (level,)
            ring = np.zeros(g.n, np.float32)
            hot = ring.copy()
            for i, lv in enumerate(levels):
                p = turned(st["xyz"], yaw=1.6 * st["spin"] * (1 - 2 * i), pitch=lean * (0.5 if scene == 3 else 1), at=(0, 1.2 * lv, 0))
                off = np.abs(p[:, 1])
                ring = np.maximum(ring, np.clip((0.27 - off) / 0.04, 0, 1))
                hot = np.maximum(hot, np.clip((0.55 - off) / 0.3, 0, 1) * 0.4)
            seam = ring * (np.abs((g.around - 0.5 * st["spin"]) % 1.0 - 0.5) < 0.06)
            ring = ring * (0.35 + 0.65 * depth) * (0.5 if scene == 3 else 1)
        # the bite itself: the whole front square closes at once, then drops into the rolling hoop
        shut = float(np.clip(1.5 - s.since / 4, 0, 1)) if s.since < 6 else 0.0
        ring = np.maximum(ring, shut * (g.z > 0.6))
        beat = 0.72 + 0.28 * st["thump"]
        rgb += c["toffee"] * (hot * k_ * (g.z > 0) * 0.6)[:, None]
        rgb += c["caramel"] * (ring * k_ * beat * 1.15)[:, None]
        rgb += c["cream"] * (seam * k_ * 0.9)[:, None]
        # the ears: down the posts, then out along the rail
        fl = st["flap"]
        ears = np.maximum(st["down"] * (1 - fl), st["out"] * fl)
        rgb += c["toffee"] * (ears * k_ * 1.3)[:, None]
        rgb += c["tongue"] * (ears * k_ * ear.crack * 0.55)[:, None]

    rgb *= s.light
    # --- the singer: pink licks along the middle of the front rails, one for each syllable
    if h.note:
        st["words"] = st["words"][-2:] + [[0.0, h.pitch]]
    for w in st["words"]:
        w[0] += b
        half = 0.10 + 0.30 * min(1.0, 4 * w[0])
        lick = np.clip((half - np.abs(g.x)) * 14, 0, 1) * (g.y > 0.75) * (g.z > 0.6)
        rgb += c["tongue"] * (lick * np.exp(-w[0] / 0.7) * alive * s.hero_light * 0.8)[:, None]
