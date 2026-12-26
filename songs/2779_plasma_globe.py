"""A glass globe with lightning in it, waiting for a hand. A dim violet ball fills the middle of every edge and
thin pink threads wander over it, frayed at the ends. When she sings, a peach fingertip lands on a front post
and every thread leans over to it and twists into one bright rope, sliding with her voice. At the drop a second
hand comes down on the other post: the rope tears in two and burns white from palm to palm, over the top on the
kick and back underneath on the snare. The second drop has four hands and two ropes that cross."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Touch", "artist": "Hybrid Minds, Tiffani Juno", "bpm": 171.96, "seconds": 313}
SWATCHES = {"glass": "#3a0ca8", "thread": "#ff2f9e", "skin": "#ff9a5c", "hot": "#fff1f4", "deep": "#8a18ff"}
K = 8


def setup(cube):
    g = Place(cube)
    th = np.arctan2(g.y, g.x)
    r = np.linalg.norm(cube.xyz, axis=1)
    rng = cube.rng
    # jagged noise along the frame, so nothing electric has a smooth side
    line = np.interp(np.arange(1024) % 1024, np.arange(0, 1025, 8), np.append(rng.random(128), 0.5))
    return {"hero": Hero("voice", 280, 1150), "score": Score(), "at": g, "th": th.astype(np.float32),
            "dirs": (cube.xyz / r[:, None]).astype(np.float32), "r": r.astype(np.float32), "near": np.flatnonzero(g.z > -0.2),
            "deep": ((1 - g.z) / 2).astype(np.float32), "noise": line.astype(np.float32),
            "cell": ((th / TAU % 1) * 1024).astype(int), "side": np.abs(g.z) < 0.86,
            "a": np.arange(K) / K * TAU, "pace": rng.uniform(-1, 1, K), "lift": rng.uniform(0.45, 1.1, K),
            "clock": 0.0, "spin": 0.0, "finger": 0.0, "post": 0, "rope": 0.0, "bolts": [], "hands": np.array([0.2, -0.2]),
            "goal": np.array([0.5, -0.5]), "grab": 0.0, "crack": 0.0, "n": 0}


def wrap(a):
    return (a + np.pi) % TAU - np.pi


def add(rgb, colour, light):
    """Only touch the lights that are on: most of them are off."""
    on = np.flatnonzero(light > 0.004)
    rgb[on] += (light[on, None] * colour).astype(np.float32)


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["bolts"].clear()
    alive = min(1.0, 3 * f.energy)
    ease = lambda x, to, slow: x + (to - x) * (1 - np.exp(-beats / slow))
    st["clock"] += beats
    st["spin"] += beats * (0.35 + 0.5 * s.drive)
    st["grab"] = ease(st["grab"], float(np.clip((s.storm - 0.45) / 0.3, 0, 1)), 0.25)
    grab, th, deep, r = st["grab"], st["th"], st["deep"], st["r"]
    build = float(np.clip(1 - s.togo / 16, 0, 1)) if s.togo < 90 else 0.0
    front = 1 - 0.72 * deep
    jag = st["noise"][(st["cell"] + int(st["clock"] * 8) * 137) % 1024]  # a new crackle twice a beat
    second = s.drops >= 2
    scene = s.scene % 4

    # the glass: the middle of every edge, breathing, narrower as the drop comes near
    rim = 1.865 + 0.02 * np.sin(st["clock"] * TAU / 16) + 0.07 * ear.thump * s.drive - 0.05 * build
    glass = np.clip((rim - r) / 0.03, 0, 1) * ~st["side"]
    add(rgb, c["glass"], glass * front * alive * (0.5 + 0.25 * ear.rumble * s.drive) * (1 - 0.6 * build))

    # one finger, on the left or right front post. It slides with the pitch of her voice.
    if h.note and h.held < 0.12 and h.since == 0 and st["rope"] < 0.25:
        st["post"] ^= 1
    st["finger"] = ease(st["finger"], 1.7 * h.pitch - 0.85, 0.5)
    st["rope"] = ease(st["rope"], h.shine * (0.45 + 0.55 * h.level), 0.35)
    touch = np.arctan2(st["finger"], 1.0 if st["post"] else -1.0)
    rope = st["rope"] * (1 - grab)

    # the threads: ends that wander over the glass, and lean to whatever touches it
    st["a"] = (st["a"] + beats * 0.09 * st["pace"] * (1 + 1.5 * s.drive)) % TAU
    wander = st["a"] + 0.35 * np.sin(st["clock"] * 0.31 * (1.3 + st["pace"]) + 9 * st["pace"])
    lean = rope * (0.55 + 0.45 * np.abs(st["pace"]))
    ang = wander + wrap(touch - wander) * lean
    v = np.stack((np.cos(ang), np.sin(ang), st["lift"] * (1 - lean) + 0.85 * lean + 0.25 * np.sin(st["clock"] * 0.4 + 7 * st["pace"])), 0)
    v = (v / np.linalg.norm(v, axis=0)).astype(np.float32)
    near_, shown = st["near"], (1 - grab) if scene != 2 else 1 - 0.35 * grab
    gap = np.sqrt(np.maximum(2 - 2 * (st["dirs"][near_] @ v), 0))
    wide = 0.12 + 0.03 * s.drive + 0.08 * ear.crack * s.drive
    core = np.clip(1.6 - 1.6 * gap / wide, 0, 1).max(axis=1)
    fray = np.clip(1 - np.abs(gap - wide * 1.9) / 0.05, 0, 1).max(axis=1) * (jag[near_] > 0.55)
    lit = alive * (1 - 0.7 * build) * shown
    sparks = c["thread"] * ((core**1.5 * 1.1 + fray * 0.5) * (0.55 + 0.45 * jag[near_]) * lit)[:, None]
    rgb[near_] += sparks + c["hot"] * (core**4 * 0.35 * lit)[:, None]

    # while the drums play without a chorus: arcs jump along the frame from one end to the other
    if s.drive > 0.5 or grab > 0.3:
        if ear.kick or ear.beat and ear.beats % 2 == 0:
            st["bolts"] = st["bolts"][-3:] + [[0.0, 1]]
            st["n"] += 1
            st["goal"][:] = f.cube.rng.uniform(0.15, 0.8, 2) * (1, -1) * (1 if st["n"] % 2 else -1)
        elif ear.snap:
            st["bolts"] = st["bolts"][-3:] + [[0.0, -1]]
    st["hands"] += (st["goal"] - st["hands"]) * (1 - np.exp(-beats / 0.18))
    st["bolts"] = [[age + beats, way] for age, way in st["bolts"] if age < 1.6]

    work = max(grab, 0.55 * s.drive)
    if work > 0.03:
        turn = 0.0
        if scene == 1:
            turn = 0.6 * np.sin(st["clock"] * TAU / 16)      # both hands slide round the glass
        elif scene == 3:
            turn = st["clock"] * TAU / 16                    # and go right the way round
        pairs = [(np.arctan2(st["hands"][0], -1) + turn, np.arctan2(st["hands"][1], 1) + turn, "thread")]
        if second and grab > 0.3:
            pairs.append((pairs[0][0] + np.pi / 2, pairs[0][1] + np.pi / 2, "skin"))
        for j, (a, b, tint) in enumerate(pairs):
            clockwise = (a - b) % TAU
            q = (a - th) % TAU
            over = q < clockwise                              # the way over the top, or underneath
            q = np.where(over, q / clockwise, (TAU - q) / (TAU - clockwise + 1e-6))
            braid = np.abs(np.sin(5 * q * np.pi - TAU * st["spin"] + 2 * deep))
            strand = np.clip((braid - 0.9 + 0.22 * jag) * 9, 0, 1)
            near = (deep < 0.25) + (0.5 if scene == 2 else 0.12) * (deep >= 0.75)
            near = near * ~st["side"]
            add(rgb, c[tint], strand * near * grab * alive * (0.55 + 0.3 * ear.rumble))
            for age, way in st["bolts"]:
                head = 1.25 * age / 0.55
                x = q if way > 0 else 1 - q
                x = x + 0.25 * deep
                tail = np.clip((head - x) * 14, 0, 1) * np.clip(1 - (head - x) / 0.42, 0, 1)
                on = tail * (over if (way > 0) ^ (j == 1) else ~over) * (0.45 + 0.55 * (jag > 0.3)) * near
                add(rgb, c["hot"], on * work * alive * 1.15)
            for a_ in (a, b):                                 # the palms
                palm = np.clip(1.5 - 1.5 * np.abs(wrap(th - a_)) / (0.22 + 0.12 * ear.thump), 0, 1) * (deep < 0.2)
                add(rgb, c["skin"], palm * grab * alive * 1.1)
    # the snare splits the glass: the four edges that run to the back spark
    if s.drive > 0.4:
        run = np.clip(1 - np.abs(deep - (1 - ear.crack)) / 0.2, 0, 1) * st["side"]
        add(rgb, c["deep"], run * s.drive * (0.4 + 0.6 * ear.crack) * (jag > 0.25))

    rgb *= s.light * (1 - 0.4 * rope)
    # her voice: the threads twist into one rope that ends at the fingertip
    if rope > 0.02:
        off = np.abs(wrap(th - touch))
        reach = 0.3 + 1.0 * st["rope"]
        taper = np.clip((reach - off) * 5, 0, 1) * (deep < 0.2)
        twist = np.abs(np.sin(7 * off + TAU * 1.5 * st["spin"] + 5 * deep))
        body = taper * np.clip((twist - 0.6) * 6, 0, 1) * (0.6 + 0.4 * jag)
        fade = np.clip(1 - off / reach, 0, 1)[:, None]
        rgb += (c["thread"] * (1 - fade**2) + c["hot"] * fade**2) * (body * rope * s.hero_light * alive * 1.1)[:, None]
    tip = np.clip(1.6 - 1.6 * np.abs(wrap(th - touch)) / 0.2, 0, 1) * (deep < 0.2)
    add(rgb, c["skin"], tip * h.shine * (1 - 0.6 * grab) * s.hero_light * alive * 1.2)
