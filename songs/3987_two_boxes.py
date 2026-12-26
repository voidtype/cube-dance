"""A ballot with two boxes and the same word next to both. The front of the cube is two empty chalk
brackets with a gap between them, and a fat magenta felt pen dithers along them: on every "yeah" it lunges
at one box, then the other, and leaves wet ink behind. The boxes take turns with the kick and never decide.
The drop ticks both: down-up, down-up, one huge stroke down a post, along the floor and up the far post,
bursting the chalk. Then it can't be stopped, and ticks get slashed on the floor, the roof and every side, always
coming back to the front. The second time two pens cross each other and the ink runs down the posts.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Yeah Yeah (D. Ramirez Vocal Remix)", "artist": "Bodyrox", "bpm": 128, "seconds": 172}
SWATCHES = {"chalk": "#e8eee6", "pen": "#ff0a86", "stain": "#a8004e", "wet": "#ffb0dc"}

FRONT, RIGHT, BACK, LEFT, FLOOR, ROOF = range(6)
# Which sides each beat slashes. The front is never left out for more than a beat.
ROUNDS = (
    ((FRONT,), (FRONT,), (FRONT, LEFT), (FRONT, RIGHT)),
    ((FRONT, FLOOR), (LEFT, RIGHT), (FRONT, ROOF), (LEFT, RIGHT, FLOOR)),
    ((FRONT, BACK), (FLOOR, ROOF), (FRONT, LEFT), (FRONT, ROOF, RIGHT)),
    ((FRONT, RIGHT, BACK, LEFT), (ROOF,), (FRONT, RIGHT, BACK, LEFT), (FLOOR, ROOF)),
)
# Where the pen dithers to, in sides of the front square: 0 is bottom middle, 2 top middle, either way round
DITHER = (-0.5, -0.9, 0.5, 0.2, 0.9, -0.4, -1.4, 1.0, 0.4, 1.5, -1.0, -0.2)


def tick(u, v, face):
    """How far along the stroke each light is: a short way down, along, and all the way up. 9 is off it."""
    p = np.full(len(u), 9.0, np.float32)
    down, along, up = face & (u < -0.78) & (v < 0.25), face & (v < -0.78), face & (u > 0.78)
    p[along] = 0.22 + 0.33 * (u[along] + 1) / 2
    down &= v + 1 > u + 1
    p[down] = 0.22 * (0.25 - v[down]) / 1.25
    up &= v + 1 > 1 - u
    p[up] = 0.55 + 0.45 * (v[up] + 1) / 2
    return p


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    sides = ((x, y, z), (-z, y, x), (-x, y, -z), (z, y, -x), (x, -z, -y), (x, -z, y))
    front = z > 0.74
    # The way round the front square from bottom middle, -2 to 2, left is negative
    ax = np.abs(x)
    way = np.where(-y >= ax, 0.5 * ax, np.where(y >= ax, 2 - 0.5 * ax, 1 + 0.5 * y)) * np.where(x < 0, -1, 1)
    return {
        "hero": Hero("voice", 300, 1300), "score": Score(), "at": at, "front": front, "way": way.astype(np.float32),
        "paths": [[tick(m * u, v, d > 0.74) for m in (1, -1)] for u, v, d in sides],
        "box": [(front & (m * x > 0.3)).astype(np.float32) for m in (-1, 1)],
        "shoulder": [((z <= 0.74) & (m * x > 0.74)).astype(np.float32) for m in (-1, 1)],
        "hatch": ((x + y + z) * 5 % 1.0 < 0.5).astype(np.float32),
        "ink": np.zeros(cube.n, np.float32), "wet": np.zeros(cube.n, np.float32),
        "ticks": [], "pen": -0.5, "to": -0.5, "step": 0, "turn": np.array([1.0, 0.0]), "burst": 0.0,
        "yeah": np.zeros(2), "last": 0, "lunge": 0.0, "squeak": 0.0,
    }


def stroke(age):
    """Down fast, a tiny stop on the corner, then the long slash up. Ages are in beats."""
    return np.interp(age, (0, 0.2, 0.3, 0.85), (0, 0.24, 0.27, 1.03))


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, at = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["ticks"].clear()
        st["ink"][:] = st["wet"][:] = 0
    ink, wet = st["ink"], st["wet"]
    full = s.drive * min(1.0, 3 * f.energy)
    ticking = s.drops > 0 and s.drive > 0.55 and s.togo > 6
    wild = s.storm > 0.7
    # The last bars before a drop hold their breath: boxes shut down to their corners
    breath = float(np.clip((s.togo - 1) / 9, 0.12, 1)) if s.togo < 10 else 1.0

    # --- the ink dries
    ink *= np.exp(-beats / (0.55 if not ticking else 0.8 if s.drops < 2 else 0.95))
    wet *= np.exp(-beats / 0.22)

    # --- ticks
    if s.drop:
        st["burst"] = 1.0
        st["ticks"] = [[side, m, 0.0] for side in (FRONT, LEFT, RIGHT) for m in (0, 1)]
    elif ear.beat and ticking:
        n = st["step"]
        if wild:
            sides = ROUNDS[(s.scene + (2 if s.drops > 1 else 0)) % 4][n % 4]
            st["ticks"] += [[side, (n // 2 + n) % 2, 0.0] for side in sides]
            if s.drops > 1 and n % 2 == 0:
                st["ticks"].append([FRONT, (n // 2 + n + 1) % 2, 0.0])
        elif n % 2 == 0:
            st["ticks"] += [[side, n // 2 % 2, 0.0] for side in (FRONT, (LEFT, FLOOR, RIGHT, ROOF)[n // 2 % 4])]
    for one in st["ticks"]:
        was = stroke(one[2])
        one[2] += beats
        now, p = stroke(one[2]), st["paths"][one[0]][one[1]]
        fresh = (p <= now) & (p >= was - 0.03)
        ink[fresh] = 1.0
        wet[fresh] = 1.0
    st["ticks"] = [one for one in st["ticks"] if one[2] < 0.9]
    if s.drops > 1 and wild:  # it runs down the posts
        run = (at.up * 2.2 + 0.5 * at.lane + 0.55 * f.t / s.span) % 1.0 < 0.2
        ink[run & at.post] = np.maximum(ink[run & at.post], 0.5 * full)

    # --- the pen makes up its mind, and changes it
    st["lunge"] *= np.exp(-beats / 0.35)
    st["squeak"] *= np.exp(-beats / 0.3)
    st["yeah"] *= np.exp(-beats / 0.5)
    if ear.beat:
        st["step"] += 1
        st["turn"][st["step"] % 2] = 1.0
        st["to"] = DITHER[st["step"] % len(DITHER)]
    if h.note:
        st["last"] ^= 1
        st["yeah"][st["last"]] = 1.0
        st["lunge"] = 1.0
        st["to"] = (1.35 if st["last"] else -1.35) * (0.7 + 0.4 * h.pitch)
    if ear.snap:
        st["squeak"] = 1.0
    st["turn"] *= np.exp(-beats / 0.7)
    before = st["pen"]
    st["pen"] += (st["to"] - st["pen"]) * (1 - np.exp(-beats / 0.16))
    shake = 0.05 * np.sin(2 * np.pi * f.t / s.span * 2)
    lo, hi = sorted((before, st["pen"]))
    fat = 0.13 + 0.10 * st["lunge"] + 0.05 * ear.rumble
    way = st["way"] - shake
    nib = st["front"] & (way > lo - fat) & (way < hi + fat)
    if not (ticking and wild):
        ink[nib] = np.maximum(ink[nib], 0.35 + 0.6 * st["lunge"])

    # --- the two boxes, in chalk
    st["burst"] *= np.exp(-beats / 1.2)
    boxes = 1.0 if not ticking else 0.45 if not wild else 0.0
    alive = min(1.0, 0.25 + 3 * f.energy)
    for k in (0, 1):
        level = boxes * alive * (0.05 + 0.10 * (1 - full) + full * 0.9 * st["turn"][k] ** 1.6)
        reach = 1.0 if breath >= 1 else 0.15 + 0.85 * breath
        shut = np.abs(at.y) > 1 - reach if reach < 1 else 1.0
        rgb += c["chalk"] * (st["box"][k] * level * shut)[:, None]
        # the chalk has a side to it, so a box is a box from the wings too
        rgb += c["chalk"] * (st["shoulder"][k] * st["hatch"] * boxes * alive * breath * (0.04 + 0.6 * full * st["turn"][k] ** 1.6))[:, None]
    if st["burst"] > 0.02:  # bust: the outlines fly back along the sides in pieces
        fly = np.abs((1 - at.z) / 2 - (1 - st["burst"])) < 0.22
        rgb += c["chalk"] * (fly * st["hatch"] * st["burst"] ** 0.6)[:, None]
    squeaks = None
    # The snare squeaks: hatching scratched through whatever's inked, and along the roof
    if st["squeak"] > 0.03:
        where = np.maximum((ink > 0.12) * 0.55, (at.y > 0.8) & st["front"] & (at.x * (1 if st["last"] else -1) > 0.3)) * (1 - st["hatch"])
        squeaks = c["chalk"] * (where * st["squeak"] * full * 0.7)[:, None]

    # --- what's written
    boom = 0.62 + 0.38 * ear.rumble
    rgb *= (1 - np.clip(ink * 4, 0, 1))[:, None]  # felt pen covers chalk
    rgb += c["stain"] * (np.clip(ink * 3.2, 0, 1) * (ink > 0.12) * 0.42 * breath)[:, None]
    rgb += c["pen"] * (ink ** 1.4 * boom * breath)[:, None]
    if squeaks is not None:
        rgb += squeaks
    rgb *= s.light

    # --- the voice: the nib itself, and in the drop a dot over each box in turn
    if not (ticking and wild):
        rgb[nib] = np.maximum(rgb[nib] * 0.3, c["pen"] * (0.75 + 0.25 * h.level) * alive * s.hero_light)
        core = nib & (np.abs(way - st["pen"]) < 0.05 + 0.08 * st["lunge"])
        rgb[core] = c["wet"] * alive * s.hero_light
    rgb += c["wet"] * (wet * 0.75)[:, None]
    if ticking:
        for k in (0, 1):
            if st["yeah"][k] > 0.04:
                dot = st["box"][k] * (np.hypot(np.abs(at.x) - 1, at.y - 1) < 0.25 + 0.55 * st["yeah"][k])
                glow = dot * min(1.0, 1.4 * st["yeah"][k])
                rgb *= (1 - 0.8 * glow)[:, None]
                rgb += c["wet"] * (glow * s.hero_light)[:, None]
