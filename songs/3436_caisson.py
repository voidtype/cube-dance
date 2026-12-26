"""Men digging under a river in an iron box. The bottom of the cube is a dry chamber full of
lamp-yellow, shut in by a hard rust-red ceiling, and black-green water leans on the box above it.
Every kick drops the box a hand's width and the lamps flare. Every clap is a shovel: it bites black
gaps out of the lit floor, and the clay goes up a front post in a bucket, a step a beat.

The voice from deep inside is the air they breathe: each word lets go a white bubble at the foot of
both front posts, which swells as it rises and bursts along the top edge. In a breakdown the river
comes down until one thin strip of lamplight is left. The drop is the blowout: white air punches up
through the water in columns, throws the river off the roof, and the box slams on to bedrock and
rings pale gold. Later the chamber is blown up to twice the height, and then the river turns.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "01. Hardrive - Deep Inside (Shadow Child Remix)", "artist": "", "bpm": 124.0, "seconds": 403}
SWATCHES = {"lamp": "#ffa81e", "river": "#00707a", "rust": "#d02c08",
            "clay": "#c4501c", "air": "#eefaff", "rock": "#ffe08a"}


INK = {name: i for i, name in enumerate(SWATCHES)}


def setup(cube):
    at = Place(cube)
    for name in ("x", "y", "z", "up"):
        setattr(at, name, getattr(at, name).astype(np.float32))
    # Which way is along the floor from the middle of each side, for shovels and for the ring
    along = np.where(np.abs(at.x) < np.abs(at.z), at.x, at.z)
    side = np.where(np.abs(at.x) < np.abs(at.z), np.where(at.z > 0, 0, 2), np.where(at.x > 0, 1, 3))
    return {"hero": Hero("voice", 250, 1100), "score": Score(), "at": at, "along": along,
            "plate": ((along + 1) * 5.999).astype(int) + 12 * side,  # twelve floor plates a side
            "legs": (np.abs(at.x) > 0.82) & (np.abs(at.z) > 0.82),
            "ink": np.zeros((len(SWATCHES), cube.n), np.float32),
            # Full on the front, the two side floors half lit, nothing on the back
            "near": np.where(at.z > 0.6, 1.0, np.where((at.up < 0.12) & (at.z > -0.6), 0.5, 0.0)).astype(np.float32),
            "front": at.z > 0.6, "dug": np.zeros(48), "bubbles": [], "slams": [], "roof": 0.3,
            "drop_by": 0.0, "sink": 0.0, "flow": 0.0, "bucket": 0.0, "step": 0, "blow": 9.0,
            "jet": 0.0, "jets": 0, "water": 0.7}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats, y = s.ear, dt / s.span, g.up
    if f.discontinuity:
        st["bubbles"].clear(), st["slams"].clear()
        st["blow"] = 9.0
        st["dug"][:] = 0
    alive = min(1.0, 3 * f.energy)
    w = st["ink"]                                      # how much of each colour, mixed at the end
    w.fill(0)
    drive, storm = s.drive, s.storm
    build = float(np.clip(1 - s.togo / 8, 0, 1)) if s.togo < 90 else 0.0
    scene = s.scene % 3 if storm > 0.5 else 0
    if s.drop:
        st["blow"] = 0.0
    st["blow"] = min(99.0, st["blow"] + beats)
    blow = st["blow"]

    # --- the box: how high its ceiling is, and the kick that sinks it ---
    if ear.beat and drive > 0.35:
        st["sink"] = 1.0
        st["step"] += 1
        if storm > 0.5 or st["step"] % 2 == 0:
            st["slams"] = st["slams"][-3:] + [0.0]
    st["sink"] *= np.exp(-beats / 0.35)
    calm = 1 - drive
    want = 0.34 - 0.03 * (st["step"] // 8 % 4)       # a notch deeper every two bars
    want = want + storm * (0.12 if scene == 0 else 0.30 if scene == 1 else 0.16)
    want = want * (1 - 0.5 * calm) * (1 - 0.6 * build)
    st["roof"] += (want - st["roof"]) * (1 - np.exp(-beats / 0.6))
    roof = st["roof"] + 0.10 * st["sink"] * drive
    if blow < 1:                                       # it falls from the top of the river
        roof = 1.0 - (1.0 - roof) * min(1.0, blow * 1.15) ** 3
    inside = np.clip((roof - y) / 0.012, 0, 1)

    # --- the river outside: bands of weight sliding down on to the ceiling ---
    st["flow"] += beats * (0.10 + 0.16 * drive + 0.2 * build)
    st["water"] += ((0.62 + 0.38 * max(calm, storm)) - st["water"]) * (1 - np.exp(-beats / 4))
    top = st["water"] + 0.035 * np.sin(3 * g.x + 2 * st["flow"] * 6.283) * calm
    if scene == 2:   # the river turns: leaning bands run across the front instead
        lean = y * 1.6 + 0.8 * g.x * np.sign(g.z + 1e-6)
    else:
        lean = y * 2.4 + 0.12 * np.abs(st["along"])
    band = (lean + st["flow"]) % 1.0
    wet = np.clip((band - 0.42) * 14, 0, 1) * np.clip((top - y) * 40, 0, 1) * (1 - inside)
    weight = (0.26 + 0.44 * ear.rumble * drive + 0.12 * calm) * (1 - 0.65 * build) * alive
    w[INK["river"]] += wet * band * weight * 1.3 * st["near"]

    # --- the chamber: lamps, plates dug away by the claps ---
    if ear.snap and drive > 0.3:
        first = int(f.cube.rng.integers(0, 3))
        for side in range(4):                         # every third or so plate, all four sides
            st["dug"][side * 12 + (first + np.arange(0, 12, 3)) % 12] = 1.0
        st["bucket"] = 0.0
        st["jet"] = 1.0
        st["jets"] += 1
    st["dug"] *= np.exp(-beats / 0.7)
    st["jet"] *= np.exp(-beats / 0.45)
    lamp = (0.34 + 0.55 * st["sink"] * drive + 0.12 * calm) * alive * (1 - 0.5 * build)
    bite = 1 - np.clip(st["dug"][st["plate"]] * 1.6, 0, 1) * ~st["legs"] * (y < 0.25)
    glow = 0.55 + 0.45 * np.clip(1 - y / max(roof, 0.05), 0, 1)
    floor = inside * bite * glow * lamp * st["near"]
    w[INK["lamp"]] += floor * (1 - 0.6 * storm)
    w[INK["rock"]] += floor * (0.6 * storm)
    # The iron ceiling, always the hardest line there is
    rim = np.clip(1.5 - np.abs(y - roof) / 0.022, 0, 1)
    w[INK["rust"]] += rim * (0.1 + 0.9 * st["front"]) * (0.55 + 0.6 * st["sink"]) * alive

    # --- clay going up the front posts, a step a beat ---
    st["bucket"] += beats
    if drive > 0.3 and st["bucket"] < 5:
        whole = np.floor(st["bucket"])
        lift = whole + np.clip((st["bucket"] - whole) * 4, 0, 1)
        lump = np.clip(1.6 - np.abs(y - roof - 0.04 - lift * 0.17) / 0.035, 0, 1) * st["legs"]
        w[INK["clay"]] += lump * (~inside.astype(bool)) * 1.1 * drive * (1 - build)

    # --- the ring in the bedrock: from the middle of each side out to the posts and up them ---
    if st["slams"]:
        st["slams"] = [v + beats for v in st["slams"] if v < 1.6]
        far = np.abs(st["along"]) + np.maximum(y - 0.12, 0) * 1.2
        for v in st["slams"]:
            ring = np.clip(1.5 - np.abs(far - v * 1.7) / 0.14, 0, 1) * (st["legs"] | (y < 0.15))
            w[INK["rock"]] += ring * (0.25 + 0.85 * storm) * np.exp(-v / 0.8) * drive

    # --- air: columns through the water on the claps, once the river has been broken ---
    if storm > 0.4 and st["jet"] > 0.03:
        reach = roof + (1 - st["jet"] ** 2) * 1.3
        odd = st["jets"] % 2 == 0
        pick = st["legs"] & ((g.x * np.sign(g.z) > 0) == odd) if scene != 1 else st["legs"]
        col = pick & (y > roof) & (y < reach)
        w[INK["air"]] += col * st["jet"] * storm * 1.1
        lid = (y > 0.90) & (np.abs(st["along"]) > 1.05 - (1 - st["jet"]) * 0.9)
        w[INK["air"]] += lid * st["jet"] * storm * 0.5

    w *= s.light
    # --- the blowout ---
    if blow < 4:
        front = blow * 1.7
        col = st["legs"] * np.clip((front - y) * 10, 0, 1) * np.clip((y + 0.9 - front * 0.55) * 4, 0, 1)
        spread = (y > 0.88) * np.clip((front - 0.9 - (1 - np.abs(st["along"]))) * 8, 0, 1)
        w[INK["air"]] += (col + spread) * np.exp(-blow / 1.5)

    # --- the voice: bubbles up the front posts, bursting along the top ---
    if h.note and (not st["bubbles"] or st["bubbles"][-1][0] > 0.55):
        st["bubbles"] = st["bubbles"][-4:] + [[0.0, h.pitch]]
    w *= 1 - 0.35 * h.shine
    st["bubbles"] = [b for b in st["bubbles"] if b[0] < 1.75]
    for b in st["bubbles"]:
        b[0] += beats * 0.62
        rise = b[0]
        if rise < 1:
            size = 0.05 + 0.08 * rise
            lit = np.clip(2 - 2 * np.abs(y - rise) / size, 0, 1) * st["legs"] * np.where(st["front"], 1, 0)
        else:
            head = 1 - (rise - 1) * 1.6               # along the top edge, in to the middle
            lit = np.clip(2 - 2 * np.abs(np.abs(st["along"]) - head) / 0.16, 0, 1) * (y > 0.88)
            lit = lit * np.clip(2.4 - (rise - 1) * 3, 0, 1) * np.where(st["front"], 1, 0)
        w[INK["air"]] += lit * (0.8 + 0.4 * h.level) * alive * s.hero_light
    mouth = st["front"] & (y < 0.10)                   # and the voice itself lies along the front floor
    word = np.abs(st["along"]) < 0.15 + 0.75 * h.level
    w[INK["air"]] += (mouth & word) * h.shine * h.level * 0.9 * alive * s.hero_light
    rgb += w.T @ np.array([c[name] for name in SWATCHES], np.float32)
