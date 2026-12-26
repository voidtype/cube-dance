"""A 1974 car chase over San Francisco. The hills are burnt-brick blocks that march past in steep steps, so one
front post is a summit while the other is a valley, each with a painted yellow kerb on top. A long tan saloon
laps the front face: along the floor, up the hill, off the crest, a hang over the roof, and a hard landing on
squashed springs that throws sparks along the floor. A chrome hubcap works loose and rolls ahead of it.
At the drop the hubcap wins: a big spinning chrome disc that slams from post to post on the wah, going off the
roof or the road in between, and splits a white dent up and down whatever it hits. Then they race nose to tail,
then there are two hubcaps. After the second drop the whole city hangs upside down from the roof.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Be Funky", "artist": "Father Funk/TWOGOOD", "bpm": 120, "seconds": 300}
SWATCHES = {"tan": "#ff9e45", "paint": "#ffc400", "chrome": "#e8f4ff", "brick": "#c43a00", "tail": "#ff0a14", "glint": "#3a9cff"}
KNOBS = {"car": Knob(1.0, 0.2, 1.3), "hills": Knob(1.0, 0.2, 1.4), "hubcap": Knob(1.0, 0.3, 1.2)}
PADS = {"clang": Pad("fire", "chrome"), "chase": Pad("hold", "tan")}
STEPS = 7


def setup(cube):
    at = Place(cube)
    # The front is the picture. The back is the same picture turned half round, so all four posts differ
    x = np.where(at.z >= 0, at.x, -at.x).astype(np.float32)
    y = at.y.astype(np.float32)
    lap = np.where(np.abs(x) > np.abs(y), np.where(x > 0, 1.5 + y / 2, 3.5 - y / 2),
                   np.where(y > 0, 2.5 - x / 2, 0.5 + x / 2)) % 4      # floor, right post, roof, left post
    return {"hero": Hero("stab", 300, 2000), "score": Score(), "at": at, "x": x, "y": y, "lap": lap.astype(np.float32),
            "face": np.abs(at.z) > 0.72, "wave": np.sin(at.around * 4 * np.pi), "wave2": np.cos(at.around * 4 * np.pi),
            "clock": 0.0, "last": 0.0, "squash": 0.0, "scroll": 0.0, "lead": 0.0, "spin": 0.0, "since": 9.0, "fly": 1.0,
            "from": (-0.9, 0.0), "to": (0.9, 0.2), "roof": 1, "bounces": 0, "hit": [], "chase": False,
            "smoke": np.zeros(cube.n, np.float32)}


def drive(q):
    """Eight beats round: along the floor, up the hill, off the crest, hang, and down hard."""
    return float(np.interp(q % 8, (0, 2.4, 4.0, 4.6, 6.6, 7.2, 7.6, 8), (0, 1, 2, 2.38, 2.62, 3, 3.35, 4)))


def spot(lap):
    """Where on the face a place on the lap is."""
    i, part = int(lap % 4), lap % 1
    a = 2 * part - 1
    return ((a, -1.0), (1.0, a), (-a, 1.0), (-1.0, -a))[i]


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, at, x, y, lap, face = st["hero"], st["at"], st["x"], st["y"], st["lap"], st["face"]
    s = st["score"].follow(f, h)
    ear, beats, alive = s.ear, f.dt / s.span, min(1.0, 4 * f.energy)
    if f.discontinuity:
        st.update(hit=[], lead=0.0, fly=1.0, chase=False)
        st["smoke"][:] = 0
    st["chase"] = s.since < 34 or s.storm > (0.45 if st["chase"] else 0.65)
    chase = st["chase"] or f.pad["chase"].active
    act = s.scene % 3 if chase else -1           # 0 the hubcap slams about, 1 nose to tail, 2 two hubcaps
    if s.drops % 2 == 0 and chase:
        act = (0, 2, 1)[act]
    hung = chase and s.drops > 0 and s.drops % 2 == 0

    # --- the clock leans on to the beat, so the landing falls on one
    st["clock"] += beats * (2.0 if chase else 1.0)
    if ear.beat:
        st["clock"] += 0.35 * (np.round(st["clock"]) - st["clock"])
    if s.drop:
        st["clock"] = np.round(st["clock"] / 8) * 8.0
    phase = st["clock"] % 8
    if phase < st["last"] - 4 or s.drop:
        st["squash"] = 1.0
    st["last"] = phase
    st["squash"] *= np.exp(-beats / 0.7)
    car = drive(phase)

    # --- the hills: they jump along on every half beat, and flatten out before a drop
    st["scroll"] += beats * (1.0 if chase else 0.5)
    if ear.beat:
        st["scroll"] += 0.35 * (np.round(st["scroll"] * 2) / 2 - st["scroll"])
    turn = np.floor(st["scroll"] * 2 + 0.05) * np.pi / 4
    wave = 0.5 + 0.5 * (st["wave"] * np.cos(turn) - st["wave2"] * np.sin(turn))
    tall = np.clip(s.togo / 12, 0, 1) * (0.84 + 0.22 * ear.rumble if chase else 0.45 + 0.4 * s.drive)
    top = np.floor(wave * tall * (STEPS + 0.4))
    height = (1 - at.up if hung else at.up) * STEPS
    step = np.floor(np.minimum(height, STEPS - 0.01))
    solid = (step < top) & (height % 1 < 0.66)   # a dark joint between the courses
    kerb = solid & (step == top - 1)
    ground = (0.30 + 0.45 * ear.thump) if chase else 0.20 + 0.15 * ear.thump
    rgb += (solid * ground * k["hills"] * alive)[:, None] * c["brick"]
    rgb[kerb] = c["paint"] * (0.45 + 0.5 * max(ear.crack, 0.5 * ear.thump) if chase else 0.4) * k["hills"] * alive

    # --- the saloon: white in front, red behind, flat and wide when it lands. Tail lights smear at speed
    long = 0.17 * (1 + 0.4 * st["squash"]) * (1.2 if 4 < phase < 7.6 else 1.0) * (1.15 if chase else 1.0)
    gap = (lap - car + 2) % 4 - 2                # ahead of the car is positive
    rgb[face & (np.abs(gap) < long + 0.13)] = 0  # a dark outline keeps it solid against the hill
    if chase:
        smear = face & (gap < -long - 0.05) & (gap > -long - 0.42)
        rgb[smear] = c["tail"] * 0.65 * alive
    body = face & (np.abs(gap) < long)
    rgb[body] = c["tan"] * 0.9 * k["car"] * alive
    rgb[body & (gap > long - 0.06)] = c["chrome"] * 0.9 * k["car"] * alive
    rgb[body & (gap < 0.07 - long)] = c["tail"] * k["car"] * alive
    if st["squash"] > 0.1:                       # sparks run along the floor from where it landed
        out = np.abs(x + 1 - 0.3 - (1 - st["squash"]) * 1.8)
        rgb[face & (out < 0.16) & (y < -0.75)] = c["paint"] * min(1, 1.6 * st["squash"]) * alive
    rgb *= s.light

    # --- the hubcap
    bright = min(1.0, k["hubcap"] * s.hero_light * alive)
    st["since"] += beats
    st["hit"] = [(a, b, age + beats) for a, b, age in st["hit"] if age + beats < 1.1]
    st["spin"] += beats * (2.6 if chase else 1.2)
    if act in (0, 2):
        if (h.note and st["since"] > 0.7) or (st["since"] > 1.6 and ear.beat) or s.drop or f.pad["clang"].pressed:
            st["bounces"] += 1                   # it leaves for the other post. An open wah hits higher up
            side = 1 if st["bounces"] % 2 else -1
            st["from"], st["to"] = st["to"], (0.92 * side, float(np.clip(1.8 * h.pitch - 0.8, -0.7, 0.7)))
            st["roof"] = -st["roof"]
            st["fly"], st["since"] = 0.0, 0.0
        was = st["fly"]
        st["fly"] = min(1.0, st["fly"] + beats / 0.4)
        if was < 1 <= st["fly"]:
            st["hit"] = (st["hit"] + [(*st["to"], 0.0)])[-4:]
        (ax, ay), (bx, by), t = st["from"], st["to"], st["fly"]
        cx = ax + (bx - ax) * t                  # off the roof or the road on the way over
        cy = np.interp(t, (0, 0.5, 1), (ay, 0.92 * st["roof"], by))
        places, size = [(cx, cy)] + ([(-cx, -cy)] if act == 2 else []), 0.50
        for a, b, age in st["hit"]:              # the dent: two hard white pieces part up and down the post
            for way in (1, -1) if act == 2 else (1,):
                mine = face & (x * a * way > 0.5)
                off = np.abs(y - b * way)
                rgb[mine & (off < 1.5 * age) & (off > 1.5 * age - 0.5)] = c["glint"] * 0.6 * (1.1 - age) * bright
                rgb[mine & (np.abs(off - 1.5 * age) < 0.15 * (1.3 - age))] = c["chrome"] * bright
    else:                                        # it rolls ahead of the car. A note kicks it on and swells it
        st["lead"] = st["lead"] * np.exp(-beats / 1.2) + (0.28 if h.note and st["lead"] < 0.5 else 0)
        places = [spot(car + 0.62 + st["lead"])]
        size = 0.42 if chase else 0.24 + 0.12 * h.level
    st["smoke"] *= np.exp(-beats / 0.25)
    flat = st["smoke"] > 0.12
    rgb[flat] = np.maximum(rgb[flat], (st["smoke"][flat] * 0.65 * bright)[:, None] * c["glint"])
    for cx, cy in places:                        # a rim, a hub and three turning spokes with real dark between
        dx, dy = x - cx, y - cy
        far = np.hypot(dx, dy)
        m = np.flatnonzero(face & (far < size + 0.08))
        d = far[m]
        spokes = np.cos(3 * (np.arctan2(dy[m], dx[m]) - st["spin"] * 1.7)) > -0.1
        shine = ((d < 0.3 * size) | (d > 0.74 * size) | spokes) & (d < size)
        rgb[m] = (shine * bright)[:, None] * c["chrome"]
        st["smoke"][m[d < size]] = 1.0 if chase else 0.6
