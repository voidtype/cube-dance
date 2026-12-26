"""The wheel that turns the wrong way in old westerns. A hickory wheel with twelve pale spokes rolls
across the front of the cube, and the next one follows it. Each time the band moves on, the spokes
slow, stand dead still, then creep backwards, while red road dust always flies ahead of them.

The chorus lands on the standstill: the rim vanishes and twelve straight cream bars hang in the air,
odd and even ones trading places with the beat. After eight beats the rim comes back and it all rolls on.
Every sung syllable sets one spoke alight, the next one round. The kick is a rut: the wheel drops and
the road under it flares. In the last choruses the wagon gallops and the dust closes in.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Wagon Wheel", "artist": "Darius Rucker", "bpm": 148, "seconds": 298}
SWATCHES = {"hickory": "#a04a12", "cream": "#ffe2ae", "road": "#ff3512", "denim": "#1a3c86", "sun": "#ffa01c"}

SPOKES = 12
STEP = TAU / SPOKES
APART = 3.3   # metres from one axle to the next
RIM = 1.56


def setup(cube):
    at = Place(cube)
    x, y, z = np.asarray(cube.xyz, np.float32).T
    noise = np.fft.rfft(cube.rng.standard_normal(1024))
    dust = np.fft.irfft(noise * np.exp(-np.square(np.arange(513) / 60)))
    dust = (np.argsort(np.argsort(dust)) / 1024).astype(np.float32)
    front = np.clip((at.z + 1) / 2, 0, 1)
    return {
        "hero": Hero("voice", 260, 1200), "score": Score(), "at": at, "x": x, "y": y,
        "front": (0.09 + 0.91 * front**2.4).astype(np.float32),
        "face": (at.z > 0.8).astype(np.float32),
        "round": (np.arctan2(y, x) / TAU % 1.0 + 0.07 * at.z).astype(np.float32),
        "road": ((at.y < -0.8) * (0.25 + 0.75 * front)).astype(np.float32),
        "sky": ((at.y > 0.8) & (at.z < -0.8)).astype(np.float32),
        "low": np.clip(0.75 - 0.45 * at.y, 0.3, 1).astype(np.float32),
        "dust": dust, "off": 0.0, "turn": 0.0, "rate": 0.4, "blow": 0.0, "loose": 1.0, "rut": 0.0,
        "flare": np.zeros(SPOKES), "next": 0, "swap": 0, "bar": 0.0, "act": 1.0,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["flare"][:] = 0
        st["rut"] = st["bar"] = 0.0

    def ease(name, to, span):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / span))

    drive = s.drive
    gallop = s.drops >= 2 and s.scene >= 3 and s.since < 900
    hung = s.since < 8                      # the standstill the chorus lands on
    mode = s.scene % 4
    if s.drop:
        st["off"], st["turn"], st["loose"], st["rate"] = 0.0, 0.0, 0.0, 0.0

    # Steps of a spoke per beat. Clockwise is the way it really rolls.
    ease("rate", 0.0 if hung else (0.55, 0.22, 0.0, -0.42)[mode] * (1.7 if gallop else 1.0), 1.5)
    ease("loose", 0.0 if hung else 1.0, 0.7)
    ease("act", 0.35 + 0.65 * drive, 1.0)
    st["turn"] = (st["turn"] - st["rate"] * STEP * beats) % TAU
    if not hung:
        st["off"] = (st["off"] + beats * APART / (8 if gallop else 16) * (0.4 + 0.6 * drive)) % APART
    st["blow"] = (st["blow"] + beats * (0.035 + 0.075 * drive + 0.05 * gallop)) % 1.0
    if ear.beat:
        st["swap"] += 1
        st["bar"] = 1.0
    st["bar"] *= np.exp(-beats / 0.55)
    st["rut"] = max(st["rut"] * np.exp(-beats / 0.35), ear.thump * drive)

    # The wheels, side by side along the road
    dx = (st["x"] - st["off"] + APART / 2) % APART - APART / 2
    dy = st["y"] + 0.13 * st["rut"]
    r = np.hypot(dx, dy)
    k = (np.arctan2(dy, dx) - st["turn"]) / STEP
    which = np.floor(k + 0.5)
    aside = np.abs(k - which) * STEP * r     # metres from the middle of its spoke
    which = which.astype(int) % SPOKES
    trade = np.where(which % 2 == st["swap"] % 2, 1.0, 0.0)
    loose = st["loose"]
    held = r < RIM
    within = np.where(held, 1.0, 1 - loose)

    wide = 0.065 + 0.055 * trade * st["bar"] * drive + 0.075 * (1 - loose) * trade
    spoke = np.clip((wide - aside) / 0.03, 0, 1) * within
    # The six whose turn it is are pale, the six between them bare wood
    pale = spoke * trade * (0.42 + 0.33 * st["act"] * st["bar"] + 0.45 * (1 - loose)) * st["front"] * alive
    wood = spoke * (1 - trade) * (0.45 + 0.35 * (1 - loose)) * st["front"] * alive
    rgb += c["cream"] * pale[:, None] + c["hickory"] * wood[:, None]

    # The rim. It swells with the bass and jumps on the backbeat.
    thick = 0.07 + 0.08 * ear.rumble * drive
    rim = np.clip((thick - np.abs(r - RIM - 0.06)) / 0.03, 0, 1) * loose
    rgb += c["hickory"] * (rim * (0.45 + 0.35 * ear.rumble + 0.5 * ear.crack * drive) * st["front"] * alive)[:, None]

    # Road dust, thrown ahead all the time. It never slows down.
    grain = st["dust"][((st["round"] + st["blow"]) * 1024).astype(int) % 1024]
    much = (0.06 + 0.12 * drive + 0.05 * s.storm + 0.12 * gallop) * (0.3 + 0.7 * loose)
    fleck = np.clip((grain - 1 + much) * 9, 0, 1) * (1 - spoke)
    rgb += c["road"] * (fleck * st["low"] * (0.22 + 0.33 * ear.air + 0.25 * st["rut"]) * st["front"] * alive)[:, None]

    # The rut in the road, and a denim sky far behind
    rgb += c["road"] * (st["road"] * (1 - spoke) * ear.thump * drive * 0.75)[:, None]
    rgb += c["denim"] * (st["sky"] * (0.22 + 0.3 * ear.voice) * alive)[:, None]
    # On the drop the sun shows between the bars for a moment
    if s.since < 2:
        gap = np.clip((aside - 0.26) / 0.05, 0, 1) * st["face"]
        rgb += c["sun"] * (gap * 0.8 * np.exp(-s.since / 0.6))[:, None]
    rgb *= s.light

    # The singer: one spoke alight for each syllable, the next one round
    if h.note:
        st["next"] = (st["next"] - 1) % SPOKES
        st["flare"][st["next"]] = 1.0
    keep = st["flare"][st["next"]]
    st["flare"] *= np.exp(-beats / 0.9)
    if h.on:
        st["flare"][st["next"]] = max(keep * 0.98, 0.6)
    # Three-fold, so a lit one is always inside the front of the frame
    fl = np.maximum(st["flare"], np.maximum(np.roll(st["flare"], 4), np.roll(st["flare"], 8)))[which]
    blaze = np.clip((0.07 + 0.09 * fl - aside) / 0.03, 0, 1) * within * fl * st["front"]
    rgb *= (1 - 0.6 * blaze)[:, None]
    rgb += (c["sun"] * 1.05) * (blaze * alive * s.hero_light)[:, None]
