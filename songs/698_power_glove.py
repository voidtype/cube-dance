"""A giant power glove has hold of the front of the cube. Four fat fingers of steel-blue light grip one side of the frame with
bare black between them, and the outer two reach along its neighbours. Each synth stab flexes one finger, solid and bright,
with its orange knuckle button lit. Every eight bars the hand lets go and grabs another side. The drop closes it into a fist:
the gaps shut, the knuckles flare from orange to near white, and on the kick they slam along both posts and hit the far side,
with everything else black."""
import math
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Power Glove", "artist": "Knife Party", "bpm": 128.0, "seconds": 261}
SWATCHES = {"steel": "#4c84ff", "button": "#ff5a00", "spark": "#fff0c8"}
KNOBS = {"grip": Knob(1.0, 0.2, 1.4)}
PADS = {"fist": Pad("fire", "button"), "flex": Pad("fire", "steel")}
PLAY = (1, 2, 0, 3, 1, 3, 2, 0)  # the order the synth uses the fingers in
HOLDS = (0, 1, 2, 3)  # the side it grips: top, right, floor, left


def setup(cube):
    g = Place(cube)
    x, y = g.x.astype(np.float32), g.y.astype(np.float32)
    face = np.abs(g.z) > 0.75
    grips = []
    for u, v in ((x, y), (-y, x), (-x, -y), (y, -x)):  # u runs along the gripped side, v is 1 there and -1 across from it
        side = v > 0.75
        outer = np.abs(u) > 0.70
        finger = np.where(u < -0.70, 0, np.where(u < 0, 1, np.where(u <= 0.70, 2, 3)))
        inner = side & ~outer & (np.abs(np.abs(u) - 0.35) < 0.24)
        knuckle = np.where(outer, v > 0.75, inner & (np.abs(np.abs(u) - 0.35) < 0.11))
        grips.append({"u": u, "v": v, "side": side & face, "finger": finger, "outer": outer & face, "inner": inner & face,
                      "knuckle": knuckle & face, "far": (v < -0.75) & face & (np.abs(np.abs(u) - 0.35) < 0.24)})
    return {"hero": Hero("stab", 300, 2200), "score": Score(), "grips": grips, "near": np.where(g.z > 0, 1.0, 0.42).astype(np.float32),
            "face": face, "press": np.zeros(4, np.float32), "turn": 0, "fist": 9.0, "shut": 0.0, "hold": 1.0, "idle": 0.0,
            "grab": 0, "new": 9.0, "beat": 0, "slam": 0.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["press"][:] = 0
        st.update(fist=9.0, shut=0.0, new=9.0)
    alive = min(1.0, 3 * f.energy)
    storm = s.drops > 0 and s.drive > 0.5 and (s.storm > 0.5 or s.since < 8)

    # --- which side it has hold of. It lets go for half a beat and grabs the next
    grab = HOLDS[(s.scene + max(0, s.drops - 1)) % 4] if s.drops else HOLDS[(s.opened // 32) % 4]
    if s.drop:
        grab = 0 if s.drops % 2 else 2  # the fist comes down, and next time it's an uppercut
    elif s.drops and s.scene == 0:
        grab = 0 if s.drops % 2 else 2
    if grab != st["grab"]:
        st["grab"], st["new"] = grab, 0.0
    st["new"] += beats
    taken = float(np.clip(st["new"] / 0.5, 0, 1))
    g = st["grips"][st["grab"]]

    # --- the fingers
    press = st["press"]
    press *= math.exp(-beats / 0.55)
    st["idle"] += beats
    if h.note or f.pad["flex"].pressed:
        press[PLAY[st["turn"] % 8]] = 1.0
        st["turn"] += 1
    rest = 0.55 * np.clip(np.cos((st["idle"] / 4 - np.arange(4) * 0.5) * np.pi), 0, 1) ** 3 * (1 - 0.6 * s.drive)
    flex = np.maximum(press, rest).astype(np.float32)

    # --- the fist: shut on the drop, then on every other beat while the chorus runs
    if ear.beat:
        st["beat"] += 1
    if s.drop:
        st["beat"] = 0
    heavy = s.drop or storm and ear.beat and st["beat"] % 2 == 0 and st["fist"] > 1.2
    if heavy or f.pad["fist"].pressed:
        st["fist"] = 0.0
    st["fist"] += beats
    fist = st["fist"]
    shut = 1.0 if fist < 1.25 and (storm or s.since < 8 or not s.drops and fist < 1.2) else 0.0
    st["shut"] += (shut - st["shut"]) * (1 - math.exp(-beats / (0.03 if shut else 0.15)))
    shut = st["shut"]

    # Before a drop it opens its hand, one finger after another
    goal = float(np.clip((s.togo - 1) / 7, 0.15, 1)) if s.togo < 8 else 1.0
    st["hold"] += (goal - st["hold"]) * (1 - math.exp(-beats / 0.25))
    if s.since < 2:
        st["hold"] = 1.0
    hold = st["hold"]
    k = f.knob["grip"] * alive * taken

    # Open hand: a dim solid block for each finger, bright and longer when it plays
    v, near = g["v"], st["near"]
    mine = flex[g["finger"]]
    reach = 1 - (0.55 + 1.25 * mine * hold)  # how far along the neighbour sides the outer two go
    limb = g["inner"] | g["outer"] & (v > reach)
    open_ = limb * (0.20 + 0.18 * s.drive + 0.85 * mine) * hold
    tap = g["far"] * np.clip(2 * mine - 0.9, 0, 1) * 0.9  # the middle two reach right over to tap the far side
    knuckle = g["knuckle"] * np.clip(1.5 * mine - 0.25, 0, 1)
    steel = np.maximum(open_, tap) * (1 - shut) * (knuckle < 0.05)  # the button is orange and nothing else
    button = knuckle * (1 - shut) * (0.4 + 0.6 * hold)
    spark = np.zeros_like(steel)

    # Fist: one solid lump, the knuckles white hot, then the slam down both posts
    if shut > 0.02:
        big = 1.25 if s.since < 8 else 1.0
        fall = min(1.0, max(0.0, (fist - 0.12) / 0.38)) ** 2  # it lands on the half beat
        lump = 1 - 2 * fall
        block = g["side"] * (1.0 if fall < 0.4 else 0.35)
        ram = g["outer"] & (v < 1.0) & (v > lump - 0.12) & (v < lump + 0.62)
        trail = g["outer"] & (v >= lump + 0.4)
        hit = (v < -0.75) & st["face"] if fall >= 1 else np.zeros_like(limb)
        after = math.exp(-max(0.0, fist - 0.5) / (0.9 if s.since < 8 else 0.5))
        heat = math.exp(-fist / 0.35)
        button += shut * big * (block * (0.45 + 0.55 * heat) + ram * 1.0 + hit * after)
        spark += shut * (block * heat * 0.9 + ram * 0.35 + hit * (after ** 3) * 0.7)
        steel += shut * trail * 0.55 * big
    warm = np.clip(button + spark, 0, 1)
    steel *= 1 - warm
    light = (np.stack((steel * 1.1, button, spark), 1) * (near * k)[:, None]).astype(np.float32)
    rgb += light @ np.stack((c["steel"], c["button"], c["spark"])) * s.light
    f.light("flex", c["steel"], 0.3 + 0.7 * float(press.max()))
