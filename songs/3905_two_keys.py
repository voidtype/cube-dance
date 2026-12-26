"""Two keys that look the same until you try them. The front left post is an old brass key, the front right
one a blank of steel. A guide finger steps down the brass teeth a notch a beat and the cutter bites the same
notch into the steel, throwing sparks on the horn stabs. One notch comes out too shallow: a speck of red.
In the chorus both go in the lock. Gold tumblers drop into line along the posts, the brass key turns, and
the copy gets a little way round, jams with a grey clunk and falls back.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "What\u2019s the Difference", "artist": "Dr. Dre", "bpm": 91.9, "seconds": 244}
SWATCHES = {"brass": "#ff9c12", "gold": "#ffd045", "steel": "#7d9db4", "spark": "#fff2d8", "red": "#ff1a10",
            "bench": "#7a2c06"}
CELLS = 8
TEETH = np.array([0.92, 0.45, 0.78, 0.30, 0.88, 0.40, 0.70, 0.25], np.float32)  # how long each tooth is
WRONG = 5


def setup(cube):
    g = Place(cube)
    front = g.z > 0.70
    post = np.hypot(np.minimum(np.abs(np.abs(g.x) - 0.88), 9), np.abs(np.abs(g.z) - 0.88)) < 0.30
    place = (1 - g.y) / 2 * CELLS  # counted from the top, where the bow of the key is
    cell = np.clip(place.astype(int), 0, CELLS - 1)
    tooth = np.abs(place - cell - 0.5) * 2 < TEETH[cell]
    shaft = np.abs(g.x) > 0.86
    angle = np.arctan2(g.y, g.x)
    # once round the front of the cube, clockwise from the top left corner, one side is 1
    round_ = np.select([(g.y >= np.abs(g.x)), (g.x > np.abs(g.y)), (g.y <= -np.abs(g.x))],
                       [(g.x + 1) / 2, 1 + (1 - g.y) / 2, 2 + (1 - g.x) / 2], 3 + (g.y + 1) / 2)
    return {
        "hero": Hero("stab"), "score": Score(), "at": g, "front": front, "post": post, "cell": cell, "tooth": tooth,
        "shaft": shaft, "bow": g.y > 0.74, "left": g.x < 0, "angle": angle, "round": round_,
        "near": np.where(front, 1.0, 0.55).astype(np.float32), "rail": np.abs(g.y) > 0.70,
        "which": (g.x > 0) * 1 + (g.z < 0) * 2,
        "step": 0, "bite": 0.0, "sparks": [], "beats": 0, "stab": 0.0, "wide": 0.0,
        "from": cube.rng.uniform(-0.62, 0.62, (8, 4, 4)).astype(np.float32), "pins": np.zeros((4, 4), np.float32),
        "turn": 0.0, "copy": 0.0, "kick": 0.0, "snare": 0.0, "clunk": 0.0,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear = s.ear
    step = dt / s.span
    alive = min(1.0, 3 * f.energy)
    left, front, near = st["left"], st["front"], st["near"]
    if f.discontinuity:
        st["sparks"].clear()
        st["step"] = 0
    if s.drop:
        st["beats"] = -1 if ear.beat else 0
        st["turn"] = st["copy"] = 0.0
    if ear.beat:
        st["beats"] += 1
        st["step"] += 1
        st["bite"] = 1.0
    st["bite"] *= np.exp(-step / 0.25)
    st["kick"] = 1.0 if ear.kick else st["kick"] * np.exp(-step / 0.35)
    st["snare"] = 1.0 if ear.snap else st["snare"] * np.exp(-step / 0.30)
    st["stab"] = 1.0 if h.note else st["stab"] * np.exp(-step / 0.55)
    st["wide"] += (h.level - st["wide"]) * (1 - np.exp(-step / 0.10))
    locked = s.storm > 0.5
    drive = s.drive

    if not locked:
        # --- the locksmith's bench ---------------------------------------------------------
        at = st["step"] % (2 * CELLS)
        notch = min(at, CELLS - 1)
        done = at >= CELLS  # all cut: hold them side by side for two bars
        dim = np.where(front, 1.0, 0.14)  # the back pair is only a shadow of them
        cell, tooth, shaft, post = st["cell"], st["tooth"], st["shaft"], st["post"]
        brass = post & left & (shaft | tooth | st["bow"])
        cut = (cell < notch) | done
        steel = post & ~left & (shaft | st["bow"] | np.where(cut, tooth, True))
        rgb += c["brass"] * (brass * dim * (0.34 + 0.30 * st["kick"] * drive) * alive)[:, None]
        rgb += c["steel"] * (steel * dim * (0.28 + 0.32 * st["snare"] * drive) * alive)[:, None]
        # the finger and the cutter, always at the same height
        if not done and f.energy > 0.05:
            here = post & front & (cell == notch)
            rgb *= (1 - 0.8 * here)[:, None]
            rgb += c["gold"] * (here & left)[:, None] * (0.45 + 0.55 * st["bite"])
            rgb += c["spark"] * (here & ~left)[:, None] * (0.40 + 0.75 * st["bite"])
        # the notch that's a hair too shallow
        if done or notch > WRONG:
            speck = post & front & ~left & (cell == WRONG) & ~shaft
            rgb[speck] = c["red"] * (0.65 + 0.35 * st["snare"]) * alive
        # the bench they're clamped to
        bench = front & (g.y < -0.72) & (np.abs(g.x) < 0.70)
        rgb += c["bench"] * (bench * (0.25 + 0.55 * st["kick"]) * alive)[:, None]
        if h.note and len(st["sparks"]) < 5:
            st["sparks"].append([0.0, notch if not done else WRONG])
    else:
        # --- in the lock -----------------------------------------------------------------------
        beats = st["beats"]
        scene = s.scene % 4 if s.since < 900 else beats // 32 % 4
        if scene in (0, 2):  # tumblers: one more falls into line on every beat, then they all hold
            count = beats % 8
            jumble = st["from"][(beats // 8) % 8]
            level = np.array([0.60, 0.20, -0.20, -0.60], np.float32)
            home = (np.arange(4)[None] < count) | (count >= 4)
            aim = np.where(home, level[None], jumble)
            st["pins"] += (aim - st["pins"]) * (1 - np.exp(-step / 0.09))
            lined = count >= 4
            gap = np.abs(g.y[:, None] - st["pins"][st["which"]])
            pin = gap.min(axis=1) < (0.185 if lined else 0.15)
            wrong = scene == 2
            grey = wrong & ~left  # the second time round, the right side is the copy's lock
            tone = np.where(grey[:, None] if wrong else np.zeros((g.n, 1), bool), c["steel"], c["gold"])
            glow = (0.62 + 0.38 * st["kick"]) if not lined else (0.80 + 0.20 * st["kick"])
            shift = 0.10 * st["snare"] if wrong and lined else 0.0
            rgb += tone * (st["post"] * pin * near * glow)[:, None]
            if shift:
                bad = front & ~left & st["post"] & ~pin
                rgb += c["red"] * (bad * st["snare"] * 0.55)[:, None]
            # the plug round each keyhole rings on the kick
            plug = front & (np.abs(g.y) > 0.76) & (np.abs(g.x) > 0.76)
            rgb += tone * (plug * (0.22 + 0.70 * st["kick"]))[:, None]
            # lined up, the shear line opens: brass runs along the lintel and the sill
            bolt = 0.18 + (0.55 * (count - 3) / 4 if lined else 0.0)
            open_ = st["rail"] & (np.abs(g.x) < bolt) & ~st["post"]
            rgb += c["brass"] * (open_ * near * (0.60 + 0.4 * st["kick"]))[:, None]
        elif scene == 1:  # the original turns a quarter every two beats, the copy sticks
            quarter = np.pi / 2 * ((beats // 2) % 4 + (beats // 8) * 4)
            st["turn"] += (quarter - st["turn"]) * (1 - np.exp(-step / 0.22))
            want = 0.55 if beats % 4 < 2 else 0.0
            st["copy"] += (want - st["copy"]) * (1 - np.exp(-step / (0.10 if want else 0.05)))
            swing = np.angle(np.exp(1j * (st["angle"] + st["turn"] - 3 * np.pi / 4)))
            blade = np.abs(swing) < 0.62
            tail = np.abs(np.angle(np.exp(1j * (swing - np.pi)))) < 0.26
            rgb += c["gold"] * ((blade | tail) * near * (0.70 + 0.30 * st["kick"]))[:, None]
            copy = np.abs(np.angle(np.exp(2j * (st["angle"] + st["copy"]))) / 2) < 0.24
            rgb += c["steel"] * (copy & ~blade & ~tail)[:, None] * near[:, None] * (0.45 + 0.50 * st["snare"])
            if beats % 4 >= 2:
                rgb += c["red"] * (copy & front & ~blade & ~left)[:, None] * (0.8 * st["snare"])
        else:  # the difference: brass teeth step clockwise round the front, and the copy goes against them
            st["turn"] += (beats * 0.25 - st["turn"]) * (1 - np.exp(-step / 0.10))
            way = (st["round"] - st["turn"]) * 2 % 1.0
            brass = way < 0.42
            rgb += c["gold"] * (brass * near * left * (0.66 + 0.34 * st["kick"]))[:, None]
            back = (st["round"] + st["turn"]) * 2 % 1.0 < 0.42
            rgb += c["steel"] * (back * near * ~left * (0.60 + 0.40 * st["snare"]))[:, None]
        if h.note and len(st["sparks"]) < 5:
            st["sparks"].append([0.0, 0])
    rgb *= s.light

    # --- the horns: brass blown out from the middle of the lintel, with sparks off the ends ---------
    horn = front & (g.y > 0.70) & (np.abs(g.x) < 0.16 + 0.54 * st["wide"])
    loud = max(st["stab"], 0.45 * st["wide"]) * alive * s.hero_light
    if loud > 0.02:
        rgb *= (1 - 0.85 * horn * min(1.0, loud * 2))[:, None]
        rgb += (c["brass"] * 0.35 + c["spark"] * 0.65) * (horn * loud)[:, None]
    for one in st["sparks"]:
        one[0] += step
        age = one[0]
        fly = 0.70 - 1.25 * age  # leftwards along the bench and the lintel, and back down the sides
        dots = front & st["rail"] & (np.abs((g.x - fly) % 0.34) < 0.075) & (g.x > fly - 0.05) & (g.x < fly + 0.75)
        side = ~front & st["rail"] & (g.x > 0.70) & (np.abs(g.z - (0.70 - 1.5 * age)) < 0.09)
        rgb += c["spark"] * ((dots | side) * np.clip(1.1 - age, 0, 1) * s.hero_light * alive)[:, None]
    st["sparks"] = [v for v in st["sparks"] if v[0] < 1.1]
