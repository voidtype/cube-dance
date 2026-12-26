"""A boulder and a hill. A pale grey rock is shoved along the ground and up the steep side of a dusty amber hill,
a kick at a time, and slips back half a step after every shove. Near the top it gets away, tumbles all the way
down, and it starts again.

The hill fills one half of the front face, cut corner to corner, in bands of clay that sink with each kick. The other
half is sky. Claps burst off the rock as rings of pale dust. In the long breakdown the rock creeps up while the voice
lifts cold blue bars off the ridge. On the drop it crests, hangs for two beats and thunders down the sky side trailing
gold, then gets shoved straight back up. Later the hill swaps sides and it all goes twice as fast, and then rocks rain
down both posts. A swell in a breakdown is not a drop: the rock keeps creeping until the kick is really back. Then two
rocks go over the ridge at once and pour thick gold down both front posts.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "5839531_Pushing_On_Original_Mix", "artist": "", "bpm": 122.0, "seconds": 417}
SWATCHES = {"dust": "#ff8a1c", "clay": "#c23c04", "gold": "#ffb920", "rock": "#b4c2dc", "pale": "#fff0d2",
            "sky": "#2f5cff", "dusk": "#7a3cff"}
LAYERS = ("clay", "dust", "gold", "pale", "sky", "dusk", "rock")


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    depth = np.square(z - 0.9)
    return {"hero": Hero("voice", 260, 1300), "score": Score(fade=False), "x": x, "y": y, "grain": at.grain,
            "depth": depth, "near": np.where(z > 0.7, 1.0, np.where(z > -0.7, 0.36, 0.0)).astype(np.float32),
            "deep": (x - y, -x - y),  # under the ridge, for a hill on the right and one on the left
            "layers": np.zeros((cube.n, len(LAYERS)), np.float32),
            "clock": 0.0, "goal": 0.15, "rock": 0.15, "falling": False,
            "wake": np.zeros(cube.n, np.float32), "rings": [], "bars": [], "strata": 0.0, "last": {},
            "pillar": (z > 0.71) & (at.post | at.corner), "brow": (y > 0.71) & (z > 0.71),
            "over": 0, "since": 999.0, "began": 0, "thin": 0.0, "hush": 0.0}


def around(p):
    """A place on the outline of the front face: 0 bottom left, 1 bottom right, 2 top right, 3 top left."""
    p %= 4.0
    side, u = int(p), 2 * (p % 1.0) - 1
    return ((u, -1.0), (1.0, u), (-u, 1.0), (-1.0, -u))[side]


def over_the_top(q, quick):
    """Where the rock is, q beats after a drop: (place, falling, just shoved)."""
    if q < 2:
        return 2.5, False
    u = (q - 2) * quick % 8
    if u < 2.5:
        return 2.5 + 1.5 * (u / 2.5) ** 2, True
    if u < 7.5:  # five shoves, each one slipping back a little
        n, part = int(u - 2.5), (u - 2.5) % 1.0
        return 4.0 + 0.5 * (n + 1.3 * (1 - np.exp(-8 * part)) - 0.3 * part), False
    return 6.5, False


def render(f, rgb):
    st, c, a = f.state, f.colour, f.audio
    h, x, y, near = st["hero"], st["x"], st["y"], st["near"]
    s = st["score"].follow(f, h)
    ear, dt, beats = s.ear, f.dt, f.dt / s.span
    if f.discontinuity:
        st["wake"][:] = 0
        st["rings"].clear(), st["bars"].clear()
        st.update(goal=0.15, rock=0.15, falling=False, over=0, since=999.0, began=0, thin=0.0, hush=0.0)
    alive = min(1.0, 3 * f.energy)
    # The first drop is the score's. After that only the full weight of the kick, back after 16 thinner beats, is one.
    weight = getattr(ear, "_loud", 0.0) / max(getattr(ear, "_full", 0.0), 1e-3)
    if st["over"] == 0:
        drop = s.drop
    else:
        drop = st["thin"] > 16 and weight > 0.95 and (ear.beat or ear.kick)
    st["thin"] = 0.0 if drop or weight > 0.95 else st["thin"] + beats * (weight < 0.88)
    st["since"] = min(999.0, st["since"] + beats)
    if drop:
        st["over"] += 1
        st["clock"], st["since"], st["began"], st["hush"] = 0.0, 0.0, ear.beats, 0.0
    twin = st["over"] > 1 and st["over"] % 2 == 0
    if beats > 0:
        st["clock"] += beats + 0.08 * ((a.beat - st["clock"] + 0.5) % 1.0 - 0.5)
    loose = st["over"] > 0 and st["thin"] < 12  # over the top, until a breakdown puts the rock back
    scene = (ear.beats - st["began"]) // 32 % 3 if loose else 0
    st["hush"] += ((st["over"] > 0 and not loose) - st["hush"]) * (1 - np.exp(-beats / 2))
    rush = max(0.0, s.drive) * (1 - 0.85 * st["hush"])
    out = st["layers"]
    out[:] = 0
    clay, dust, gold, pale, sky, dusk, grey = out.T

    # --- the shove: rocks as (place, falling, mirrored, size) ---
    if not loose:
        if st["falling"]:
            st["goal"] -= 0.62 * beats
            st["falling"] = st["goal"] > 0.15
        elif rush > 0.5:
            st["goal"] += 0.27 * ear.beat - 0.14 * beats
            st["falling"] = st["goal"] > 2.0
        else:
            st["goal"] = min(1.9, st["goal"] + 0.008 * beats + 0.012 * h.note)
        st["goal"] = max(0.15, st["goal"])
        st["rock"] += (st["goal"] - st["rock"]) * (1 - np.exp(-dt / 0.06))
        rocks = [(st["rock"], st["falling"], False, 0.50)]
    else:
        st["goal"] = st["rock"] = 0.15
        st["falling"] = False
        q = st["clock"]
        if scene == 2:  # rocks rain down the two posts in turn, off the top edge
            rocks = []
            for k in range(3):
                u = (q + 4 * k / 3) / 4
                rocks.append((2.45 + 1.75 * (u % 1.0) ** 1.5, True, (int(u) + k) % 2 == 1, 0.42))
        else:
            place, down = over_the_top(q + (2 if twin and scene == 0 else 0), 2 if scene == 1 else 1)  # two of them don't wait
            rocks = [(place, down, scene == 1, 0.60)]
            if twin:
                rocks.append((place, down, scene != 1, 0.60))

    # --- the hill: bands of clay that sink with each kick ---
    deep = st["deep"][1 if scene == 1 else 0]
    st["strata"] += 0.25 * ear.beat
    sink = 0.25 * (1 - min(1.0, a.beat * 3)) if rush > 0.5 else 0.0
    band = ((deep - st["strata"] + sink) % 0.50) < 0.11 + 0.10 * ear.rumble
    under = deep > 0.06
    clay += under * band * near * (0.30 + 0.20 * rush * ear.rumble + 0.70 * ear.thump * rush)
    dust += (np.abs(deep) < 0.08) * near * (0.40 + 0.60 * ear.thump * rush)

    # --- the sky: each sung note lifts a cold bar off the ridge ---
    if h.note and alive > 0.2 and (not st["bars"] or st["bars"][-1][0] > 1.2):
        st["bars"] = st["bars"][-4:] + [[0.0, h.pitch]]
    calm = 1 - rush
    for bar in st["bars"]:
        bar[0] += beats
        glow = np.exp(-bar[0] / (1.5 + 2.0 * calm)) * (0.55 + 0.45 * calm)
        line = (np.abs(deep + 0.15 + 0.34 * bar[0]) < 0.09 + 0.05 * calm) * near * glow * 1.2
        sky += line * (1 - bar[1])
        dusk += line * bar[1]
    st["bars"] = [b for b in st["bars"] if b[0] < 6]
    if calm > 0.05:  # the last light along the top edge swells with the voice
        sky += (y > 0.93) * near * (calm * (0.15 + 0.6 * h.level))

    # --- the rocks ---
    st["wake"] *= np.exp(-beats / 1.0)
    shown, wake = np.zeros_like(x), st["wake"]
    for k, (place, down, mirrored, size) in enumerate(rocks):
        px, py = around(place)
        px = -px if mirrored else px
        size *= (1 + 0.14 * ear.thump * rush) * f.size**0.5
        ox, oy = x - px, y - py
        far = np.sqrt(ox * ox + oy * oy + st["depth"])
        ball = np.flatnonzero(far < size)
        turn = (-1 if mirrored else 1) * place * 5.0
        stripe = np.sin(2 * np.arctan2(oy[ball], ox[ball]) - turn) > -0.45
        shown[ball] = np.maximum(shown[ball], np.where(stripe | (far[ball] > size - 0.07), 1.0, 0.12))
        if down:
            wake[ball] = 1.0
        landed = down and place % 4.0 < 2.0 and place > 3.9 or down and place > 3.93
        if landed and not st["last"].get(k) and loose:
            st["rings"].append([0.0, px, py, 1.0])
        st["last"][k] = landed
        if ear.snap and rush > 0.5 and k == 0:
            st["rings"].append([0.0, px, py, 0.85])
    if drop:
        st["rings"].append([0.0, 0.0, 1.0, 1.2])
    st["rings"] = [r for r in st["rings"] if r[0] < 1.0][-3:]
    for ring in st["rings"]:
        ring[0] += beats * 0.8
        far = np.sqrt(np.square(x - ring[1]) + np.square(y - ring[2]) + st["depth"])
        pale += (np.abs(far - 0.55 - 2.3 * ring[0]) < 0.13) * near * ((1 - ring[0]) * ring[3])
    gold += wake * near * (0.30 + 0.70 * (st["grain"] > 0.5)) * (1.5 if loose else 1.0)
    if twin and st["since"] < 12 and loose:  # gold pours down both front posts behind the rocks, stands, and runs out
        q = st["since"]
        fill = st["pillar"] & (y > 1 - 2.1 * (q / 2.5) ** 2) & (y < 1.05 - 2.1 * max(0.0, (q - 9) / 3))
        gold[fill] = 1.0 + 0.25 * ear.thump
        clay[fill] = dust[fill] = 0
        burst = st["brow"] & (np.abs(x) < 0.25 + 1.0 * q)
        pale[burst] = np.maximum(pale[burst], 1.1 * np.exp(-q / 3.0))
    solid = shown > 0
    out[solid] = 0
    grey += shown * ((0.45 + 0.35 * rush + 0.35 * loose) * (0.75 + 0.35 * ear.thump * rush))
    rgb += (out @ np.array([c[k] for k in LAYERS], np.float32)) * np.float32(alive)
