"""Nuts working loose. The cube is a tall machine held together by threaded bolts, and it's shaking itself apart.

The posts and the front rails are bolts with a fine zinc-green thread. On every hit a big hexagon nut jerks
a quarter turn along its bolt, trembling with the bass, until it runs off the end, falls and clangs in the
corner. When the drums stop they don't: they creep round on their own until the next hit jerks them on.

At the drop the thread goes dark and the deck the nuts were holding, a thick slab of tungsten yellow right
across the top, comes down flat through the whole cube in four beats, hits the floor and is thrown back up.
There it rocks: it sags on each kick and tips to the other side on each snare, while nuts rain down the posts. Then
the nuts go back up, spinning. The second drop has a deck above and a deck below, trying to meet.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Tremors", "artist": "Delta Heavy", "bpm": 174, "seconds": 188}
SWATCHES = {"zinc": "#3cf0b4", "shine": "#d6fff0", "tungsten": "#ffc21f", "sag": "#ff6a00"}
STEP = 0.095      # how far a quarter turn takes a nut, in bolts
HALF = 0.105      # half a nut


def setup(cube):
    P = np.array(cube.xyz, np.float32)
    X, Y, Z = P.T
    g = Place(cube)
    axis = np.abs(P).argmin(axis=1)
    rows = np.arange(cube.n)
    phi = np.arctan2(np.abs(P[rows, (axis + 2) % 3]) - 1.18, np.abs(P[rows, (axis + 1) % 3]) - 1.18) / (2 * np.pi)
    upright = (np.abs(X) > 0.95) & (np.abs(Z) > 0.95)
    which = (X > 0).astype(int) + 2 * (Z < 0).astype(int)  # 0 and 1 are the front posts
    front = (Z > 0.95) & ~upright
    bolts = []
    for k in range(4):
        i = np.flatnonzero(upright & (which == k))
        bolts.append((i, (Y[i] + 1.35) / 2.7, phi[i].astype(np.float32)))
    for part in (front & (Y > 0), front & (Y < 0)):  # these two run outwards from the middle
        i = np.flatnonzero(part)
        bolts.append((i, np.abs(X[i]) / 1.0, phi[i].astype(np.float32)))
    threads = np.flatnonzero(upright | front)
    turn = (P[rows, axis] * 3.4 + phi) % 1.0
    foot = [np.flatnonzero((which == k) & (Y < -0.95) & (np.abs(X) > 0.75) & (np.abs(Z) > 0.75)) for k in range(4)]
    beam = np.flatnonzero(~upright & (Z < 0.95) & (Y > 0.95))
    return {"hero": Hero("bass"), "score": Score(), "X": X, "Y": Y, "Z": Z, "bolts": bolts, "foot": foot,
            "threads": threads, "turn": turn[threads].astype(np.float32), "beam": beam,
            "along": P[rows, axis][beam], "lane": (6.28 * g.lane).astype(np.float32), "ys": Y[threads],
            "goal": [0.15, 0.50, 0.70, 0.35, 0.10, 0.45], "at": [0.15, 0.50, 0.70, 0.35, 0.10, 0.45],
            "fall": [-1.0] * 6, "bang": [0.0] * 6, "spin": 0.0, "clock": 0.0, "wait": 9.0, "hits": 0,
            "level": 0.6, "speed": 0.0, "tip": 0.0, "tips": 0.4, "rain": 0.0, "deck": 0.0, "plunge": 9.0}


def nut(rgb, bolt, at, half, turn, c, power):
    """A solid block round its bolt. Its six faces catch the light in turn as it goes round."""
    i, q, phi = bolt
    near = np.flatnonzero(np.abs(q - at) < half)
    if len(near):
        face = np.floor((phi[near] + turn) * 6) % 2
        edge = np.abs(q[near] - at) > half * 0.72
        glow = (0.42 + 0.58 * face) * power
        tone = np.where(edge[:, None], c["shine"], c["zinc"] * 0.75 + c["shine"] * 0.25)
        rgb[i[near]] = tone * glow[:, None]


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, float(dt / s.span)
    X, Y, Z = st["X"], st["Y"], st["Z"]
    bass, drive = float(h.level), float(s.drive)
    alive = float(min(1.0, 3 * f.energy))
    if f.discontinuity:
        st["fall"], st["bang"], st["deck"] = [-1.0] * 6, [0.0] * 6, 0.0
        st["plunge"] = 9.0
    st["clock"] = t = (st["clock"] + beats) % 4096
    st["wait"] += beats
    storm = s.storm > 0.62
    st["deck"] += ((1.0 if storm else 0.0) - st["deck"]) * (1 - float(np.exp(-dt / (0.02 if s.since < 1 else 0.4))))
    deck = st["deck"]
    scene = s.scene % 3 if storm else 0
    second = s.drops >= 2
    if s.drop:  # the first one off is at the front, and the deck comes down
        st["level"], st["speed"], st["tips"], st["fall"][1] = 1.15, 0.0, 0.55, 0.0
        st["bang"], st["deck"], st["plunge"] = [0.0] * 6, 1.0, 0.0
        deck = 1.0
    down = st["plunge"] < 4  # four beats from the ceiling to the floor
    if down:
        st["plunge"] += beats
        st["level"], st["speed"], st["tip"] = 1.10 - 2.15 * min(1.0, st["plunge"] / 4) ** 1.7, 0.0, 0.0
        if st["plunge"] >= 4:  # it lands, and is thrown back up
            st["speed"], st["bang"] = 9.0, [1.0] * 6

    # --- the shaking ---
    hit = (ear.kick or ear.snap or ear.beat) and st["wait"] > 0.42 and drive > 0.3
    if hit:
        st["wait"] = 0.0
        st["hits"] += 1
        fierce = s.drops > 0 or s.opened > 64
        for k in range(6):
            if (k + st["hits"]) % 2 == 0 or fierce:
                st["goal"][k] += STEP
        st["spin"] += 1
    # Nothing is hitting them: they creep round by themselves, an eighth of a turn a beat, until something does
    creep = STEP * 0.5 * beats * min(1.0, max(0.0, st["wait"] - 1.5))
    st["goal"] = [g + creep for g in st["goal"]]
    move = 1 - float(np.exp(-beats / 0.10))
    for k in range(6):
        st["bang"][k] *= float(np.exp(-beats / 0.45))
        if st["fall"][k] >= 0:
            st["fall"][k] += beats
            if st["fall"][k] > 0.95:
                st["fall"][k], st["goal"][k], st["at"][k], st["bang"][k] = -1.0, 0.06, -0.05, 1.0
        else:
            st["at"][k] += (st["goal"][k] - st["at"][k]) * move
            if st["at"][k] > 0.97:
                st["fall"][k] = 0.0 if k < 4 else 0.94
    if ear.kick:
        st["speed"] -= 3.2
    if ear.snap and st["wait"] < 0.05:
        st["tips"] = -st["tips"]
    step = min(beats, 0.15)
    if not down:
        st["speed"] += (-30 * (st["level"] - 0.62) - 5.5 * st["speed"]) * step
        st["level"] += st["speed"] * step
        st["tip"] += (st["tips"] - st["tip"]) * (1 - float(np.exp(-beats / 0.22)))
    st["rain"] = (st["rain"] + beats * (0.42 + 0.25 * bass) * (-1 if scene == 2 else 1)) % 1.0

    # --- threads and the humming beams ---
    i = st["threads"]
    turning = float(np.mean(st["at"])) * 9 + (t * 1.5 if scene == 2 else 0)
    thread = (st["turn"] - turning) % 1.0 < 0.20
    hush = 0.04 + 0.96 * min(1.0, max(0.0, (s.since - 8) / 4))  # nearly out for eight beats after a drop
    rgb[i] += c["zinc"] * (thread * hush * (0.20 + 0.20 * bass * drive + 0.35 * (scene == 2)) * (1 - 0.55 * deck * (scene != 2)))[:, None]
    i = st["beam"]
    hum = np.abs(((st["along"] * 1.5 + 0.06 * bass * np.sin(9 * t + st["lane"][i])) % 1.0) - 0.5) < 0.05 + 0.09 * bass
    rgb[i] += c["sag"] * (hum * (0.40 + 0.5 * ear.thump * drive) * (1 - deck))[:, None]
    if drive < 0.5:  # hardly shaking: a filament warms the front beam
        i = st["bolts"][4][0]
        rgb[i] += c["tungsten"] * (np.clip(np.sin(3 * X[i] + 0.8 * t) , 0, 1) * (1 - drive) * 0.7)[:, None]

    # --- the deck ---
    if deck > 0.02:
        lean = st["tip"] * X + 0.16 * float(np.sin(0.8 * t)) * Z
        shiver = 0.05 * bass * np.sign(np.sin(14 * (X + Z) + 9 * t))
        thick = 0.36 if down else 0.24 + 0.10 * bass
        if down:
            lean, shiver = 0.0, 0.0
        gap = np.abs(Y - st["level"] - lean - shiver) - thick
        slab = np.clip(-gap * 25, 0, 1)
        if (second or scene == 1) and not down:  # the other jaw, tipping against it
            low = np.abs(Y + st["level"] + 0.12 + lean - shiver) - thick * 0.8
            slab = np.maximum(slab, np.clip(-low * 25, 0, 1))
            gap = np.minimum(np.abs(gap), np.abs(low))
        lip = np.clip(1.5 - np.abs(gap) / 0.05, 0, 1)
        part = deck * (0.35 if scene == 2 else 1.0)
        rgb *= (1 - slab * part)[:, None]
        rgb += (c["sag"] + (c["tungsten"] - c["sag"]) * (1.0 if down else 0.45 + 0.55 * float(ear.thump))) * (slab * part * 0.95)[:, None]
        rgb += c["tungsten"] * (lip * part * 0.6)[:, None]
        if down:  # solid yellow, and the glow it drags down behind it
            rgb += c["tungsten"] * (slab * 0.6)[:, None]
            wake = np.clip(1 - (Y - st["level"] - thick) / 1.5, 0, 1) * (Y > st["level"] + thick)
            rgb += c["sag"] * (wake * 0.45)[:, None]

    # Between the drops it runs at full power with the deck gone: only its rim is left, still rocking,
    # and there are two nuts to a post.
    mad = s.drops > 0 and drive > 0.6 and deck < 0.5 and s.togo > 14
    if mad:
        gap = np.abs(Y - 1.5 * (st["level"] - 0.62) - 1.6 * st["tip"] * X - 0.25 * float(np.sin(0.8 * t)) * Z)
        rail = np.clip(1.6 - gap / (0.09 + 0.05 * bass), 0, 1)
        rgb *= (1 - rail)[:, None]
        rgb += c["tungsten"] * (rail * (0.75 + 0.25 * float(ear.thump)))[:, None]

    # --- nuts ---
    for k, bolt in enumerate(st["bolts"]):
        if down and k == 4:
            continue  # nothing in front of the deck while it falls
        turn = st["at"][k] / STEP / 4
        if deck > 0.5 and k < 4:
            for j in range(3 if scene != 1 else 2):
                q = 1.12 - 1.24 * ((st["rain"] + j / (3 if scene != 1 else 2) + 0.17 * k) % 1.0)
                nut(rgb, bolt, q, 0.062, 3 * q, c, 1.0)
            continue
        at = st["at"][k] + 0.014 * bass * float(np.sin(31 * t + k))
        if k < 4 and st["fall"][k] >= 0:
            at = 1.0 - 1.05 * (st["fall"][k] / 0.95) ** 2
            turn = at * 4
        late = max(0.15, min(1.0, s.togo / 14)) if s.togo < 14 and k != 1 else 1.0
        nut(rgb, bolt, at, HALF * (1 if k < 4 else 1.6), turn, c, late * (0.62 + 0.20 * drive + 0.18 * float(ear.thump)))
        if mad and k < 4:
            nut(rgb, bolt, (at + 0.5) % 1.0, HALF * 0.8, -turn, c, 0.8)
    for k in range(4):
        if st["bang"][k] > 0.04:
            rgb[st["foot"][k]] += c["shine"] * (st["bang"][k] * 0.8)

    rgb *= 0.35 + 0.65 * alive
    if s.togo < 12 and s.since > 16:
        rgb *= 0.40 + 0.60 * s.togo / 12
    if s.since > 0.5:
        rgb *= 0.4 * s.light + 0.6 * s.hero_light
