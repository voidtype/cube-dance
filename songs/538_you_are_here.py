"""You are here. A dark map in teal tick marks, and three thin white crosshair planes hunting over it for one spot.

One plane slides in from the left, one from the top and one from the front, a new guess every bar, and they swell
with the strings. As a section ends they close in on one place on the front. The drop is where they cross: a
scarlet pin falls the full height of a front post, sticks, quivers, and rings spread from it through the whole
cube on every kick. Then a new spot is picked, a bar at a time. As the beat rolls on, pins rain on both posts, the
planes sweep wall to wall, and the rings run backwards into the spot. The snare snaps the corners of a viewfinder.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Right Here, Right Now", "artist": "Fatboy Slim", "bpm": 124.69, "seconds": 388}
SWATCHES = {"pin": "#ff0a1e", "hair": "#f4f8ff", "map": "#00a08c"}
# Places on the front square that can be "here", left to right and up
SPOTS = ((-0.87, -0.45), (0.87, -0.05), (0.0, -0.97), (0.87, -0.60), (-0.87, 0.05), (0.35, -0.97), (-0.87, -0.70), (0.87, 0.15))


def setup(cube):
    g = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (g.x, g.y, g.z))
    fore = z > 0.6
    far = [np.sqrt((x - a) ** 2 + (y - b) ** 2 + (z - 0.9) ** 2).astype(np.float32) for a, b in SPOTS]
    return {"hero": Hero("voice", 300, 1100), "score": Score(fade=False), "x": x, "y": y, "z": z, "far": far,
            "fore": fore.astype(np.float32), "look": np.where(fore, 1.0, 0.55).astype(np.float32),
            "sides": [((x * s > 0.6) & fore & g.post).astype(np.float32) for s in (-1, 1)],
            "finder": ((g.arm < 0.27) & fore).astype(np.float32), "grid": x + 0.5 * y + 0.8 * z,
            "low": 0.0, "top": 0.22, "full": False, "go": 0.0, "wait": False, "thin": 9.0, "booms": 0, "since": 999.0,
            "n": 0, "b": 0.0, "hair": np.array([-1.4, 1.4, -1.4]), "spot": 0, "pins": [], "rings": [], "pan": 0.0}


def _weight(f, st, dt):
    """How heavy the low end is now. This song's drops aren't marked as such, but the bass gives them away."""
    wave = f.audio.wave
    if dt <= 0:
        return
    if wave is None or len(wave) < 64:
        now = 0.25 * f.audio.bass
    else:
        total = np.cumsum(np.asarray(wave).mean(axis=1, dtype=np.float64))
        now = float(np.sqrt(np.mean(((total[24:] - total[:-24]) / 24) ** 2)))
    st["low"] += (now - st["low"]) * (1 - np.exp(-dt / (0.15 if now > st["low"] else 0.6)))
    st["top"] = max(st["low"], st["top"] * float(np.exp(-dt / 400)))


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt, span = s.ear, f.dt, s.span
    beats = dt / span
    if f.discontinuity:
        st["pins"], st["rings"] = [], []
        st.update(full=False, go=0.0, thin=9.0, low=0.0, since=999.0, wait=False)
    _weight(f, st, dt)
    x, y, z, look, fore = st["x"], st["y"], st["z"], st["look"], st["fore"]
    st["b"] = 0.0 if ear.beat else st["b"] + beats
    b = min(1.0, st["b"])
    st["n"] += bool(ear.beat)
    st["since"] = min(999.0, st["since"] + beats)
    alive = min(1.0, 4 * f.energy)

    # --- is the big beat on? ------------------------------------------------------------------
    heavy = st["low"] / st["top"]
    if not st["full"]:
        st["thin"] += beats
        if heavy > 0.62:
            st["full"], st["wait"] = True, st["thin"] > 8
    elif heavy < 0.30:
        st["full"], st["thin"], st["wait"] = False, 0.0, False
    boom = st["wait"] and (ear.beat or f.audio.beat < 0.3)
    if boom:
        st["wait"], st["since"], st["n"] = False, 0.0, 0
        st["booms"] += 1
        st["spot"] = 0 if st["booms"] % 2 else 1
        st["pins"], st["rings"] = [[st["spot"], 0.0]], [[st["spot"], 0.0], [st["spot"], -0.5]]
    goal = 1.0 if st["full"] and not st["wait"] else 0.0
    st["go"] += (goal - st["go"]) * (1 - np.exp(-dt / (0.03 if goal else 0.5)))
    go = float(st["go"])
    n, bar = st["n"], st["n"] // 4
    ends = f.track.next_phrase_in if f.track is not None and f.track.phrase else None
    ends = ends / span if ends is not None else 99.0
    lock = float(np.clip(1 - (ends - 0.5) / 5, 0, 1)) if go < 0.3 else 0.0      # closing in on the spot
    scene = (n // 32 + 2 * (st["booms"] > 1)) % 4
    if st["since"] < 16:
        scene = 0

    # --- picking spots and dropping pins --------------------------------------------------------
    if ear.beat:
        if go > 0.5:
            each = 1 if scene in (1, 3) else 4
            if n % each == 0 and not boom:
                st["spot"] = (st["spot"] + 1) % len(SPOTS)
                st["pins"].append([st["spot"], 0.0])
            if scene != 2:
                st["rings"].append([st["spot"], 0.0])
        elif n % 4 == 0 and lock == 0:
            st["spot"] = (st["spot"] + 3) % len(SPOTS)
    sx, sy = SPOTS[st["spot"]]
    keep = 6.0 if scene != 1 else 3.0
    for one in st["pins"] + st["rings"]:
        one[1] += beats
    st["pins"] = [p for p in st["pins"][-4:] if p[1] < keep]
    st["rings"] = [r for r in st["rings"][-3:] if r[1] < 2.6]

    white, red, teal = (np.zeros(len(x), np.float32) for _ in range(3))

    # --- the map --------------------------------------------------------------------------------
    st["pan"] += beats * (0.05 + 0.15 * go)
    ticks = ((st["grid"] * 3.2 + st["pan"]) % 1.0) < 0.20
    teal += ticks * look * (alive * (1 - 0.8 * lock) * (0.30 + 0.35 * h.level * (1 - go) + 0.30 * go * ear.rumble))

    # --- the three planes -------------------------------------------------------------------------
    hair = st["hair"]
    if go > 0.5 and scene == 2:
        # wall to wall: left to right and back on the kicks, top to bottom on the snares
        swing = 1 - 2 * min(1.0, 1.2 * b) ** 1.5
        goto = np.array([swing if n % 4 < 2 else -swing, swing if n % 2 else -swing, 1.0 if n % 2 else -swing])
        hair[:] = goto
        near = np.abs(x - hair[0]) < 0.26 if n % 2 == 0 else np.abs(y - hair[1]) < 0.26
        red += near * look * (go * alive * 0.95)
        teal += (np.abs(z - hair[2]) < 0.30) * (1 - fore) * (go * alive * 0.8)
    else:
        lost = 1 - max(lock, go)                        # still guessing: they drift about their target
        wander = lost * 0.55 * np.sin(np.array([0.41, 0.33, 0.27]) * (n + b) * 0.8 + np.array([0, 2, 4]))
        goto = np.array([sx, sy, 0.84]) * (1 - 0.35 * lost) + wander
        hair += (goto - hair) * (1 - np.exp(-beats / (0.30 if go > 0.5 else 0.7)))
    fat = 0.045 + 0.075 * h.level * (1 - go) + 0.03 * go + 0.05 * ear.thump * go
    shine = alive * (0.75 + 0.35 * h.level + 0.3 * lock) * (1 - 0.45 * go) * s.hero_light
    hold = 1 - 0.75 * lock                              # only the cross itself is left at the end
    here = (np.abs(x - sx) < 0.16) & (np.abs(y - sy) < 0.16)
    for k, line in enumerate((np.abs(x - hair[0]) < fat, np.abs(y - hair[1]) < fat, np.abs(z - hair[2]) < fat)):
        if k < 2:
            white += line * (fore + 0.4 * (1 - fore) * (1 - go) * (k == 1)) * (shine * hold)
            teal += (np.abs((x, y)[k] - hair[k]) < 0.20) * fore * (shine * hold * 0.40 * (1 - go))
        else:
            white += line * (1 - fore * (np.abs(z) > 0.9)) * (shine * hold * (1 - go))
    white += here * fore * (alive * lock * (0.4 + 0.6 * (b < 0.5)))

    # --- here ---------------------------------------------------------------------------------------
    tips = []
    for spot, age in st["pins"]:
        px, py = SPOTS[spot]
        fade = float(np.clip((keep - age) / 1.5, 0, 1))
        if abs(px) > 0.6:
            col = st["sides"][int(px > 0)]
            fall = min(1.0, age / 0.45) ** 2
            tip = 1.1 + (py - 1.1) * fall
            wobble = 0.16 * float(np.sin(9 * age) * np.exp(-age / 1.3)) * (fall >= 1)
            tall = 0.62 + wobble + 0.10 * ear.thump
            body = (y > tip) & (y < tip + tall)
            red += col * body * (1.1 * fade)
            tips.append(col * (np.abs(y - tip) < 0.06) * fade)
            if fall < 1:                                # the streak it leaves behind
                red += col * (y > tip) * 0.6
        else:
            red += (np.abs(x - px) < 0.22 + 0.10 * ear.thump) * fore * fade
    for spot, age in st["rings"]:
        if age < 0:
            continue
        r = 1.25 * age if scene != 3 else 2.9 - 1.25 * age
        thick = 0.17 if scene != 1 else 0.12
        far = st["far"][spot]
        gone = float(np.clip(1.25 - age / 2.4, 0, 1))
        red += (np.abs(far - r) < thick) * look * (alive * gone * (0.9 + 0.2 * go))
    white += st["finder"] * (alive * ear.crack * (0.25 + 0.75 * go) * (1 - lock))

    # --- the drop: a wave of red out from the pin, thinning into rings --------------------------------
    if st["since"] < 6:
        t = st["since"]
        far = st["far"][0 if st["booms"] % 2 else 1]
        left = max(0.0, 1 - t / 6)
        red += (far < 1.6 * t) * (((far * 2.2 - 1.5 * t) % 1.0) < 0.30 + 0.45 * left) * look * left
        white += (np.abs(far - 1.6 * t) < 0.13) * left

    # scarlet stays scarlet: where a ring or the pin is, the map and the planes give way
    teal *= 1 - np.clip(red, 0, 1)
    white *= 1 - 0.95 * np.clip(red, 0, 1)
    for tip in tips:                                    # the needle's point stays white
        white += tip
    mix = np.stack((white, red, teal))
    rgb += mix.T @ np.stack((c["hair"], c["pin"], c["map"])).astype(np.float32)
