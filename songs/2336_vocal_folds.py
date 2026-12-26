"""A beatboxer's vocal folds as the doctor's camera sees them. The front of the frame is the camera's
picture: two wet pearl-pink folds reach in from the two sides. The kick slaps them shut in the middle of the
rails and a wet ripple runs out through the flesh, the bass makes their rims buzz like lips, the hats hiss as
white spit in the slit between them, and the snare is a puff of cold air that shoots back down the throat.
At the drop the mouth does all of it at once, and the camera's strobe catches six copies of the rims at six
moments of the same slap, stepping through the frame. Later the whole picture turns on its side, so the folds
come from the top and the bottom and slap shut halfway up the posts. For Jack Beats, "Beatbox"."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Score

API = 1
SONG = {"title": "Beatbox", "artist": "Jack Beats", "bpm": 124, "seconds": 263}
SWATCHES = {"pearl": "#ffd9dc", "flesh": "#ff3f6e", "deep": "#a00838", "air": "#a8f0ff"}
KNOBS = {"buzz": Knob(1.0, 0, 2), "hiss": Knob(1.0, 0, 1.5)}
PADS = {"slap": Pad("fire", "flesh"), "strobe": Pad("hold", "pearl")}
FAR = 2.32                      # metres along the frame from where the folds meet to where they are rooted
D = np.linspace(-0.2, FAR + 0.2, 320, dtype=np.float32)
TINTS = np.array([[1.0, .85, .86], [1.0, .50, .62], [1.0, .22, .42], [.95, .10, .40], [.75, .05, .45], [.50, .04, .50]], np.float32)


def setup(cube):
    x, y, z = (v.astype(np.float32) for v in cube.xyz.T)
    rail = np.abs(y) > 0.95
    d = np.where(rail, np.minimum(np.abs(x), 1.16), 1.16 + np.clip(1.16 - np.abs(y), 0, 1.16)).astype(np.float32)
    run = np.zeros(cube.n, int)
    for i, part in enumerate(cube.runs):
        run[part] = i
    lane = cube.rng.random(len(cube.runs))[run].astype(np.float32) - 0.5
    front, back = np.flatnonzero(z > 0.95), np.flatnonzero(z < -0.95)
    throat = np.flatnonzero(z < 0.95)
    return {"hero": Hero("drums"), "score": Score(), "d": d, "lane": lane, "z": z, "x": x, "y": y,
            "front": front, "back": back, "throat": throat, "cell": np.floor(cube.rng.random(cube.n) * 16).astype(int),
            "block": (np.floor((x + 1.4) * 9) * 7 + np.floor((y + 1.4) * 9) * 13 + run * 5).astype(int),
            "shut": 9.0, "past": np.full(64, 0.6, np.float32), "clock": 0.0, "tick": 0, "waves": [], "puffs": [],
            "step": 0.0, "jolt": np.zeros(6), "last": -1}


def fold_gap(since, drive, clock):
    """How far the rims stand from each other's line: slapped together, a held touch, then springing open."""
    beating = 0.80 * np.clip((since - 0.16) / 0.42, 0, 1) ** 0.7
    breathing = 0.62 + 0.24 * np.sin(TAU * clock / 8)
    return float(beating * drive + min(breathing, 0.10 + since) * (1 - drive))


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    s = st["score"].follow(f, st["hero"])
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    move = 0.0 if f.freeze else beats
    drive = float(np.clip(s.drive, 0, 1))
    if f.discontinuity:
        st["waves"].clear()
        st["puffs"].clear()
    if s.drop:
        st["step"] = 0.0
    st["step"] += move
    st["clock"] += move
    st["shut"] += move
    if ear.kick or s.drop or f.pad["slap"].pressed:
        st["shut"] = 0.0
        st["waves"].append(0.0)
    if ear.snap:
        st["puffs"].append(0.0)
    st["waves"] = [v + move for v in st["waves"][-4:] if v < 1.4]
    st["puffs"] = [v + move for v in st["puffs"][-3:] if v < 1.1]

    gap = fold_gap(st["shut"], drive, st["clock"])
    # the last moments of the slap, a twelfth of a beat apart, for the strobe
    tick = int(st["clock"] * 12)
    for _ in range(min(12, tick - st["tick"])):
        st["past"] = np.roll(st["past"], 1)
        st["past"][0] = gap
    st["tick"] = tick
    quarter = int(st["clock"] * 4)
    if quarter != st["last"]:
        st["jolt"], st["last"] = f.cube.rng.uniform(-1, 1, 6), quarter

    copies = s.drops > 0 and (s.since < 32 or s.storm > 0.45) or f.pad["strobe"].held
    act = (s.scene + s.drops - 1) % 3 if copies else 0
    sideways = act == 1 or act == 2 and st["step"] % 8 >= 4

    # --- the folds, painted once along their depth and then laid on the frame --------------
    buzz = k["buzz"] * ear.rumble
    paint = np.zeros((len(D), 3), np.float32)
    burst = float(np.clip(1 - s.since / 6, 0, 1)) if copies else 0.0      # the drop: raw flesh to the root, draining
    thick = 0.70 if not copies else 0.5 + 1.9 * burst
    flesh = (D > gap) & (D < gap + thick) & ((D * 5 - 2 * st["clock"]) % 1 < 0.72)
    paint += (c["deep"] * (0.34 if not copies else 0.45) + c["flesh"] * 0.8 * burst) * flesh[:, None]
    for v in st["waves"]:                      # the wet ripple that each slap sends out through the flesh
        crest = np.abs(D - 2.5 * v) < 0.11 + 0.06 * v
        paint += c["flesh"] * (crest * (1 - v / 1.4) * (0.35 + 0.65 * drive))[:, None]
    if copies:
        lit = int(st["clock"] * 3) % 3
        for i in range(5, -1, -1):
            at = st["past"][2 * i] * 0.55 + 0.36 * i + 0.05 * st["jolt"][i] * buzz
            line = np.abs(D - at) < 0.10
            paint[line] = TINTS[i] * (1.0 if i % 3 == lit else 0.55)
    else:
        paint[np.abs(D - gap - 0.05) < 0.07] = c["pearl"] * (0.60 + 0.25 * ear.thump)
    if st["shut"] < 0.3:                       # shut: one hard bright line where they meet
        paint[np.abs(D) < 0.13] = c["pearl"]

    def lay(on, power):
        """The rims of neighbouring strips are thrown apart by the bass, so they buzz like lips."""
        d = st["d"][on]
        d = FAR - d if sideways else d
        teeth = 0.16 * buzz * np.sin(TAU * (st["lane"][on] * 3 + 3 * st["clock"]) + 9 * d)
        i = np.clip((d + teeth + 0.2) * (len(D) - 1) / (FAR + 0.4), 0, len(D) - 1).astype(int)
        return paint[i] * power, d

    front, back, throat = st["front"], st["back"], st["throat"]
    look, d = lay(front, alive * s.hero_light)
    # --- the hiss: white spit in the slit, a new handful every eighth of a beat ------------
    toss = (st["block"][front] * 37 + int(st["clock"] * 6) * 101) % 97 / 97
    spit = (d < max(gap, 0.25) - 0.04) & (toss < 0.40 * ear.air)
    look[spit] = c["air"] * (0.9 * min(1.0, k["hiss"]) * alive * s.hero_light)
    if copies:                                 # the strobe's far wall
        rgb[back] += lay(back, 0.70 * alive * s.light)[0]
        z = st["z"][throat]                    # and the same six moments as rings going down the throat
        for i in range(6):
            ring = np.abs(z - 0.80 + 0.32 * i - 0.10 * st["jolt"][i] * buzz) < 0.075
            rgb[throat] += TINTS[i] * (ring * (0.95 if i % 3 == lit else 0.30) * alive * s.light)[:, None]
    # --- the puff of air down the throat ---------------------------------------------------
    z = st["z"][throat]
    for v in st["puffs"]:
        ring = np.abs(z - (1.1 - 2.4 * v)) < 0.13 + 0.08 * v
        rgb[throat] += c["air"] * (ring * (1 - 0.6 * v) * (0.4 + 0.6 * drive) * alive * s.light)[:, None]
    # the windpipe's own rings, barely there, crawling with the bass
    pipe = ((z + 0.25 * st["clock"]) % 0.5 < 0.05) & (not copies)
    rgb[throat] += c["deep"] * (pipe * (np.abs(z) < 0.95) * (0.18 + 0.5 * ear.rumble * drive) * alive * s.light)[:, None]
    rgb[front] = look
    f.light("slap", c["flesh"], 0.3 + 0.7 * ear.thump)
