"""Stage snow, done the way theatres do it. A canvas sling full of paper hangs across the top of the front, and two
unseen hands rock it on the beat, so ivory flakes sift down the posts in lazy steps while painted cobalt frost
creeps up from the floor. On the drop one end is let go: the cloth swings down across the front, hinged at one
corner, and all the winter falls out in a single heap. Each brass stab laughs in hot orange, ha, ha, ha, one step higher
up the posts. Later a wind machine turns its great cobalt blades, then the heap is shovelled from side to side,
then the sling is hung up again and let go from the other end."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Different Kinda Cold feat. Bdice & Def3", "artist": "K+Lab", "bpm": 93, "seconds": 248}
SWATCHES = {"paper": "#ffe9c8", "frost": "#0a3cff", "ice": "#58b4ff", "brass": "#ff6a08", "ember": "#c22a00"}


def setup(cube):
    at = Place(cube)
    x, y, z = cube.xyz.astype(np.float32).T
    rng = cube.rng
    # Frost has a ragged top: every strip reaches its own height
    ragged = rng.random(997).astype(np.float32)[(at.run * 31 + np.floor(x * 9).astype(int)) % 997]
    return {"hero": Hero("stab", 320, 1800), "score": Score(), "at": at, "x": x, "y": y, "z": z, "ragged": ragged,
            "hash": rng.random(4096).astype(np.float32), "column": at.run * 37, "pace": (0.8 + 0.5 * at.lane).astype(np.float32),
            "front": (z > 0.9).astype(np.float32), "near": np.where(z > 0.9, 1.0, 0.13).astype(np.float32),
            "turn": np.arctan2(y, x).astype(np.float32), "rad": np.hypot(x, y),
            "fall": 0.0, "goal": 0.0, "rock": 1.0, "sway": 0.0, "frost": 0.25, "free": 99.0, "hinge": -1.0, "part": 0,
            "puff": 0.0, "crack": 0.0, "ha": np.zeros(3), "step": 0, "blade": 0.0, "throw": 9.0, "way": 1.0, "heap": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, at = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = float(f.dt / s.span)
    x, y, z, front, near = st["x"], st["y"], st["z"], st["front"], st["near"]
    if f.discontinuity:
        st.update(free=99.0, puff=0.0, crack=0.0, throw=9.0)
        st["ha"][:] = 0
    alive = float(min(1.0, 3 * f.energy))
    storm, drive = float(s.storm), float(s.drive)
    hold = float(np.clip(1 - s.togo / 8, 0, 1)) if s.togo < 8 else 0.0
    loud = alive * (0.45 + 0.20 * drive + 0.35 * storm) * (1 - 0.7 * hold)
    scene = s.scene % 4 if storm > 0.5 else -1

    # --- the hands on the ropes ---------------------------------------------------------------
    if ear.beat:
        st["rock"] = -st["rock"]
        st["goal"] += 0.55 if storm > 0.5 else 0.40
        st["puff"] = 1.0
        st["throw"], st["way"] = 0.0, -st["way"]
    st["puff"] *= float(np.exp(-beats / 0.4))
    st["throw"] += beats
    st["sway"] += (0.42 * st["rock"] - st["sway"]) * (1 - float(np.exp(-beats / 0.3)))
    st["fall"] += (st["goal"] - st["fall"]) * (1 - float(np.exp(-beats / 0.45))) + 0.06 * beats
    if ear.snap:
        st["crack"] = 1.0
    st["crack"] *= float(np.exp(-beats / 0.35))
    if s.drop or scene == 0 and st["part"] != 0:  # let go of one end
        st["free"], st["hinge"] = 0.0, -st["hinge"]
    st["part"] = scene
    st["free"] = min(99.0, st["free"] + beats)
    free = st["free"]
    hung = not (scene == 0 and free < 40)

    # --- painted frost, creeping up the posts ----------------------------------------------------
    want = 0.25 + 0.75 * drive + 0.45 * storm - 0.8 * hold
    st["frost"] += (want - st["frost"]) * (1 - float(np.exp(-beats / 12)))
    level = -1.35 + st["frost"] * (0.75 + 0.55 * float(ear.rumble)) + 0.75 * st["ragged"] * st["frost"]
    cold = np.clip((level - y) * 12, 0, 1) * near
    tip = cold * np.clip(1 - (level - y) * 5, 0, 1)
    rgb += c["frost"] * (cold * loud * (0.34 + 0.40 * float(ear.rumble)))[:, None]
    rgb += c["ice"] * ((tip * 0.6 + cold * st["crack"] * 0.55 * drive) * loud)[:, None]

    # --- paper flakes: big, few, and down a step on each beat -------------------------------------
    cell = np.floor((y + 4 + st["fall"] * st["pace"]) * 5.0).astype(int)
    flake = st["hash"][(cell * 7 + st["column"]) % 4096]
    share = 0.13 + 0.10 * drive + 0.12 * (scene == 3) + 0.07 * np.clip(x * np.sign(st["sway"]), 0, 1)
    fall = (flake < share * (1 - 0.8 * hold)) & at.post
    shape = np.where(fall, np.maximum(near, 0.4), 0) * (0.85 + 0.15 * drive) * loud
    rgb *= (1 - 0.9 * np.where(fall, near, 0))[:, None]
    rgb += c["paper"] * shape[:, None]

    # --- the wind machine ---------------------------------------------------------------------------
    if scene == 1:
        st["blade"] += beats * (1.05 + 0.6 * float(ear.rumble))
        spin = np.cos(3 * (st["turn"] - st["blade"]))
        blade = (spin > 0.25) * front
        lip = ((spin > 0.25) & (spin < 0.62) & (np.sin(3 * (st["turn"] - st["blade"])) > 0)) * front
        rgb *= (1 - 0.85 * front)[:, None]
        rgb += (c["frost"] * 0.7 + c["ice"] * 0.3) * (blade * alive * (0.62 + 0.38 * st["puff"]))[:, None]
        rgb += c["paper"] * (lip * alive * 0.8)[:, None]

    # --- the heap on the floor: the kick makes it jump -----------------------------------------------
    size = 0.30 * drive + (0.55 if scene == 0 else 0.35 if scene == 2 else 0.15) * storm
    if scene == 0:
        size *= min(1.0, max(0.0, free - 0.6) * 2)
    st["heap"] += (size * (1 - hold) - st["heap"]) * (1 - float(np.exp(-beats / 0.3)))
    lean = 0.75 * st["way"] if scene == 2 else -0.45 * st["hinge"] if scene == 0 else 0.0
    top = -1.46 + st["heap"] * (1.6 + 0.9 * st["puff"]) * np.exp(-np.square((x - lean) / (0.75 + 0.45 * storm)))
    mound = (y < top) * near
    rgb *= (1 - 0.9 * mound)[:, None]
    rgb += c["paper"] * (mound * loud * (0.50 + 0.40 * st["puff"]))[:, None]
    if scene == 2:  # a shovelful goes over from one side to the other on every beat
        t = min(1.0, st["throw"] * 1.25)
        px, py = st["way"] * (2.3 * t - 1.15), -1.0 + 8.6 * t * (1 - t)
        lump = np.clip((0.62 - np.sqrt((x - px) ** 2 + (y - py) ** 2)) * 9, 0, 1) * front
        rgb *= (1 - 0.9 * lump)[:, None]
        rgb += c["paper"] * (lump * alive)[:, None]

    # --- the sling, hung up or let go -------------------------------------------------------------------
    if hung:
        across = x - st["sway"]
        cloth = (np.abs(across) < 0.80) & (y > 1.0)
        slits = np.abs(np.sin(across * 7.5)) > 0.22
        rgb *= (1 - 0.9 * cloth)[:, None]
        rgb += c["paper"] * (cloth * slits * near * loud * (0.70 if scene < 0 else 0.95))[:, None]
    else:
        # It swings from one top corner like a rope, wide at first, and dies away on the beat
        angle = -np.pi / 2 + (np.pi / 2) * float(np.cos(np.pi * free / 2) * np.exp(-free / 14))
        ax, ay = -st["hinge"] * float(np.cos(angle)), float(np.sin(angle))
        dx, dy = x - 1.2 * st["hinge"], y - 1.2
        along, off = dx * ax + dy * ay, np.abs(dy * ax - dx * ay)
        cloth = ((along > -0.2) & (off < 0.24 + 0.16 * np.clip(along, 0, 3))) * front
        weave = 0.55 + 0.45 * (np.sin(along * 9) > -0.3)
        rgb *= (1 - 0.9 * cloth)[:, None]
        rgb += c["paper"] * (cloth * weave * alive * 0.95)[:, None]
        if free < 3:  # and everything in it comes down at once
            edge = 1.4 - 1.9 * free
            lump = (y > edge) & (y < edge + 2.6 - 0.2 * free) & (flake < 0.85 - 0.2 * free)
            rgb += c["paper"] * (lump * near * alive * (1 - free / 3.2))[:, None]
    rgb *= float(s.light)

    # --- the laugh: ha, ha, ha, in hot brass, a step up each time ------------------------------------------
    if h.note:
        st["step"] = (st["step"] + 1) % 3
        st["ha"][st["step"]] = 1.0
    st["ha"] *= float(np.exp(-beats / 0.42))
    lamp = alive * float(s.hero_light) * (0.50 + 0.30 * drive + 0.35 * storm)
    for k in range(3):
        v = float(st["ha"][k])
        if v > 0.04:
            tall = 0.20 + 0.12 * v
            bar = (np.abs(y - (-0.62 + 0.68 * k)) < tall) * at.post * near
            if k == 2:
                bar = np.maximum(bar, ((np.abs(x) < 0.45 + 0.85 * (1 - v)) & (y > 1.0)) * near)
            rgb *= (1 - bar * min(1.0, 1.6 * v))[:, None]
            rgb += (c["ember"] + (c["brass"] - c["ember"]) * min(1.0, 1.5 * v)) * (bar * v * lamp * 1.1)[:, None]
