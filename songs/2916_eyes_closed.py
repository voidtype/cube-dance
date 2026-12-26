"""A china doll whose eyes shut when you lay her down. Each front post is an eye: cornflower iris, dark pupil,
a pale lid that rolls down from the top with stiff ginger lashes on its rim, and a cold porcelain brow above.
A lead weight swings along the bottom rail, and as she tips back a bar at a time the lids come down step by step,
then click open. The drop rocks her: kicks see-saw the frame, snares blink her eyes. Then the lids stay down and
blue blazes out from behind them, the weight breaks loose and rolls round her face with her eyes on it, and
light pours from the back of her head to the front. The second drop starts with her eyes already shut.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "01_Eyes-Closed", "artist": "", "bpm": 174, "seconds": 379}
SWATCHES = {"iris": "#1f5cff", "sky": "#6fb4ff", "china": "#e9dcf2", "ginger": "#ff6a14", "lead": "#8794b4"}
KNOBS = {"blaze": Knob(1.0, 0.3, 1.4)}
PADS = {"shut": Pad("hold", "china"), "blaze": Pad("fire", "iris")}
TALL = 0.68      # half the height of an eye


def setup(cube):
    g = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (g.x, g.y, g.z))
    ax, ay, az = np.abs(x), np.abs(y), np.abs(z)
    column = (ax > 0.7) & (az > 0.7)
    # Once round the face, clockwise from the top left, 0 to 4
    side = np.where(ay >= ax, np.where(y > 0, 0, 2), np.where(x > 0, 1, 3))
    along = np.choose(side, [(x + 1) / 2, (1 - y) / 2, (1 - x) / 2, (y + 1) / 2])
    comb = ((1 - ax) * 11 % 1.0 < 0.5) & (ax > 0.32) & (ax < 0.9)
    deep = np.where(z > 0, 1.0, 0.3).astype(np.float32)
    return {
        "hero": Hero("voice"), "score": Score(), "y": y, "x": x, "z": z, "deep": deep,
        "column": column.astype(np.float32), "eye": (column & (ay < TALL + 0.06)) * deep,
        "face": (az > 0.7).astype(np.float32), "side_rail": (az <= 0.7).astype(np.float32),
        "brow": ((y > 0.7) & (az > 0.7)) * deep, "chin": ((y < -0.7) & (az > 0.7)) * deep,
        "comb_top": (comb & (y > 0.7) & (az > 0.7)) * deep, "comb_low": (comb & (y < -0.7) & (az > 0.7)) * deep,
        "off_eye": (1 - ax) + (1 - az), "lap": (side + np.clip(along, 0, 1)).astype(np.float32),
        "tip": 0.0, "lid": 1.0, "gaze": 0.0, "swing": 0.0, "rock": 1.0, "lean": 0.0, "blink": 0.0, "snaps": 0,
        "rings": [], "roll": 0.0, "slam": 0.0, "busy": 0.0, "wide": 0.0,
        "soft": 0.0, "full": 0.36, "since": 99.0, "rest": 0.0, "drops": 0, "began": 0,
    }


def weigh(f, st, s):
    """How heavy the song is right now, and True as the weight lands after a rest."""
    dt, wave = f.dt, f.audio.wave
    if f.discontinuity:
        st.update(rest=0.0, heavy=0.0, soft=0.0, since=99.0, drops=0, began=s.ear.beats)
    loud = float(np.sqrt(np.mean(np.square(np.asarray(wave).mean(axis=1))))) if wave is not None and len(wave) >= 32 else 0.4 * s.drive
    st["soft"] += (loud - st["soft"]) * (1 - np.exp(-dt / (0.15 if loud > st["soft"] else 0.45)))
    st["full"] = max(st["soft"], st["full"] * np.exp(-dt / 400), 0.36)   # an intro on its own is still an intro
    heavy = float(np.clip((st["soft"] / st["full"] - 0.52) / 0.2, 0, 1))
    st["since"] = min(99.0, st["since"] + dt / s.span)
    if heavy > 0.7 and st["rest"] > 12 and s.ear.beat or s.drop and st["since"] > 32:
        st.update(rest=0.0, since=0.0, began=s.ear.beats, drops=st["drops"] + 1)
    elif heavy < 0.3:
        st["rest"] += dt / s.span
    return heavy, st["since"] == 0.0


def add(rgb, mask, colour):
    rgb += mask[:, None].astype(np.float32) * colour


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        st["rings"].clear()
        st.update(tip=0.0, blink=0.0, busy=0.0)
    loud, landed = weigh(f, st, s)
    st["busy"] += (loud - st["busy"]) * (1 - np.exp(-dt / (0.08 if loud > st["busy"] else 0.7)))
    busy, alive = st["busy"], 0.25 + 0.75 * min(1.0, 3 * f.energy)
    order = (1, 2, 0, 3) if st["drops"] > 1 else (0, 1, 2, 3)      # the second drop starts with her eyes shut
    act = order[(ear.beats - st["began"]) // 32 % 4] if busy > 0.4 else -1
    y, x = st["y"], st["x"]

    # --- what the drums do
    if ear.beat:
        st["rock"] = -st["rock"]
    if ear.kick:
        st["slam"] = 1.0
        if len(st["rings"]) < 5:
            st["rings"].append(0.0)
    if ear.snap:
        st["snaps"] += 1
        st["blink"] = 1.0
    if landed or f.pad["blaze"].pressed:
        st["wide"] = 1.0
        st["rings"][:] = [0.0]
    st["slam"] *= np.exp(-dt / (0.5 * s.span))
    st["blink"] *= np.exp(-dt / (0.45 * s.span))
    st["wide"] *= np.exp(-dt / (6 * s.span))
    st["rings"][:] = [r + 1.25 * beats for r in st["rings"] if r < 3.4]
    st["lean"] += (st["rock"] * (0.4 + 0.6 * busy) - st["lean"]) * (1 - np.exp(-dt / (0.12 * s.span if busy > 0.4 else s.span)))

    # --- the lids
    st["tip"] = (st["tip"] + beats / 4) % 9
    step = np.floor(st["tip"])
    lid = {-1: 1 - min(step, 7) / 7, 0: 1.0 if st["blink"] < 0.45 else 0.0, 1: 0.0, 2: 1.0 if st["blink"] < 0.6 else 0.35,
           3: 0.12 + 0.25 * st["blink"]}[act]
    if f.pad["shut"].held:
        lid = 0.0
    st["lid"] += (lid - st["lid"]) * (1 - np.exp(-dt / 0.045))
    rim = -TALL + 2 * TALL * st["lid"]
    eye, deep = st["eye"], st["deep"]

    # --- the weight: a slow pendulum, or loose and rolling round her face
    st["swing"] = (st["swing"] + beats / 8) % 1.0
    st["roll"] = (st["roll"] + beats * 0.75) % 4
    if act == 2:
        behind = (st["roll"] - st["lap"]) % 4
        two = np.minimum(behind, (behind + 2) % 4)      # two of them, opposite each other
        blob = np.clip((1.25 - two) / 1.0, 0, 1) ** 1.6
        add(rgb, blob * st["face"] * deep * busy, c["lead"] * 0.95)
        add(rgb, (two < 0.3) * st["face"] * deep * busy, c["china"] * 0.8)
        add(rgb, st["side_rail"] * (np.abs(st["z"] - 0.7 + 1.4 * (1 - st["slam"])) < 0.42) * busy, c["iris"] * 0.9)
        side, at = int(st["roll"]), st["roll"] % 1
        look = 0.32 * (1 - 2 * at if side == 1 else 2 * at - 1 if side == 3 else 1 if side == 0 else -1)
    else:
        where = 0.72 * np.sin(2 * np.pi * st["swing"])
        size = 0.2 + 0.1 * ear.rumble
        add(rgb, np.clip((size - np.abs(x - where)) / 0.06, 0, 1) * st["chin"] * (1 - busy), c["lead"] * 0.9 * alive)
        look = 0.22 * where + 0.12 * (h.pitch - 0.5)
    st["gaze"] += (look - st["gaze"]) * (1 - np.exp(-dt / 0.10))

    # --- the frame of her face
    add(rgb, st["brow"], c["china"] * ((0.20 + 0.14 * h.level) * alive * (1 - 0.6 * busy)))
    if act == 0:       # see-saw: one end up, the other down, on every beat
        up = np.clip((st["lean"] * x - 0.05) / 0.15, 0, 1) * (y > 0.7) + np.clip((-st["lean"] * x - 0.05) / 0.15, 0, 1) * (y < -0.7)
        add(rgb, up * deep * busy, c["china"] * (0.62 + 0.25 * st["slam"]))
        add(rgb, (st["side_rail"] * up) * busy, c["iris"] * 0.8)
    if act in (1, 3):  # shut, and the blue gets out
        far = st["off_eye"] + np.abs(y - rim)
        glow = np.clip(1 - far / (0.5 + 0.5 * ear.rumble), 0, 1)
        for r in st["rings"]:
            glow = np.maximum(glow, np.clip(1 - np.abs(far - r) / 0.34, 0, 1) ** 0.5 * (1 - r / 4.5))
        add(rgb, glow * (0.55 + 0.45 * st["face"]) * deep * busy, c["iris"] * 1.05 * f.knob["blaze"])
        add(rgb, np.clip(1 - far / 0.35, 0, 1) * deep * busy, c["sky"] * (0.5 + 0.5 * st["slam"]))
    if act == 3:       # from the back of her head to the front, a slab to every beat
        front = (st["swing"] * 4 % 1.0) * 2.8 - 1.4
        add(rgb, (np.abs(st["z"] - front) < 0.34) * (np.abs(y) > 0.7) * busy, c["sky"] * 0.75)
    if st["wide"] > 0.03:   # the drop itself: every blue thing opens at once
        far = st["off_eye"] + np.abs(y)
        add(rgb, np.clip((3.4 * (1 - st["wide"] ** 3) + 0.4 - far) / 0.1, 0, 1) * deep * st["wide"], c["iris"] * 0.6)
    rgb *= s.light

    # --- the eyes, last and brightest
    off = np.abs(y - st["gaze"])
    seen = eye * np.clip((rim - y) / 0.04, 0, 1)
    power = (0.55 + 0.45 * max(h.level, busy)) * alive * s.hero_light
    rgb *= (1 - 0.85 * np.clip(eye * 1.2, 0, 1) * (1 if act in (-1, 0, 2) else 0))[:, None]
    add(rgb, seen * ((off < 0.38) & (off > 0.10)), c["iris"] * power * 1.1)
    add(rgb, seen * ((off < 0.18) & (off > 0.10)), c["sky"] * power * 0.7)
    add(rgb, seen * ((off > 0.46) & (off < 0.62)), c["china"] * 0.5 * power)
    add(rgb, eye * np.clip((y - rim) / 0.04, 0, 1), c["china"] * (0.08 if act in (1, 3) else 0.34 if act >= 0 else 0.19) * power)
    rim_light = np.clip(1.6 - np.abs(y - rim) / 0.05, 0, 1) * eye
    rgb *= (1 - rim_light)[:, None]
    lash = (0.9 + 0.1 * st["blink"]) * alive * s.hero_light
    add(rgb, rim_light, c["ginger"] * lash)
    add(rgb, st["comb_top"] * st["lid"] ** 2 + st["comb_low"] * (1 - st["lid"]) ** 2, c["ginger"] * 0.8 * lash)
    np.clip(rgb, 0, 1, out=rgb)
