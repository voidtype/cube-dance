"""A china doll whose eyes shut when you lay her down. While the song is quiet she's all but asleep: one thin cornflower
slit between ginger lashes on one front post, and a lead weight swinging along the bottom rail below it. In the last
beat the lids press shut and everything goes black. Then the weight lands and both eyes snap wide open, whole front
posts of blue with a black pupil. From there she's rocked: one eye clicks shut as the other opens, on every beat, while
the weight thumps to the low side. Next the lids are down and blue pours out from under them, one narrow stream at a
time, down the post and away along the floor. Then the weight breaks loose and rolls round her face with both eyes
following it, and at last the blue comes from the back of her head, over the roof and down behind her lids.
The second time she wakes, it starts with the pouring.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "01_Eyes-Closed", "artist": "", "bpm": 174, "seconds": 379}
SWATCHES = {"iris": "#1f5cff", "sky": "#6fb4ff", "china": "#e9dcf2", "ginger": "#ff6a14", "lead": "#8794b4"}
KNOBS = {"blaze": Knob(1.0, 0.3, 1.4)}
PADS = {"shut": Pad("hold", "china"), "blaze": Pad("fire", "iris")}
TALL = 0.72      # half the height of an eye
FAR = 99.0


def setup(cube):
    g = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (g.x, g.y, g.z))
    ax, ay, az = np.abs(x), np.abs(y), np.abs(z)
    post = (ax > 0.7) & (az > 0.7) & (ay < TALL)
    deep = np.where(z > 0, 1.0, 0.42).astype(np.float32)
    # Once round the face, clockwise from the top left, 0 to 4
    side = np.where(ay >= ax, np.where(y > 0, 0, 2), np.where(x > 0, 1, 3))
    along = np.choose(side, [(x + 1) / 2, (1 - y) / 2, (1 - x) / 2, (y + 1) / 2])
    low, high, front, end = y < -0.7, y > 0.7, z > 0.7, az > 0.7
    floor, roof = [], []                      # how far a stream has come, for the left eye and the right
    for way in (-1, 1):
        own = x * way > 0.7
        d = np.full(cube.n, FAR, np.float32)
        d[own & end] = (TALL - y)[own & end]                           # down the post
        d[low & end] = (1 + TALL + 1 + x * -way)[low & end]            # then across the floor
        d[low & own & ~end] = (1 + TALL + 1 - z)[low & own & ~end] # and back along the side
        floor.append(d)
        d = np.full(cube.n, FAR, np.float32)
        d[own & (z < -0.7)] = (1 + y)[own & (z < -0.7)]                # up the back of her head
        d[own & high & ~(z < -0.7)] = (3 + z)[own & high & ~(z < -0.7)]
        d[own & front & ~high] = (5 - y)[own & front & ~high]          # and down behind the lid
        roof.append(d)
    return {
        "hero": Hero("voice"), "score": Score(fade=False), "x": x, "y": y, "z": z, "deep": deep,
        "eyes": [(post & (x * way > 0)) * deep for way in (-1, 1)],
        "ends": [((x * way > 0.7) & front & (ay >= TALL)).astype(np.float32) for way in (-1, 1)],
        "one": (post & (x < 0) & front).astype(np.float32),
        "face": front.astype(np.float32), "chin": (low & front).astype(np.float32),
        "temple": [((x * way > 0.7) & ~end).astype(np.float32) for way in (-1, 1)], "chin2": low * deep, "side_rail": ((az <= 0.7) & (y < 0)).astype(np.float32),
        "lap": (side + np.clip(along, 0, 1)).astype(np.float32), "floor": floor, "roof": roof,
        "lids": [0.0, 0.0], "gaze": 0.0, "swing": 0.0, "rock": 0, "blink": 0.0, "slam": 0.0, "roll": 0.0,
        "runs": [], "pours": 0, "busy": 0.0, "wide": 0.0, "low": 0.0, "slow": 0.0, "full": 0.3,
        "since": 99.0, "rest": 0.0, "drops": 0, "began": 0, "slit": 0.1,
    }


def add(rgb, mask, colour):
    rgb += mask[:, None].astype(np.float32) * colour


def weigh(f, st, s):
    """How heavy the bottom end is, whether it has just gone missing, and True as it lands."""
    dt, wave, low = f.dt, f.audio.wave, 0.33 * s.drive
    if wave is not None and len(wave) >= 32:
        total = np.cumsum(np.asarray(wave).mean(axis=1, dtype=np.float64))
        n = max(1, len(total) // 16)
        low = float(np.sqrt(np.mean(np.square((total[n:] - total[:-n]) / n))))
    st["low"] += (low - st["low"]) * (1 - np.exp(-dt / (0.05 if low > st["low"] else 0.25)))
    st["slow"] += (st["low"] - st["slow"]) * (1 - np.exp(-dt / 2.5))
    st["full"] = max(st["slow"], st["full"] * np.exp(-dt / 400), 0.3)
    heavy = float(np.clip((st["low"] / st["full"] - 0.5) / 0.25, 0, 1))
    gone = st["low"] < 0.4 * st["slow"] and st["slow"] > 0.035 and heavy < 0.1
    st["since"] = min(99.0, st["since"] + dt / s.span)
    landed = heavy > 0.7 and st["rest"] > 7
    if landed:
        st.update(rest=0.0, since=0.0, began=s.ear.beats, drops=st["drops"] + 1)
    elif heavy < 0.3:
        st["rest"] += dt / s.span
    elif heavy > 0.7:
        st["rest"] = 0.0
    return heavy, gone, landed


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        st["runs"].clear()
        st.update(low=0.0, slow=0.0, rest=99.0, since=99.0, drops=0, blink=0.0, slam=0.0, busy=0.0, wide=0.0, began=ear.beats)
    heavy, gone, landed = weigh(f, st, s)
    st["busy"] += (heavy - st["busy"]) * (1 - np.exp(-dt / (0.03 if heavy > st["busy"] else 0.12 if gone else 0.6)))
    busy, alive = st["busy"], min(1.0, 4 * f.energy)
    x, y = st["x"], st["y"]
    order = (1, 2, 0, 3) if st["drops"] > 1 else (0, 1, 2, 3)
    act = order[(ear.beats - st["began"]) // 32 % 4] if busy > 0.4 else -1

    # --- what the drums do
    if ear.beat:
        st["rock"] += 1
        st["slam"] = 1.0
        if act in (1, 3) and st["rock"] % 2 == 0 and len(st["runs"]) < 4:
            st["pours"] += 1
            st["runs"].append([act, st["pours"] % 2, 0.0])
    if ear.snap:
        st["blink"] = 1.0
    if landed or f.pad["blaze"].pressed:
        st["wide"] = 1.0
        st["runs"][:] = []
    st["slam"] *= np.exp(-beats / 0.5)
    st["blink"] *= np.exp(-beats / 0.45)
    st["wide"] = max(0.0, st["wide"] - beats / 8)
    awake = st["wide"] > 0 and busy > 0.4                    # eight beats of staring after she wakes

    # --- the lids: 1 is open. She rocks, so one shuts as the other opens
    if f.pad["shut"].held:
        want = (0.0, 0.0)
    elif awake:
        want = (1.0, 1.0)
    elif act == 0:
        want = (1.0, 0.0) if st["rock"] % 2 else (0.0, 1.0)
    elif act == 2:
        want = (0.15, 0.15) if st["blink"] > 0.7 else (1.0, 1.0)
    else:
        want = (0.0, 0.0)
    for i in (0, 1):
        st["lids"][i] += (want[i] - st["lids"][i]) * (1 - np.exp(-dt / (0.02 if awake else 0.04)))

    # --- asleep: one slit and the weight under it
    st["swing"] = (st["swing"] + beats / 8) % 1.0
    where = 0.70 * np.sin(2 * np.pi * st["swing"])
    near = float(np.clip(st["slow"] / 0.09, 0, 1))           # something heavy is coming: she stirs
    st["slit"] += ((0.07 + 0.13 * h.level + 0.08 * near) * (not gone) - st["slit"]) * (1 - np.exp(-dt / 0.07))
    sleep = (1 - busy) * alive * (0.04 if gone else 1.0)
    if sleep > 0.01:
        off = np.abs(y - 0.10 * where)
        slit, one = st["slit"], st["one"]
        add(rgb, one * (off < slit), (c["iris"] + 0.4 * c["sky"]) * (0.75 + 0.25 * h.level) * sleep)
        add(rgb, one * (off >= slit) * (off < slit + 0.055), c["ginger"] * 0.9 * sleep)
        add(rgb, st["chin2"] * (np.abs(x - where) < 0.22 + 0.10 * near), c["lead"] * 0.9 * sleep)
        add(rgb, st["chin"] * (np.abs(x - where) < 0.06), c["china"] * 0.8 * sleep)

    # --- the weight, awake: it thumps to the low side, or rolls round her face
    look = 0.0
    if busy > 0.02:
        if act == 2:
            st["roll"] = (st["roll"] + beats * 0.5) % 4
            behind = (st["roll"] - st["lap"]) % 4
            add(rgb, (behind < 1.15) * np.clip(1.15 - behind, 0, 1) ** 0.6 * st["deep"] * (np.abs(st["z"]) > 0.7), c["lead"] * busy)
            add(rgb, (behind < 0.28) * st["face"], c["china"] * busy)
            side, at = int(st["roll"]), st["roll"] % 1
            look = 0.30 * (1 - 2 * at if side == 1 else 2 * at - 1 if side == 3 else 1 if side == 0 else -1)
            add(rgb, st["side_rail"] * (np.abs(st["z"] - 1.0 + 1.9 * (1 - st["slam"])) < 0.45), c["iris"] * 0.9 * busy)
        elif act == 0:
            way = 1 if st["rock"] % 2 else -1                # the shut eye is the low side
            reach = 0.25 + 0.75 * (1 - st["slam"])
            add(rgb, st["chin2"] * (np.abs(x - way * reach) < 0.30), c["lead"] * busy)
            lit = np.abs(st["z"]) < 0.30 + 0.45 * st["slam"]  # behind the open eye her temple lights up
            add(rgb, st["temple"][st["rock"] % 2 ^ 1] * lit, c["iris"] * 0.7 * busy)

    # --- the blue that gets out from under the lids, one narrow stream at a time
    for run in st["runs"]:
        run[2] += beats * 1.35
        way = st["floor" if run[0] == 1 else "roof"][run[1]]
        tail = run[2] - way
        body = (tail > 0) * (tail < 2.6) * st["deep"]
        ripple = 0.45 + 0.55 * ((way * 2.2 - run[2] * 1.4) % 1.0 < 0.6)
        add(rgb, body * ripple, c["iris"] * 1.05 * f.knob["blaze"] * busy)
        add(rgb, body * (tail < 0.45), c["sky"] * 0.9 * busy)
    st["runs"][:] = [r for r in st["runs"] if r[2] < (6.6 if r[0] == 1 else 8.6)]
    if awake:                                                # as she wakes the blue also bolts away down both sides
        reach = (1 - st["wide"]) * 8 * 0.9
        far = 1 - st["z"]
        add(rgb, (np.abs(far - reach) < 0.45) * (np.abs(st["z"]) < 0.99) * (np.abs(x) > 0.7) * st["deep"], c["iris"] * busy)

    # --- the eyes, last and brightest
    st["gaze"] += (look - st["gaze"]) * (1 - np.exp(-dt / 0.08))
    off = np.abs(y - st["gaze"])
    power = busy * (0.8 + 0.2 * max(h.level, float(awake)))
    if busy > 0.02:
        for i, eye in enumerate(st["eyes"]):
            half = TALL * st["lids"][i]                      # both lids part from the middle
            on = eye > 0
            seen = eye * (np.abs(y) < half)
            rgb[on & (np.abs(y) < half + 0.05)] = 0
            add(rgb, seen * ((off > 0.12) & (off < 0.50)), c["iris"] * power * 1.1)
            add(rgb, seen * ((off > 0.12) & (off < 0.22)), c["sky"] * power * 0.8)
            add(rgb, seen * (off > 0.55), c["china"] * power * 0.8)
            edge = eye * (np.abs(np.abs(y) - half) < 0.05)
            add(rgb, edge, c["ginger"] * power)
            if awake or act == 0:
                add(rgb, st["ends"][i], c["china"] * power * st["lids"][i] * (0.95 if awake else 0.6))
    np.clip(rgb, 0, 1, out=rgb)
