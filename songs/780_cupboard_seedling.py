"""A seedling shut in a cupboard. One pale thread creeps out of a floor corner, along the
ground and up the near post, always towards a thin white crack on the far post, and it leaps a hand further
every four bars. Once a bar something heaves the door open from outside: a hard white edge sweeps across the
back, daylight falls over the floor, and it slams shut again, wider every phrase. In the breakdown the door
stays shut and only the thread is left, searching. The first sound of the drop blows the door open in one
flash, and on that frame the thread is a thick upright stem with two broad green leaves that flap on the kick.
Each chord runs up the stem as sap and out along the veins. Later it flowers, pink petals opening one after
another all the way round the roof, and in the quiet end the light goes gold and sinks behind the door frame.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, turned, slab, inside

API = 1
SONG = {"title": "Let There Be Light", "artist": "Jus†ice", "bpm": 122.99, "seconds": 295}
SWATCHES = {"pale": "#dfe88a", "leaf": "#12c22a", "sap": "#b6ff3c", "day": "#fff6e2", "gold": "#ff9a1f",
            "petal": "#ff3f7d", "shade": "#0e2a52"}
KNOBS = {"plant": Knob(1.0, 0.2, 1.4), "daylight": Knob(1.0, 0.1, 1.4)}
PADS = {"open": Pad("fire", "day"), "shut": Pad("hold", "shade")}

# The way the thread goes: along the floor, up the near post, then back to the top of the crack
WAY = np.array([[-1.33, -1.3, 1.31], [1.3, -1.3, 1.31], [1.3, 1.3, 1.31], [1.3, 1.3, -1.3]], np.float32)


def setup(cube):
    p = np.asarray(cube.xyz, np.float32)
    away, along = np.full(cube.n, 9.0, np.float32), np.zeros(cube.n, np.float32)
    for i, (a, b) in enumerate(zip(WAY[:-1], WAY[1:])):
        t = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
        d = np.linalg.norm(p - a - t[:, None] * (b - a), axis=1)
        near = d < away
        away[near], along[near] = d[near], (i + t)[near]
    x, y, z = p.T
    back = z < -0.94
    # A leaf leaves the top of the stem along x, its twin along z. s runs from stalk to tip.
    leaves = [((1.3 - x) / 2.15, z > 0.94), ((1.3 - z) / 2.15, x > 0.94)]
    stem = (x > 0.94) & (z > 0.94)
    return {
        "hero": Hero("stab", 250, 2000), "score": Score(fade=False), "at": Place(cube), "x": x, "y": y, "z": z, "p": p,
        "thread": np.flatnonzero(away < 0.17), "along": along[away < 0.17], "thick": (away < 0.075)[away < 0.17],
        "sill": np.flatnonzero(back), "crackline": (np.minimum(np.hypot(x - 1.0, z + 1.0), np.hypot(x - 1.3, z + 1.0)) < 0.075),
        "door": (1.35 - x[back]) / 2.7, "rim": (np.maximum(np.abs(x[back]), np.abs(y[back])) > 1.24),
        "leaves": [(np.flatnonzero(m & (y > 0.2)), s[m & (y > 0.2)], y[m & (y > 0.2)]) for s, m in leaves],
        "stem": np.flatnonzero(stem), "sy": (y[stem] + 1.35) / 2.7,
        "core": (np.abs(x[stem] - z[stem]) < 0.12),
        "root": np.flatnonzero((y < -1.2) & ((x > 0.94) | (z > 0.94))), "bloom": np.linalg.norm(p - np.array([1.2, 1.2, 1.2], np.float32), axis=1),
        "grown": 0.35, "open": 0.0, "speed": 0.0, "push": 0.0, "dusk": 0.0, "flap": [0.0, 0.0], "sap": [], "t": 0.0,
        "beats": 0, "env": 0.0, "peak": 0.0, "alive": 0.0, "shaft": 0.0, "snap": 999.0, "mute": 0.0, "bed": 0.0, "most": 0.0, "thin": 0.0, "bare": 0.0,
        "bloomed": 0.0, "wide": 0.0, "reach": 0.35, "heard": 0.0, "loud": 0.0, "fresh": 9.0,
        "roof": np.flatnonzero(y > 0.94), "round": (np.abs(1.3 - x) + np.abs(1.3 - z))[y > 0.94] / 5.2,
        "ground": np.flatnonzero(y < -0.94), "far_floor": (np.abs(1.3 - x) + np.abs(1.3 - z))[y < -0.94] / 5.2,
    }


def render(f, rgb):
    h, st, c = f.state["hero"], f.state, f.colour
    s = st["score"].follow(f, h)
    ear, y = s.ear, st["y"]
    b = f.dt / s.span
    st["t"] += b
    if f.discontinuity:
        st.update(sap=[], open=0.0, speed=0.0, grown=0.35, dusk=0.0, snap=999.0, beats=0, mute=0.0, thin=0.0, bare=0.0, bloomed=0.0, wide=0.0,
                  reach=0.35, bed=0.0, most=0.0, heard=0.0, loud=0.0)
    ease = lambda now, to, beats: now + (to - now) * (1 - np.exp(-b / beats))
    st["alive"] = ease(st["alive"], min(1.0, 4 * f.energy), 1.0)
    alive, drive = st["alive"], s.drive
    # The weight can be back a beat before anyone is sure of it: if the door is shut, that's enough
    wave = f.audio.wave
    low, loud, bassy = 0.3 * f.audio.bass, 0.3 * f.audio.bass, True
    share = 0.0
    if wave is not None and len(wave) >= 32:
        total = np.cumsum(np.mean(wave, axis=1, dtype=np.float64))
        n = len(total) // 16
        low = float(np.sqrt(np.mean(np.square((total[n:] - total[:-n]) / n))))
        mono = np.asarray(wave).mean(axis=1)
        loud = float(np.sqrt(np.square(mono).mean()))
        spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono)), 512))
        share = float(np.square(spec[3:15]).sum()) / (float(np.square(spec[3:230]).sum()) + 1e-12)
        bassy = share > 0.02
    st["env"] = max(low, st["env"] * np.exp(-f.dt / 0.3))
    if ear.drive > 0.8:
        st["peak"] = ease(st["peak"], st["env"], 8.0)
    # Was there a stretch with no weight in it, and then a held breath? The first sound after that is the drop.
    playing = loud > 0.12 * st["loud"] and loud > 1e-3
    st["loud"] = max(loud, st["loud"] * np.exp(-f.dt / 60))
    st["heard"] += b if playing else 0.0
    st["fresh"] = 0.0 if playing and st["mute"] > 0.7 else st["fresh"] + f.dt
    first = playing and st["fresh"] < 0.14 and st["thin"] > 12 and share > 0.45 and loud > 0.3 * st["loud"]
    weight = st["thin"] > 20 and low > 0.8 * st["most"] and st["open"] < 0.5
    st["mute"] = 0.0 if playing else st["mute"] + f.dt
    st["bed"] = ease(st["bed"], low, 2.0)
    st["most"] = max(st["most"] * np.exp(-f.dt / 200), st["bed"])
    st["thin"] = st["thin"] + b if st["bed"] < 0.62 * st["most"] and st["heard"] > 32 else 0.0
    st["bare"] = (max(0.0, st["bare"] - 4 * b) if bassy else st["bare"] + b) if playing else st["bare"]
    if (first or weight or s.drop) and st["snap"] > 8 and st["bare"] < 8 or f.pad["open"].pressed:
        st.update(speed=1.0, snap=0.0, dusk=0.0, sap=[])
    st["snap"] += b
    shut = f.pad["shut"].held
    if st["speed"] > 0:
        st["open"] = min(1.0, max(0.55, st["open"]) + b / 0.35)  # blown open, not swung
        if st["open"] >= 1:
            st["speed"] = 0.0
    if shut:
        st["open"] = ease(st["open"], 0.0, 0.5)
    opened = st["open"]
    inside_dark = 1 - opened
    if st["bare"] > 6 and opened < 1 and not shut and st["speed"] <= 0:  # nothing left but chords: this is the end of the day
        st["open"], st["snap"] = min(1.0, opened + b / 6), max(100.0, min(st["snap"], 800.0))
    if st["open"] < 0.05 and st["snap"] > 900:
        st["bloomed"] = 0.0
    evening = opened > 0.9 and (s.calm > 12 or st["bare"] > 8) and st["snap"] > 32
    st["dusk"] = min(1.0, st["dusk"] + b / 150) if evening else ease(st["dusk"], 0.0, 4.0)
    dusk = st["dusk"]
    if ear.beat:
        st["beats"] += 1
        st["push"] = 1.0 if drive > 0.4 else 0.25
        st["flap"][st["beats"] % 2 if s.scene % 2 else 0] = 1.0
        if s.scene % 2 == 0:
            st["flap"][1] = 1.0
    st["push"] *= np.exp(-b / 0.42)
    st["flap"] = [v * np.exp(-b / 0.4) for v in st["flap"]]
    if h.note:
        st["sap"] = st["sap"][-4:] + [0.0]
    st["sap"] = [v + b / 0.9 for v in st["sap"] if v < 2.4]

    # --- shut in: the crack, the shove on the door, the thread ---------------------------------------
    sill, door = st["sill"], st["door"]
    if inside_dark > 0.01 and (st["speed"] <= 0):
        phrase, count = st["beats"] // 16, st["beats"] % 16
        st["reach"] = min(2.95, 0.50 + 0.22 * (phrase + min(1.0, st["heard"] / 16) * 0.5))  # a hand further every four bars
        st["grown"] = ease(st["grown"], st["reach"], 1.2)
        grown = st["grown"]
        # Once a bar the door is heaved open and slams, further every phrase
        bar = st["beats"] % 4
        heave = (0.55, 0.80, 1.0, 0.70)[st["beats"] // 4 % 4]  # harder and harder, then a rest
        aim = heave * min(1.0, 0.62 + 0.06 * phrase) if bar < 3 and drive > 0.4 and st["thin"] < 6 else 0.0
        st["wide"] = ease(st["wide"], aim, 0.45 if aim > st["wide"] else 0.12)
        give = st["wide"]
        lit = (door < give) * (give > 0.02)
        rgb[sill] += c["day"] * (lit * (0.50 + 0.45 * st["rim"]) * inside_dark * alive * f.knob["daylight"])[:, None]
        rgb[sill] += c["day"] * ((np.abs(door - give) < 0.035) * (give > 0.06) * inside_dark * alive)[:, None]
        # and a blade of daylight falls through the gap across the floor and the posts opposite
        swing = -0.10 + 1.0 * give  # it wheels round as the door swings
        dx, dz = 1.3 - st["x"], st["z"] + 1.3
        off = np.abs(dx * np.sin(swing + 0.54) - dz * np.cos(swing + 0.54))
        blade = (off < 0.30 * give) * (dx + dz > 0.8)
        rgb += c["day"] * (blade * inside_dark * alive * 0.85 * (give > 0.06))[:, None]
        thin = 0.16 + 0.84 * (give > 0.06) if drive > 0.4 else 0.22 + 0.1 * np.sin(st["t"] * np.pi / 4)
        rgb[st["crackline"]] += c["day"] * (thin * inside_dark * alive * 1.1)
        # The thread: pale all the way down, with sap beads climbing to a bright searching tip
        a = st["along"]
        sway = 0.05 * np.sin(st["t"] * np.pi / 4) * (0.3 + s.calm / 8 if s.calm < 8 else 1.3)
        tip = grown + sway
        body = (a < tip) * np.where(st["thick"], 0.70 + 0.25 * h.level, 0.30)
        bead = np.zeros_like(a)
        for v in st["sap"]:
            bead = np.maximum(bead, np.clip(1.6 - np.abs(a - tip * v / 1.6) / 0.05, 0, 1))
        head = np.clip(1.6 - np.abs(a - tip) / 0.075, 0, 1)
        rgb[st["thread"]] += c["pale"] * ((body + bead * (a < tip)) * inside_dark * alive * f.knob["plant"])[:, None]
        rgb[st["thread"]] += c["day"] * (head * (0.6 + 0.6 * h.level) * inside_dark * alive)[:, None]
        # its two folded seed leaves, a fat bud round the tip
        k = min(2, int(tip)); at = WAY[k] + (WAY[k + 1] - WAY[k]) * min(1.0, tip - k)
        bud = inside(np.linalg.norm(st["p"] - at, axis=1) - (0.17 + 0.10 * h.level), 0.03)
        rgb += c["pale"] * (bud * inside_dark * alive * 0.75 * f.knob["plant"])[:, None]

    # --- the door is open -----------------------------------------------------------------------------
    if opened > 0.01:
        sun = c["day"] + (c["gold"] - c["day"]) * min(1.0, dusk * 1.6)
        power = alive * f.knob["daylight"] * (1 - 0.65 * dusk)
        front = opened * 1.1 if st["snap"] > 1 else 1.1
        gone = np.clip((front - door) * 30, 0, 1)
        burst = np.exp(-st["snap"] / 2.5)
        frame = np.where(st["rim"], 0.75, 0.95 * burst)  # bright all over at first, then just the frame of the doorway
        height = 1.35 - 2.7 * dusk * 0.8
        frame = frame * np.clip((height - y[sill]) * 12, 0.12, 1) if dusk > 0.02 else frame
        rgb[sill] += sun * (gone * frame * power * (0.7 + 0.3 * st["push"]))[:, None]
        rgb[sill] += c["day"] * (np.clip(1.5 - np.abs(door - front) / 0.05, 0, 1) * (opened < 1))[:, None]
        # One flat shaft of sun leans in through it and slides over the frame
        st["shaft"] += b / 32
        lean = 0.75 + 0.2 * np.sin(2 * np.pi * st["shaft"])
        reach = -0.9 + 0.75 * np.sin(2 * np.pi * st["shaft"] * 0.5) + 0.9 * dusk
        q = turned(st["p"], 0.0, lean, 0.0, (0, reach, 0))
        rgb += sun * (inside(slab(q, 0.09), 0.012) * (st["z"] > -0.94) * power * opened * 0.55)[:, None]

        # The stem snaps up like a sprung rule, then stands
        up = min(1.0, 0.45 + st["snap"] / 0.25)
        kick = np.exp(-st["snap"] / 1.2) * np.cos(st["snap"] * np.pi * 2)
        plant = alive * f.knob["plant"] * (1.0 if st["snap"] < 2 and not shut else opened) * (1 - 0.2 * dusk)
        sy = st["sy"]
        stem = (sy < up) * np.where(st["core"], 0.85, 0.50)
        flow, vein = np.zeros_like(sy), [np.zeros_like(st["leaves"][0][1]), np.zeros_like(st["leaves"][1][1])]
        for v in st["sap"]:
            flow = np.maximum(flow, np.clip(1.6 - np.abs(sy - v) / 0.09, 0, 1))
        rgb[st["stem"]] += c["leaf"] * (stem * plant)[:, None]
        rgb[st["stem"]] += c["sap"] * (flow * plant * 1.0)[:, None]
        root = st["root"]
        gap = np.abs(st["x"][root] - 1.3) + np.abs(st["z"][root] - 1.3)
        rgb[root] += c["gold"] * ((gap < 0.5 + 0.9 * ear.rumble) * plant * 0.35)[:, None]
        grow = np.clip(0.35 + st["snap"] / 0.6, 0, 1) ** 0.6
        for i, (idx, along, hy) in enumerate(st["leaves"]):
            lift = st["flap"][i] if drive > 0.4 else 0.4 + 0.4 * np.sin(st["t"] * np.pi / 8 + 2 * i)
            u = np.clip(along / max(grow, 0.05), 0, 1.2)
            middle = 1.22 - (0.42 - 0.40 * lift + 0.25 * kick) * u * u
            wide = 0.36 * np.sin(np.pi * np.clip(u, 0, 1) ** 0.75) + 0.02
            blade = np.clip((wide - np.abs(hy - middle)) * 40, 0, 1) * (u < 1)
            for v in st["sap"]:
                vein[i] = np.maximum(vein[i], np.clip(1.5 - np.abs(u - (v - 1)) / 0.10, 0, 1) * (v > 0.95))
            rim = np.abs(wide - np.abs(hy - middle)) < 0.05
            rgb[idx] += c["leaf"] * (blade * plant * (0.65 + 0.35 * lift))[:, None]
            rgb[idx] += c["sap"] * (blade * plant * (0.35 * rim + 0.9 * vein[i]))[:, None]
        # After sixteen bars, or once the music rests, it flowers: petals open one by one all round the roof
        flower = 64 < st["snap"] < 900 or dusk > 0.02
        st["bloomed"] = min(1.0, st["bloomed"] + b / 16) if flower else ease(st["bloomed"], 0.0, 2.0)
        if st["bloomed"] > 0.01:
            roof, far = st["roof"], st["round"]
            slot = far * 10.0
            opening = np.clip((st["bloomed"] * 11.5 - np.floor(slot)) / 1.5, 0, 1)
            breathe = 0.40 + 0.05 * np.sin(st["t"] * np.pi / 4 + 2.4 * np.floor(slot))
            petal = np.abs(slot % 1.0 - 0.5) < breathe * opening
            glow = np.full(len(roof), 0.72 + 0.25 * h.level, np.float32)
            for v in st["sap"]:  # each chord runs on out through the petals
                glow += 0.6 * np.clip(1.4 - np.abs(far - (v - 1.0) * 0.75) / 0.08, 0, 1) * (v > 1)
            rgb[roof] *= (1 - 0.92 * opening)[:, None]
            tip_ = np.abs(slot % 1.0 - 0.5) > breathe * 0.72
            rgb[roof] += (c["petal"] * (petal * glow * np.where(tip_, 1.0, 0.70))[:, None]) * plant
            size = 0.46 + 0.10 * h.level
            heart = st["bloom"] < size * min(1.0, 2 * st["bloomed"])
            rgb[heart] = c["gold"] * (1.1 * plant)
            # and the gold it throws on the floor, out from the root
            ground = st["ground"]
            pool = st["far_floor"] < (0.10 + 0.62 * dusk ** 0.5 + 0.10 * ear.rumble) * st["bloomed"]
            rgb[ground] += c["gold"] * (pool * plant * (0.35 + 0.30 * h.level))[:, None]
    f.light("open", c["day"], 0.3 + 0.7 * st["push"])
