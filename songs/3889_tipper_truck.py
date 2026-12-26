"""A tipper truck with an absurdly big load. A plum steel tray fills the lower half of the cube, its rear end
swaying from side to side on the two-step, and the violins are a thin silver string stretched round the top rail,
shivering in more and shorter waves the higher they play. Now and then the tray hitches up a notch, thinks better
of it and drops. On the drop it goes right up on its ram and fat silver discs pour along the top, down the tail and
out across the floor in three great dumps and a rest: truck, truck, truck. The second drop dumps off both ends."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "20 Thong Song (Artful Dodger Remix)", "artist": "", "bpm": 134.01, "seconds": 333}
SWATCHES = {"plum": "#7a1060", "rim": "#ff2f9e", "silver": "#dfe9ff", "tail": "#ff1408", "amber": "#ff8a10"}
TOP, FLOOR = 0.92, -0.92


def _chute(cube, legs):
    """One way for the load to go: lights and how far along they are, in edges."""
    idx, far = [], []
    for k, (a, b, upto) in enumerate(legs):
        i, p = cube.route(a, b)
        keep = p <= upto
        idx.append(i[keep])
        far.append(p[keep] + k)
    return np.concatenate(idx), np.concatenate(far).astype(np.float32)


def _wheel(x, y, z, middle):
    idx = np.flatnonzero((np.abs(z) > 0.9) & (np.hypot(x - middle, y + 1.12) < 0.42))
    return idx, 3 * np.arctan2(y[idx] + 1.12, x[idx] - middle)


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    # Corners count up in x (4), y (2) and z (1). The tail of the truck is at +x.
    tail = [_chute(cube, [(2, 6, 1), (6, 4, 1), (4, 5, 0.5)]), _chute(cube, [(3, 7, 1), (7, 5, 1), (5, 4, 0.5)])]
    nose = [_chute(cube, [(6, 2, 1), (2, 0, 1), (0, 1, 0.5)]), _chute(cube, [(7, 3, 1), (3, 1, 1), (1, 0, 0.5)])]
    along = np.where(np.abs(x) > np.abs(z), z * np.sign(x), -x * np.sign(z))  # runs on round the four sides
    side = np.where(np.abs(x) > np.abs(z), np.where(x > 0, 0, 2), np.where(z > 0, 1, 3))
    return {"hero": Hero("lead", 330, 1100), "score": Score(), "x": x, "y": y, "z": z,
            "ribs": (np.abs((np.where(cube.posts, y * 1.0, np.where(np.abs(x) > np.abs(z), z, x)) / 0.52) % 1 - 0.5) < 0.24),
            "ring": np.flatnonzero((y > 1.2) & (np.abs(cube.normals[:, 1]) < 0.5) & (cube.rails | cube.corners)), "round": (along / 2.7 + 0.5 + side).astype(np.float32),
            "wheel": [_wheel(x, y, z, q) for q in (-0.72, 0.72)],
            "back": (x > 1.24) & (np.abs(z) > 0.9) & (np.abs(y + 0.45) < 0.16),
            "tail": tail, "nose": nose, 
            "beat": 0.0, "tilt": 0.0, "speed": 0.0, "sway": 0.0, "hitch": 0.0, "waves": 2, "phase": 0.0, "pluck": 0.0,
            "loads": [], "pile": 0.0, "count": -1, "roll": 0.0, "notes": 0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, x, y, z = s.ear, st["x"], st["y"], st["z"]
    beats = f.dt / s.span
    if f.discontinuity:
        st["loads"] = []
        st.update(pile=0.0, tilt=0.0, speed=0.0, count=-1)
    alive = min(1.0, 3 * f.energy)
    st["beat"] += beats
    if ear.beat:
        st["beat"] += (round(st["beat"]) - st["beat"]) * 0.6
    if s.drop:
        st["beat"], st["count"], st["loads"] = 0.0, -1, []
    beat = st["beat"]
    whole = int(np.floor(beat + 0.02))
    new = whole != st["count"]
    st["count"] = whole
    scene = s.scene % 4 if s.since < 900 else 1
    dumping = s.storm > 0.5 and s.since < 900 and scene in (0, 2)

    # --- the tray, hinged at the tail and lifted by a ram ---------------------------------
    third = whole % 4
    if dumping:
        goal = (0.55, 0.68, 0.80, 0.36)[third]
    elif s.drive > 0.4 and whole % 16 in (13, 14):  # a hitch, and a change of mind
        goal = 0.17
    else:
        goal = 0.0
    if scene == 3 and s.storm > 0.5:  # bouncing home empty
        goal = 0.16 * (whole % 2)
    pull = 90.0 if goal > st["tilt"] else 60.0
    for _ in range(2):  # a stiff spring, so it lands with a bump
        st["speed"] += (pull * (goal - st["tilt"]) - 11.0 * st["speed"]) * min(beats, 0.12) / 2
        st["tilt"] += st["speed"] * min(beats, 0.12) / 2
    tilt = float(np.clip(st["tilt"], -0.05, 0.95))
    st["sway"] += ((1.0 if whole % 2 else -1.0) * s.drive * (1 - 0.6 * dumping) - st["sway"]) * (1 - np.exp(-beats / 0.16))
    floor = -1.35 + (1.35 - x) * tilt * 0.75
    deep = 1.25 - 0.55 * min(1.0, 1.6 * tilt)
    lid = floor + deep + 0.24 * st["sway"] * z * (x + 1.35) / 2.7
    steel = (y > floor - 0.02) & (y < lid)
    lip = np.abs(y - lid) < 0.055
    fall = 0.0 if s.drive > 0.4 else 1.0
    heavy = 0.34 + 0.30 * ear.thump * s.drive
    rgb += c["plum"] * (steel * st["ribs"] * heavy * alive * (1 - 0.55 * fall))[:, None]
    rgb += c["rim"] * (lip * (0.45 + 0.45 * ear.thump) * alive * (1 - 0.6 * fall))[:, None]
    # the ram, a bright stub under the nose while it's up
    if tilt > 0.08:
        ram = (x < -1.2) & (y < floor) & (np.abs(z) > 0.9)
        rgb += c["amber"] * (ram * (np.floor((y + 1.35) / 0.2) % 2 == 0) * 0.75 * alive)[:, None]
    # tail lights on the snare
    rgb += c["tail"] * (st["back"] * ear.crack * s.drive * alive)[:, None]

    # --- driving: two wheels each side, turning ---------------------------------------------
    st["roll"] += beats * 0.25
    if s.storm > 0.5 and scene in (1, 3) or s.storm <= 0.5 and s.drive > 0.5:
        for idx, turn in st["wheel"]:
            rgb[idx] = c["silver"] * (0.45 * alive * (np.cos(turn + 12.566 * st["roll"]) > 0))[:, None]

    # --- the load: three dumps and a rest ------------------------------------------------------
    if new and dumping and third < 3:
        ways = 2 if scene == 2 or s.drops % 2 == 0 and third == 1 else 1
        st["loads"] = st["loads"][-5:] + [[0.12, third + 3, ways]]
    elif new and s.storm > 0.5 and scene == 1 and whole % 4 == 3:
        st["loads"] = st["loads"][-5:] + [[-0.05, 2, 1]]  # one drops off the back on the way
    if new and dumping:
        st["pile"] = 0.0 if third == 0 else st["pile"]
    st["pile"] += ((0.16 * (third + 1) if dumping else 0.0) - st["pile"]) * (1 - np.exp(-beats / 0.5))
    for one in st["loads"]:
        one[0] += beats * (0.75 + 0.55 * min(one[0], 2.0))  # slides, then falls
    st["loads"] = [one for one in st["loads"] if one[0] < 4.6]
    for way, chutes in enumerate((st["tail"], st["nose"])):
        loads = [one for one in st["loads"] if one[2] > way]
        for idx, far in chutes if loads else ():
            lit = np.zeros(len(idx), np.float32)
            for head, many, _ in loads:
                behind = (head - far) / 0.34
                k = np.floor(behind)
                disc = (k >= 0) & (k < many) & (np.abs(behind - k - 0.5) < 0.34)
                np.maximum(lit, disc * (1.15 - 0.13 * k), out=lit)
            on = lit > 0
            rgb[idx[on]] = c["silver"] * lit[on, None]
    if st["pile"] > 0.05:
        heap = (y < -1.35 + 1.1 * st["pile"] * (1 - np.abs(z) / 1.9)) & (x > 0.9)
        rgb += c["silver"] * (heap * 0.55 * alive)[:, None]

    rgb *= s.light * (1 - 0.35 * h.shine)

    # --- the violins: a string along the top rail -------------------------------------------------
    if h.note:
        st["notes"] += 1
        st["waves"], st["pluck"] = 1 + int(round(4 * np.clip(h.pitch, 0, 1))), 1.0
    st["pluck"] *= np.exp(-beats / 0.7)
    st["phase"] += beats * 1.0
    ring, place = st["ring"], st["round"][st["ring"]]
    swing = np.abs(np.sin(np.pi * st["waves"] * place + 0.5 * np.pi * (st["notes"] % 2)))
    open_ = 0.10 + 0.72 * max(st["pluck"], 0.75 * h.shine)
    belly = np.clip((swing - (1 - open_)) * 9, 0, 1)
    shiver = 0.8 + 0.2 * np.sin(6.283 * (3 * st["phase"] + 2 * place))
    bright = (0.25 + 1.0 * max(st["pluck"], 0.8 * h.level * h.shine)) * alive * s.hero_light
    rgb[ring] += c["silver"] * (belly * shiver * bright)[:, None]
