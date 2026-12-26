"""A burr stuck in a white hood. Soft white folds hang round a dark face-shaped opening on the front of the cube, and a
crimson burr with hooks clings to the edge of it. Each la-la-la shakes the cloth and the burr lands somewhere closer.
With the beat it becomes a neat row of burrs stepping round and round the brow in perfect time: one row, then two rows
passing through each other, then a tight little train, then rows down every seam. The kick swells them, the snare throws
their hooks out, and each sung note lights up the next one in line. After the quiet part the hood is inside out:
crimson lining, white burrs.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Kylie_Minogue_-_Cant_Get_You_Out_of_My_Head_(HQ)", "artist": "", "bpm": 125.99, "seconds": 231}
SWATCHES = {"cloth": "#e8ecff", "crimson": "#ff0a2c", "lining": "#c00420", "pink": "#ff8fb0"}
TAU = 2 * np.pi
LOOP = 10.4  # metres round the front, from the bottom left corner up over the brow and back


def setup(cube):
    x, y, z = (cube.xyz[:, i].astype(np.float32) for i in range(3))
    front = z > 0.85
    top, bottom = y > 1.0, y < -1.0
    way = np.where(top, 3.9 + x, np.where(bottom, 9.1 - x, np.where(x < 0, y + 1.3, 6.5 - y))).astype(np.float32)
    # the opening: an oval that hangs a little low, open at the neck
    out = np.hypot(x / 1.02, (y + 0.45) / 1.45)
    lean = np.abs(np.arctan2(x, y + 0.45))
    fold = np.where(front, 1.05 * lean + 0.9 * out, 1.15 * (1.3 - z) + 0.45 * np.abs(y) + 0.3).astype(np.float32)
    return {"hero": Hero("voice", 300, 1300), "score": Score(fade=False), "at": Place(cube),
            "front": front, "way": way % LOOP, "out": out.astype(np.float32), "fold": fold,
            # the seams going back from the front, as metres from it
            "seam": (1.3 - z).astype(np.float32), "clock": 0.0, "goal": 0.0, "pos": 0.0, "turn": 0,
            "sway": 0.0, "tug": 0.0, "lit": 0.0, "spike": 0.0, "swell": 0.0, "one": 1.2, "to": 1.2, "hop": 0,
            "full": False, "gap": 9.0, "width": 0.3, "open": 0.0, "last": 9.0}


HOPS = (1.2, 6.4, 2.3, 5.4, 3.0, 4.7, 3.9)  # nearer and nearer to the middle of the brow


def burrs(st, c, rgb, off, k, chosen, body, invert):
    """Burrs at ``off`` metres from each light, ``k`` saying which one is nearest."""
    r = np.abs(off)
    rgb[r < 0.50] *= 0.0 if body > 0.12 else 0.4  # the cloth is pushed aside
    size = body * (1 + 0.45 * st["swell"])
    mine = k == chosen
    size = size + mine * 0.10 * st["lit"]
    core = r < size
    reach = size + 0.09 + 0.22 * st["spike"]
    hook = (r > size + 0.045) & (r < reach)
    rgb[core] = c["cloth" if invert else "crimson"]
    rgb[hook] = c["pink"] * (0.55 + 0.45 * st["spike"])
    rgb += c["pink"] * (core & mine)[:, None] * (0.9 * st["lit"])


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    st["clock"] += beats
    st["gap"] += beats
    st["open"] -= beats
    st["last"] += beats
    if ear.kick:  # two heavy kicks in a row and the beat is back, before the drive has caught up
        if s.calm > 8 and st["last"] < 1.3 and ear.rumble > 0.5:
            st["open"] = 6.0
        st["last"] = 0.0
    st["full"] = s.drive > (0.35 if st["full"] else 0.6) or st["open"] > 0
    full = st["full"]
    turned = s.drops > 0 and s.scene % 4 != 3  # inside out after the quiet part, now and then the right way again
    if h.note and st["gap"] > 0.4:
        st["gap"], st["lit"], st["tug"] = 0.0, 1.0, 1.0
        st["turn"] += 1
        st["hop"] = (st["hop"] + 1) % len(HOPS)
        st["to"] = HOPS[st["hop"]]
    if ear.beat:
        st["goal"] += 0.65
    if ear.kick:
        st["swell"] = 1.0
    if ear.snap:
        st["spike"] = 1.0
    st["swell"] *= np.exp(-beats / 0.35)
    st["spike"] *= np.exp(-beats / 0.40)
    st["lit"] *= np.exp(-beats / 0.6)
    st["tug"] *= np.exp(-beats / 0.5)
    ease = 1 - np.exp(-beats / 0.10)
    st["pos"] += (st["goal"] - st["pos"]) * ease
    st["one"] += (st["to"] - st["one"]) * ease

    # --- the hood -------------------------------------------------------------------------------
    front = st["front"]
    st["width"] += ((0.27 + 0.15 * ear.rumble if full else 0.26) - st["width"]) * (1 - np.exp(-beats / 0.4))
    sway = 0.10 * np.sin(TAU * st["clock"] / 8) + 0.16 * st["tug"] * np.sin(TAU * st["clock"] * 1.5)
    fold = (st["fold"] * 1.6 + sway + 0.03 * st["clock"]) % 1.0
    crease = fold < st["width"] * np.where(front, 1.0, 0.6)
    # each fold is brightest at its edge, like cloth under a lamp
    shape = crease * (1 - 0.65 * fold / st["width"]) * (st["out"] > 1.02)
    dim = 0.75 if full else 0.75 - 0.45 * min(1.0, s.calm / 24)  # it closes in while it's quiet
    shape = shape * np.where(front, dim, 0.45 * dim) * alive
    rgb += c["lining" if turned and full else "cloth"] * shape[:, None]
    if s.since < 6:  # thrown open: a bright hem runs from the face to the back
        rgb += c["cloth"] * ((np.abs(st["seam"] - 0.45 * s.since) < 0.22) * (1 - s.since / 6))[:, None]

    # --- the burr, or the row of them -----------------------------------------------------------
    way = st["way"]
    if not full or s.opened < 12:
        off = np.where(front, (way - st["one"] + LOOP / 2) % LOOP - LOOP / 2, 9.0)
        burrs(st, c, rgb, off, 0, 0, 0.20 * alive + 0.05 * h.level, False)
        return
    scene = s.scene % 4
    if scene == 1:  # two rows that pass through each other
        for sign, first in ((1, 0), (-1, 4)):
            a = way - sign * 0.5 * st["pos"] + (0 if sign > 0 else 0.4)
            k = np.floor(a / 2.6) % 4 + first
            burrs(st, c, rgb, np.where(front, a % 2.6 - 1.3, 9.0), k, st["turn"] % 8, 0.19, turned)
        return
    if scene == 2:  # a tight train of five, and another opposite
        a = (way - 1.5 * st["pos"]) % (LOOP / 2)
        k = np.floor(a / 0.66)
        burrs(st, c, rgb, np.where(front & (k < 5), a % 0.66 - 0.33, 9.0), k, st["turn"] % 5, 0.17, turned)
        return
    a = way - st["pos"]  # the neat row round the brow
    k = np.floor(a / 1.3) % 8
    burrs(st, c, rgb, np.where(front, a % 1.3 - 0.65, 9.0), k, st["turn"] % 8, 0.19, turned)
    if scene == 3:  # and down every seam, away from the crowd
        b = st["seam"] - st["pos"]
        burrs(st, c, rgb, np.where(front, 9.0, b % 1.3 - 0.65), 0, st["turn"] % 2, 0.16, turned)
