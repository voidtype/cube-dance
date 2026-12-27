"""Fortune's wheel in a torchlit cloister. A huge iron wheel stands upright through the cube from corner to
corner, so one half of it is on each side of the nearest post. Four riders sit on its rim. Every word of the
choir hauls it on one more notch, and whoever is at the top wears crimson and gold; the other three are iron.

Drop: the wheel is heaved half round in one crash, the king goes under and the beggar burns at the top, with
fire running down the post below him. Then it lurches on with the kick, a new king every second beat. After
eight bars a second wheel turns against it, then the wheel topples and rolls round the roof, and then it spins
free. Each new drop heaves it the other way. In a breakdown only the torches and a creeping wheel are left.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Era, Jesse Bloch - The Mass (Extended)", "artist": "", "bpm": 135, "seconds": 234}
SWATCHES = {"iron": "#7a0a10", "crimson": "#ff0a18", "gold": "#ff4a20", "torch": "#ff2a08", "rust": "#7a1008"}
PI, TAU = np.pi, 2 * np.pi


def setup(cube):
    at = Place(cube)
    x, y, z = cube.xyz.T
    wheels = []
    for a in ((x - z) * 0.7071, (x + z) * 0.7071):
        idx = np.flatnonzero(np.hypot(a, y) > 1.02)       # the rim. Nothing near the axle.
        wheels.append((idx, np.arctan2(a[idx], y[idx]).astype(np.float32)))
    idx = np.flatnonzero(y > 1.0)                          # lying down, it rolls round the roof
    wheels.append((idx, (np.arctan2(x[idx], z[idx]) - PI / 4).astype(np.float32)))
    # the posts under the king, nearest and farthest, then the other two
    return {"hero": Hero("voice", 280, 1100), "score": Score(), "at": at, "wheels": wheels,
            "pillars": [cube.route(c ^ 2, c) for c in (7, 2, 3, 6)],
            "rot": 0.0, "goal": 0.0, "speed": 0.0, "smear": 0.0, "way": 1, "crash": 99.0, "clock": 0.0,
            "wait": 0.0, "tick": 0.0, "crown": 0.0}


def wheel(rgb, c, spot, rot, smear, wide, king, iron, spokes):
    """Four riders and the spoke ends between them. The higher a rider sits, the more it burns."""
    idx, angle = spot
    near = (angle - rot + PI / 4) % (PI / 2) - PI / 4      # to the closest rider
    gap = np.abs(near)
    drag = min(0.5, abs(smear)) if abs(smear) > 0.12 else 0.0
    spoke = np.abs(gap - PI / 4) < 0.022
    some = np.flatnonzero((gap < wide * 1.3 + drag) | spoke if spokes > 0 else gap < wide * 1.3 + drag)
    idx, near, gap, spoke = idx[some], near[some], gap[some], spoke[some]
    crown = np.clip((np.cos(angle[some] - near) - 0.66) / 0.14, 0, 1)      # how near the top that rider sits
    half = wide * (0.36 + 0.74 * crown)
    body = gap < half
    rim = body & (gap > half - 0.07) & (crown > 0.3)
    cold = np.clip(1 - 2.5 * crown, 0, 1)[:, None]         # iron goes out before the crimson comes up
    light = (c["iron"] * iron * cold + c["crimson"] * king * crown[:, None]) * body[:, None]
    light[rim] = c["gold"] * king * crown[rim, None]
    if drag:                                               # what the speed drags out behind each rider
        tail = -near * np.sign(smear)
        light[(tail > half) & (tail < half + drag)] = c["rust"] * 0.9 * king
    if spokes > 0:
        light[spoke] += c["iron"] * spokes
    rgb[idx] = np.maximum(rgb[idx], light)


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["crash"], st["wait"], st["speed"], st["rot"], st["goal"] = 99.0, 0.0, 0.0, 0.0, 0.0
    alive = 0.2 + 0.8 * min(1.0, 3 * f.energy)
    wild = bool(s.drops) and s.storm > 0.5
    calm = s.drive < 0.4 and not wild
    scene = s.scene % 4 if wild else -1
    st["clock"] += beats
    st["crash"] += beats
    st["wait"] -= beats

    # --- what turns it
    way = st["way"]
    if s.drop:
        st["way"] = way = -way
        st["goal"] = np.round(st["goal"] / (PI / 2)) * (PI / 2) + way * PI      # half round, in one go
        st["crash"], st["wait"] = 0.0, 3.5
    elif wild:
        if scene == 3:
            st["goal"] += way * beats * PI / 3                                   # spinning free
        elif ear.beat and ear.beats % 2 == 0 and st["wait"] < 0:
            st["goal"] = np.round(st["goal"] / (PI / 2)) * (PI / 2) + way * PI / 2
    elif calm and s.togo < 8:
        st["goal"] -= way * beats * PI / 40                                      # wound back, ready to go
    elif calm:
        st["goal"] += way * beats * PI / 64
    if not wild and h.note and st["wait"] < 0 and s.togo > 8:
        st["goal"] += way * PI / 16
        st["wait"], st["tick"] = 0.45, 1.0
    st["tick"] *= np.exp(-beats / 0.35)
    steps = max(1, int(np.ceil(beats / 0.04)))
    q = min(beats, 0.5) / steps
    for _ in range(steps):                                 # heavy: it runs past the mark and rocks back
        st["speed"] += ((st["goal"] - st["rot"]) * 42 - st["speed"] * 7.5) * q
        st["rot"] += st["speed"] * q
    st["smear"] = 0.16 * st["speed"]
    if abs(st["rot"]) > 50 * TAU:
        lap = np.trunc(st["rot"] / TAU) * TAU
        st["rot"], st["goal"] = st["rot"] - lap, st["goal"] - lap
    rot = float(st["rot"])

    # --- the torches: one on each post, low when the choir is in
    flick = 0.5 + 0.28 * np.sin(5.1 * st["clock"] + np.arange(4) * 2.1) + 0.22 * np.sin(8.7 * st["clock"] + np.arange(4) * 4.4)
    torch = (0.75 if calm else 0.5) * alive * (1 - 0.8 * wild)
    if torch > 0.12:
        for k, (idx, y) in enumerate(st["pillars"]):
            tip = 0.45 + 0.05 * flick[k] + (0.05 if calm else 0.02)
            flame = np.flatnonzero((y > 0.40) & (y < tip))
            hot = np.clip((tip - y[flame]) / (tip - 0.40), 0, 1)[:, None]
            rgb[idx[flame]] += (c["rust"] + (c["torch"] - c["rust"]) * hot) * float(torch * (0.7 + 0.5 * flick[k]))

    # --- the fire under the king
    t = st["crash"]
    if wild:
        for k in ((0, 1, 2, 3) if s.drops >= 3 and t < 8 else (0, 1)):
            idx, y = st["pillars"][k]
            if t < 8:                                      # the crash: it runs down the post and burns there
                front = 1.0 - 1.1 * min(1.0, t / 0.8) ** 1.5
                burn = np.clip(1.15 - t / 9, 0, 1)
            elif scene == 3 or scene == 0:                 # then it hangs from the crown as deep as the bass
                front, burn = 0.92 - 0.55 * ear.rumble, 0.75
            else:
                continue
            lit = y > front
            lick = 0.65 + 0.35 * np.sin(17 * y[lit] + 6 * st["clock"])
            heat = np.clip((y[lit] - front) * 1.1, 0, 1)[:, None]
            rgb[idx[lit]] += (c["torch"] + (c["crimson"] - c["torch"]) * heat) * (lick * burn)[:, None]
            edge = lit & (y < front + 0.05)
            rgb[idx[edge]] = c["gold"] * burn
    # sparks: a hard gold square knocked out along the floor by the crash
    if 0.6 < t < 3.5:
        out = (t - 0.6) * 0.75
        spark = (g.y < -0.8) & (np.abs(np.abs(g.x - g.z) - out) < 0.10)
        rgb[spark] += c["gold"] * float(1 - (t - 0.6) / 2.9)

    rgb *= s.light
    # --- the wheel. The choir is how brightly the king burns.
    voice = 0.45 + 0.75 * h.level
    king = float(voice * alive * (1.25 if wild else 0.85) * s.hero_light)
    iron = float((0.75 if wild else 0.42) * alive * s.light * (1 + 0.5 * st["tick"]))
    wide = 0.27 + (0.06 * ear.thump if wild else 0.0)
    if scene == 2:
        wheel(rgb, c, st["wheels"][2], rot, st["smear"], wide * 1.25, king, iron, iron)
    else:
        if scene == 1:                                     # fortune has another wheel, going the other way
            wheel(rgb, c, st["wheels"][1], PI / 4 - rot, -st["smear"], wide * 0.7, king * 0.8, 0.0, 0)
        wheel(rgb, c, st["wheels"][0], rot, st["smear"], wide, king, iron, iron * 1.2)
