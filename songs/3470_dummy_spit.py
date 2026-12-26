"""He keeps offering her a baby's dummy. A powder-blue ring rolls in from the left on the rubbery bass and gets as far
as the middle, while dark claret lips on the right side of the frame sing, thinking about it. Ptoo: back it goes, a bit harder
each time. When the weight comes in the lips take the whole front, opening wide with the voice, and dummies are fired
across the full width one after another, until she blows a kiss that spreads from the middle and leaves her print."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "9335306_Don_t_Call_Me_Baby_Original_12__Mix", "artist": "", "bpm": 124.51, "seconds": 466}
SWATCHES = {"dummy": "#58b4ff", "teat": "#ffc27a", "claret": "#c00038", "gloss": "#ff8fae"}


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    return {"voice": Hero("voice"), "bass": Hero("bass"), "score": Score(), "at": Place(cube), "x": x, "y": y, "z": z,
            "high": np.abs(y), "front": z > 0.93, "deep": (1.35 - z) / 2.7, "t": 0.0, "mark": 0.0, "low": 0.0, "since": 999.0,
            "mouth": 0.2, "bob": 0.0, "whole": 0.0, "clap": 0.0, "claps": 0, "bump": np.zeros(2), "up": 0.0}


def ring(st, cx, cy, r, w):
    """A ring standing up in the front face, with a hard side."""
    d = np.abs(np.hypot(st["x"] - cx, st["y"] - cy) - r)
    return np.clip((w - d) / 0.03, 0, 1)


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    v, b = st["voice"], st["bass"]
    s = st["score"].follow(f, v)
    ear, beats = s.ear, dt / s.span
    b.hear(f.audio, ear, dt, s.span)
    if f.discontinuity:
        st.update(since=999.0, low=0.0, whole=0.0, clap=0.0, mark=round(st["t"]))
        st["bump"][:] = 0
    if f.energy > 0.04:
        st["t"] += beats
    if ear.beat:
        st["t"] += 0.6 * (round(st["t"]) - st["t"])
    t, x, y = st["t"], st["x"], st["y"]
    alive = min(1.0, 3 * f.energy)
    full = float(np.clip((ear.drive - 0.4) / 0.4, 0, 1))
    st["since"] += beats
    st["up"] = st["up"] + beats if ear.drive > 0.8 else 0.0
    if ear.drive < 0.75:
        st["low"] += beats
    elif st["up"] > 0.7:
        if st["low"] > 6 and ear.beat and st["since"] > 16:
            st["since"], st["mark"], st["low"] = 0.0, round(t), 0.0
        st["low"] = max(0.0, st["low"] - beats)
    if s.drop and st["since"] > 2:
        st["since"], st["mark"], st["low"] = 0.0, round(t), 0.0
    p = t - st["mark"]
    scene = int(p // 32) % 4 if st["since"] < 900 else (int(p // 32) + 3) % 4
    if full < 0.4:
        scene = 3
    # 0: the big mouth, dummies fired across. 1: kisses. 2: a whole row of dummies rolls by. 3: the offer
    whole = 1.0 if scene in (0, 1) else 0.0
    st["whole"] += (whole - st["whole"]) * (1 - np.exp(-beats / 0.35))
    big = st["whole"]

    st["bob"] += ((b.level if b.on else 0.0) - st["bob"]) * (1 - np.exp(-beats / 0.15))
    st["bump"] *= np.exp(-beats / 0.8)
    if ear.beat:
        st["bump"][int(round(t)) % 2] = 1.0
    st["clap"] *= np.exp(-beats / 0.6)
    if ear.snap and st["clap"] < 0.4:
        st["clap"] = 1.0
        st["claps"] += 1
    goal = 0.10 + 0.85 * v.level * (0.4 + 0.6 * v.shine)
    bump = st["bump"][(x > 0).astype(int)]
    dim = 0.55 + 0.45 * full

    # --- the offer, 16 beats or 8: rolls in for ten, waits, and is spat out over the last four
    q = p * (2 if full > 0.6 else 1) % 16  # twice as pushy while the beat is on
    spit = 0.0
    dummies = []
    if scene == 3:
        if q < 10:
            cx = -1.75 + 1.7 * (np.floor(q / 2) + min(1.0, (q % 2) * 1.3)) / 5  # a nudge every other beat
        elif q < 12:
            cx = -0.05
            goal = 0.03  # lips shut tight
        else:
            spit = q - 12
            cx = -0.05 - 2.2 * spit**1.5
            goal = max(goal, 0.95 - 0.3 * spit)
        dummies.append((cx, 0.10 * st["bob"] + (0.5 * spit if spit else 0.0), 1.08, 1.0))
    elif scene == 0:  # one fired right to left every four beats, and the one before it going back over the top
        for k in (0.0, 2.0):
            g = ((p + k) % 4) / 4
            cx = 2.6 - 5.2 * g if k == 0 else -2.6 + 5.2 * g
            dummies.append((cx, 0.12 * st["bob"], 1.0, 1.0))
    elif scene == 2:
        for k in range(3):
            g = (p / 12 + k / 3) % 1
            dummies.append((-3.0 + 6.0 * g, 0.14 * st["bob"] * (1 if k % 2 else -1), 0.98, 1.0))
    st["mouth"] += (goal - st["mouth"]) * (1 - np.exp(-beats / 0.12))
    m = st["mouth"]

    # --- the lips: upper and lower, meeting at the corners of the mouth. On the right, or right across the front
    edge = 0.25 - 1.7 * big
    mine = np.clip((x - edge) / 0.04, 0, 1)
    centre = 0.68 * (1 - big)
    curve = 1 - np.square((x - centre) / 1.75)
    lip = np.clip((st["high"] - (1.30 * m * np.clip(curve, 0.25, 1))) / 0.04, 0, 1)
    bow = (y > 1.2) & (np.abs(x - centre) < 0.10 + 0.05 * bump)  # the dip in the top lip
    fall = np.where(st["front"], 1.0, 0.5 * (st["deep"] < 0.4))
    lips = lip * mine * ~bow * fall
    rgb += c["claret"] * (lips * (0.50 + 0.42 * bump * full + 0.12 * big) * dim * alive)[:, None]
    line = np.clip(1 - np.abs(st["high"] - 1.30 * m - 0.10) / 0.09, 0, 1) * mine * st["front"]
    shine = np.clip(1 - np.abs(x - centre + 0.5 - 0.25 * (st["claps"] % 5)) / 0.16, 0, 1) * st["clap"] * mine
    rgb += c["gloss"] * ((0.65 * line * v.shine + 0.9 * shine * fall) * dim * alive)[:, None]

    # --- the kiss: a pair of lips drawn as an outline, spreading from the middle
    if scene == 1:
        shape = np.hypot(x * 0.80, y * (1.25 - 0.25 * np.cos(2.2 * x)))
        for k in (0.0, 2.0):
            g = ((p + k) % 4) / 4
            kiss = np.clip((0.22 - np.abs(shape - 0.55 - 1.5 * g)) / 0.03, 0, 1) * (1 - 0.6 * g) * np.where(st["front"], 1, 0.6)
            rgb *= (1 - 0.7 * kiss)[:, None]
            rgb += c["gloss"] * (kiss * alive * 0.95)[:, None]

    # --- the dummies, on top: blue ring, darker shield, rubber teat out in front
    for cx, cy, r, glow in dummies:
        if abs(cx) > 2.6:
            continue
        w = 0.19 + 0.09 * st["bob"]
        body = ring(st, cx, cy, r, w) * np.where(st["front"], 1.0, 0.5 * (st["deep"] < 0.5)) * glow
        rgb *= (1 - 0.92 * body)[:, None]
        rgb += c["dummy"] * (body * (0.70 + 0.35 * st["bob"]) * alive * dim)[:, None]
        teat = np.clip((0.24 - np.abs(x - cx - 0.25)) / 0.04, 0, 1) * (st["high"] < 1.12) * st["front"]
        rgb *= (1 - 0.9 * teat)[:, None]
        rgb += c["teat"] * (teat * (0.8 + 0.2 * st["bob"]) * alive * dim)[:, None]
    if spit:  # the wind of it goes across the front
        gust = np.clip(1 - np.abs(x - 1.2 + 2.6 * spit) / 0.3, 0, 1) * st["front"] * max(0.0, 1 - spit / 2)
        rgb += c["gloss"] * (gust * alive)[:, None]
    rgb *= s.light
