"""A cheer squad builds a pyramid up the four corner posts: four gold dots on the floor, three on their
shoulders, then two, then one, so it climbs round the cube like a stair. Every handclap shakes scarlet pom-poms
and wobbles the tower, the top the most. The voice is the hero: each word makes the next cheerleader hop and go
white, and a shout after a pause throws the top one round the ceiling with a double twist of scarlet ribbon.
While the drums play, more pom-poms burst along the ceiling on every clap and a marching drum swells out of the
middle of the floor on every kick. On the drop everybody lets go at once and falls into a red and white checked blanket stretched over the floor.
It sags, pulls tight at the corners and tosses them all up again, and then they climb back for another go.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "7157043_Hip_Hip_Hooray_Radio_Edit", "artist": "", "bpm": 122.99, "seconds": 225}
SWATCHES = {"gold": "#ffb000", "scarlet": "#ff1408", "white": "#fff4e6"}
KNOBS = {"squad": Knob(1.0, 0.3, 1.5), "ribbon": Knob(1.0, 0, 1.5)}
PADS = {"let go": Pad("fire", "scarlet"), "throw": Pad("fire", "gold")}
POSTS = [1, 5, 4, 0]  # floor corners going round
WHO = [(q, floor) for floor in range(4) for q in range(4 - floor)]  # ten of them: which post, whose shoulders
Q = np.array([q for q, _ in WHO])
STAND = np.array([0.07, 0.35, 0.63, 0.90])[[floor for _, floor in WHO]]
TALL = np.array([1.0, 0.75, 0.88, 0.62, 0.45, 0.55, 0.38, 0.28, 0.20, 0.95])  # how high the blanket throws each


def setup(cube):
    g = Place(cube)
    x, y, z = cube.xyz.T.astype(np.float32).copy()
    near = []
    for k in POSTS:  # the lights by each post
        off = np.square(x - cube.corner_xyz[k][0]) + np.square(z - cube.corner_xyz[k][2])
        idx = np.flatnonzero(off < 0.36 ** 2)
        near.append((idx, off[idx].astype(np.float32), y[idx]))
    # How far round the square each light is, 0 to 4, starting at the first post
    wide = np.abs(x) > np.abs(z)
    lap = np.where(wide, np.where(x > 0, 1.5 - z / 2.6, 3.5 + z / 2.6), np.where(z > 0, 0.5 + x / 2.6, 2.5 - x / 2.6))
    return {"hero": Hero("voice", 280, 1500), "score": Score(fade=False), "near": near, "lap": (lap % 4).astype(np.float32),
            "up": g.up.astype(np.float32), "top": g.up > 0.90, "floor": g.up < 0.15, "post": g.post | g.corner,
            "tuft": np.minimum(lap % 1, 1 - lap % 1).astype(np.float32), "fringe": (lap * 12 % 1.0) < 0.5,
            "drum": np.abs(lap % 1 - 0.5).astype(np.float32), "big": 999.0, "rest": 0.0, "low": 0.0,
            "full": 1e-3, "quick": 0.0, "usual": 0.0, "party": 0.0, "mode": "build", "t": 0.0, "done": 0.0, "from": STAND.copy(), "now": STAND * 0 + 0.07, "stay": 32.0,
            "hop": np.zeros(10), "n": 0, "wob": 0.0, "clap": 0.0, "fly": 9.0, "laps": 0, "quiet": 0.0}


def struck(f, st):
    """The first kick at this song's full weight after a bar or two without. Needs no deck, and lands on the kick."""
    ear, wave, beats = st["score"].ear, f.audio.wave, f.dt / st["score"].span
    st["big"] += beats
    now = 0.0
    if wave is not None and len(wave) >= 32:
        total = np.cumsum(np.asarray(wave).mean(axis=1, dtype=np.float64))
        now = float(np.sqrt(np.square((total[12:] - total[:-12]) / 12).mean()))
        loud = float(np.sqrt(np.square(np.asarray(wave).mean(axis=1)).mean()))
        st["quick"] += (loud - st["quick"]) * (1 - np.exp(-f.dt / 0.06))
    jump = st["quick"] > 1.45 * st["usual"]  # everything has to come up, not just one boom
    st["usual"] += (st["quick"] - st["usual"]) * (1 - np.exp(-f.dt / 3))
    st["low"] = max(now, st["low"] * np.exp(-beats / 0.9))
    st["full"] = max(st["full"] * np.exp(-beats / 700), st["full"] + (st["low"] - st["full"]) * (1 - np.exp(-beats / 0.5)), 1e-3)
    hit = st["rest"] > 6 and st["big"] > 12 and jump and now > 0.80 * st["full"] and (ear.kick or ear.beat or ear.thump > 0.5)
    st["rest"] = st["rest"] + beats if st["low"] < 0.66 * st["full"] else max(0.0, st["rest"] - 1.5 * beats)
    if hit:
        st["big"], st["rest"] = 0.0, 0.0
    return bool(hit)


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, up = st["hero"], st["up"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(big=999.0, rest=0.0, party=0.0, mode="build", t=0.0, done=0.0, fly=9.0, quiet=0.0)
    alive = float(min(1.0, 3 * f.energy))
    big = struck(f, st)
    calm = st["rest"] > 3
    st["party"] = 1.0 if big else st["party"] + ((s.drive if st["big"] < 128 else 0.0) - st["party"]) * (1 - np.exp(-beats / 3))
    party = float(st["party"])
    gold, red, white = (np.zeros(f.cube.n, np.float32) for _ in range(3))

    # Climb for a while, stand, and let go together. A breakdown always climbs, slowly.
    st["t"] += beats
    st["done"] += beats / (6.0 if calm else 2.5)  # how many have climbed up
    let_go = big or f.pad["let go"].pressed
    if st["mode"] == "build" and not calm and st["done"] > 12 and ear.beat and (ear.beats % 4 == 0 or st["done"] > 15):
        let_go = True
    if let_go:
        st.update(mode="toss", t=0.0, stay=33.0 if big or party > 0.5 else 17.0, fly=9.0)
        st["from"] = st["now"].copy()
    elif st["mode"] == "toss" and (st["t"] > st["stay"] or calm):
        st.update(mode="build", t=0.0, done=0.0)
        st["from"] = st["now"].copy()
    t = st["t"]

    # Claps shake the tower, and the higher up the more
    if ear.snap:
        st["wob"], st["clap"] = 0.0, 1.0
    st["wob"] += beats
    st["clap"] *= np.exp(-beats / 0.35)
    wobble = 0.075 * STAND * np.sin(2 * np.pi * st["wob"] * 1.5 + Q) * np.exp(-st["wob"] / 0.7)

    # The voice: the next one hops with every word, and a shout after a pause is a throw
    st["quiet"] += beats
    st["hop"] *= np.exp(-beats / 0.45)
    st["fly"] += beats
    if h.note or f.pad["throw"].pressed:
        st["n"] = (st["n"] + 3) % 10
        st["hop"][st["n"]] = 1.0
        if (st["quiet"] > 1.5 or st["fly"] > 12) and st["fly"] > 4.5 or f.pad["throw"].pressed:
            st["fly"], st["laps"] = 0.0, st["laps"] + 1
        st["quiet"] = 0.0
    flying = st["fly"] < 4

    posts, streak = Q, np.zeros(10)
    if st["mode"] == "build":
        step = np.clip(st["done"] - np.arange(10) + 4, 0, 1)
        step = step * step * (3 - 2 * step)
        down = np.maximum(0.07, st["from"] * max(0.0, 1 - t) ** 2)
        now = down + (STAND - 0.07) * step + wobble * step + 0.02 * ear.thump * s.drive
        shown = np.maximum(np.arange(10) < 4, step > 0.02)
        sag = 0.0
    else:
        if t < 1:  # everybody lets go
            now, sag = st["from"] * (1 - t * t) + 0.05 * t, 0.0
            streak = st["from"] - now
        else:
            turn = int((t - 1) // 2)
            p = (t - 1) / 2 - turn
            swap = turn // 8 % 2  # sometimes the diagonals take it in turns
            p = (p + 0.5 * swap * (Q % 2)) % 1.0
            now = 0.06 + 0.86 * np.roll(TALL, turn) * 4 * p * (1 - p)
            streak = np.where(p < 0.5, -0.16, 0.16) * np.abs(1 - 2 * p)
            posts = (Q + turn) % 4
            sag = float(np.exp(-((t - 1) % 2) / 0.45)) * (1.7 if st["big"] < 40 else 1.0)
        shown = np.ones(10, bool)
    st["now"] = now
    now = now + 0.07 * st["hop"]

    # The blanket: big checks over the floor square, its corners pulled up the posts when it catches them
    if st["mode"] == "toss":
        open_ = float(min(1.0, 0.7 + t)) * alive * float(np.clip(st["stay"] - t, 0, 1))
        check = (st["lap"] * 6 % 1.0) < 0.5
        cloth = st["floor"] | (st["post"] & (up < 0.14 + 0.26 * sag))
        fold = check ^ (st["post"] & (up * 12 % 1.0 < 0.5) & ~st["floor"])
        power = open_ * (0.60 + 0.60 * max(sag, float(np.exp(-t / 0.7))))
        red += (cloth & fold) * power
        white += (cloth & ~fold) * (0.85 * power)
    else:  # a marching drum in the middle of each floor side
        size = 0.05 + 0.36 * ear.thump * s.drive
        red += (st["floor"] & (st["drum"] < size)) * float(alive * (0.3 + 0.8 * ear.thump))

    # Pom-poms along the ceiling, out from the corners on every clap
    if s.drive > 0.3 and st["clap"] > 0.08:
        burst = st["top"] & (st["tuft"] < 0.10 + 0.32 * st["clap"])
        shake = float(alive * s.drive * (0.25 + 0.95 * st["clap"]))
        red += (burst & st["fringe"]) * shake
        white += (burst & ~st["fringe"]) * (0.5 * shake)

    # The squad
    bright = alive * k["squad"] * (0.65 if calm else 1.15)
    for i in range(10):
        if not shown[i] or (i == 9 and flying and st["mode"] == "build"):
            continue
        idx, off, y = st["near"][posts[i]]
        dy = y - np.float32((now[i] * 2 - 1) * 1.3)
        d = np.sqrt(off + dy * dy)
        r = 0.20 + 0.05 * st["hop"][i]
        body = d < r
        gold[idx] += body * float(bright * (1.1 - 0.5 * st["hop"][i]))
        white[idx] += body * float(bright * 1.1 * st["hop"][i])
        if st["clap"] > 0.1:  # pom-poms
            red[idx] += ((d >= r + 0.03) & (d < r + 0.17)) * float(1.2 * alive * st["clap"])
        if abs(streak[i]) > 0.04:
            behind = dy / np.float32(2.6 * streak[i])
            gold[idx] += ((behind > 0) & (behind < 1) & (off < 0.09) & ~body) * (0.45 * bright)

    # The throw: once round the ceiling with a double twist of ribbon
    if st["fly"] < 6:
        way = 1 if st["laps"] % 2 else -1
        gone = float(min(st["fly"], 4.0))
        behind = ((way * gone - st["lap"]) * way) % 4
        length = min(gone, 1.7) * float(np.clip((6 - st["fly"]) / 2, 0, 1))
        tail = st["top"] & (behind < length)
        twist = np.sin(2 * np.pi * (3.0 * behind - 1.0 * st["fly"]) + 2.6 * np.sign(up - 0.955)) > 0
        glow = alive * k["ribbon"] * (1 - 0.4 * behind / 1.7)
        red += (tail & twist) * glow * 1.2
        white += (tail & ~twist) * glow * 0.35
        if flying:
            body = st["top"] & (np.minimum(behind, 4 - behind) < 0.10)
            white += body * (1.2 * alive)
            gold += body * (0.6 * alive)
    rgb += np.stack((gold, red, white), 1).astype(np.float32) @ np.stack([c[v] for v in ("gold", "scarlet", "white")])
    f.light("let go", c["scarlet"], 0.3 + 0.7 * min(1.0, t / 32))
