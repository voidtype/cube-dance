"""The driver is winding the destination blind on the front of the bus.

A black roll with fat fluoro-yellow words runs down over the brow of the frame: whirr, clunk, whirr. The
wobbling bass is the handle. When the horns land it jams on a name and the whole block shouts on bus red.
Kicks are the headlamps in the two bottom front corners, snares the indicators above them, left then right.
The drop spins the blinds on all four sides like a fruit machine; they stop one by one, and then it's only the
front that shouts, with one lit blind sliding away down a side. Next the wobble shoves the front blind up and down.
Then everything goes out but one huge bus-red word, letters as tall as the cube, crawling over black.
In a breakdown the bus is out at night: the names slip by slowly and amber street lamps pass down its sides.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Superstylin'", "artist": "Groove Armada", "bpm": 129.0, "seconds": 360}
SWATCHES = {"fluoro": "#d2ff00", "bus": "#ff0818", "lamp": "#fff2d8", "amber": "#ff8a00"}
TALL = 2.3 / 3  # one name on the brow, two down the posts, one on the bumper
STOP = (4.0, 4.5, 5.5, 5.0)  # the beat each side's reel stops on


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    front, back = z > 0.9, z < -0.9
    face = np.where(front, 0, np.where(back, 2, np.where(x > 0, 1, 3)))
    u = np.where(front, x, np.where(back, -x, np.where(x > 0, -z, z)))
    names = np.ones((32, 6), bool)  # six fat letters across, one or two of them missing
    names[np.arange(32), cube.rng.integers(0, 6, 32)] = False
    names[np.arange(0, 32, 2), cube.rng.integers(1, 5, 16)] = False
    win = np.ones(6, bool)
    gap = np.linalg.norm(cube.xyz[:, None] - cube.corner_xyz[[1, 5, 3, 7]][None], axis=2)
    return {"hero": Hero("stab", 350, 1900), "bass": Hero("bass", 45, 240), "score": Score(), "at": Place(cube),
            "face": face, "y": y, "z": z, "front": front, "x": x, "top": y > 0, "post": np.abs(x) > 0.95, "side": ~(front | back), "names": names, "win": win,
            "cell": ((u + 1.36) / 2.72 * 6).astype(np.float32), "v": ((y - 1.15) / TALL).astype(np.float32),
            "lamps": np.flatnonzero(gap[:, :2].min(axis=1) < 0.55), "blink": [np.flatnonzero(gap[:, k] < 0.42) for k in (2, 3)],
            "roll": np.array([0.0, 7.0, 13.0, 21.0]), "n": 0, "shout": 0.0, "jam": 0.0,
            "turn": 0, "flash": np.zeros(2), "road": 0.0, "shove": 0.0,
            "beam": 0.0, "dim": 9.0, "crawl": 0.0, "crawlto": 0.0}


def render(f, rgb):
    st, c, a = f.state, f.colour, f.audio
    h, w = st["hero"], st["bass"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    w.hear(a, ear, f.dt, s.span)
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st.update(n=0, shout=0.0, jam=0.0, beam=0.0)
    if ear.beat:
        st["n"] += 1
    if s.drop:
        st["n"], st["shout"] = 0, 1.0
    p = a.beat if a.bpm else 0.0
    storm = s.storm > 0.6
    scene = s.scene % 3 if storm else -1
    at = (st["n"] + p) % 8
    st["jam"] = max(0.0, st["jam"] - beats)
    st["shout"] *= np.exp(-beats / 0.5)
    if h.note and h.level > 0.55 and not (scene == 0 and at < 4):
        st["jam"], st["shout"] = 0.8, 1.0  # the horns: it sticks on a name
    st["shove"] += (w.level - st["shove"]) * (1 - np.exp(-beats / 0.1))

    # --- winding
    roll = st["roll"]
    stopped = np.zeros(4, bool)
    if scene == 0:
        for k in range(4):
            stopped[k] = at >= STOP[k]
            if stopped[k]:
                roll[k] += (np.round(roll[k]) - roll[k]) * (1 - np.exp(-beats / 0.12))
            else:
                roll[k] += beats * (2.4 + 0.5 * k) * (-1 if s.drops % 2 == 0 else 1)
    elif st["jam"] > 0:
        roll += (np.round(roll) - roll) * (1 - np.exp(-beats / 0.08))
    else:
        roll += beats * (0.25 + 0.9 * w.level * (0.4 + 0.6 * s.drive)) * np.array([1.0, 0.8, 1.0, 0.8])
    whole = np.floor(roll)
    shown = whole + np.clip((roll - whole) * 1.7 - 0.35, 0, 1) if scene != 0 else roll  # whirr, clunk
    if scene == 1:
        shown = shown + 0.9 * st["shove"] * np.array([1, -1, 1, -1])

    v = st["v"] + shown[st["face"]].astype(np.float32)
    row = np.round(v)
    won = stopped[st["face"]]
    line = np.clip(((0.36 if stopped.any() else 0.26) - 0.10 * (stopped.any() and ~won) - np.abs(v - row)) / 0.03, 0, 1)
    number = row.astype(int) % 32
    cell = st["cell"]
    fat = (np.abs(cell % 1 - 0.5) < 0.31) | (st["front"] & st["post"])  # wide black gaps between the letters
    cell = np.clip(cell.astype(int), 0, 5)
    word = st["names"][number, cell]
    if stopped.any():
        word = np.where(won, st["win"][cell], word)
    word = word & fat
    text = line * word

    # --- how much of the roll is out: only the brow at first, then down the posts, then the sides
    if storm:
        much = np.where(st["front"], 1.0, 0.75 * (s.since < 6))
    else:
        out = min(1.0, 0.25 + s.opened / 48) if not s.drops else 1.0
        much = np.where(st["front"], st["y"] > 1.0 - 2.4 * out, 0.0)
    hold = 1.0 if storm else float(np.clip(s.togo / 8, 0.35, 1)) * (0.5 + 0.3 * s.drive)
    pulse = 0.68 + 0.32 * (ear.thump if storm else max(w.level, h.level))
    if scene == 2:
        much = much * 0.0
    rgb += c["fluoro"] * (text * much * pulse * hold * alive)[:, None]
    # One lit blind slides away down a side, front to back, then down the other
    gone = (st["n"] + p) / 4
    if (storm and scene != 0 or scene == 0 and s.since > 6 or s.drive > 0.6) and alive > 0:
        blind = st["side"] & ((st["x"] > 0) == (int(gone) % 2 == 0)) & (np.abs(st["z"] - 1.2 + 2.6 * (gone % 1)) < 0.34)
        rgb += (c["bus"] if scene != 2 else c["fluoro"]) * (blind * 0.8 * hold * alive)[:, None]
    if scene == 2:
        # The one huge word. It comes in from the right a jerk at a time, each letter a tall stem with feet
        if ear.beat:
            st["crawlto"] += 0.34
        st["crawl"] += (st["crawlto"] - st["crawl"]) * (1 - np.exp(-beats / 0.12))
        across = (st["x"] + st["crawl"] - 1.3) / 1.06
        letter = np.floor(across).astype(int)
        inked = np.abs(across - letter - 0.5) < 0.30
        kind = letter % 5  # four letters and a space
        foot = np.where(st["top"], np.isin(kind, (0, 1, 3)), np.isin(kind, (0, 2, 3)))
        big = st["front"] & inked & (kind < 4) & (st["post"] | foot)
        rgb += (c["bus"] * (0.80 + 0.20 * w.level) + c["lamp"] * (0.45 * st["shout"])) * (big * alive)[:, None]
    # The name that shouts: its whole block goes bus red behind the letters
    loud = st["shout"] * (0.5 + 0.5 * s.drive)
    if scene == 0:
        loud = max(loud * 0.6, 0.65 + 0.35 * ear.thump if at >= 5.5 else 0.0)
    if loud > 0.03 and scene != 2:
        block = line * ~word * st["front"]
        rgb += c["bus"] * (block * loud * much * hold * alive)[:, None]
        rgb += c["lamp"] * (text * st["front"] * 0.35 * loud * hold * alive)[:, None]

    # --- the bus itself
    st["dim"] += beats
    if ear.kick and st["dim"] > 1.7:  # every other kick is plenty
        st["dim"], st["beam"] = 0.0, 1.0
    st["beam"] *= np.exp(-beats / 0.7)
    lamp = st["beam"] * s.drive * (0.4 if scene == 2 else 1.0)
    i = st["lamps"]
    rgb[i] = rgb[i] * (1 - 0.8 * lamp) + c["lamp"] * (lamp * alive * hold)
    st["flash"] *= np.exp(-beats / 0.55)
    if ear.snap and s.drive > 0.4 and st["flash"].max() < 0.04 and scene != 2:
        st["turn"] ^= 1
        st["flash"][st["turn"]] = 1.0
    for i, on in zip(st["blink"], st["flash"]):
        rgb[i] = rgb[i] * (1 - 0.8 * on) + c["amber"] * (on * alive * hold)
    # Out at night: street lamps going by
    st["road"] += beats * 0.35
    night = (1 - s.drive) * alive
    if night > 0.05:
        far = np.abs((st["z"] / 2.7 - st["road"]) % 1.0 - 0.5) * 2.7
        rgb += c["amber"] * (np.clip((0.3 - far) / 0.05, 0, 1) * (st["side"] | (st["front"] & (st["y"] < -0.9))) * 0.6 * night)[:, None]
    rgb *= max(s.light, 0.7 * s.hero_light if h.on else 0.0)
