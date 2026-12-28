"""A four-cylinder engine, and the song is somebody learning to drive it.

Each post of the cube is a cylinder with a steel piston in it. A kick fires one: a white spark at the top, then
orange fire shoves the piston down the post and cools to red as it comes back up. The bass is the crank, a heavy
steel lump going round the floor, and every riff of the lead blows a puff of exhaust round the top from the
cylinder that fired last.

At the start it won't catch: only the front left cylinder coughs, then the front two. The first drop is the moment
it starts, all four at once, one cylinder a beat. In the breakdowns it stalls and the heads cool. Then the starter
shudders, the pistons come up together and stop, and each drop after that it comes back faster: two cylinders a
beat, and near the end all four on every kick, with the block glowing red.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Don't You Know (Extended Mix)", "artist": "Baccus", "bpm": 124.0, "seconds": 232}
SWATCHES = {"steel": "#a8c8ff", "fire": "#ff7a00", "ember": "#ff1c08", "spark": "#fff4d0"}
KNOBS = {"stroke": Knob(1.0, 0.5, 1.2), "heat": Knob(1.0, 0.3, 1.8)}
PADS = {"backfire": Pad("fire", "spark"), "choke": Pad("hold", "ember")}
FIRST = 0.26  # seconds to the first beat
PLAN = ((0, "cold"), (16, "cough"), (80, "run"), (112, "stall"), (144, "starter"), (184, "rev"), (248, "stall"),
        (264, "starter"), (280, "rev"), (312, "flat"), (344, "rev"), (376, "cold"))  # in beats
TAU = 2 * np.pi
EVERY = {"run": 4, "rev": 2, "flat": 1}  # beats between one cylinder's fires
TURN = (0, 2, 1, 3)  # the place of each cylinder in the firing order


def setup(cube):
    p = np.asarray(cube.xyz, np.float32) / 1.3
    x, y, z = p.T
    posts, far = [], []
    top, low = np.flatnonzero(y > 0.8), np.flatnonzero(y < -0.8)
    for sx, sz in ((-1, 1), (1, 1), (1, -1), (-1, -1)):  # front left, front right, back right, back left
        i = np.flatnonzero((x * sx > 0.72) & (z * sz > 0.72))
        posts.append((i, y[i], 1.0 if sz > 0 else 0.6, (y[i] > 0.86).astype(np.float32)))
        far.append(np.abs((np.arctan2(z[top], x[top]) - np.arctan2(sz, sx) + np.pi) % TAU - np.pi).astype(np.float32))
    return {"hero": Hero("stab", 350, 2000), "score": Score(), "posts": posts,
            "top": (top, far, np.where(z[top] > 0, 1.0, 0.6).astype(np.float32)),
            "low": (low, np.arctan2(z[low], x[low]), np.where(z[low] > 0, 1.0, 0.6).astype(np.float32)),
            "act": 0, "into": 0.0, "wait": 0.0, "new": False, "n": 0, "kick": 9.0, "bass": 0.0, "warm": 0.0,
            "since": [99.0] * 4, "at": [1.0] * 4, "crank": 0.0, "pace": 0.0, "last": 0, "puffs": [], "bang": 9.0}


def where(f, st, s, beats):
    """The part of the song, from the deck. It only turns over on a beat that's heard."""
    song, st["into"], st["new"], at = f.track, st["into"] + beats, False, None
    togo = 99.0
    if song is not None and song.elapsed is not None and abs((song.duration or 0) - SONG["seconds"]) < 6:
        at = max(0.0, (song.elapsed - FIRST) * SONG["bpm"] / 60)
        now = max(i for i, (b, _) in enumerate(PLAN) if b <= at + 0.2)
        togo = PLAN[now + 1][0] - at if now + 1 < len(PLAN) else 99.0
    elif s.calm > 6:
        now = 3 if s.calm < 24 else 4
    else:
        now = (1 if s.ear.beats < 64 else 2) if not s.drops else 5 if s.drops < 3 else 9
    if now != st["act"]:
        st["wait"] += beats
        if s.ear.beat or s.ear.kick or s.drop or st["wait"] > 1:
            st["act"], st["into"], st["wait"], st["new"] = now, 0.0, 0.0, True
    if at is not None and now == st["act"]:
        st["into"] = max(0.0, at - PLAN[now][0])  # so a loop or a jump lands in the right place
    return PLAN[st["act"]][1], st["into"], togo


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    act, into, togo = where(f, st, s, beats)
    alive = float(0.12 + 0.88 * min(1.0, 3 * f.energy))
    st["kick"] += beats
    st["bang"] += beats
    st["bass"] += float(ear.rumble * s.drive - st["bass"]) * (1 - np.exp(-beats / 0.12))
    choke = f.pad["choke"].held
    every = EVERY.get(act, 4)
    running = act in EVERY and not choke
    fired = []
    if ear.beat and s.drive > 0.3:
        st["kick"], st["n"] = 0.0, st["n"] + 1
        n = st["n"]
        if running:
            fired = [k for k in range(4) if (n - TURN[k]) % every == 0]
        elif act == "cough" or choke:  # it won't catch: the front left, and later the front right too
            if n % 4 == 0:
                fired = [0]
            elif n % 4 == 2 and into >= 32 and not choke:
                fired = [1]
    if (running and st["new"]) or f.pad["backfire"].pressed:
        fired, st["bang"] = [0, 1, 2, 3], 0.0  # all four at once
    for k in fired:
        st["since"][k], st["last"] = 0.0, k
        st["puffs"].append([k, 0.0, 0.5])
    if h.note and act not in ("cold", "starter"):
        st["puffs"].append([st["last"], 0.0, 1.0])
    del st["puffs"][:-8]
    thump = float(np.exp(-st["kick"] / 0.35)) if s.drive > 0.3 else 0.0
    st["warm"] += ((1.0 if act == "flat" else 0.6 if running else 0.0) - st["warm"]) * (1 - np.exp(-beats / 12))
    hold = act == "starter" and togo < 1.1  # all up, and still, before it goes
    part = min(1.0, into / 40)

    # --- the four cylinders
    stroke, heat = f.knob["stroke"], f.knob["heat"]
    for k, (i, y, face, head) in enumerate(st["posts"]):
        st["since"][k] += beats
        t = st["since"][k]
        took = every if running else 4
        burn = float(np.exp(-t / (0.3 * took))) if t < took * 1.5 else 0.0
        if hold:
            goal = 1.0
        elif act == "starter":  # the starter shakes them, harder and faster
            goal = 1.0 - (0.2 + 0.6 * part) * (0.5 - 0.5 * np.cos(TAU * into * (0.5 + part) + k * np.pi / 2))
        else:
            goal = np.cos(TAU * min(t / took, 1.0))
        st["at"][k] += (goal - st["at"][k]) * (1 - np.exp(-beats / 0.07))
        mid = -0.05 + 0.7 * stroke * st["at"][k]
        gain = alive * face * (0.25 if hold else 1.0)
        # fire above the piston, cooling to red
        above = np.clip((y - np.float32(mid + 0.15)) * 10, 0, 1)
        glow = burn * 1.7 * heat + 0.3 * st["warm"]
        tone = c["ember"] + (c["fire"] - c["ember"]) * min(1.0, burn * 2.4)
        out = (above * np.float32(min(1.0, glow) * gain))[:, None] * tone.astype(np.float32)
        # the head: a red cap that's always there, and the spark
        if t < 0.16:
            out += (c["spark"].astype(np.float32) - out) * (head * np.float32(gain))[:, None]
        else:
            np.maximum(out, (head * np.float32(gain * (0.3 + 0.3 * st["warm"])))[:, None] * c["ember"].astype(np.float32), out=out)
        slab = np.clip((0.17 - np.abs(y - np.float32(mid))) * 14, 0, 1) * np.float32(gain)
        out += ((c["steel"] * (0.75 + 0.25 * burn)).astype(np.float32) - out) * slab[:, None]
        rgb[i] = out

    # --- the crank: a steel lump round the floor, once for every time a cylinder goes round
    pace = (1.0 / every if running else 0.5 * part if act == "starter" else 0.25 if act == "cough" else 0.0)
    st["pace"] += (pace * (0 if hold else 1) - st["pace"]) * (1 - np.exp(-beats / 2.0))  # it coasts when it stalls
    st["crank"] = (st["crank"] + TAU * st["pace"] * beats) % TAU
    i, around, face = st["low"]
    off = np.abs((around - st["crank"] + np.pi) % TAU - np.pi)
    lump = np.clip((1.0 - off) * 3, 0, 1) * (0.5 + 0.35 * st["bass"] + 0.15 * thump)
    weight = np.clip((0.4 - np.abs(off - np.pi)) * 4, 0, 1) * 0.35
    moving = min(1.0, st["pace"] * 8) * alive
    rgb[i] = (lump * face * moving)[:, None] * c["steel"] + (weight * face * moving)[:, None] * c["ember"]

    # --- exhaust: each puff runs both ways round the top from the cylinder that blew it
    i, away, face = st["top"]
    smoke = np.zeros(len(i), np.float32)
    st["puffs"] = [q for q in st["puffs"] if q[1] < 2.5]
    for puff in st["puffs"]:
        puff[1] += beats
        post, t, loud = puff
        far = 1.2 if loud < 1 else 2.5
        if t < far:
            ring = np.abs(away[post] - np.float32(0.25 + 1.1 * t))
            np.maximum(smoke, np.clip(1 - ring * 5, 0, 1) * np.float32(loud * (1 - t / far)), out=smoke)
    j = np.flatnonzero(smoke > 0.02)
    rgb[i[j]] += (c["steel"] - rgb[i[j]]) * (smoke[j] * face[j] * alive * s.hero_light)[:, None]
    t = st["bang"]
    if t < 1.0:  # it catches
        rgb += (c["spark"] - rgb) * float((1 - t) ** 2 * 0.6 * alive)
    f.light("backfire", c["spark"], 0.25 + 0.75 * thump)
    f.light("choke", c["ember"], 1.0 if choke else 0.3)
