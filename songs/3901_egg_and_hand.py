"""A steel hand learning to hold an egg. Two jointed fingers in gunmetal, a cold cyan line at each knuckle,
climb the front posts and creep in along the roof to one smooth cream egg, a jerk for every kick. Too soft
and it slips off and drops down a post; too hard and it cracks, and deep yellow yolk runs down the frame.
Each try shakes less. Before the drop only the egg is left, held perfectly in the dark. Then the hand
squeezes anyway: the joints flare white and yolk pumps out of the grip, and later the egg is rolled right
round the front from knuckle to knuckle, or the whole hand turns into a conveyor of eggs and breaks them."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Humanoid 2.0", "artist": "EPROM", "bpm": 110, "seconds": 213}
SWATCHES = {"steel": "#4a5f86", "joint": "#12d8ff", "egg": "#ffe6bd", "yolk": "#ff9c00", "flare": "#ffffff"}
BONE = 0.64  # from knuckle to knuckle, half a side is 1


def setup(cube):
    g = Place(cube)
    axis = np.abs(np.stack((g.x, g.y, g.z), 1)).argmin(axis=1)
    roof, floor, deep = (axis == 0) & (g.y > 0), (axis == 0) & (g.y < 0), axis == 2
    # The way from the egg to the wrist: out along the roof, down a post, in along the floor
    d = np.where(roof, np.abs(g.x), np.where(floor, 4 - np.abs(g.x), 2 - g.y)).astype(np.float32)
    front, back = np.flatnonzero(~deep & (g.z > 0)), np.flatnonzero(~deep & (g.z < 0))
    lap = np.where(g.x >= 0, d, 8 - d)  # the same, but once round the front
    return {"hero": Hero("bass", 50, 300), "score": Score(), "g": g, "front": front, "back": back,
            "deep": np.flatnonzero(deep), "d": d, "lap": lap.astype(np.float32), "right": g.x > 0,
            "tip": 1.8, "goal": 1.8, "jerk": 0.0, "n": 0, "ph": 1.0, "flare": 0.0, "tries": 0, "at": 0.0,
            "yolk": [], "slip": 0.0, "off": 0.0, "whole": 1.0, "belt": 0.0, "roll": 0.0, "busy": 0.0, "dark": 0.0}


def render(f, rgb):
    m, h, g, c = f.state, f.state["hero"], f.state["g"], f.colour
    s = m["score"].follow(f, h)
    ear, step = s.ear, min(0.15, f.dt / s.span)
    if f.discontinuity:
        m["yolk"].clear()
    alive = min(1.0, 3 * f.energy)
    full = max(ear.drive, s.drive) > 0.45  # half-time drums leave gaps, so give it time before it's calm
    m["busy"] += (full - m["busy"]) * (1 - np.exp(-step / (0.5 if full else 4.0)))
    busy = m["busy"]
    wild = s.drops > 0 and (busy > 0.35 or s.since < 16)
    scene = (s.scene + s.drops - 1) % 4 if wild else -1

    m["ph"] += step
    hit = ear.kick or ear.beat and m["ph"] > 0.8
    if hit:
        m["n"] += 1
        m["ph"] = 0.0
        m["jerk"] = 1.0
    m["jerk"] *= np.exp(-step / 0.22)
    if h.note or ear.snap and busy > 0.4:
        m["flare"] = 1.0
    m["flare"] *= np.exp(-step / 0.35)

    def crack(size=1.0):
        m["yolk"] = m["yolk"][-3:] + [[0.0, size]]
        m["whole"] = 0.0

    # --- learning: eight beats a try, four once the drums are at full weight ---
    if s.drop:
        crack(1.6)
        m["flare"] = 1.5
        m["at"] = 0.0
    m["whole"] = min(1.0, m["whole"] + step / 1.2)  # a fresh egg is set in place
    if not wild:
        was, m["at"] = m["at"], m["at"] + step / (4 if busy > 0.5 else 8)
        waits = s.togo < 8 and s.calm > 4  # this time it gets it right
        if m["at"] >= 1:
            m["at"] -= 1
            m["tries"] += 1
            m["slip"] = 0.0
        soft = m["tries"] % 2 == 0
        if was < 0.72 <= m["at"] and not waits:
            if soft:
                m["slip"] = 0.01
            else:
                crack()
        # It closes in notches, one for each eighth of the try, then lets go
        reach = np.floor(m["at"] * 8 + 0.01) / 5
        m["goal"] = 1.75 - 1.33 * min(1.0, reach) if m["at"] < 0.88 else 1.55
        if waits:
            m["goal"] = 0.44
        if not soft and 0.6 < m["at"] < 0.88 and not waits:
            m["goal"] = 0.24
    else:
        m["slip"] = 0.0
        m["goal"] = 0.62 - 0.40 * m["jerk"]
        if scene in (0, 3) and hit and m["n"] % 2 == 0:
            crack(1.2)
        if scene == 2 and ear.snap:
            m["whole"] = 0.0
    if m["slip"] > 0:
        m["slip"] += step * (0.4 + 2.2 * m["slip"])
    shake = 0.16 / (1 + 0.25 * m["tries"]) + 0.10 * wild
    m["tip"] += (m["goal"] - m["tip"]) * (1 - np.exp(-step / 0.09))
    tip = m["tip"] + shake * m["jerk"] * np.sin(38 * m["ph"])
    m["belt"] += step * (0.9 * np.exp(-m["ph"] / 0.3) * 2.2 if scene == 2 else 0.0)
    m["roll"] = (m["roll"] + step * (1.3 + 1.2 * np.exp(-m["ph"] / 0.25))) % 8 if scene == 1 else 0.0

    # --- the hand: bones with dark gaps, bright knuckles, all sliding with the fingertip ---
    lit = 0.35 + 0.45 * ear.rumble + 0.25 * m["jerk"]
    wide = 0.13 + 0.10 * h.level + 0.08 * m["flare"]
    joint = c["joint"] + (c["flare"] - c["joint"]) * min(1.0, m["flare"])
    for i, near in ((m["front"], True), (m["back"], False)):
        d = m["d"][i]
        start = tip if near else 2.0 - tip  # the hand behind opens as this one closes
        u = (d - start + m["belt"] * (1 if near else -1)) / BONE
        part = u - np.floor(u)
        on = d > start if scene != 2 else np.ones(len(d), bool)
        if not wild:  # still only a hand: the wrists end at the feet of the posts
            on &= d < 3.0
        knuckle = on & (part < wide / BONE)
        bone = on & (part > 0.34) & (part < 0.82)
        k = 1.0 if near else 0.55
        if near or wild and scene != 1:
            rgb[i] += c["steel"] * (bone * lit * k * (0.35 + 0.65 * max(busy, 0.3)))[:, None]
        rgb[i] += joint * (knuckle * k * (0.35 + 0.45 * h.level + 0.45 * min(1.0, m["flare"])))[:, None]
        if scene == 2:  # an egg in every other gap, broken by the snare
            egg = (np.floor(u) % 2 == 0) & (part > 0.34) & (part < 0.84)
            rgb[i[egg]] = (c["yolk"] + (c["egg"] - c["yolk"]) * (m["whole"] > 0.6)) * (0.95 * k)

    # --- the snare fires the tendons, straight back along the sides ---
    if ear.crack > 0.1 and busy > 0.4:
        i = m["deep"]
        rgb[i] += c["joint"] * ((g.z[i] > 1.05 - 1.9 * ear.crack) * (0.25 + 0.55 * ear.crack))[:, None]

    # --- yolk: out of the grip both ways, down the posts, thinning as it goes ---
    for one in m["yolk"]:
        one[0] += step
        run = 2.3 * one[0] ** 0.8 if wild else 1.5 * one[0]
        for i, k in ((m["front"], 1.0), (m["back"], 0.6 * (one[1] > 1.1))):
            if k:
                behind = run - m["d"][i]
                drip = (behind > 0) & (behind < 0.75 * one[1])
                rgb[i[drip]] = c["yolk"] * (k * min(1.0, 1.1 * one[1]) * max(0.25, 1 - 0.18 * one[0]))
    m["yolk"] = [one for one in m["yolk"] if one[0] < 5]
    rgb *= alive * s.light

    # --- the egg, last of all to go dark ---
    m["dark"] += ((s.light < 0.5) - m["dark"]) * (1 - np.exp(-step / 0.5))
    shine = alive * max(s.hero_light, 0.45 * m["dark"]) * (0.75 + 0.25 * h.level)
    i = m["front"]
    if scene == 1:  # rolled round the front from knuckle to knuckle, with its twin opposite
        for turn in (0, 4):
            off = np.abs((m["lap"][i] - m["roll"] - turn + 4) % 8 - 4)
            rgb[i[off < 0.60]] = 0.0
            rgb[i[(off > 0.44) & (off < 0.60)]] = joint * shine
            rgb[i[off < 0.36]] = c["egg"] * shine
    elif scene != 2:
        size = 0.34 * m["whole"] ** 0.5 * (1 - 0.25 * m["jerk"] * wild)
        if m["slip"] > 0:  # off it goes, to one side and down
            off = np.abs(np.where(m["right"][i] == (m["tries"] % 4 == 0), m["d"][i], -m["d"][i]) - m["slip"])
            size *= m["slip"] < 3
        else:
            off = m["d"][i]
        rgb[i[off < size + 0.07]] = 0.0
        rgb[i[off < size]] = c["egg"] * shine
