"""A spacecraft turning round with no road to push on.

One long ivory needle hangs across the frame, seen where the frame cuts it: an arrowhead folded over
the corner it points at, and a small square tail at the corner opposite. It has nothing to steer with
but mint jets at its two ends. A kick spits them one way, a snare the other, always as a pair, and
every few bars they swing it round to a new corner and stop it dead. The bass is the pilot light
glowing at its tail. A lead note is a signal, two sparks that run up both sides from tail to nose.

At the drop the engine cuts for a breath, then a solid cobalt spike bursts from the tail and the ship
goes exactly where it was pointing: shock diamonds pour away behind it and lines of stars rush past.
As the burn goes on it tumbles like a firework wheel, then a second ship
joins it and the two swing apart and together like scissors, a step a beat.
"""
import numpy as np

from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Direction VIP", "artist": "Wilkinson", "bpm": 174.0, "seconds": 312}
SWATCHES = {"ivory": "#ffeccb", "mint": "#3dffa0", "cobalt": "#1c46ff", "core": "#8fc4ff"}
COURSE = (1, 7, 3, 5, 7, 1, 5, 3)  # corners to point at, in eighths of a turn


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    back = (1 - z) / 2
    return {"hero": Hero("lead", 290, 950), "score": Score(), "x": x, "y": y, "z": z,
            "angle": np.arctan2(y, x), "near": (1 - 0.80 * back ** 0.7).astype(np.float32), "front": np.flatnonzero(z > 0.45),
            "from": TAU / 8, "to": TAU / 8, "turned": 1.0, "time": 1.5, "leg": 0, "clock": 0.0, "tumble": 0.0, "apart": 0.0, "apart_to": 0.0,
            "puffs": [], "kick": 0.0, "snare": 0.0, "exhaust": 0.0, "stars": [], "signals": [],
            "fast": 0.0, "slow": 0.0, "most": 1e-3, "burst": 99.0, "burn": 0.0, "act": 0}


def wrap(a):
    return (a + np.pi) % TAU - np.pi


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, x, y, near = st["hero"], st["x"], st["y"], st["near"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["puffs"].clear(), st["stars"].clear(), st["signals"].clear()
        st.update(fast=0.0, slow=0.0, burst=99.0, burn=0.0)

    # --- how hard it's going, next to the loudest this song has been
    wave = f.audio.wave
    loud = float(np.sqrt(np.square(np.asarray(wave)).mean())) if wave is not None and len(wave) else float(f.audio.level)
    st["fast"] += (loud - st["fast"]) * (1 - np.exp(-beats / 1.5))
    st["slow"] += (loud - st["slow"]) * (1 - np.exp(-beats / 12))
    st["most"] = max(st["most"] * np.exp(-beats / 900), st["slow"], 1e-3)
    st["burst"] += beats
    surge = st["burst"] > 48 and s.drive > 0.6 and st["fast"] > 1.35 * st["slow"] and ear.beat and s.togo > 16
    if s.drop or surge:
        st["burst"], st["clock"], st["act"] = 0.0, 0.0, st["act"] + 1
        st["turned"] = 1.0  # it goes where it was pointing
    cut = s.togo < 8  # engine off, and wait for it
    burning = not cut and (st["burst"] < 24 or s.calm < 4 and st["fast"] > 0.75 * st["most"] and st["burst"] < 900)
    st["burn"] += (burning - st["burn"]) * (1 - np.exp(-beats / (0.10 if burning else 0.6)))
    burn = st["burn"]
    scene = int(st["burst"] // 32) % 4 if burning else 0

    # --- the hits: a pair of jets, one at each end, pushing the same way round
    small = 0.6 if st["act"] == 0 else 0.8  # before the first burn it only tries its jets
    if ear.kick and st["kick"] < 0.45:
        st["kick"] = 1.0
        st["puffs"].append([0.0, 1.0, 0.75 * small])
        if burn > 0.5:
            st["stars"] = st["stars"][-1:] + [0.0]
    if ear.snap and st["snare"] < 0.35:
        st["snare"] = 1.0
        st["puffs"].append([0.0, -1.0, 1.15 * small])
    st["kick"] *= np.exp(-beats / 0.45)
    st["snare"] *= np.exp(-beats / 0.45)

    # --- steering
    old = st["clock"]
    st["clock"] += beats
    leg = 4 if burning and st["act"] > 1 else 8 if s.drive > 0.6 else 16
    if st["clock"] // leg > old // leg:
        st["leg"] += 1
        st["from"] = st["to"]
        st["to"] = st["from"] + float(wrap(COURSE[st["leg"] % 8] * TAU / 8 - st["from"]))
        st["turned"], st["time"] = 0.0, 1.5 if s.drive > 0.6 else 6.0
        st["puffs"].append([0.0, -np.sign(st["to"] - st["from"]), 1.0])
    if st["turned"] < 1:
        st["turned"] += beats / st["time"]
        if st["turned"] >= 1:  # and a puff to stop it
            st["puffs"].append([0.0, np.sign(st["to"] - st["from"]), 1.0])
    u = min(1.0, st["turned"])
    wheel = burning and scene == 1
    if wheel:
        st["tumble"] += beats * TAU / 8
    else:  # finish the turn it's in
        rest = -st["tumble"] % TAU
        st["tumble"] = (st["tumble"] + min(rest, beats * TAU / 4)) % TAU
        if min(st["tumble"], TAU - st["tumble"]) < 1e-3:
            st["tumble"] = 0.0
    aim = st["from"] + (st["to"] - st["from"]) * u * u * (3 - 2 * u) + st["tumble"] + 0.09 * (st["snare"] - st["kick"])
    st["exhaust"] += beats * (0.5 + 0.9 * burn + 0.8 * ear.rumble)

    pair = burning and scene == 2
    if pair:  # two ships swing apart and together like scissors, an eighth of a turn a beat
        if ear.beat:
            st["apart_to"] += TAU / 8
        st["apart"] += (st["apart_to"] - st["apart"]) * (1 - np.exp(-beats / 0.22))
    else:
        st["apart"] = st["apart_to"] = 0.0
    ships = [aim + st["apart"] / 2, aim - st["apart"] / 2] if pair else [aim]
    slim = 0.55 if pair else 1.0
    for n, a in enumerate(ships):
        ca, sa = np.cos(a), np.sin(a)
        along = x * ca + y * sa  # to the nose, about 1.3 in a corner
        off = np.abs(y * ca - x * sa)
        behind = -along
        # --- the engine
        spike = 0.14 + 0.08 * ear.rumble + (0.26 + 0.52 * np.clip(behind, 0, 2)) * burn * slim * (0.75 + 0.25 * st["kick"])
        start = 0.95 - 0.95 * burn - 0.25 * ear.rumble * (1 - burn)
        flame = np.clip((spike - off) * 14, 0, 1) * np.clip((behind - start) * 10, 0, 1)
        glow = flame * (near + (1 - near) * 0.35 * burn) * ((0.80 + 0.20 * st["kick"]) * burn + (0.28 + 0.22 * ear.rumble) * (1 - burn)) * (not cut)
        rgb += c["cobalt"] * glow[:, None]
        if burn > 0.05:
            gem = np.abs((behind * 2.2 - st["exhaust"]) % 1.0 - 0.5)
            gem = np.clip((0.20 - gem) * 12, 0, 1) * np.clip((0.62 * spike - off) * 14, 0, 1)
            rgb += c["core"] * (gem * flame * near * burn * (0.80 + 0.20 * st["kick"]))[:, None]
        if n == 0:
            for i in range(len(st["stars"])):  # lines of stars, square to the course
                line = np.clip((0.07 - np.abs(along - 1.5 + 3.0 * st["stars"][i])) * 30, 0, 1)
                rgb += c["core"] * (line * (off > 0.35) * near * burn * 0.55)[:, None]
    st["stars"] = [one + beats / 1.1 for one in st["stars"] if one < 1]

    # --- the jets, over everything the engine does
    st["puffs"] = st["puffs"][-4:]
    if st["puffs"]:
        ring = wrap(st["angle"] - aim)  # round the frame from the nose
        for puff in st["puffs"]:
            age, way, size = puff
            reach = size * (1 - np.exp(-age / 0.16)) + 0.10
            tail = 0.8 * size * min(1.0, age / 1.2)  # the gas leaves the nozzle behind
            for end in (0.0, np.pi):
                gone = (ring if end == 0 else wrap(ring - np.pi)) * way - 0.30
                jet = np.clip((reach - gone) * 16, 0, 1) * np.clip((gone - tail) * 16, 0, 1)
                rgb += c["mint"] * (jet * near * max(0.0, 1 - age / 1.2) * 0.50)[:, None]
            puff[0] += beats
        st["puffs"] = [one for one in st["puffs"] if one[0] < 1.2]
    rgb *= alive * s.light

    # --- the needle and its signals, last
    here = st["front"]
    for one in st["signals"]:
        one[0] += beats
    if h.note and (not st["signals"] or st["signals"][-1][0] > 0.6):
        st["signals"] = st["signals"][-2:] + [[0.0]]
    st["signals"] = [one for one in st["signals"] if one[0] < 0.75]
    shine = alive * s.hero_light
    for n, a in enumerate(ships):
        along, off = x * np.cos(a) + y * np.sin(a), np.abs(y * np.cos(a) - x * np.sin(a))
        head = np.clip(((0.36 + 0.10 * h.shine) * slim - off) * 16, 0, 1) * (along > 0.55)
        end = np.clip((0.15 - off) * 16, 0, 1) * (along < -0.55)
        hull = np.maximum(head * (1 - 0.55 * off / 0.5), end * (0.7 - 0.4 * burn)) * near
        rgb *= (1 - 0.9 * head)[:, None]
        rgb += c["ivory"] * (hull * shine * (0.80 + 0.30 * h.shine))[:, None]
        if n == 0:
            for (age,) in st["signals"]:
                spark = np.clip((0.13 - np.abs(along[here] + 1.35 - 2.7 * age / 0.7)) * 20, 0, 1)
                rgb[here] += c["ivory"] * (spark * shine * 0.6)[:, None]
