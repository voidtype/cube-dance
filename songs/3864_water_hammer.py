"""Water hammer. The frame is old copper pipe, dull and sweating. Two solid slugs of glacier water rush up the
front from the middle of the floor, round the corners, and smash into each other at the top as the valve
shuts. Bang: the pipe jumps off its brackets, a flat fan of white water is thrown right across to the far
side, and the shock goes back the way it came, thinner, then forward again. Before a drop the valve shuts
faster and faster on less and less water. At the drop every tap is wrenched shut at once: slugs slam outward
into all the corners on every beat, the solder splits in white rings along the pipes, and a fan bursts from
one front corner after another. Later drops send the water one way round as well, chased by its own shock.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Kayzo - Surge (No Mana Remix)", "artist": "", "bpm": 155.0, "seconds": 209}
SWATCHES = {"copper": "#c4531a", "flare": "#ff8a3c", "ice": "#38d6c4", "white": "#e6fffa"}

LONG = (0.80, 0.55, 0.36, 0.24)         # how much water comes each time the shock turns round, in edges
FANS = ((-1, -1), (1, 1), (1, -1), (-1, 1))


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    g = Place(cube)
    front, back = z > 0.95, z < -0.95
    ax = np.abs(x)
    # The way up a face from the middle of its foot (0) round a corner to the middle of its head (2)
    side = np.argmin(np.stack((np.abs(y + 1.15), np.abs(ax - 1.15), np.abs(y - 1.15))), axis=0)
    way = np.choose(side, (ax / 2.6, 0.5 + (y + 1.3) / 2.6, 2 - ax / 2.6)).astype(np.float32)
    face = np.flatnonzero(front | back)
    fi = np.flatnonzero(front)
    # One way round the front: up the left, along the head, down the right, back along the floor
    s4 = np.argmin(np.stack((np.abs(x[fi] + 1.15), np.abs(y[fi] - 1.15), np.abs(x[fi] - 1.15), np.abs(y[fi] + 1.15))), axis=0)
    lap = np.choose(s4, (y[fi] + 1.3, x[fi] + 1.3, 1.3 - y[fi], 1.3 - x[fi])) / 2.6
    lap = (s4 + np.clip(lap, 0, 0.999)).astype(np.float32)
    # How far off the middle line of a fan each front light is, for fans from the foot, the head and corners
    up = np.arctan2(ax[fi], y[fi] + 1.35), np.arctan2(ax[fi], 1.35 - y[fi])
    fans = [np.where(np.abs(y[fi] - e * 1.15) < 0.25, a, 9.0) for a, e in zip(up, (1, -1))]
    for sx, sy in FANS:
        dx, dy = 1.35 - sx * x[fi], 1.35 - sy * y[fi]
        fans.append(np.where(np.maximum(dx, dy) > 2.2, np.abs(np.arctan2(dy, dx) - np.pi / 4), 9.0))
    along = np.where(cube.posts, y, np.where(np.abs(z) < 0.95, z, x))
    seam = (np.abs((along + 1.3) / 0.325 % 1 - 0.5) < 0.10) & cube.edges
    return {"hero": Hero("stab", 280, 1500), "score": Score(), "face": face, "way": way[face],
            "mirror": front[face], "all": way, "fi": fi, "lap": lap, "fans": [a.astype(np.float32) for a in fans],
            "arm": g.arm.astype(np.float32), "front": front, "side": ~front & ~back, "post": np.asarray(cube.posts),
            "odd": g.run % 2 == 1, "grain": g.grain, "seam": np.flatnonzero(seam), "y": y,
            "phase": 0.0, "leg": 0, "clock": 0.0, "bang": 99.0, "end": 0, "hard": 0.0,
            "fan": 99.0, "from": 0, "slam": 99.0, "turn": 0, "ring": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(phase=0.0, leg=0, clock=0.0, bang=99.0, fan=99.0, slam=99.0, hard=0.0)
    alive = min(1.0, 5 * f.energy)
    for k in ("bang", "fan", "slam"):
        st[k] += beats
    heavy = ear.drive > 0.5 and s.drive > 0.4
    wild = heavy and s.storm > 0.6
    if s.drop:
        st["clock"] = 0.0
    st["clock"] += beats
    if ear.beat:
        st["clock"] += 0.4 * (round(st["clock"]) - st["clock"])
    act = int(max(0.0, st["clock"]) // 32) % 4 if wild and s.drops else 1
    burst = wild and act in (0, 2)                      # every tap at once
    round_ = wild and act == 3                          # one way round, with the shock behind it
    build = s.togo < 16 and not wild

    # --- the hammer: how long the water takes from valve to valve, in beats
    takes = 1.0 if heavy else 4.0
    if build:
        takes = 4.0 if s.togo > 12 else 2.0 if s.togo > 8 else 1.0 if s.togo > 3 else 0.5
    st["phase"] += beats / takes
    if ear.beat and takes >= 1:
        st["phase"] += 0.4 * (round(st["phase"] * takes) / takes - st["phase"])
    leg = int(st["phase"])
    if leg != st["leg"]:
        if leg > st["leg"] and alive > 0.2 and not burst:
            power = 1.0 if heavy else 0.55
            st.update(bang=0.0, end=st["leg"] % 2, hard=power)
            if heavy or leg % 2 == 0:
                st.update(fan=0.0)
                st["from"] = 0 if st["leg"] % 2 else 1  # water that hit the head sprays the floor
        st["leg"] = leg
    if s.drop or burst and ear.beat and st["slam"] > 0.6:
        st["turn"] += 1
        st.update(slam=0.0, bang=0.0, hard=1.0, fan=0.0)
        st["from"] = 2 + st["turn"] % 4

    # --- the pipe: dull copper with sweat running down it, jumping between its brackets on a bang
    knock = st["hard"] * np.exp(-st["bang"] / 0.35)
    jump = int(st["bang"] * 8) % 2 == 0 and st["bang"] < 0.75
    base = np.where(st["front"], 0.12, 0.03) * (0.45 if build else 1.0)
    sweat = (st["y"] * 1.1 + 0.32 * (st["clock"] / 4) + st["grain"] * 0.06 + 3 * st["odd"]) % 0.62 < 0.09
    if burst:                                           # the pipes that were hit: posts, then rails
        near = st["post"] == (st["turn"] % 2 == 1)
    else:                                               # the length of pipe next to the valve
        near = np.abs(st["all"] - (0 if st["end"] else 2)) < 0.95
    glow = base + 0.85 * knock * ((st["odd"] == jump) & near & st["front"])
    glow += sweat * st["post"] * st["front"] * (0.25 + 0.6 * h.level) * (not wild)
    rgb += (glow * alive)[:, None] * c["copper"]

    # --- the water
    water = c["ice"] * 1.1
    if burst:
        u = min(st["slam"], 1.0)
        away = 0.62 * np.sin(np.pi * u ** 0.8)          # off the corner, back to the middle, and in again
        thick = 0.42 - 0.16 * u
        arm = st["arm"]
        on = (arm >= away) & (arm < away + thick)
        whose = st["front"] | (st["post"] if st["turn"] % 2 else st["side"])
        hit = np.exp(-st["slam"] / 0.22)
        rgb += (on & whose)[:, None] * (water * (0.55 + 0.45 * u) + c["white"] * (0.9 * hit)) * alive
        split = st["seam"]
        rgb[split] += c["white"] * (0.75 * np.exp(-st["slam"] / 0.25) * st["front"][split] * alive)[:, None]
    elif round_:
        st["ring"] = (st["ring"] + beats) % 4
        lap, fi = st["lap"], st["fi"]
        for k in (0.0, 2.0):
            behind = (st["ring"] + k - lap) % 4
            slug = behind < 0.75
            shock = np.abs((lap + st["ring"] * 2 + k + 2) % 4 - 2) < 0.10
            rgb[fi] += (water * (slug * 0.95 + 0.0)[:, None] + c["white"] * ((behind < 0.12) + shock * 0.9)[:, None]) * alive
    if not burst:
        u = st["phase"] - leg
        back = leg % 2 == 1
        slug = LONG[leg % 4] * (0.65 if build else 1.0) * (0.45 if round_ else 1.0)
        head = (u ** 1.35) * (2 + 0.5 * slug)           # it keeps gathering speed until the valve
        way = np.where(st["mirror"], st["way"], 2 - st["way"])
        gone = head - (2 - way if back else way)
        solid = (gone >= 0) & (gone < slug)
        wet = (gone >= slug) * np.clip(1 - (gone - slug) / 0.5, 0, 1) * 0.18
        lit = (solid * (0.95 if heavy else 0.7) + wet) * np.where(st["mirror"], 1.0, 0.0 if heavy else 0.6)
        lip = (gone >= 0) & (gone < 0.09)
        rgb[st["face"]] += (water * lit[:, None] + c["white"] * (lip * st["mirror"] * 0.8)[:, None]) * alive
        if st["bang"] < 1.2:                            # where the two of them meet
            spot = np.abs(st["way"] - (0 if st["end"] else 2)) < 0.12 + 0.35 * min(1.0, st["bang"] / 0.3)
            rgb[st["face"]] += c["white"] * ((spot & st["mirror"]) * knock * alive)[:, None]

    # --- a flat fan of white water, thrown right across
    if st["fan"] < 1.6 and not build:
        wide = 0.40 * (1 - np.exp(-st["fan"] / 0.16))
        off = st["fans"][st["from"]]
        spray = (off < wide) * (off / 0.115 % 1 < 0.62) * np.exp(-st["fan"] / 0.30) * (0.7 + 0.3 * (st["grain"][st["fi"]] > 0.4))
        rgb[st["fi"]] += c["white"] * (1.1 * spray * (0.5 + 0.5 * st["hard"]) * alive)[:, None]
    if h.note and heavy and st["fan"] > 0.45:           # the riff squirts out of the solder between bangs
        st["ring_seam"] = 0.0
    st["ring_seam"] = st.get("ring_seam", 9.0) + beats
    if st["ring_seam"] < 1 and not burst:
        split = st["seam"]
        rgb[split] += c["flare"] * (np.exp(-st["ring_seam"] / 0.3) * st["front"][split] * alive)[:, None]
    rgb *= min(s.light, s.hero_light)
