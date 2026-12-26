"""How low can he go? A thief on wires. Two taut white lines run down from the roof the front posts from a
winch on the front roof rail, and where they end hangs a flat black figure, seen only by the turquoise light on his edges. The floor below is one
angry red line with his shadow on it, wider the nearer he comes. First a bead of sweat falls and splashes on it, then he's let down, a notch at a time.

At the drop the winch lets go. He falls the whole way and stops a finger above the red, wires whipping, and spins
there face down: a black bar with turquoise sides sweeping round just over a floor that swells with the bass. Every
word tugs the wires and jolts him round, every kick throws the red up the posts at him and every snare slips the winch
a notch. Later he's hauled up and let down low, low, low, low, once a bar. Then a red
beam hunts him up and down the posts and along the rails, and at the end there are two of him turning opposite ways.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Low (feat. T-Pain)", "artist": "Flo Rida, T-Pain", "bpm": 128.0, "seconds": 231}
SWATCHES = {"rim": "#10f0d8", "alarm": "#ff1408", "wire": "#f4fbff"}
FLOOR = -0.98   # metres: as low as he may go
ROOF = 1.30


def setup(cube):
    x, y, z = cube.xyz.T
    wide = np.abs(cube.xyz)
    legs = ((np.abs(x) > 0.9) & (np.abs(z) > 0.9))
    edge = legs & (wide[:, 0] + wide[:, 2] > 2.32)
    wires = np.flatnonzero(edge & (z > 0))
    rail = (np.abs(z) > 0.9) & (np.abs(x) < 1.0)
    roof, ground = np.flatnonzero(rail & (y > 0.9) & (z > 0)), np.flatnonzero(rail & (y < -0.9))
    low = np.flatnonzero(y < -0.35)
    drip = np.flatnonzero(edge & (x > 0) & (z > 0))
    return {"hero": Hero("voice", 320, 1300), "score": Score(), "y": y.astype(np.float32),
            "legs": np.flatnonzero(legs), "wires": wires, "low": low, "drip": drip,
            "roof": roof, "rx": np.abs(x[roof]), "ground": ground, "gx": x[ground],
            "foot": np.flatnonzero(legs & (y < 0.1)), "reel": 0.0, "slip": 0.0, "flame": 0.0,
            "lx": x[low].astype(np.float32), "lz": z[low].astype(np.float32), "ly": y[low].astype(np.float32),
            "deep": np.flatnonzero((y < -0.9) & (y > -1.2)), "red": np.flatnonzero(y < -1.2), "splash": np.linalg.norm(cube.xyz[y < -1.2] - [1.2, -1.3, 1.2], axis=1),
            "h": 0.95, "v": 0.0, "spin": 0.6, "speed": 0.0, "jolt": 0.0, "tugs": [], "bead": 9.0, "wait": 1.0,
            "beats": 0.0, "whip": 0.0, "two": 0.0, "anger": 0.15}


def _bar(st, turn, c, rgb, light, head):
    """The figure lying flat over the floor: black in the middle, light on both of his sides."""
    x, z, y, low = st["lx"], st["lz"], st["ly"], st["low"]
    off = np.abs(x * np.sin(turn) - z * np.cos(turn))
    along = x * np.cos(turn) + z * np.sin(turn)
    body = 0.17 + 0.09 * (along > 0)            # shoulders one end, feet the other
    black = np.clip((body + 0.42 - off) * 25, 0, 1) * (y < np.where(along > 0, -0.36, -0.75))
    rgb[low] *= (1 - black)[:, None]
    side = black * np.clip((off - body) * 25, 0, 1) * (y > -1.2)
    rgb[low] += np.outer(side * light * np.where(along > 0, 1.0, 0.6), c["rim"] * (1 - head) + c["wire"] * head)


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    if f.discontinuity:
        st["tugs"].clear()
        st.update(h=0.95, v=0.0, bead=9.0, wait=1.0, whip=0.0, speed=0.0, two=0.0, beats=0.0)
    step = dt / s.span
    alive = min(1.0, 3 * f.energy)
    st["beats"] += step
    if s.drop:
        st.update(beats=0.0, whip=1.0, speed=1.6, bead=9.0)
    storm = s.storm > 0.42 or (s.drive > 0.6 and s.togo > 16 and (s.drops > 0 or s.opened > 20))
    order = (3, 1, 2, 0) if s.drops > 1 else (0, 1, 2, 3)
    scene = order[s.scene % 4] if storm else -1
    bar = st["beats"] % 4

    # --- where the winch has him --------------------------------------------
    beam = None
    if scene in (0, 3):
        want, quick = FLOOR, 0.10
    elif scene == 1:    # up in a snap on the last half beat, then low, low, low, low
        want, quick = (0.9 if bar >= 3.5 else (0.45, -0.05, -0.5, FLOOR)[int(bar)]), 0.07
    elif scene == 2:    # the beam climbs, he goes the other way
        beam = 1.05 * np.cos(np.pi * st["beats"] / 8)
        want, quick = -0.95 * np.cos(np.pi * st["beats"] / 8 + 0.35), 0.10
    else:               # let down one notch each bar while it's quiet, and lower as the drop comes near
        notch = min(1.0, (int(st["beats"]) // 4) / 10)
        want, quick = 0.95 - 1.35 * notch, 0.15
        if s.togo < 16:
            want = min(want, 0.5 - 1.0 * (1 - s.togo / 16))
    was = st["h"]
    st["h"] += (want - st["h"]) * (1 - np.exp(-step / quick))
    if ear.snap:
        st["slip"] += 0.5
    slip = st["slip"] * (1 - np.exp(-step / 0.08))
    st["slip"] -= slip
    st["reel"] = (st["reel"] + slip + 2.5 * (was - st["h"])) % 1.0
    st["whip"] *= np.exp(-step / 0.8)
    low = float(np.clip(1 - (st["h"] - FLOOR) / 0.25, 0, 1)) if scene in (0, 1, 3) else 0.0
    hh = st["h"] + 0.05 * st["whip"] * np.sin(9 * st["beats"])

    # --- the floor ----------------------------------------------------------------
    near = np.clip((0.9 - st["h"]) / 1.8, 0, 1)
    anger = 0.16 + 0.30 * near + (0.45 * ear.rumble + 0.25 * ear.thump) * s.drive
    if beam is not None:
        anger *= 0.35
    st["anger"] += (anger - st["anger"]) * (1 - np.exp(-step / 0.08))
    rgb[st["red"]] += c["alarm"] * (st["anger"] * alive)
    if storm and beam is None:   # in the drop the whole depth of it burns, except where he hides it
        heat = (0.20 + 0.45 * ear.thump + 0.35 * ear.rumble + 0.5 * st["whip"]) * low * alive
        rgb[st["deep"]] += c["alarm"] * min(1.0, heat)
    if s.since < 1.5:   # the shock of him stopping runs along the floor from under each wire
        idx = st["red"]
        gone = np.minimum(np.abs(st["splash"] - 2.4), 3)
        rgb[idx] += np.outer(np.clip(1.5 - np.abs(gone - 1.7 * s.since) / 0.12, 0, 1) * (1.5 - s.since) / 1.5, c["wire"])

    y, legs = st["y"], st["legs"]
    if storm:               # each kick throws the red up the posts at him
        st["flame"] = max(ear.thump, st["flame"] * np.exp(-step / 0.35))
        foot = st["foot"]
        rgb[foot] += np.outer(np.clip((0.95 * st["flame"] - 1.0 - y[foot]) * 25, 0, 1) * 0.6 * alive, c["alarm"])
    if beam is not None:    # a red sheet looking for him, and the same light swinging along the rails
        rgb[legs] += np.outer(np.clip((0.13 - np.abs(y[legs] - beam)) * 40, 0, 1) * 1.1 * alive, c["alarm"])
        aim = 0.8 * np.sin(np.pi * st["beats"] / 4)
        rgb[st["ground"]] += np.outer(np.clip((0.3 - np.abs(st["gx"] - aim)) * 30, 0, 1) * alive, c["alarm"])

    # --- the winch on the roof: blocks that run out from the middle as the wire does --------
    turnout = np.clip((0.5 - (st["rx"] * 2.5 - st["reel"]) % 1.0) * 12, 0, 1)
    winch = 0.10 + 0.12 * near if not storm else 0.42 + 0.45 * ear.crack + 0.3 * st["whip"]
    rgb[st["roof"]] += np.outer(turnout * winch * alive, c["wire"])

    # --- sweat ----------------------------------------------------------------------
    st["wait"] -= step
    if st["wait"] < 0 and not storm:
        st["bead"], st["wait"] = 0.0, 8.0
    fall = st["bead"]
    st["bead"] += step
    if fall < 6:
        drip, top = st["drip"], max(-0.2, st["h"])
        place = top - 0.32 * fall ** 2
        if place > -1.15:
            tail = y[drip] - place
            drop = np.clip((0.07 - np.abs(tail)) * 30, 0, 1) + 0.35 * np.clip(1 - tail / (0.05 + 0.10 * fall), 0, 1) * (tail > 0)
            rgb[drip] += np.outer(np.minimum(drop, 1) * alive, c["wire"])
        else:
            since = fall - np.sqrt((top + 1.15) / 0.32)
            ring = np.clip(1.5 - np.abs(st["splash"] - 1.6 * since) / 0.08, 0, 1) * np.clip(1 - since / 1.4, 0, 1)
            rgb[st["red"]] += np.outer(ring * alive, c["wire"])

    # --- the wires, and the voice running down them --------------------------------------
    if h.note and h.level > 0.3:
        st["tugs"] = st["tugs"][-3:] + [0.0]
        st["jolt"] = 1.0
    st["jolt"] *= np.exp(-step / 0.25)
    rgb *= s.light
    wires, wy = st["wires"], y[st["wires"]]
    above = np.clip((wy - hh - 0.36) * 30, 0, 1)
    taut = 0.36 + 0.14 * s.drive + 0.18 * s.storm + 0.5 * st["whip"]
    if st["whip"] > 0.05:
        taut = taut * (0.6 + 0.4 * np.sin(14 * wy + 12 * st["beats"]))
    pulse = np.zeros_like(wy)
    span = ROOF - hh
    for i, age in enumerate(st["tugs"]):
        st["tugs"][i] = age = age + step
        pulse += np.clip(1.5 - np.abs(ROOF - wy - span * age / 0.5) / 0.13, 0, 1) * (age < 0.55)
    rgb[wires] += np.outer(above * (taut + 0.75 * np.minimum(pulse, 1)) * alive * s.hero_light, c["wire"])

    # --- him ------------------------------------------------------------------------------
    voice = h.level * h.shine
    him = (0.62 + 0.30 * voice + 0.45 * st["jolt"] + 0.3 * st["whip"]) * alive * s.hero_light
    white = 0.75 * st["jolt"] * (h.shine > 0.3)
    hung = 1 - low
    if hung > 0.02:
        gap = np.abs(y[legs] - hh)
        black = np.clip((0.34 - gap) * 30, 0, 1) * hung
        rgb[legs] *= (1 - black)[:, None]
        rim = black * np.clip((gap - 0.12) * 30, 0, 1)
        rgb[legs] += np.outer(rim * him * 1.15, c["rim"] * (1 - white) + c["wire"] * white)
        # his shadow on the floor in front: swinging, arms out on every word, wider as he comes down
        ground = st["ground"]
        reach = np.abs(st["gx"] - 0.3 * np.sin(np.pi * st["beats"] / 4)) - (0.12 + 0.30 * near + 0.14 * st["jolt"])
        dark = np.clip((0.24 - reach) * 30, 0, 1) * hung
        rgb[ground] *= (1 - dark)[:, None]
        rgb[ground] += np.outer(dark * np.clip(reach * 30, 0, 1) * him, c["rim"] * (1 - white) + c["wire"] * white)
    speed = 1.0 if storm else 0.1
    st["speed"] += (speed - st["speed"]) * (1 - np.exp(-step / 2))
    st["spin"] = (st["spin"] + step * np.pi / 4 * st["speed"] * (0.55 + 1.8 * st["jolt"])) % (2 * np.pi)
    if low > 0.02:
        _bar(st, st["spin"], c, rgb, low * min(1.2, him * 1.25), white)
    st["two"] += (float(scene == 3) - st["two"]) * (1 - np.exp(-step / 0.5))
    if st["two"] > 0.05 and low > 0.02:
        _bar(st, 1.1 - st["spin"], c, rgb, st["two"] * low * min(1.0, him), 0.85)
