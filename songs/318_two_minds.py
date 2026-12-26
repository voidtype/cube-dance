"""A pair of scales that can't make up its mind. The top of the cube is the beam, an orange load hangs
on the left posts and a teal one on the right, and every growl of the bass drops another brick on the
lighter side: it dips, dithers and dips back, and a pan that touches down lights the floor under it.
On the drop the beam snaps in the middle and both loads land at once. After that the two minds have it
out: they stamp in turn, then shove each other along the rails with a white seam between them, then the
whole beam comes loose and see-saws round the cube. The second time they've swapped sides, and the shoving comes first.
"""

import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "12. Insideinfo - 2 Minds", "artist": "", "bpm": 172, "seconds": 265}
SWATCHES = {"orange": "#ff5a00", "teal": "#00c8a8", "chalk": "#f4efe2", "iron": "#4a5070"}
BRICK = 0.20  # height of one weight, where the cube is 2 high


def hard(gap, edge=0.03):
    """1 where gap is above zero, with a crisp side."""
    return np.clip(gap / edge + 0.5, 0, 1)


def setup(cube):
    at = Place(cube)
    ax, ay, az = np.abs(at.x), np.abs(at.y), np.abs(at.z)
    column = (ax > 0.7) & (az > 0.7)
    beam = (ay > 0.7) & (az > 0.7)  # the four rails that run from left to right
    return {
        "hero": Hero("bass"), "score": Score(), "at": at,
        "column": [np.flatnonzero(column & (at.x < 0)), np.flatnonzero(column & (at.x > 0))],
        "top": np.flatnonzero(beam & (at.y > 0)), "low": np.flatnonzero(beam & (at.y < 0)),
        "floor": [np.flatnonzero((at.y < -0.7) & (at.x < 0) & ((ax > 0.7) | (az > 0.7))),
                  np.flatnonzero((at.y < -0.7) & (at.x > 0) & ((ax > 0.7) | (az > 0.7)))],
        "sill": [np.flatnonzero((at.y < -0.7) & (at.x < -0.7)), np.flatnonzero((at.y < -0.7) & (at.x > 0.7))],
        "load": [1, 1], "tilt": 0.0, "speed": 0.0, "side": 0, "wait": 9.0, "fresh": [9.0, 9.0], "down": [0.0, 0.0],
        "leap": [9.0, 9.0], "high": [1.0, 1.0], "seam": 0.0, "push": 0.0, "goal": 0.35,
        "turn": 0.0, "turn_to": 0.0, "hit": 0.0,
    }


def render(f, rgb):
    v, c, dt = f.state, f.colour, f.dt
    h, g = v["hero"], v["at"]
    s = v["score"].follow(f, h)
    beats = dt / s.span
    if f.discontinuity:
        v.update(load=[1, 1], tilt=0.0, speed=0.0, wait=9.0, fresh=[9.0, 9.0], leap=[9.0, 9.0], down=[0.0, 0.0])
    alive = min(1.0, 3 * f.energy)
    swapped = s.drops % 2 == 0 and s.drops > 0
    tint = [c["teal"], c["orange"]] if swapped else [c["orange"], c["teal"]]
    storm = s.storm if s.drops else 0.0
    fighting = storm > 0.45

    # One decision at a time: a growl counts if the last one has had time to land
    v["wait"] += beats
    act = (h.note and v["wait"] > (0.9 if fighting else 1.8)) or (fighting and s.ear.beat and v["wait"] > 1.9)
    if s.drop:
        act = False
        v.update(leap=[1.0, 1.0], down=[1.0, 1.0], load=[1, 1], wait=0.0, seam=0.0, push=0.0)
    if act:
        v["wait"] = 0.0
        v["side"] = 1 - v["side"]
        v["hit"] = 1.0
    v["hit"] *= np.exp(-beats / 0.5)
    side = v["side"]
    for i in (0, 1):
        v["fresh"][i] += beats
        v["leap"][i] += beats
        v["down"][i] *= np.exp(-beats / 0.9)

    # --- the scales -----------------------------------------------------------
    calm = float(np.clip(1.0 - 2.2 * storm, 0, 1))
    if act and not fighting:
        load = v["load"]
        side = v["side"] = 0 if load[0] < load[1] else 1 if load[1] < load[0] else side
        load[side] += 2 if load[side] < 5 else 0
        v["fresh"][side] = 0.0
        if min(load) >= 5:
            v["load"] = [1, 1]
            v["load"][side] = 2
    want = np.clip((v["load"][1] - v["load"][0]) * 0.55, -0.9, 0.9)
    # A heavy, slightly underdamped beam: it overshoots and dithers before it settles
    step = min(beats, 0.25)
    v["speed"] += (2.6 * (want - v["tilt"]) - 0.75 * v["speed"]) * step
    was = v["tilt"]
    v["tilt"] = float(np.clip(was + v["speed"] * step, -1, 1))
    for i, way in ((0, -1), (1, 1)):
        if way * v["tilt"] > 0.80 >= way * was:
            v["down"][i] = 1.0  # that pan has touched the floor

    if calm > 0.02:
        dim = calm * alive * s.light
        top = v["top"]
        x = g.x[top]
        # The beam: dull iron, chalk from the pivot to wherever the balance point has slid
        lean = 0.72 * v["tilt"]
        needle = hard(0.10 - np.abs(x - lean))
        arm = hard(x * np.sign(lean + 1e-6) + 0.02) * hard(abs(lean) - np.abs(x))
        rgb[top] += c["iron"] * ((0.14 + 0.35 * arm) * dim)[:, None]
        rgb[top] += c["chalk"] * (needle * calm * alive * s.hero_light * (0.65 + 0.45 * v["hit"]))[:, None]
        for i, way in ((0, -1), (1, 1)):
            idx = v["column"][i]
            y = g.y[idx]
            pan = -0.08 - 0.82 * way * v["tilt"]  # height of the pan
            n = v["load"][i]
            up = (y - pan) / BRICK
            cell = np.floor(up)
            brick = (cell >= 0) & (cell < n) & (up - cell > 0.16)
            newest = brick & (cell == n - 1)
            plate = hard(0.045 - np.abs(y - pan + 0.03))
            cord = (y > pan) & ~brick
            shine = 0.36 + 0.3 * h.level
            rgb[idx] += c["iron"] * (cord * 0.16 * dim)[:, None]
            rgb[idx] += tint[i] * (brick * shine * calm * alive * s.hero_light)[:, None]
            glow = np.exp(-v["fresh"][i] / 0.7)
            rgb[idx] += c["chalk"] * ((newest * glow * 0.8 + plate * 0.6) * calm * alive * s.hero_light)[:, None]
            rgb[v["sill"][i]] += tint[i] * (v["down"][i] * dim * 0.9)

    # --- the argument -----------------------------------------------------------
    if storm > 0.02:
        power = min(1.0, 1.4 * storm) * alive * s.light
        # The beam snapped: two ends fly apart, and only stumps are left
        if s.since < 6:
            top = v["top"]
            ax = np.abs(g.x[top])
            crack = 0.08 + 0.95 * (1 - np.exp(-s.since / 0.9))
            rgb[top] += c["chalk"] * (hard(ax - crack) * hard(crack + 0.30 - ax) * np.exp(-s.since / 2.0) * storm * alive)[:, None]
        # Both land at once, and the floor splits into their two colours
        slam = np.exp(-s.since / 1.1)
        if slam > 0.02:
            for i in (0, 1):
                rgb[v["floor"][i]] += tint[i] * (1.1 * slam * storm * alive)
        scene = (s.scene + (1 if swapped else 0)) % 3 if s.since > 3 else 0

        if scene == 0:  # they stamp in turn
            if act:
                v["leap"][side], v["high"][side] = 0.0, 0.75 + 0.55 * float(h.pitch)
            for i in (0, 1):
                u = v["leap"][i]
                lift = 4 * v["high"][i] * u * (1 - u) if u < 1 else 0.0
                if 1 <= u < 1 + beats:
                    v["down"][i] = 1.0
                idx = v["column"][i]
                foot = -1.0 + lift
                y = g.y[idx]
                body = hard(y - foot) * hard(foot + 0.85 - y)
                sole = body * hard(foot + 0.12 - y)
                rgb[idx] += tint[i] * (body * (0.7 + 0.4 * (u < 1)) * power)[:, None]
                rgb[idx] += c["chalk"] * (sole * (0.25 + 0.6 * (u < 1)) * power)[:, None]
                rgb[v["floor"][i]] += tint[i] * ((0.06 + 0.8 * v["down"][i]) * power)
        elif scene == 1:  # shoulder to shoulder on the rails, each shove moves the seam
            if act:
                v["push"] += (2.0 + 1.0 * float(h.pitch)) * (1 if side == 0 else -1)
            v["push"] -= (5.0 * v["seam"] + 2.2 * v["push"]) * step
            v["seam"] = float(np.clip(v["seam"] + v["push"] * step, -0.62, 0.62))
            for idx, way in ((v["top"], 1), (v["low"], -1)):
                d = g.x[idx] - way * v["seam"]
                near = hard(0.75 - np.abs(d))
                rgb[idx] += tint[0] * (near * (d < 0) * (0.65 + 0.45 * h.level) * power)[:, None]
                rgb[idx] += tint[1] * (near * (d >= 0) * (0.65 + 0.45 * h.level) * power)[:, None]
                rgb[idx] += c["chalk"] * (hard(0.055 - np.abs(d)) * (0.6 + 0.6 * v["hit"]) * power)[:, None]
        else:  # the whole beam is loose: a sheet that see-saws and swings round
            if act:
                v["goal"] = (0.55 + 0.5 * float(h.pitch)) * (-1 if v["goal"] > 0 else 1)
            if act and side == 0:
                v["turn_to"] += np.pi / 4
            v["turn"] += (v["turn_to"] - v["turn"]) * (1 - np.exp(-beats / 0.5))
            v["seam"] += (v["goal"] - v["seam"]) * (1 - np.exp(-beats / 0.28))
            along = g.x * np.cos(v["turn"]) + g.z * np.sin(v["turn"])
            d = g.y - v["seam"] * along
            sheet = hard(0.15 - np.abs(d))
            tip = sheet * hard(np.abs(along) - 1.12)
            rgb += tint[0] * (sheet * (along < -0.06) * 0.85 * power)[:, None]
            rgb += tint[1] * (sheet * (along > 0.06) * 0.85 * power)[:, None]
            rgb += c["chalk"] * (tip * v["hit"] * 0.7 * power)[:, None]
