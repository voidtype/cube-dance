"""A dragster that has to stop before the sand. White-hot headlamps tear out of the back along the rails on every kick
(low pair) and snare (high pair) and smash into the front corners, with lime streaks racing past and closing on the crowd.
In a breakdown a small orange knot tumbles round the front frame on its cord. The drop is the yank: everything stops dead, a striped
orange and bone canopy claps open across the front from the top, the streaks crawl at half pace, and the car hangs at
the back of the cube snorting blue smoke with the bass. The cloth heaves on every hit until the chute is cut and it's off again."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Slow Down - Vip Mix", "artist": "Break", "bpm": 174.0, "seconds": 402}
SWATCHES = {"lamp": "#fff4e0", "lime": "#a8ff10", "chute": "#ff5a00", "bone": "#ffdca8", "smoke": "#1450ff"}


def setup(cube):
    c = cube.corner_xyz
    edges = [(a, a | bit) for a in range(8) for bit in (1, 2, 4) if not a & bit]
    far, along = [], []
    for a, b in edges:
        t = np.clip((cube.xyz - c[a]) @ (c[b] - c[a]) / 2.6 ** 2, 0, 1)
        far.append(np.linalg.norm(cube.xyz - c[a] - t[:, None] * (c[b] - c[a]), axis=1)); along.append(t)
    best = np.argmin(far, axis=0)
    t = np.array(along)[best, np.arange(cube.n)]
    a, b = np.array(edges)[best].T
    rail = (a ^ b) == 1                                 # runs from the back to the front
    front = ~rail & ((a & 1) == 1)
    fold = np.minimum(t, 1 - t)
    # the road: out from the middles of the back edges, down the rails, and in to the middles of the front edges
    road = np.where(rail, t, np.where(front, 1 + fold, -fold))
    x, y, z = cube.xyz.T / 1.3
    # the cloth: distance round the face from the middle of the top (0) to the middle of the bottom (4)
    hem = np.where((a ^ b) == 4, np.where(y > 0, np.abs(x), 4 - np.abs(x)), 2 - y).clip(0, 4)
    lane = np.zeros(cube.n)
    for i, part in enumerate(cube.runs):
        lane[part] = (i * 0.381966) % 1
    ends = [np.linalg.norm(cube.xyz - c[i], axis=1) for i in (1, 5, 3, 7)]
    low = np.minimum(ends[0], ends[1]); high = np.minimum(ends[2], ends[3])
    F = np.float32
    return {"hero": Hero("bass"), "score": Score(), "at": Place(cube), "road": road.astype(F), "rail": rail, "front": front,
            "back": ~rail & ~front, "hem": hem.astype(F), "side": np.where(x < 0, -1, 1), "lane": lane.astype(F), "low": low.astype(F), "high": high.astype(F),
            "down": y < 0, "roll": 0.0, "speed": 0.0, "lamps": [9.0, 9.0], "hit": [0.0, 0.0], "knot": 0.0, "open": 0.0,
            "shift": 0.0, "puff": 0.0, "heave": 0.0, "y": y.astype(F)}


def render(f, rgb):
    st, h, col = f.state, f.state["hero"], f.colour
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["lamps"], st["hit"], st["open"] = [9.0, 9.0], [0.0, 0.0], 0.0
    loud = s.drive > 0.45
    act = s.scene % 4
    chute = loud and s.since < 900 and s.storm > 0.4 and act != 2
    if s.drop:
        st["open"], st["speed"], st["shift"] = 0.0, 0.0, 0.0
    hold = float(np.clip(s.togo / 12, 0.12, 1))         # the road empties before a drop

    # the road
    pace = (0.32 if chute else 0.85 if loud else 0.22) * (0.0 if s.since < 1 else 1.0)
    st["speed"] += (pace - st["speed"]) * (1 - np.exp(-beats / 0.5))
    st["roll"] += st["speed"] * beats
    duty = (0.08 if chute else 0.21 if loud else 0.12) * hold
    phase = (st["road"] * 0.9 - st["roll"] + st["lane"]) % 1.0
    streak = (phase > 1 - duty) * (0.35 + 0.65 * (phase - 1 + duty) / max(duty, 1e-3))
    if chute:
        streak = streak * ~st["front"]
    rgb += (streak * (0.55 if chute else 0.85 if loud else 0.4))[:, None] * col["lime"]

    # the headlamps: low pair on the kick, high pair on the snare, faster and faster until they hit
    for k, (hit, gap) in enumerate(((ear.kick, st["low"]), (ear.snap, st["high"]))):
        if hit and not chute and hold > 0.3 and st["lamps"][k] > 0.55:
            st["lamps"][k] = 0.0
        was = st["lamps"][k]
        st["lamps"][k] = now = min(9.0, was + beats)
        if was < 0.5 <= now:
            st["hit"][k] = 1.0
        else:
            st["hit"][k] *= np.exp(-beats / 0.45)
        half = st["down"] if k == 0 else ~st["down"]
        if now < 0.5:
            nose = (now / 0.5) ** 1.7 * 1.05
            back = nose - st["road"]
            beam = ((back > 0) & (back < 0.42)) * np.clip(1.15 - back / 0.42, 0, 1) * (st["rail"] & half)
            rgb += (beam * (1 if loud else 0.55))[:, None] * col["lamp"]
        if st["hit"][k] > 0.04:
            glare = np.clip(((0.3 + 0.8 * st["hit"][k]) * (1 if loud else 0.55) - gap) / 0.06, 0, 1) * st["hit"][k] ** 0.6
            rgb += (glare * st["front"])[:, None] * col["lamp"]

    if not loud:
        # the knot tumbles on its cord, and the car idles a long way back
        st["knot"] += 0.13 * beats
        swing = 2.6 * np.sin(st["knot"] * 1.9) + 0.5 * np.sin(st["knot"] * 5.3)
        spot = st["hem"] * st["side"] * st["front"]
        size = 0.40 + 0.12 * h.level
        rgb += (st["front"] * np.clip((size - np.abs(spot - swing)) / 0.04, 0, 1))[:, None] * col["chute"]
        cord = st["front"] * (spot * np.sign(swing) > 0) * (np.abs(spot) < abs(swing)) * (st["lane"] < 0.7)
        rgb += (0.38 * cord)[:, None] * col["bone"]
        idle = st["rail"] & st["down"] & (st["road"] < 0.12 + 0.12 * ear.rumble)
        rgb += (0.8 * idle)[:, None] * col["lamp"]

    if chute:
        # the cloth: claps open, then heaves in on every hit and fills again
        st["heave"] = 1.0 if ear.kick or ear.snap else st["heave"] * np.exp(-beats / 0.28)
        st["open"] += (1.0 - st["open"]) * (1 - np.exp(-beats / 0.16))
        if ear.snap:
            st["shift"] += 0.5                          # the stripes jerk round a notch
        reach = 4.1 * st["open"] * (1 - 0.5 * st["heave"] * (s.since > 1))
        wide = 1.0 if act < 3 else 0.66
        turn = (st["hem"] / wide + st["shift"] * (1 if act != 1 else st["side"])) % 2.0
        cloth = np.clip((reach - st["hem"]) / 0.06, 0, 1) * st["front"]
        orange = (turn < 0.92) * (0.78 + 0.22 * st["heave"])
        bone = (turn > 1.24) & (turn < 1.56)
        rgb += (cloth * orange)[:, None] * col["chute"] + (cloth * bone * 0.8)[:, None] * col["bone"]
        rim = np.clip((0.13 - np.abs(reach - st["hem"])) / 0.03, 0, 1) * st["front"]
        rgb += rim[:, None] * col["lamp"]
        if act == 3:                                    # a second chute goes out of the back
            rgb += ((st["hem"] < 4.1 * st["heave"]) * st["back"] * 0.8)[:, None] * col["chute"]
        # the car hangs there, blowing smoke up the rails with the bass
        st["puff"] += (h.level - st["puff"]) * (1 - np.exp(-beats / (0.08 if h.level > st["puff"] else 0.5)))
        smoke = np.clip((0.85 * st["puff"] - st["road"] - 0.25 * st["lane"]) / 0.12, 0, 1) * st["rail"]
        rgb += (smoke * (0.85 - 0.3 * (st["y"] > 0)))[:, None] * col["smoke"]
        nose = 0.22 + 0.1 * st["puff"]
        rgb += (st["rail"] & st["down"] & (np.abs(st["road"] - nose) < 0.07))[:, None] * col["lamp"]
    elif s.since > 1:
        st["open"] = 0.0
    rgb *= s.light
