"""A slide rule. Two scales lie against each other along every edge, ivory on the inside and boxwood on the outside, ruled
the way real ones are: wide apart at 1 and crowding up towards 10. Each snare slips the ivory one way, each kick
slips the boxwood the other, the bass leans on both, and they never quite agree. A red hairline glides over the
front and stops on a reading with every bass note. When the bass comes back, and at the top of every eight bars, the
ticks meet: the marks go even, and the answer shoots out of the hairline down every edge. Then the sum changes:
plain rulers running past each other in twos, two hairlines multiplying, big blocks swapping places."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "let it slide", "artist": "Haywyre ", "bpm": 173.97, "seconds": 233}
SWATCHES = {"ivory": "#fff0c8", "boxwood": "#ff9a2e", "red": "#ff0c18", "green": "#00c070"}


def setup(cube):
    p = np.asarray(cube.xyz, np.float32)
    x, y, z = p.T
    axis = np.abs(p).argmin(axis=1)
    n = np.arange(cube.n)
    across = np.where(axis == 1, 0, 1)
    return {"hero": Hero("bass", 45, 260), "score": Score(fade=False), "at": Place(cube), "x": x, "y": y, "z": z,
            "along": p[n, axis] + 1.35, "outer": np.abs(p[n, across]) > 1.17, "axis": axis,
            "front": z > 0.9, "scale": (z > 0.9) & (axis == 0),
            "slip": np.zeros(2), "goal": np.zeros(2), "hair": np.zeros(2), "read": np.array([-0.6, 0.5]), "notes": 0,
            "snaps": 0, "answer": 9.0, "beats": 0, "hot": 0.0, "low": 0.0, "slow": 0.0, "wait": 99.0, "kick": 0.0, "snare": 0.0,
            "at_x": 0.0, "at_y": 0.0, "run": 0.0}


READ = (-0.95, 0.35, -0.3, 1.0, 0.65, -0.65, 0.05, -1.1, 0.85, -0.45)


def _log(u, width):
    """Ticks at 1 to 10, spaced as on a slide rule, over and over. One decade is 1.35 m."""
    u = (u / 1.35) % 1.0
    k = np.round(10.0 ** u)
    gap = np.abs(u - np.log10(k)) * 1.35
    return np.clip((width * (1.25 - 0.07 * k) - gap) / 0.012, 0, 1)


def _even(u, step, width):
    return np.clip((width - np.abs((u + step / 2) % step - step / 2)) / 0.012, 0, 1)


def render(f, rgb):
    q, c = f.state, f.colour
    h = q["hero"]
    s = q["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    x, y, z, along, outer = q["x"], q["y"], q["z"], q["along"], q["outer"]
    if f.discontinuity:
        q.update(answer=9.0, wait=99.0, low=0.0, slow=0.0)
    alive = min(1.0, 5 * f.energy)
    q["answer"] += beats
    q["wait"] += beats
    if ear.beat:
        q["beats"] += 1
    # bass coming back after going missing is the sum working out
    q["low"] += (ear.rumble - q["low"]) * (1 - np.exp(-beats / 1.0))
    q["slow"] += (ear.rumble - q["slow"]) * (1 - np.exp(-beats / 12.0))
    back = q["low"] > 0.45 and q["low"] > 1.5 * q["slow"]
    if q["wait"] > 24 and (back or s.drop or ear.beat and q["beats"] % 32 == 0):
        q["answer"], q["wait"] = 0.0, 0.0
        q["goal"][:] = np.round(q["goal"] / 1.35) * 1.35  # the two ones line up
        q["at_x"], q["at_y"] = q["hair"]
    met = float(np.clip((4.5 - q["answer"]) / 0.5, 0, 1))
    act = q["beats"] // 32 % 4
    # --- the slips: ivory on the snare, boxwood on the kick, quick and then still
    if ear.snap:
        q["snaps"] += 1
        q["snare"] = 1.0
        if met == 0:
            q["goal"][0] += 0.34 if q["snaps"] % 3 else -0.52
    if ear.kick:
        q["kick"] = 1.0
        if met == 0:
            q["goal"][1] -= 0.27 if q["snaps"] % 4 < 2 else -0.41
    q["kick"] *= np.exp(-beats / 0.8)
    q["snare"] *= np.exp(-beats / 0.8)
    q["slip"] += (q["goal"] - q["slip"]) * (1 - np.exp(-beats / 0.22))
    q["run"] += beats * (0.10 + 0.12 * s.drive) * (0.3 if act != 1 else 1.0)
    # --- the hairline: a new reading for each bass note
    if h.note:
        q["notes"] += 1
        q["read"][0] = READ[q["notes"] % 10]
        if q["notes"] % 2:
            q["read"][1] = READ[(3 * q["notes"] + 4) % 10]
        q["hot"] = 1.0
    q["hot"] *= np.exp(-beats / 1.0)
    q["hair"] += (q["read"] - q["hair"]) * (1 - np.exp(-beats / 0.45))

    lean = 0.10 * (h.pitch - 0.4) * (1 - met)
    ua = along - q["slip"][0] - q["run"] * (1 - met) - lean
    ub = along - q["slip"][1] + q["run"] * (1 - met) + lean
    u = np.where(outer, ub, ua)
    # the cursor is a glass: ticks swell under it, more on each bass note, and every tick jumps with its drum
    glass = np.clip(1.3 - np.abs(x - q["hair"][0]) / 0.5, 0, 1) * q["front"]
    wide = np.where(outer, q["kick"], q["snare"]) * 0.03 + 0.03 * glass * q["hot"]
    if met > 0:
        marks = _even(along, 0.27, 0.055 + 0.03 * q["kick"])
    elif act == 1:
        marks = _even(u, 0.36, 0.075 + wide)
    elif act == 3:
        marks = _even(u, 0.90, 0.20 + 2 * wide)
    else:
        marks = _log(u, 0.05 + 0.7 * wide)
    # the scales themselves, on the two front rails: solid, with the ticks cut out in black
    solid = q["scale"] & (np.abs(x) < 1.3) if act != 3 and met == 0 else np.zeros(1, bool)
    body = np.where(solid & ~outer, 1 - marks, marks)
    hit = np.where(outer, 0.30 + 0.70 * q["kick"], 0.30 + 0.70 * q["snare"])
    # with the drums away only the front keeps counting
    room = np.where(q["front"], 1.0, 0.12 + 0.88 * s.drive)
    glow = body * np.maximum(np.maximum(hit, 0.95 * met), glass * (0.4 + 0.6 * q["hot"])) * room * alive * (0.45 + 0.55 * s.drive)
    ivory = glow * ~outer
    rgb += ivory[:, None] * c["ivory"]
    rgb += (glow * outer)[:, None] * (c["boxwood"] * (1 - met) + c["ivory"] * met)

    # --- the answer runs out from the hairline along every edge, green for right
    if q["answer"] < 5:
        gone = np.abs(x - q["at_x"]) + np.abs(y - q["at_y"]) * 0.8 + np.abs(z - 1.2)
        reach = 1.7 * (q["answer"] % 2.0) + 0.05
        front = np.clip(1.3 - np.abs(gone - reach) / 0.32, 0, 1) * met
        ahead = gone > reach if q["answer"] < 2 else np.zeros(1, bool)
        rgb *= np.where(ahead, 0.25, 1.0)[:, None]
        rgb += (front * alive)[:, None] * c["green"]

    # --- the hairline last, in its own black window so it's never lost
    both = act != 1 or met > 0
    for k, place in enumerate((x, y)):
        if k and not both:
            break
        gap = np.abs(place - q["hair"][k])
        rgb *= np.clip((gap - 0.19) / 0.02, 0, 1)[:, None]
        line = np.clip((0.08 + 0.06 * q["hot"] - gap) / 0.015, 0, 1)
        rgb += (line * alive * (0.75 + 0.25 * h.level))[:, None] * c["red"]
    np.clip(rgb, 0, 1, out=rgb)
