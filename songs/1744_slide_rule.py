"""A slide rule, as big as the front of the cube. The top rail carries the ivory scale and the bottom one the boxwood, both
ruled in marks nearly half a metre long. Each snare slips the ivory one way, each kick slips the boxwood the other, and
they never quite agree. A thick red hairline rides up and down the two posts and stops on a reading with every bass
note, leaving a dull red trail to show where it's been. When the drums go away the fine ticks can be seen.

When the bass comes back, and at the top of every eight bars, the marks line up. One black beat, and the answer shoots
out of the hairline down every edge of the cube in solid green. Then the sum changes: two hairlines that multiply,
scales up the posts with the hairline along the rails, and scales that change places."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "let it slide", "artist": "Haywyre ", "bpm": 173.97, "seconds": 233}
SWATCHES = {"ivory": "#fff0c8", "boxwood": "#ff9a2e", "red": "#ff0c18", "green": "#00e878"}
READ = (-0.75, 0.35, -0.3, 0.8, 0.55, -0.65, 0.05, -0.8, 0.7, -0.45)
PITCH = 0.90


def setup(cube):
    x, y, z = np.asarray(cube.xyz, np.float32).T
    front = z > 0.93
    return {"hero": Hero("bass", 45, 260), "score": Score(fade=False), "x": x, "y": y, "z": z, "front": front,
            "rail": front & (np.abs(y) > 0.93), "post": front & (np.abs(x) > 0.93) & (np.abs(y) < 1.05),
            "tall": front & (np.abs(x) > 0.93), "flat": front & (np.abs(y) > 0.93) & (np.abs(x) < 1.05),
            "slip": np.zeros(2), "goal": np.zeros(2), "hair": np.zeros(2), "trail": np.zeros(2), "read": np.array([-0.6, 0.5]),
            "notes": 0, "snaps": 0, "answer": 9.0, "beats": 0, "hot": 0.0, "low": 0.0, "slow": 0.0, "wait": 99.0,
            "kick": 0.0, "snare": 0.0, "at": np.zeros(2), "act": 0, "fine": 0.0}


def _log(u):
    """Ticks at 1 to 10, spaced as on a slide rule, over and over. One decade is 1.35 m."""
    u = (u / 1.35) % 1.0
    k = np.round(10.0 ** u)
    return np.abs(u - np.log10(k)) * 1.35 < 0.05 - 0.003 * k


def render(f, rgb):
    q, c = f.state, f.colour
    h = q["hero"]
    s = q["score"].follow(f, h)
    ear = s.ear
    beats = f.dt / s.span
    x, y, z = q["x"], q["y"], q["z"]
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
    if q["wait"] > 24 and f.energy > 0.1 and (back or s.drop or ear.beat and q["beats"] % 32 == 0):
        q["answer"], q["wait"] = 0.0, 0.0
        q["goal"][:] = np.round(q["goal"] / PITCH) * PITCH
        q["at"][:] = (1.2, q["hair"][0]) if q["act"] != 2 else (q["hair"][0], 1.2)
        q["act"] = (q["act"] + 1) % 4
    act, answer = q["act"], q["answer"]

    # --- the slips: ivory on the snare, boxwood on the kick, quick and then still
    if ear.snap:
        q["snaps"] += 1
        q["snare"] = 1.0
        q["goal"][0] += 0.45
    if ear.kick:
        q["kick"] = 1.0
        q["goal"][1] -= 0.45
    q["kick"] *= np.exp(-beats / 0.8)
    q["snare"] *= np.exp(-beats / 0.8)
    q["goal"] += np.array([0.05, -0.05]) * beats * s.drive
    q["slip"] += (q["goal"] - q["slip"]) * (1 - np.exp(-beats / 0.22))
    # --- the hairline: a new reading for each bass note
    if h.note:
        q["notes"] += 1
        q["read"][0] = READ[q["notes"] % 10]
        q["read"][1] = -q["read"][0]
        q["hot"] = 1.0
    q["hot"] *= np.exp(-beats / 1.0)
    q["hair"] += (q["read"] - q["hair"]) * (1 - np.exp(-beats / 0.35))
    q["trail"] += (q["read"] - q["trail"]) * (1 - np.exp(-beats / 3.0))

    # --- the answer
    if answer < 1:
        return
    if answer < 5.5:
        far = np.minimum(np.abs(x - q["at"][0]), np.abs(x + q["at"][0]) if act != 3 else 9.0) + np.abs(y - q["at"][1]) + np.abs(z - 1.2)
        reach = 3.4 * (answer - 1)
        going = np.where(far < reach, 0.45, 0.0) + 0.75 * ((far < reach) & (far > reach - 1.3))
        going = np.maximum(going, 0.9 * q["front"] * (far < reach))
        fade = float(np.clip((5.5 - answer) / 1.0, 0, 1))
        rgb += (np.minimum(going, 1.0) * fade * alive)[:, None] * c["green"]
        return

    # --- the scales. The rails carry them, or the posts do in the third sum
    calm = s.calm > 8
    q["fine"] += (calm - q["fine"]) * (1 - np.exp(-beats / 1.0))
    turned = act == 2
    along, across = (y, -x) if turned else (x, y)
    where = q["tall"] if turned else q["rail"]
    top = across > 0
    if act == 3:
        top = ~top  # they've changed places
    u = np.where(top, along - q["slip"][0], along - q["slip"][1])
    if q["fine"] > 0.5:
        marks = _log(u)
        level = 0.75 + 0.25 * np.where(top, q["snare"], q["kick"])
    else:
        jump = np.where(top, q["snare"], q["kick"])
        marks = np.abs((u / PITCH) % 1.0 - 0.5) < 0.27 + 0.05 * jump
        level = 0.62 + 0.38 * jump
    glow = where * marks * level * alive
    rgb += (glow * top)[:, None] * c["ivory"] + (glow * ~top)[:, None] * c["boxwood"]

    # --- the hairline, as thick as an arm, with its dull trail, on whichever pair of edges is free
    free = q["flat"] if turned else q["post"]
    travel = x if turned else y
    second = act == 1 or act == 3  # two readings, one the mirror of the other
    left = (y > 0) if turned else (x < 0)
    hair = np.where(left & second, q["hair"][1], q["hair"][0])
    trail = np.where(left & second, q["trail"][1], q["trail"][0])
    wide = 0.21 + 0.08 * q["hot"]
    bar = free & (np.abs(travel - hair) < wide)
    between = free & ~bar & (travel > np.minimum(hair, trail) - 0.55) & (travel < np.maximum(hair, trail) + 0.55)
    gap = free & ~bar & (np.abs(travel - hair) < wide + 0.07)
    rgb += ((between & ~gap) * 0.24 * alive)[:, None] * c["red"]
    rgb += (bar * alive * (0.8 + 0.2 * h.level))[:, None] * c["red"]
    np.clip(rgb, 0, 1, out=rgb)
