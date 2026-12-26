"""A doorway that has to make room for her. The two front posts are straight walnut door posts, and a slow
double curve in plum with a gold outline comes through sideways, left, right, swaying on the soul loop. The
wood bows politely out of the way each time and springs back when she's gone. A small tan dot runs along the
top holding the door. The first chorus has her stop dead in the gap, look back and swing once: from then on
both posts stay bent. She keeps coming through, later with a second one the other way, and by the end
the dot is still holding a door that nobody's coming back through.
"""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Ms. Fat Booty", "artist": "Mos Def", "bpm": 90.46, "seconds": 222}
SWATCHES = {"walnut": "#7a2f0c", "grain": "#c8641e", "plum": "#7a0c66", "gold": "#ffb52e", "tan": "#ffd9a0",
            "brass": "#ff7a1a"}


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    post = ((at.post | at.corner) & (np.abs(x) > 0.7)).astype(np.float32)
    lines = 0.55 + 0.45 * np.sin(7 * y + 2.5 * np.sin(3.1 * y + 9 * at.lane) + 20 * at.lane)  # the wood's grain
    # her outline: shoulders, waist, hips, and in again. Half her width at each height
    shape = 0.36 + 0.17 * np.cos(TAU * (y + 0.42) / 1.35) - 0.07 * y
    return {"hero": Hero("voice", 330, 1000), "score": Score(fade=False), "x": x, "y": y, "z": z,
            "post": post * np.where(z > 0.6, 1.0, 0.0), "far": post * (z < -0.6), "lines": lines.astype(np.float32),
            "shape": shape.astype(np.float32), "bulge": np.exp(-np.square((y + 0.35) / 0.42)).astype(np.float32),
            "top": ((y > 0.7) & (z > 0.6)).astype(np.float32), "low": ((y < -0.8) & (z > 0.6)).astype(np.float32),
            "depth": np.where(z > 0.6, 1.0, np.where(z < -0.6, 0.0, 0.5)).astype(np.float32),
            "walk": 0.0, "bow": np.zeros(2), "push": np.zeros(2), "stay": 0.0, "hip": 0.0, "dot": 0.9,
            "swing": 9.0, "knock": 0.0, "sing": 0.0}


def render(f, rgb):
    q, c, dt = f.state, f.colour, f.dt
    h = q["hero"]
    s = q["score"].follow(f, h)
    ear, x, y = s.ear, q["x"], q["y"]
    beats = dt / s.span
    if f.discontinuity:
        q.update(stay=0.0, swing=9.0, hip=0.0, knock=0.0, sing=0.0)
        q["bow"][:], q["push"][:] = 0, 0
    alive = min(1.0, 3 * f.energy)
    if s.drop:
        q["swing"], q["walk"] = 0.0, 0.0
        q["stay"] = min(1.0, q["stay"] + 0.6)  # the posts never quite go straight again
    q["swing"] += beats
    if ear.kick or ear.beat:
        q["knock"] = 1.0
    q["knock"] *= np.exp(-beats / 0.35)
    q["sing"] += (h.level - q["sing"]) * (1 - np.exp(-dt / 0.06))
    storm, drive = s.storm, s.drive

    # --- where she is. She crosses in four beats, waits outside for a moment, and comes back
    still = q["swing"] < 4
    if not still:
        q["walk"] = (q["walk"] + beats / 8) % 1.0
    q["hip"] += beats * 0.5
    sway = 0.13 * np.sin(TAU * q["hip"])
    if still:  # stops dead in the gap, looks back, and swings once from post to post
        t = q["swing"]
        middle = 0.0 if t < 1 else 0.95 * np.sin(TAU * (t - 1) / 3)
        size = 1.25
    else:
        middle = 1.35 * np.sin(TAU * q["walk"])
        size = 1.0 + 0.12 * storm + 0.08 * ear.rumble

    def body(at_x, lean, grow):
        curve = at_x + lean * np.sin(2.6 * y + 0.6)
        off = np.abs(x - curve) - q["shape"] * grow
        return np.clip(0.5 - off * 14, 0, 1), np.clip(1.5 - np.abs(off) * 13, 0, 1)

    # --- the wood makes way: each post is shoved by her hips and springs back
    for k, side in enumerate((-1, 1)):
        near = max(0.0, 1 - abs(middle - side) / 0.75)
        pull = 60 * (max(near, 0.55 * q["stay"]) - q["bow"][k]) - 7 * q["push"][k]
        q["push"][k] += pull * min(dt, 0.04)
        q["bow"][k] = np.clip(q["bow"][k] + q["push"][k] * min(dt, 0.04), -0.4, 1.3)
    bow = np.where(x < 0, q["bow"][0], q["bow"][1])
    # bent wood slides off the post at hip height and shows up along the rails beside it
    gone = np.clip((q["bulge"] - 1.02 + 0.8 * np.maximum(bow, 0)) * 8, 0, 1)
    wood = q["post"] * (1 - gone) * np.clip(1.7 * q["lines"] - 0.62, 0, 1) * (0.8 + 0.2 * storm)
    rgb += c["walnut"] * (wood * alive * (0.85 + 0.35 * q["knock"]))[:, None]
    rgb += c["grain"] * (wood * (q["lines"] > 0.72) * alive * (0.45 + 0.55 * q["knock"] * drive))[:, None]
    lip = q["post"] * np.clip(1 - np.abs(q["bulge"] - 1.02 + 0.8 * np.maximum(bow, 0)) * 7, 0, 1) * (bow > 0.08)
    rgb += c["brass"] * (lip * alive * 0.9)[:, None]
    # the doorstep takes the kick: a warm bar spreading from the middle of the bottom rail
    step = q["low"] * np.clip((0.15 + 0.85 * q["knock"] - np.abs(x)) * 9, 0, 1)
    rgb += c["brass"] * (step * q["knock"] * drive * alive * 0.75)[:, None]

    # --- her
    fill, edge = body(middle, sway, size)
    if storm > 0.4 and s.drops >= 2 and s.scene % 2 == 1 and not still:  # a second one, coming the other way
        fill2, edge2 = body(-middle, -sway, 0.85)
        edge = np.maximum(edge * (1 - fill2), edge2)
        fill = np.maximum(fill, fill2)
    there = alive * q["depth"]
    rgb *= 1 - (0.92 * np.maximum(fill, edge) * q["depth"])[:, None]
    rgb += c["plum"] * (fill * there * (0.65 + 0.55 * q["sing"] + 0.15 * storm))[:, None]
    rgb += c["gold"] * (edge * there * (0.55 + 0.55 * q["sing"] + 0.2 * (still and 1)))[:, None]
    # the snare: a gold belt snaps along her waist and out over both far posts
    belt = np.clip(1.5 - np.abs(y - 0.25) * 9, 0, 1) * (q["post"] + 0.6 * q["far"])
    rgb += c["gold"] * (belt * ear.crack * drive * alive * 0.9)[:, None]

    # --- the tan dot, holding the door open for whoever's next
    goal = -0.92 if middle > 0.2 else 0.92 if middle < -0.2 else q["dot"]
    q["dot"] += (goal - q["dot"]) * (1 - np.exp(-beats / 0.45))
    dot = q["top"] * np.clip(1.7 - np.abs(x - q["dot"]) * 9, 0, 1)
    rgb *= 1 - 0.9 * np.clip(dot, 0, 1)[:, None]
    rgb += c["tan"] * (dot * alive * (0.8 + 0.35 * q["knock"]))[:, None]
    # the build narrows to a crack of light in the door before she turns up
    if s.togo < 8 and storm < 0.6:
        rgb *= 0.25 + 0.75 * s.togo / 8
    rgb *= s.light
