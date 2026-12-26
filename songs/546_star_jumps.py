"""A home workout tape. Two stick figures in headbands, one turquoise and one hot peach, exercise on opposite faces of
the cube: a headband that never moves and four limbs that snap round the frame from an I to an X on the beat. Every
eight bars the instructor calls a new move: jacks, high knees, side bends, squats. The growling bass is the effort: it
stretches and heats the limbs. The drop is the burn: star jumps at double speed, sweat flicked off the wrists along
the rails between them. In the second drop they also reach across and slap hands in the middle. In a breakdown somebody
pauses the tape: the figures hang there twitching while a tracking line crawls up the picture."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
CROWD_TURN = 3  # its best side faces the crowd
SONG = {"title": "80s Fitness", "artist": "KOAN Sound", "bpm": 110.0, "seconds": 271}
SWATCHES = {"turquoise": "#00E0D0", "peach": "#FF6038", "band": "#FF1890", "sweat": "#D8FFFF", "tape": "#A8B0E0"}

# Where hands and feet are in the two halves of each move: left hand, right hand, left foot, right foot.
# Round a face: 0 is the middle of the floor, 1 the bottom corner, 3 the top corner, 4 the middle of the top.
# The left side is minus. A left hand at -5 has gone over the head to the right.
MOVES = np.array([
    [[-3.42, 3.42, -0.22, 0.22], [-2.85, 2.85, -1.05, 1.05]],     # jumping jack, I and X
    [[-1.95, 2.95, -0.25, 1.85], [-2.95, 1.95, -1.85, 0.25]],     # high knees
    [[-4.70, 2.70, -0.75, 0.75], [-2.70, 4.70, -0.75, 0.75]],     # side bends, both hands to one side
    [[-2.95, 2.95, -0.95, 0.95], [-1.85, 1.85, -0.70, 0.70]],     # squats
])


def setup(cube):
    at = Place(cube)
    faces = []
    for side in (1, -1):
        i = np.flatnonzero(at.x * side > 0.7)
        w, y = at.z[i] * -side, at.y[i]        # as seen from outside, so each has its own left and right
        flat = np.abs(y) >= np.abs(w)
        way = np.where(flat, np.where(y < 0, np.abs(w), 3 + (1 - np.abs(w))), 1 + (y + 1))
        faces.append({"i": i, "loop": (way * np.where(w < 0, -1, 1)).astype(np.float32), "y": y.astype(np.float32),
                      "head": flat & (y > 0) & (np.abs(w) < 0.17), "low": y < 0.84,
                      "limbs": MOVES[0, 0].copy()})
    link = np.flatnonzero(np.abs(at.x) < 0.985)
    link = link[(at.y[link] > 0.7)]
    return {"hero": Hero("bass", 60, 420), "score": Score(), "faces": faces, "link": link,
            "lx": at.x[link].astype(np.float32), "lz": (at.z[link] > 0), "grain": at.grain,
            "count": 0.0, "half": 0, "push": 0.0, "flick": 9.0, "line": 0.0, "jolt": 0.0, "slap": 9.0, "rng": cube.rng}


def limbs(loop, places, long):
    """Four hard-ended strokes round the face."""
    out = np.zeros(len(loop), np.float32)
    for at in places:
        d = np.abs((loop - float(at) + 4) % 8 - 4)
        np.maximum(out, np.clip((long - d) / 0.04 + 0.5, 0, 1), out=out)
    return out


def render(f, rgb):
    v, c = f.state, f.colour
    h = v["hero"]
    s = v["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        v.update(flick=9.0, slap=9.0, jolt=0.0)
    paused = s.drive < 0.35 and s.calm > 2
    drop = s.storm > 0.6 and s.drops > 0
    act = (s.drops - 1) % 2 if s.drops else 0

    # --- count the beats out loud
    if ear.beat:
        v["count"] = np.floor(v["count"] + 0.5) + 1
        v["now"] = 0.0
    v["now"] = v.get("now", 0.0) + beats
    if s.drop:
        v["count"] = 1.0
    pace = 2 if drop else 1
    tick = int(v["count"]) * pace + (1 if drop and 0.47 < v["now"] < 1.2 else 0)
    if not drop and s.opened < 24 and s.togo > 32:
        tick //= 2                                       # warming up, at half speed
    new = tick != v["half"]
    v["half"] = tick
    out = tick % 2 == (0 if drop else 1)                 # out in the X. In the drop that's on the beat
    if drop:
        move = 0 if s.scene % 2 == 0 else 3 if act else 1
    else:
        move = (s.opened // 32) % 4
    if new and out and drop:
        v["flick"] = 0.0
    if ear.beat and drop and act and int(v["count"]) % 4 == 0:
        v["slap"] = 0.0
    v["flick"] += beats
    v["slap"] += beats
    v["push"] = float(1.0 if h.note else v["push"] * np.exp(-beats / 0.4))
    effort = float(max(0.75 * h.level, v["push"]))
    long = 0.30 + 0.16 * effort + (0.16 if drop else 0.0)
    if paused:
        v["line"] = (v["line"] + beats / 8) % 1
        if v["rng"].random() < beats * 1.5:
            v["jolt"] = float(v["rng"].normal() * 0.10)

    pair = [c["turquoise"], c["peach"]]
    if drop and act and s.scene % 2:
        pair.reverse()                                   # they swap places
    both = s.opened >= 16 or s.drops > 0 or s.togo < 40
    for k, one in enumerate(v["faces"]):
        if k and not both:
            break
        # the second figure mirrors the first, and in the side bends goes the other way
        half = int(out)
        if k and move in (1, 2):
            half = 1 - half
        if not paused:
            one["limbs"] += (MOVES[move, half] - one["limbs"]) * (1 - np.exp(-beats / 0.07))
        loop = one["loop"]
        if paused:
            tear = np.abs(one["y"] - (2.2 * v["line"] - 1.1)) < 0.22
            loop = loop + np.where(tear, 0.35, 0.0).astype(np.float32) + v["jolt"]
            line = tear * (v["grain"][one["i"]] > 0.62 + 0.1 * np.sin(9 * v["line"]))
            rgb[one["i"]] += (0.45 * line)[:, None] * c["tape"]
        body = limbs(loop, one["limbs"], long)
        shine = (0.26 if paused else 0.52 + 0.48 * effort)
        rgb[one["i"]] += (body * shine)[:, None] * pair[k]
        band = one["head"] * (0.5 if paused else 1.0)
        rgb[one["i"]] = rgb[one["i"]] * (1 - one["head"])[:, None] + band[:, None] * c["band"]

    # --- sweat: three drops off each wrist, flying along the top rails and slowing down
    edge = np.abs(v["lx"])
    if v["flick"] < 1.0:
        wet = np.zeros(len(edge), np.float32)
        for n, speed in enumerate((0.95, 0.68, 0.42)):
            gone = speed * (1 - np.exp(-3.0 * v["flick"]))
            np.maximum(wet, np.clip((0.045 - np.abs(edge - (0.93 - float(gone)))) / 0.02 + 0.5, 0, 1), out=wet)
        rgb[v["link"]] += (wet * float((1 - v["flick"]) ** 0.7))[:, None] * c["sweat"]
    # --- the slap: an arm from each side, meeting in the middle
    if v["slap"] < 1.3:
        t = v["slap"]
        reach = min(1.0, t / 0.22) if t < 0.7 else max(0.0, (1.3 - t) / 0.6)
        arm = (edge > 1 - reach).astype(np.float32)
        for side, tone in ((1, pair[0]), (-1, pair[1])):
            rgb[v["link"]] += (arm * (v["lx"] * side > 0) * v["lz"] * 0.9)[:, None] * tone
        clap = (edge < 0.14) * v["lz"] * float(np.exp(-max(0.0, t - 0.2) / 0.25) * (t > 0.18))
        rgb[v["link"]] += clap[:, None] * c["sweat"]
    rgb *= max(s.light, 0.75 * s.hero_light)
    np.clip(rgb, 0, 1, out=rgb)
