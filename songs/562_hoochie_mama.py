"""A pair of giant gold hoop earrings. Two rings hang from the top rail of the front and swing with the hips; where a
ring lies along the frame it lights a long gold arc, and when it slaps a post it throws white glints up and down it.
Fat bass heaves a fuchsia slab up from the floor. The chorus sets the hoops bouncing between floor and roof, out of
step; the next has them crossing over each other, and the one after melts them into one huge hoop that pops on the beat.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Hoochie Mama", "artist": "2 LIVE CREW", "bpm": 131.67, "seconds": 180}
SWATCHES = {"gold": "#ffa310", "deep": "#c44a00", "glint": "#fff3cf", "fuchsia": "#ff0a8c"}
R = 0.60  # the hoop, when half the cube's height is 1


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    front, back = z > 0.72, z < -0.72
    flat = front | back
    # Each face has its own picture of the hoops: along it, and up it
    u = np.where(flat, x, z)
    return {
        "hero": Hero("bass", 40, 200), "score": Score(), "u": u, "y": y, "z": z,
        "front": front.astype(np.float32), "dim": np.where(front, 1.0, np.where(back, 0.0, 0.5)).astype(np.float32),
        "turn": np.where(flat, 1.0, -1.0).astype(np.float32), "post": np.abs(x) > 0.72, "side": np.where(x < 0, 0, 1),
        "beat": 0.0, "swing": 0.0, "last": 0.0, "glint": np.array([9.0, 9.0]), "snap": 0.0, "bass": 0.0,
        "thump": 0.0, "shine": 0.0, "bounce": 0.0,
    }


def ring(u, y, cx, cy, r, thick):
    """Hard-sided hoop, and how far round it each light is."""
    a, b = u - cx, y - cy
    far = np.sqrt(a * a + b * b)
    on = np.clip((thick - np.abs(far - r)) * 28, 0, 1)
    return on, a / np.maximum(far, 0.05), b / np.maximum(far, 0.05)


def render(f, rgb):
    m, c = f.state, f.colour
    h = m["hero"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        m.update(beat=0.0, swing=0.0, last=0.0, glint=np.array([9.0, 9.0]), snap=0.0, bass=0.0, thump=0.0, bounce=0.0)
    alive = min(1.0, 3 * f.energy)
    busy = s.drive * alive
    chorus = s.storm > 0.7 and s.drops > 0
    kind = (s.drops - 1 + int(s.scene)) % 3 if chorus else -1
    still = np.clip((s.togo - 0.5) / 4, 0, 1) if s.togo < 5 else 1.0  # everything hangs still just before the chorus

    # --- the hips: one swing each way every two beats, kept in step by the beat
    m["beat"] += beats
    if ear.beat:
        m["beat"] += (round(m["beat"]) - m["beat"]) * 0.5
        m["thump"] = 1.0
    if ear.kick:
        m["thump"] = 1.0
    m["thump"] *= np.exp(-beats / 0.4)
    m["snap"] = 1.0 if ear.snap else m["snap"] * np.exp(-beats / 0.4)
    m["bass"] += (h.level * h.on - m["bass"]) * (1 - np.exp(-f.dt / (0.03 if h.on else 0.12)))
    m["shine"] += beats / 4
    wave = np.sin(np.pi * m["beat"] / 2)
    swing = np.sign(wave) * abs(wave) ** 0.7 * (0.10 + 0.18 * busy) * still
    m["glint"] += beats
    for i, way in enumerate((-1, 1)):  # a slap: the hoop has just reached the post on its own side
        if way * swing > 0.17 >= way * m["last"]:
            m["glint"][i] = 0.0
    m["last"] = swing

    # --- where the hoops are
    u, y, turn = m["u"], m["y"], m["turn"]
    thick = (0.115 if chorus else 0.08) + 0.05 * m["thump"] * busy
    hang = 1 - R - 0.05
    if kind == 2:  # one huge hoop, popping from the middles of the rails out to the corners
        pop = (m["beat"] % 1.0) ** 0.6
        hoops = [(0.0, 0.0, 0.92 + 0.46 * pop, 0.12), (0.0, 0.0, 1.38 - 0.46 * pop, 0.05)]
    elif kind == 0:  # bouncing off the floor, out of step
        m["bounce"] += beats / 2
        up = [abs(np.sin(np.pi * (m["bounce"] + k))) ** 0.8 for k in (0.0, 0.5)]
        hoops = [(-0.42 + 0.3 * swing, hang * (2 * up[0] - 1), R, thick), (0.42 + 0.3 * swing, hang * (2 * up[1] - 1), R, thick)]
    elif kind == 1:  # crossing over each other from post to post
        over = np.cos(np.pi * m["beat"] / 4)
        dip = 0.35 * np.sin(np.pi * m["beat"])
        hoops = [(-0.44 * over, hang * np.cos(np.pi * m["beat"] / 4) , R, thick), (0.44 * over, -hang * np.cos(np.pi * m["beat"] / 4) + 0.2 * dip, R, thick)]
    else:
        drop = 0.16 * m["thump"] * busy
        hoops = [(-0.36 + swing, hang - drop, R, thick), (0.36 + swing, hang - drop, R, thick)]

    # --- the bass: a fuchsia slab heaved up the front posts, with a hard bright top
    low = m["bass"] * busy * (1.0 if chorus else 0.6)
    depth = -1.02 + low * (1.25 if chorus else 0.75)
    pool = (y < depth) * (y > depth - (0.95 if chorus else 0.42)) * m["front"]  # a fat slab, not a flood: it leaves the floor on the big notes
    top = np.clip(1 - np.abs(y - depth) / 0.07, 0, 1) * m["front"]
    rgb += c["fuchsia"] * (pool * (0.35 + (0.65 if chorus else 0.4) * low) + top * low)[:, None] * alive
    if chorus:  # and it hits the roof on the claps
        rgb += c["fuchsia"] * ((y > 0.8) * (m["z"] < 0.72) * (m["z"] > 1 - 1.8 * m["snap"]) * m["snap"] * 0.8 * busy)[:, None]

    # --- the glints: sparks running both ways along a slapped post
    for i in (0, 1):
        t = m["glint"][i]
        if t < 1.2 and kind != 2:
            spark = np.clip(1 - np.abs(np.abs(y - hang) - 1.5 * t) / 0.13, 0, 1) * m["post"] * (m["side"] == i)
            rgb += c["glint"] * (spark * m["front"] * (1 - t / 1.2) * alive)[:, None]

    rgb *= s.light
    # --- the hoops, on top of everything
    gold = (0.8 + 0.3 * m["thump"] if chorus else 0.5 + 0.2 * busy + 0.12 * m["thump"]) * (0.35 + 0.65 * still) * alive * s.hero_light
    ca, sa = np.cos(2 * np.pi * m["shine"]), np.sin(2 * np.pi * m["shine"])
    for i, (cx, cy, r, w) in enumerate(hoops):
        on, a, b = ring(u, y, cx * turn, cy, r, w)
        gleam = np.clip((a * ca + b * sa * (1 - 2 * i) - 0.55) * 3, 0, 1)  # light sliding round the metal
        flash = np.clip(gleam + 0.4 * m["snap"] * busy, 0, 1)[:, None]
        metal = c["deep"] + (c["gold"] - c["deep"]) * np.clip(0.6 + 0.5 * b, 0, 1)[:, None]
        rgb *= (1 - 0.85 * on * min(1.0, gold))[:, None]
        rgb += (metal * (1 - flash) + c["glint"] * flash) * (on * m["dim"] * gold)[:, None]
