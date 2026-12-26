"""Two breakwaters round a small boat. Outside, steel-grey swell rolls in from behind and climbs the posts, throwing
cold spray off its crests. Inside, two arms of dusky rose stone reach from the back corners along the ground and
nearly touch in front, and one honey lamp rocks in the gap, nodding on every note of the tune. At a drop the biggest
sea of the night goes up the full height of the posts, the arms close, and the lamp only nods. The second chorus
sends the swell circling the harbour, the third lifts the lamp to the masthead with arms of its own up there."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "In My Arms", "artist": "Mylo", "bpm": 120.0, "seconds": 226}
SWATCHES = {"steel": "#5C7C98", "deep": "#12283E", "spray": "#CFEFFF", "rose": "#D8506A", "honey": "#FFA21A"}

DROPS = 32


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    # How far along an arm each light is: 0 in its back corner, 1 at the front corner, 2 where the two would touch.
    # The gap is at the front right corner, the one nearest the dancers, so one arm is x-, z- ... and one is z-, x+.
    # Arm A leaves the back left corner by the left side and the front. Arm B leaves it by the back and the right.
    front, right = z > 0.7, x > 0.7
    left, back = x < -0.7, z < -0.7
    a = np.where(front, 1 + (x + 1) / 2, np.where(left, (z + 1) / 2, 9.0))
    b = np.where(right, 1 + (z + 1) / 2, np.where(back, (x + 1) / 2, 9.0))
    # distance from the front right corner along the ground, signed: minus on the front, plus on the right
    gap = np.where(front & (x < 0.7), -(1 - x) / 2, np.where(right & (z < 0.7), (1 - z) / 2, (x - z) / 2 * 0.5))
    gap = np.where(front | right, gap, 9.0).astype(np.float32)
    posts = (np.abs(x) > 0.7) & (np.abs(z) > 0.7)
    # the truss is thick, so across it a drop shows on whichever tube is nearest
    squash = np.array([0.35, 1.0, 0.35], np.float32)
    flat = cube.xyz.astype(np.float32) * squash
    arms = np.minimum(a, b)
    block = np.where(arms * 6 % 1 < 0.50, 1.0, 0.0).astype(np.float32)   # laid in big square stones
    rng = cube.rng
    return {"hero": Hero("lead", 330, 1250), "score": Score(), "x": x, "y": y, "z": z, "xyz": cube.xyz.astype(np.float32),
            "a": np.minimum(a, b).astype(np.float32), "gap": gap, "low": y < -0.7, "high": y > 0.7,
            "sea": posts & ~(right & front), "mast": posts & right & front,
            "lag": ((x + z) / 2 + 1).astype(np.float32),      # 0 at the far corner, 2 at the near one
            "round": (np.arctan2(z, x) / (2 * np.pi) % 1).astype(np.float32),
            "grain": at.grain, "rng": rng, "swell": 0.0, "surge": 0.0, "reach": 1.35, "nod": 0.0, "nodv": 0.0,
            "ripple": 9.0, "lit": 0.4, "drift": 0.0, "crest": 0.0, "hoist": 0.0, "near": 1,
            "flat": flat, "flat2": np.square(flat).sum(axis=1), "squash": squash, "weave": ((9 * y + 5 * (x + z) / 2 + 5) / (2 * np.pi)).astype(np.float32), "block": block,
            "p": np.zeros((DROPS, 3), np.float32), "v": np.zeros((DROPS, 3), np.float32), "life": np.zeros(DROPS, np.float32),
            "next": 0, "corner": cube.corner_xyz[[0, 1, 4]].astype(np.float32)}


def splash(s, count, height, power):
    """Throw drops of spray from the top of the water on the three outer posts."""
    rng = s["rng"]
    i = (s["next"] + np.arange(count)) % DROPS
    s["next"] = (s["next"] + count) % DROPS
    post = s["corner"][rng.integers(0, 3, count)]
    s["p"][i] = np.column_stack((post[:, 0], np.full(count, height * 1.3), post[:, 2]))
    # it flies along a rail, towards one of the neighbouring posts
    along = rng.random(count) < 0.5
    speed = power * (0.35 + rng.random(count))
    s["v"][i, 0] = np.where(along, -np.sign(post[:, 0]) * speed, 0)
    s["v"][i, 2] = np.where(along, 0, -np.sign(post[:, 2]) * speed)
    s["v"][i, 1] = 0.25 * power * rng.random(count)
    s["life"][i] = 1.0


def render(f, rgb):
    s, c = f.state, f.colour
    h = s["hero"]
    t = s["score"].follow(f, h)
    ear, beats, y = t.ear, f.dt / t.span, s["y"]
    if f.discontinuity:
        s["life"][:] = 0
        s.update(surge=0.0, ripple=9.0, nod=0.0, nodv=0.0)
    act = (t.drops - 1) % 3 if t.drops else 0
    chorus = t.storm > 0.6

    s["swell"], s["reach"], s["hoist"] = float(s["swell"]), float(s["reach"]), float(s["hoist"])
    # --- the swell: one long wave every four beats, higher when the song is
    was = s["swell"]
    s["swell"] += beats / 4
    if t.drop:
        s["surge"] = 1.0
        s["swell"] = was = np.floor(was) + 0.25
        splash(s, 32, 0.95, 1.5)
    s["surge"] = float(s["surge"] * np.exp(-beats / 5))
    lag = s["round"] if act == 1 and chorus else 0.16 * s["lag"]
    wave = 0.5 + 0.5 * np.sin(2 * np.pi * (s["swell"] - lag))
    wave = wave * wave * (3 - 2 * wave)
    size = float(0.20 + 0.52 * t.drive * (0.55 + 0.45 * t.storm))
    level = -0.95 + 1.9 * np.maximum(wave * size, s["surge"] ** 0.5 * 1.0)
    # crests break when a wave tops out
    if np.floor(was - 0.27) != np.floor(s["swell"] - 0.27) and t.drive > 0.4:
        splash(s, 8 + int(8 * t.storm), min(0.95, -0.95 + 1.9 * size), 1.0)
    water = s["sea"] * np.clip((level - y) / 0.03 + 0.5, 0, 1)
    crest = s["sea"] * np.clip((0.09 - np.abs(level - y)) / 0.03, 0, 1)
    streak = 0.45 + 0.55 * ((s["weave"] - 2 * s["swell"]) % 1 < 0.5)
    rgb += (water * streak * (0.35 + 0.35 * t.drive))[:, None] * c["steel"]
    rgb += (crest * (0.35 + 0.5 * t.drive))[:, None] * c["spray"]

    # --- the spray
    s["life"] = np.maximum(0, s["life"] - beats / 2.2)
    s["v"][:, 1] -= 1.1 * beats
    s["p"] += s["v"] * beats
    alive = np.flatnonzero((s["life"] > 0) & (s["p"][:, 1] > -1.35))
    if len(alive):
        p = s["p"][alive] * s["squash"]
        near = s["flat"] @ (-2 * p.T)
        near += s["flat2"][:, None]
        near += np.square(p).sum(axis=1) + 0.0072 * (1 - s["life"][alive])   # a drop shrinks as it dies
        wet = np.clip(1.6 - near.min(axis=1) / 0.0045, 0, 1)
        rgb += (wet * 0.85)[:, None] * c["spray"]

    # --- the arms. They hold on a breath, and close when the sea is at its worst
    goal = 1.93 if t.since < 16 else 1.72 if chorus else 1.30 + 0.25 * t.drive
    s["reach"] += (goal - s["reach"]) * (1 - np.exp(-beats / (0.35 if t.since < 2 else 3)))
    breath = float(0.02 * np.sin(np.pi * s["swell"]))
    arm = s["a"] <= s["reach"] + breath
    tip = np.clip(1 - (s["reach"] + breath - s["a"]) / 0.22, 0, 1) * arm
    stone = arm * s["block"] * (0.34 + 0.25 * t.storm) + 0.55 * tip
    s["hoist"] += (float(act == 2 and chorus) - s["hoist"]) * (1 - np.exp(-beats / 2))
    rgb += (stone * s["low"])[:, None] * c["rose"]
    if s["hoist"] > 0.02:
        rgb += (stone * s["high"] * s["hoist"])[:, None] * c["rose"]

    rgb *= t.light

    # --- the lamp: a weight on a spring, pushed by each note, first one way and then the other
    if h.note:
        s["near"] = -s["near"]
        s["nodv"] += 0.55 * s["near"]
        s["ripple"] = 0.0
    s["ripple"] += beats
    step = float(min(beats, 0.2))
    s["nodv"] += (-9.0 * s["nod"] - 1.6 * s["nodv"]) * step
    s["nod"] += s["nodv"] * step
    s["lit"] += (max(h.level, float(h.on)) - s["lit"]) * (1 - np.exp(-beats / (0.08 if h.on else 0.8)))
    calm = 0.10 * np.sin(np.pi * s["swell"]) * (1 + (1 - t.drive))
    spot = float(np.clip(s["nod"] + calm, -0.33, 0.33))
    power = float((0.62 + 0.38 * s["lit"]) * t.hero_light)
    d = np.abs(s["gap"] - spot)
    up = s["hoist"]
    glow = np.clip((0.13 - d) / 0.03 + 0.5, 0, 1)
    ring = np.clip(1 - np.abs(np.abs(s["gap"] - spot) - 0.13 - 0.20 * s["ripple"]) / 0.035, 0, 1) * float(np.exp(-s["ripple"] / 0.8))
    here = s["low"] * (1 - up) + s["high"] * up
    lamp = here * (glow + 0.6 * ring * (np.abs(s["gap"]) < 0.55))
    # its light standing in the still water: a short column on the near post, as tall as the note is loud
    tall = float(0.08 + 0.75 * s["lit"] ** 1.5)
    beam = s["mast"] * np.where(up > 0.5, y > 0.95 - tall, y < -0.95 + tall)
    lamp = np.maximum(lamp, 0.8 * beam)
    keep = (1 - 0.9 * np.clip(lamp, 0, 1))[:, None]
    rgb *= keep
    rgb += (lamp * power)[:, None] * c["honey"]
    np.clip(rgb, 0, 1, out=rgb)
