"""All day, all night, on two ends of one rope. The rope runs up one post, over the top of the cube and down another.
A fat yellow sun tries to set down its side and a hollow blue moon on the other end yanks it back up. The knots on
the rope show it running, each word gives it a tug, and stars come out whenever the sun is low. At the drop the rope
jams: both hang level and shake, hot pink, on a rope that hums between them. Later in the drop it lets go and they
seesaw, then whirl round the cube like a bolas. In the second drop the rope is wound all the
way in, moon over sun on one corner, an eclipse with its light running out along the frame. The third is a tug of war.
While the drums play neither can sit still: each kick throws long rays off the sun right across the cube, each snare
throws cold ones back off the moon, and the bass runs a knotted pink rope round the floor, longer the louder it is.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, inside, skin

API = 1
SONG = {"title": "Loca People (original mix)", "artist": "Sak Noel", "bpm": 128.0, "seconds": 340}
SWATCHES = {"sun": "#ffc400", "moon": "#1450ff", "pink": "#ff1478", "ember": "#ff4600"}
EDGE = 2.6
# The sun's post, the corners the rope goes over, and the moon's post, as (x, z)
RIGS = [((-1, 1), (1, 1)), ((1, -1), (1, 1)), ((-1, 1), (1, 1), (1, -1))]


def rig(p, at, posts):
    """How far along the rope every light is, in metres from the foot of the sun's post, and a thin strand of it."""
    x, y, z = p.T
    along, strand = np.full(len(p), 99.0, np.float32), np.zeros(len(p), bool)

    def lay(where, how):
        along[where] = how[where]
        best = max(np.unique(at.run[where & ~at.corner]), key=lambda k: float(np.abs(p[at.run == k]).mean(axis=0).sum()))
        strand[at.run == best] = True

    for k, (a, b) in enumerate(zip(posts, posts[1:])):
        axis, side = (x, z) if a[0] != b[0] else (z, x)
        go = b[0] - a[0] if a[0] != b[0] else b[1] - a[1]
        keep = a[1] if a[0] != b[0] else a[0]
        lay((y > 1.05) & (side * keep > 1.05), EDGE * (k + 1) + EDGE / 2 + axis * np.sign(go))
    foot, last = posts[0], posts[-1]
    lay((x * foot[0] > 1.05) & (z * foot[1] > 1.05) & (y < 1.1), y + EDGE / 2)
    lay((x * last[0] > 1.05) & (z * last[1] > 1.05) & (y < 1.1), EDGE * len(posts) + EDGE / 2 - y)
    strand |= at.corner & (along < 90) & ((np.abs(p) > 1.24).sum(axis=1) >= 2)
    return {"along": along, "strand": strand & (along < 90), "all": along < 90, "long": EDGE * (len(posts) - 1), "posts": posts}


def setup(cube):
    p = cube.xyz.astype(np.float32)
    at = Place(cube)
    return {"hero": Hero("voice", 350, 1300), "score": Score(), "at": at, "p": p, "square": np.square(p).sum(axis=1), "rigs": [rig(p, at, r) for r in RIGS],
            "day": 0.0, "height": 2.0, "speed": 0.0, "tug": 0.0, "kick": 0.0, "words": [], "spin": 0.0, "hum": 0.0,
            "sun": np.array([-1.2, 1.0, 1.2], np.float32), "moon": np.array([1.2, -1.0, 1.2], np.float32), "rays": [], "bass": 0.0,
            "run": 0.0, "floor": p[:, 1] < -1.0, "middle": np.minimum(np.abs(p[:, 0]), np.abs(p[:, 2])), "long": 0.10 + 0.34 * at.lane,
            "side": 1.0, "star": at.grain, "eclipse": np.linalg.norm(p - np.array([1.2, 1.2, 1.2], np.float32), axis=1)}


def render(f, rgb):
    v, c, at, p = f.state, f.colour, f.state["at"], f.state["p"]
    h = v["hero"]
    s = v["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity or s.drop:
        v["words"].clear()
        v["rays"].clear()
    v["kick"] = max(ear.thump, v["kick"] * np.exp(-beats / 0.4))
    v["tug"] *= np.exp(-beats / 0.5)
    if h.note:
        v["tug"] = 1.0
        v["words"] = v["words"][-3:] + [0.0]
    v["words"] = [w + beats for w in v["words"] if w < 4]
    storm = s.storm > 0.6 and s.drops > 0
    scene = s.scene % 3 if storm else -1
    act = (s.drops - 1) % 3 if storm else -1
    kick, tug = v["kick"], v["tug"]

    def add(mask, colour):
        on = np.flatnonzero(mask)
        rgb[on] += (mask[on].astype(np.float32)[:, None] * np.asarray(colour, np.float32))

    def away(there):  # metres from every light to a point
        there = np.asarray(there, np.float32)
        return np.sqrt(np.maximum(v["square"] - 2 * (p @ there) + there @ there, 0))

    if scene == 2:
        # The rope has come off: they whirl round the cube on it like a bolas, faster on every kick
        v["spin"] += beats * (0.10 + 0.10 * kick)
        a = 2 * np.pi * v["spin"]
        lean = 0.6 * np.sin(np.pi * s.since / 32)
        arm = np.array([np.cos(a), lean * np.cos(a) + 0.45 * np.sin(a / 2), np.sin(a)], np.float32)
        arm = arm * (1.25 / np.abs(arm[[0, 2]]).max())
        to_sun, to_moon = away(arm), away(-arm)
        v["sun"], v["moon"] = arm, -arm
        add(inside(to_sun - 0.62 - 0.12 * kick), c["sun"])
        add(skin(to_moon - 0.55 - 0.12 * tug, 0.13), c["moon"] * 1.2)
        for k in (1, 2, 3, 4):  # where they've just been, in pink
            b = a - 0.24 * k
            was = np.array([np.cos(b), 0, np.sin(b)], np.float32) * 1.25 / max(abs(np.cos(b)), abs(np.sin(b)))
            was[1] = arm[1]
            add(inside(away(was) - 0.14) * (1 - 0.18 * k), c["pink"])
            add(inside(away(-was) - 0.14) * (1 - 0.18 * k), c["pink"])
    elif scene == 0 and act == 1:
        # Eclipse: the moon sits in front of the sun on the near top corner
        far = v["eclipse"]
        v["sun"], v["moon"] = np.array([1.2, 1.2, 1.2], np.float32), np.array([-1.2, -1.2, 1.2], np.float32)
        hole = 0.50 + 0.05 * tug
        add(inside(np.abs(far - hole - 0.18 - 0.08 * kick) - 0.13 - 0.06 * kick), c["sun"])
        add(skin(far - hole + 0.05, 0.06), c["moon"])
        ray = ((far - 0.9 * s.since) % 0.9 < 0.30) & (far > 0.95) & (far < 2.5 + 0.9 * kick)
        add(ray * (1.15 - 0.25 * far) * (0.7 + 0.5 * kick), c["pink"])
        for w in v["words"]:  # each word throws a flare right across to the far corner
            add(inside(np.abs(far - 0.9 - 1.6 * w) - 0.10) * np.exp(-w / 2), c["sun"])
    else:
        r = v["rigs"][0 if act == 0 else 2 if act > 0 else (s.opened // 32) % 3]
        if scene < 0:
            # The sun goes down over sixteen beats and is hauled back in one. Words tug at it on the way
            v["day"] = (v["day"] + beats / (32 if s.calm > 4 else 16)) % 1.0
            goal = 2.25 - 1.9 * v["day"] + 0.30 * tug
            stiff = 5.0
        elif scene == 0:
            # Jammed, level and shaking. The last time each has the upper hand for a bar
            goal = 1.3 if act == 0 else 1.3 + 0.62 * np.sign(np.sin(np.pi * s.since / 4 + 0.01))
            goal += 0.13 * np.sin(4 * np.pi * s.since) * (0.4 + 0.8 * kick)
            stiff = 14.0
        else:
            # It lets go: up and down like a seesaw, a swap every two beats
            goal = 1.3 + 0.95 * np.sign(np.sin(np.pi * s.since / 2 + 0.01))
            stiff = 6.0
        if s.drop:
            v["height"] = 1.3
        was = v["height"]
        step = min(0.25, beats)
        v["speed"] = (v["speed"] + (goal - was) * stiff * step * stiff) * np.exp(-1.1 * stiff * step)
        v["height"] = high = float(np.clip(was + v["speed"] * step, 0.25, 2.4))
        posts, along = r["posts"], r["along"]
        sun = np.array([posts[0][0] * 1.2, high - 1.3, posts[0][1] * 1.2], np.float32)
        moon = np.array([posts[-1][0] * 1.2, 1.3 - high, posts[-1][1] * 1.2], np.float32)
        to_sun, to_moon = away(sun), away(moon)
        v["sun"], v["moon"] = sun, moon
        start, end = high, high + r["long"]
        rope = (along > start) & (along < end)
        if scene < 0:
            low = np.clip((1.3 - high) / 0.8, 0, 1)
            # Night: a few stars, and the ground glows where the sun is about to touch it
            v["hum"] = (v["hum"] + beats / 64) % 1.0
            add(((v["star"] + v["hum"]) % 1.0 < 0.022) * low * alive * 0.8 * (to_sun > 0.8), c["moon"] + 0.35)
            foot = np.hypot(p[:, 0] - sun[0], p[:, 2] - sun[2])
            add(inside(foot - 1.9 * low) * (p[:, 1] < -1.1) * (0.55 + 0.4 * kick) * low * alive, c["ember"])
            knots = (along - start) % 0.36 < 0.2
            add(r["strand"] * rope * knots * alive * (0.55 + 0.4 * kick), c["ember"] * 0.5 + c["pink"] * 0.4)
            for w in v["words"]:  # a word runs down the rope from the moon to the sun
                add(rope * inside(np.abs(along - end + 2.4 * w) - 0.17) * np.exp(-w / 3) * alive, c["pink"])
            add(inside(to_sun - 0.50 - 0.18 * kick * s.drive) * alive, c["sun"] * (1 - 0.35 * low) + c["ember"] * 0.35 * low)
            add(skin(to_moon - 0.44 - 0.14 * tug, 0.16) * alive, c["moon"] * 1.2)
        else:
            # The rope hums: still at the ends, wild between, and the shake runs out from the jam in the middle
            middle = (along - start) / r["long"]
            wave = np.sin(np.pi * middle * (5 if act == 0 else 7)) * np.cos(np.pi * s.since)
            add(rope * inside(0.35 - np.abs(wave), 0.08) * (0.6 + 0.5 * kick), c["pink"])
            add(r["strand"] * rope * 0.6, c["pink"])
            add(rope * inside(np.abs(along - (start + end) / 2) - 0.16 - 0.14 * kick), c["sun"])
            for w in v["words"]:
                add(rope * inside(np.abs(np.abs(along - (start + end) / 2) - 1.8 * w) - 0.13) * np.exp(-w / 2), c["sun"])
            size = 0.60 + 0.14 * kick
            hot = c["pink"] if scene == 0 else c["sun"]
            cold = c["pink"] if scene == 0 else c["moon"] * 1.2
            add(inside(to_sun - size), hot)
            add(inside(to_sun - 0.26 - 0.1 * tug), c["sun"])
            add(skin(to_moon - size, 0.17), cold)
            add(inside(to_moon - 0.24 - 0.1 * tug), c["moon"])
            # Heat comes off the sun and cold off the moon, in rings along the rest of the frame
            blow = np.exp(-s.since / 5) if scene == 0 else 0.0
            if blow > 0.05:
                near = np.minimum(to_sun, to_moon)
                add(((near - 1.2 * s.since) % 0.8 < 0.24) * (near > 0.8) * ~r["all"] * blow, c["pink"])
    # The drums, as long as they play: rays off the sun on the kick, off the moon on the snare
    go = s.drive * alive * (1.0 if storm else 0.72)
    if go > 0.1:
        if ear.kick:
            v["rays"] = v["rays"][-3:] + [[0.0, 0, v["sun"].copy()]]
        if ear.snap:
            v["rays"] = v["rays"][-3:] + [[0.0, 1, v["moon"].copy()]]
        hot = c["pink"] if scene == 0 and act != 1 else c["sun"] * 0.6 + c["ember"] * 0.4
        for ray in v["rays"]:
            behind = 0.55 + 2.3 * ray[0] - away(ray[2])
            shape = np.clip(behind * 14, 0, 1) * (behind < v["long"])
            add(shape * np.clip(1.4 - ray[0], 0, 1) * go, c["moon"] * 1.1 + 0.06 if ray[1] else hot)
        # and the bass on the floor, out from the middle of every side
        v["run"] += beats * (0.5 + 0.5 * storm)
        rope = v["floor"] * (v["middle"] < 0.15 + 1.25 * v["bass"]) * ((v["middle"] - 0.36 * v["run"]) % 0.36 < 0.17)
        add(rope * (0.4 + 0.6 * v["bass"]) * go, c["pink"])
    v["rays"] = [[a + beats, w, there] for a, w, there in v["rays"] if a < 1.4]
    v["bass"] += (ear.rumble - v["bass"]) * (1 - np.exp(-beats / (0.08 if ear.rumble > v["bass"] else 0.3)))
    rgb *= s.light
    # The last thing left before a drop: the very end of the rope, a dot of sun on its way to the middle
    wait = (1 - s.light) * s.hero_light
    if wait > 0.05:
        r = v["rigs"][0 if s.drops == 0 else 2]
        add(r["all"] * inside(np.abs(r["along"] - EDGE - r["long"] / 2) - 0.12) * wait, c["sun"])
    np.minimum(rgb, 1, out=rgb)
