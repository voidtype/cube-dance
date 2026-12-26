"""Why an arrow has to bend to fly straight. A long ash-pale shaft with a crimson tail wriggles across the front in slow
motion: where it bows up it's on the roof edge, where it bows down it's on the floor. Each kick puts another kink in it. Before the drop the
wobble shrinks to one hard ruled line. The drop is the hit: the point bites the right-hand posts, a shock runs back
through the frame, and from then on every kick and snare sends arrows thudding into the edges, where their tails thrash
red. The volleys come level, then rain down the posts, then close in a ring round the front."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Arrows", "artist": "Icicle", "bpm": 172.0, "seconds": 247}
SWATCHES = {"ash": "#ffe2b0", "crimson": "#ff0a24", "steel": "#3f8cff", "point": "#ffffff"}
# (from, to): the arrow sticks where it ends. Each scene has kick arrows, then snare arrows shot in pairs
VOLLEYS = ((((1, 5), (3, 7)), (((0, 1), (2, 3)), ((3, 7), (0, 4)), ((4, 5), (6, 7)), ((1, 5), (2, 6)))),
           (((3, 1), (7, 5)), (((3, 7), (2, 0)), ((1, 5), (6, 4)), ((7, 3), (6, 7)), ((5, 1), (2, 3)))),
           (((1, 5), (5, 7), (7, 3), (3, 1)), (((7, 3), (2, 6)), ((3, 1), (6, 4)), ((1, 5), (4, 0)), ((5, 7), (0, 2)))))
MOST = 7


def setup(cube):
    c = cube.corner_xyz
    routes = {}
    for a in range(8):
        for bit in (1, 2, 4):
            i, t = cube.route(a, a ^ bit)
            routes[a, a ^ bit] = np.array(i), np.array(t, np.float32)
    x, y, z = (cube.xyz / 1.3).astype(np.float32).T
    ends = np.array([np.linalg.norm(cube.xyz - p, axis=1) for p in c], np.float32)
    return {"hero": Hero("bass"), "score": Score(), "at": Place(cube), "routes": routes, "x": x, "y": y, "z": z, "ends": ends,
            "arrows": [], "kinks": 1, "flip": 0.0, "amp": 1.0, "phase": 0.0, "shots": 0, "pairs": 0, "shock": 9.0, "bites": np.zeros(8)}


def _shoot(st, way, big=False):
    st["arrows"] = [a for a in st["arrows"] if a["way"] != way][-(MOST - 1):]
    st["arrows"].append({"way": way, "age": 0.0, "hit": False, "big": big})


def render(f, rgb):
    st, h, col = f.state, f.state["hero"], f.colour
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["arrows"], st["shock"], st["bites"][:] = [], 9.0, 0
    hard = s.drive > 0.45 and (s.since < 900 or s.opened >= 104)
    aim = s.togo < 14 and s.since > 20                  # the shaft straightens and everything else stops
    volley = hard and not aim

    if s.drop:
        st["arrows"], st["shock"] = [], 0.0
        for way in ((1, 5), (3, 7), (0, 4), (2, 6)):
            _shoot(st, way, True)
            st["arrows"][-1]["age"] = 0.3               # already there: the hit is on the beat
    elif volley:
        kicks, pairs = VOLLEYS[s.scene % 3]
        if ear.kick:
            _shoot(st, kicks[st["shots"] % len(kicks)])
            st["shots"] += 1
        if ear.snap:
            for way in pairs[st["pairs"] % len(pairs)]:
                _shoot(st, way)
            st["pairs"] += 1

    # the arrows: flown in a third of a beat, stuck and thrashing, gone after a few beats
    st["bites"] *= np.exp(-beats / 0.45)
    for arrow in st["arrows"]:
        arrow["age"] += beats
        age, (a, b) = arrow["age"], arrow["way"]
        if not arrow["hit"] and age >= 0.33:
            arrow["hit"], st["bites"][b] = True, 1.0
        i, t = st["routes"][a, b]
        tip = min(1.0, age / 0.33) * 1.02
        stuck = max(0.0, age - 0.33)
        fade = np.clip((5.0 - stuck) / 1.2, 0, 1)
        long = (0.86 if arrow["big"] else 0.7) * fade
        whip = 0.13 * np.exp(-stuck / 1.1) * np.sin(stuck * 11) + 0.05 * h.level * np.sin(stuck * 6)
        tail = tip - long + whip
        neck = tail + 0.30 * fade
        body = (t <= tip) & (t >= neck)
        fletch = (t < neck) & (t > tail)
        glow = 0.55 + 0.45 * np.exp(-stuck / 0.8)
        rgb[i[body]] = np.maximum(rgb[i[body]], col["ash"] * glow * fade)
        rgb[i[fletch]] = np.maximum(rgb[i[fletch]], col["crimson"] * (0.75 + 0.25 * glow) * fade)
    st["arrows"] = [a for a in st["arrows"] if a["age"] < 5.3]

    # where a point bites, the corner rings like steel
    for k in np.flatnonzero(st["bites"] > 0.06):
        bite = st["bites"][k]
        ring = np.abs(st["ends"][k] - 0.9 * (1 - bite)) < 0.16
        rgb[ring] = np.maximum(rgb[ring], col["steel"] * bite ** 0.5)
        rgb[st["ends"][k] < 0.3 * bite] = col["point"]

    # the first hit: a shock that runs back along the shaft from the right, and red posts
    st["shock"] += beats
    if st["shock"] < 4:
        front = 1.1 - 1.1 * st["shock"]
        wave = np.abs(st["x"] - front) < 0.2
        rgb[wave] = col["point"] * (1 - st["shock"] / 5)
        post = (st["x"] > 0.75) & (np.abs(st["y"]) < 1.2 - 0.25 * st["shock"])
        rgb[post] = np.maximum(rgb[post], col["crimson"] * (1 - st["shock"] / 5))

    if not volley:
        # one shaft in slow motion. Up is the roof edge, down is the floor
        if ear.kick:
            st["kinks"], st["flip"] = st["kinks"] % 4 + 1, st["flip"] + np.pi * 0.5
        st["amp"] += ((0.0 if aim and s.togo < 9 else 0.45 if aim else 1.0) - st["amp"]) * (1 - np.exp(-beats / 1.5))
        st["phase"] += (0.35 + 0.5 * h.level) * beats
        bend = st["x"] * 0.8 * st["kinks"] * np.pi / 2 - st["phase"] - st["flip"] + 0.9 * (1 - st["z"])
        height = 0.95 * (1 - st["amp"]) + st["amp"] * 1.25 * np.sin(bend)
        flat = np.abs(st["y"]) > 0.88
        lit = np.where(flat, height * np.sign(st["y"]) > 0.12, np.abs(st["y"] - height) < 0.34) & (st["z"] > (0.85 if aim else -0.8))
        thump = 0.6 + 0.4 * ear.thump
        red = st["x"] < -0.5
        rgb[lit & ~red] = np.maximum(rgb[lit & ~red], col["ash"] * thump)
        rgb[lit & red] = np.maximum(rgb[lit & red], col["crimson"] * thump)
        rgb[lit & (st["x"] > 0.86)] = col["point"] * thump
        rgb *= max(s.light, 0.55 * s.hero_light)        # the ruled line is the last thing to go
    else:
        rgb *= s.light
