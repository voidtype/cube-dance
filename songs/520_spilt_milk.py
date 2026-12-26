"""One drop of milk in slow motion, on a plain teal table.

In the quiet parts a fat bead swells in the middle of the top front bar, splits, slides down the two front
posts and hits the floor: the puddle dips, rings out, and a smooth crown with round tips climbs the posts.
While the beat plays, each kick glugs a thick slug of milk out of the puddle and along the frame, the snare makes
the crown hop, and every note of the bass throws a round bead up the front posts and swells the drop above.
The drop spills the lot: a flood runs up every edge, drains away and the crown shatters into bouncing beads.
The second drop pours from the top instead, and it's strawberry."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Spilt Milk", "artist": "Feed Me", "bpm": 128, "seconds": 315}
SWATCHES = {"milk": "#fff3e2", "teal": "#00a59b", "table": "#003f45", "berry": "#ff3f78"}
FLOOR, TOP = 1.9, 4.6  # metres along the spill: out over the floor, up the posts, in along the top
END = 5.85
FRONT = (1, 3)


def setup(cube):
    x, y, z = np.asarray(cube.xyz, np.float32).T
    post = (np.abs(x) > 0.96) & (np.abs(z) > 0.96)
    low = y < 0
    # How far milk from the middle of the floor has to run to get here
    spill = np.where(post, FLOOR + y + 1.35, np.where(low, np.hypot(x, z), TOP + 1.15 - np.where(np.abs(x) > np.abs(z), np.abs(z), np.abs(x))))
    lines, along = [], []
    for sx in (-1, 1):
        for sz in (-1, 1):
            i = np.flatnonzero(post & (x * sx > 0) & (z * sz > 0))
            lines.append(i), along.append(y[i] + 1.35)
    for sy in (-1, 1):  # floor and top bars, front, back, left, right
        for axis, side in ((0, 1), (0, -1), (2, -1), (2, 1)):
            here, other = (x, z) if axis == 0 else (z, x)
            i = np.flatnonzero((y * sy > 0.96) & (other * side > 0.96))
            lines.append(i), along.append(here[i])
    rng = cube.rng
    n = 15
    bead_line = np.concatenate((np.repeat([1, 3], 4), [0, 2], [8, 8, 4], rng.integers(5, 12, n - 13)))
    return {"hero": Hero("bass", 60, 260), "score": Score(), "spill": spill.astype(np.float32), "lines": lines, "along": along,
            "post": post, "low": low, "front": z > 0.9, "rng": rng,
            "tall": np.full(4, 0.2), "speed": np.zeros(4), "slugs": [], "beads": [], "drip": 0.0, "swell": 0.0,
            "bead_line": bead_line, "bead_at": np.zeros(n), "bead_go": np.zeros(n), "shatter": 0.0, "flood": 99.0,
            "dip": 0.0, "pink": 0.0, "n": 0}


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, min(0.3, f.dt / s.span)
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["slugs"].clear(), st["beads"].clear()
        st.update(shatter=0.0, flood=99.0, drip=0.0)
    busy = float(np.clip(s.drive * 1.4 - 0.2, 0, 1))
    hold = float(np.clip(s.togo / 8, 0, 1))  # the last two bars before a drop hold their breath
    later = bool(f.track and (f.track.progress or 0) > 0.55)  # mixed in halfway: it's the second one
    second = (s.drops >= 2 or later) and s.storm > 0.3
    st["pink"] += (float(second) - st["pink"]) * (1 - np.exp(-step / 1.5))
    scene = s.scene % 3 if s.storm > 0.5 else 2 if s.opened // 32 % 2 else 0
    pour = (scene == 1) != second  # from the top down

    # --- what the sounds do -------------------------------------------------------------
    if s.drop:
        st["flood"], st["shatter"] = 0.0, 1.0
        st["slugs"].clear()
        k = len(st["bead_line"])
        st["bead_at"] = np.where(st["bead_line"] < 4, 1.6, 0.0) + 0.5 * st["rng"].normal(size=k)
        st["bead_go"] = np.where(st["bead_line"] < 4, 1.1, 0.0) + 1.0 * st["rng"].normal(size=k)
    st["flood"] += step
    st["dip"] *= np.exp(-step / 0.35)
    if ear.beat and busy > 0.3:
        st["n"] += 1
        st["dip"] = 1.0
        if hold > 0.5 and st["flood"] > 3 and st["n"] % (2 if s.storm > 0.5 else 4) == 0:
            st["slugs"].append([0.0, pour])
        st["speed"][[1, 0] if st["n"] % 2 else [3, 2]] += 1.0 * busy * hold
    if ear.snap and busy > 0.3:
        st["speed"] += np.array([0.5, 0.9, 0.5, 0.9]) * hold
        st["bead_go"] += np.where(st["bead_line"] < 4, 0.9, 1.3 * np.sign(st["bead_at"]))
    if h.note and hold > 0.2:
        st["beads"] = st["beads"][-5:] + [[FRONT[len(st["beads"]) % 2], st["tall"][1], 1.7 + 1.0 * h.pitch]]
    st["swell"] += (h.level - st["swell"]) * (1 - np.exp(-step / 0.12))

    # The crown stands on springs, tallest just after the bead lands
    calm = 1 - busy
    st["drip"] = (st["drip"] + step / 12) % 1.0
    fall = st["drip"]
    rise = np.clip((fall - 0.40) / 0.22, 0, 1) * np.clip((1.0 - fall) / 0.3, 0, 1)
    want = calm * (0.05 + 1.45 * rise * rise * (3 - 2 * rise)) + busy * (0.12 + 0.10 * s.storm) * (0.3 + 0.7 * hold)
    if st["flood"] < 6:
        want = 0.2
    st["speed"] += ((want - st["tall"]) * 9 - st["speed"] * 2.6) * step
    st["tall"] = np.clip(st["tall"] + st["speed"] * step, 0.05, 2.3)

    # --- the milk: how far each light is from its surface, in metres ----------------------
    gap = np.full(f.cube.n, 9.0, np.float32)
    lines, along, spill = st["lines"], st["along"], st["spill"]

    def blob(line, at, half):
        i = lines[line]
        gap[i] = np.minimum(gap[i], np.abs(along[line] - at) - half)

    for p in range(4):  # a stem and a round tip
        tall = st["tall"][p]
        i, up = lines[p], along[p]
        gap[i] = np.minimum(gap[i], up - tall)
        blob(p, tall + 0.24 + 0.14 * np.clip(st["speed"][p], 0, 2), 0.11)
    # the puddle pulls back where the drop lands, then fills the floor bars
    ring = np.clip((fall - 0.36) / 0.12, 0, 1) if calm > 0.5 else 1.0
    edge = 0.97 + (0.18 * ring + 0.20 * ear.rumble) * (1 - 0.6 * st["dip"] * busy) * (0.35 + 0.65 * hold)
    low = st["low"] & ~st["post"]
    gap[low] = np.minimum(gap[low], spill[low] - edge)

    for slug in st["slugs"]:
        slug[0] += step
        whole = int(slug[0])
        far = 1.0 + 1.45 * (whole + 1 - (1 - (slug[0] - whole)) ** 2.6)  # it glugs: a shove a beat, then rests
        far = END + 1.0 - far if slug[1] else far
        np.minimum(gap, np.abs(spill - far) - (0.17 + 0.07 * s.storm), out=gap)
    st["slugs"] = [v for v in st["slugs"] if v[0] < 5]

    for bead in st["beads"]:  # thrown by the bass, up and back down
        bead[1] += bead[2] * step * 1.3
        bead[2] -= 1.7 * step
        blob(bead[0], bead[1], 0.17)
    st["beads"] = [b for b in st["beads"] if b[1] > 0.1]

    # the drop hanging over the crowd: it swells with the bass, or lets go in a breakdown
    if calm > 0.5:
        if fall < 0.16:
            blob(8, 0.0, 0.10 + 2.2 * fall)
        elif fall < 0.42:
            run = ((fall - 0.16) / 0.26) ** 1.5 * 3.9
            for way, p in ((-1, 1), (1, 3)):
                if run < 1.3:
                    blob(8, way * run, 0.30)
                blob(p, 3.95 - run, 0.30)
        else:
            blob(8, 0.0, 0.10)
    else:
        blob(8, 0.0, (0.10 + 0.42 * st["swell"]) * (0.4 + 0.6 * hold))
        blob(9, 0.0, 0.08 + 0.25 * st["swell"])

    st["shatter"] *= np.exp(-step / 40)
    if st["shatter"] > 0.2 and s.storm > 0.3 and (st["flood"] < 34 or scene == 2):
        on, up = st["bead_line"], st["bead_line"] < 4
        st["bead_go"] = (st["bead_go"] - np.where(up, 1.1, 0.0) * step) * np.exp(-step * np.where(up, 0.02, 0.35))
        at = st["bead_at"] + st["bead_go"] * step
        lo, hi = np.where(up, 0.1, -1.25), np.where(up, 2.6, 1.25)
        hit = (at < lo) | (at > hi)
        st["bead_go"] = np.clip(np.where(hit, -0.9 * st["bead_go"], st["bead_go"]), -2.5, 2.5)
        st["bead_at"] = np.clip(at, lo, hi)
        for j in range(len(on)):
            blob(int(on[j]), st["bead_at"][j], 0.10)

    if st["flood"] < 9:  # the spill: a long flood runs to the far end of every edge
        front = 1.5 + 1.5 * st["flood"]
        far = END + 0.95 - spill if second else spill
        np.minimum(gap, np.maximum(far - front, front - 1.75 - far), out=gap)

    # --- the look: white with a hard, round side, and a teal shadow on the table ---------------
    body = np.clip(0.5 - gap / 0.05, 0, 1) * (0.62 + 0.38 * np.clip(-gap / 0.16, 0, 1))
    shade = np.clip(1 - gap / 0.11, 0, 1) * (gap > 0)
    milk = c["milk"] + (c["berry"] - c["milk"]) * st["pink"]
    rgb += c["table"] * (0.36 * alive)
    if st["pink"] > 0.02:  # a white heart in the strawberry
        core = np.clip((-gap - 0.15) / 0.06, 0, 1) * st["pink"] * (st["flood"] > 6)
        rgb += (body * alive)[:, None] * (milk + (c["milk"] - milk) * core[:, None])
    else:
        rgb += milk * (body * alive)[:, None]
    rgb += c["teal"] * (shade * (0.42 + 0.25 * st["dip"] * busy) * alive)[:, None]
    rgb *= s.light if s.storm > 0.5 or s.togo > 90 else max(s.light, 0.75 * s.hero_light)
