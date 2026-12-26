"""Walking in his footprints. Huge cobalt boot prints are stamped into speckled snow on the floor, one per half-time
snare, and a tiny tangerine dot leaps from each to the next: along the floor at first, then up a post, over the top
and down the other side, only just making it. In the breakdown the snow falls and the dot waits. At the drop the big
boots stop and the dot stamps once by itself: the print is the whole floor, and snow is thrown up all four posts.
Then the dot is the giant. Each snare it stamps a whole face, floor, wall, ceiling, wall, with treads that open to the growl."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "As I Do", "artist": "Borne", "bpm": 140, "seconds": 144}
SWATCHES = {"cobalt": "#0a3cff", "snow": "#dfeaff", "dot": "#ff6a00"}
WALK = (0, 1, 5, 4)                      # the floor's corners, in walking order
FACES = ((1, -1), (0, 1), (1, 1), (0, -1), (2, 1), (2, -1))   # floor, wall, ceiling, wall, front, back: axis and side


def paint(rgb, colour, light):
    """Add light only where there is some."""
    i = np.flatnonzero(light)
    rgb[i] += colour * light[i, None].astype(np.float32)


def setup(cube):
    g = Place(cube)
    p = np.stack((g.x, g.y, g.z), 1).astype(np.float32)
    faces = []
    for n, (axis, side) in enumerate(FACES):
        deep = 1 - side * p[:, axis]                       # 0 on the face, 2 on the one opposite
        a, b = [p[:, k] for k in range(3) if k != axis]
        if n % 2:
            a, b = b, a
        tread = (a * 1.9 + 0.55 * np.abs(b)) % 1.0         # chevrons, like the sole of a boot
        faces.append((deep, np.abs(tread - 0.5) * 2))
    return {"hero": Hero("bass", 45, 260), "score": Score(), "y": p[:, 1], "gaps": np.asarray(g.gaps, np.float32) * 2.6,
            "grain": np.asarray(g.grain), "lane": np.asarray(g.lane), "faces": faces, "post": np.asarray(g.post),
            "gap": 9.0, "prints": [], "steps": 0, "path": [0, 1], "leg": 1.0, "fast": 1.0, "here": 0,
            "stamp": None, "count": 0, "fall": 0.0, "landed": 9.0}


def way(a, b, over):
    """Corners to pass from a to b, over the top of the cube if the stride is a long one."""
    path = [a]
    if over and not a & 2:
        a |= 2
        path.append(a)
    for bit in (4, 1, 2):
        if (a ^ b) & bit:
            a ^= bit
            path.append(a)
    return path


def leap(st, to, over, beats):
    path = way(st["here"], to, over)
    if len(path) > 1:
        st["path"], st["leg"], st["fast"] = path, 0.0, (len(path) - 1) / beats
        st["landed"] = 9.0


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    beats = min(0.5, f.dt / s.span)
    y = st["y"]
    if f.discontinuity:
        st.update(prints=[], stamp=None, gap=9.0, steps=0)
    alive = min(1.0, 4 * f.energy)
    heard = f.energy > 0.1
    storm = s.drops > 0 and (s.storm > 0.5 or s.since < 32)
    calm = s.drive < 0.4 and not storm
    st["gap"] += beats
    st["landed"] += beats
    if s.drop:
        st["prints"], st["count"] = [], 0

    if not storm:
        st["stamp"] = None
        # --- his footprints: one corner of the floor at a time, on the half-time snare
        due = s.ear.snap and st["gap"] > 3.2 or s.ear.beat and st["gap"] > (7.5 if calm else 4.3)
        if due and heard and s.togo > 2:
            st["gap"] = 0.0
            st["steps"] += 1
            stage = 0 if st["steps"] < 7 else 1
            st["foot"] = (st.get("foot", 0) + (2 if stage else 1)) % 4 if stage == 0 or st["steps"] % 2 else (st.get("foot", 0) + 1) % 4
            to = WALK[st["foot"]]
            st["prints"] = st["prints"][-2:] + [[0.0, to]]
            leap(st, to, stage == 1, 1.3 if stage == 0 else 2.4)
        # The snow: loose bright specks on the floor, never a wash
        speck = (y < -0.72) & (st["grain"] > 0.72)
        snow = speck * (0.30 + 0.35 * s.ear.air)
        for one in st["prints"]:
            one[0] += beats
            age, k = one
            r = st["gaps"][:, k]
            low = y < -0.45
            boot = low & (r < 1.12) & ~((r > 0.56) & (r < 0.72))    # a heel, a gap, a sole
            snow = np.where(low & (r < 1.2), 0, snow)
            fade = np.clip((9 - age) / 4, 0, 1)
            paint(rgb, c["cobalt"], boot * (fade * alive * (0.62 + 0.6 * np.exp(-age / 0.5))))
            puff = np.abs(r - 1.2 - 0.5 * min(1.0, age / 0.6)) < 0.05
            paint(rgb, c["snow"], puff * (alive * np.exp(-age / 0.5)))
        st["prints"] = [one for one in st["prints"] if one[0] < 9]
        paint(rgb, c["snow"], snow * alive)
        if calm:                                               # it's snowing: a few flakes down the posts
            st["fall"] += beats * 0.11
            flake = (y * 0.5 + st["fall"] * (0.8 + 0.4 * st["lane"]) + 7 * st["lane"]) % 1.0 < 0.035
            paint(rgb, c["snow"], (flake & st["post"]) * (0.8 * alive))
    else:
        order = (0, 1, 2, 3) if s.drops % 2 else (1, 3, 2, 0)
        scene = order[s.scene % 4]
        walk = ((0, 0), (0, 1, 2, 3), (3, 1), (4, 2, 5, 0))[scene]
        first = s.since < 6
        need = 1.7 if scene != 2 else 1.3
        hit = (s.ear.snap or scene == 2 and h.note) and st["gap"] > need or s.ear.beat and st["gap"] > 3.8
        if s.drop or not first and hit and heard:
            st["gap"] = 0.0
            n = 0 if s.drop else st["count"]
            st["count"] = n + 1
            face = 0 if s.drop else walk[n % len(walk)]
            st["stamp"] = [0.0, face, bool(s.drop)]
            st["landed"] = 0.0
            axis, side = FACES[walk[(n + 1) % len(walk)]]     # where the next one goes: get there in time
            bit = (4, 2, 1)[axis]
            to = st["here"] ^ (1 if axis != 2 else 4) ^ (4 if axis == 1 and n % 2 else 0)
            to = to | bit if side > 0 else to & ~bit
            leap(st, to, False, 1.4)
            st["landed"] = 0.0
        if st["stamp"]:
            st["stamp"][0] += beats
            age, face, whole = st["stamp"]
            deep, tread = st["faces"][face]
            weight = 0.55 + 0.65 * np.exp(-age / 0.9) + 0.35 * h.level
            if whole:                                          # one print the size of the whole floor
                solid = deep < 0.42
            else:
                solid = (deep < 0.30) & (tread < 0.32 + 0.42 * h.level)
            paint(rgb, c["cobalt"], solid * (weight * alive))
            brim = 0.44 if whole else 0.32
            paint(rgb, c["snow"], (np.abs(deep - brim - 0.03) < 0.035) * (0.9 * alive))
            # Snow thrown off the print, all the way across the cube for the first one
            far = 1.6 if whole else 0.9
            front = brim + far * (1 - np.exp(-age / (0.9 if whole else 0.5)))
            loose = (deep > brim) & (deep < front) & (st["grain"] > 0.55 + 0.45 * np.clip((front - deep) / 0.6, 0, 1))
            paint(rgb, c["snow"], loose * (alive * np.exp(-age / (2.0 if whole else 0.8)) * 1.1))
            paint(rgb, c["snow"], (np.abs(deep - front) < 0.05) * (alive * np.exp(-age / (1.6 if whole else 0.5))))
    rgb *= s.light

    # --- the dot, always on top
    legs = len(st["path"]) - 1
    if st["leg"] < legs:
        st["leg"] += beats * st["fast"]
        if st["leg"] >= legs:
            st["here"], st["landed"] = st["path"][-1], 0.0
    here = min(st["leg"], legs - 1e-3)
    k = int(here)
    idx, along = f.cube.route(st["path"][k], st["path"][k + 1])
    part = here - k
    glow = alive * s.hero_light
    if st["leg"] < legs:
        behind = part - along
        light = np.where(np.abs(behind) < 0.055, 1.3, np.where((behind > 0) & (behind < 0.28), 0.55 * (1 - behind / 0.28), 0))
    else:                                                      # standing in the middle of the print
        light = (np.abs(along - 0.93) < 0.06) * (0.95 + 0.35 * np.exp(-st["landed"] / 0.4))
        light = light * 1.0
    on = np.flatnonzero(light)
    where = idx[on]
    rgb[where] *= 0.05
    rgb[where] += c["dot"] * (light[on, None] * glow).astype(np.float32)
