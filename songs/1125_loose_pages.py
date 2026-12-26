"""An old book whose binding is giving out. The front left post is the spine, ribbed in worn claret, and one linen
thread is stitched all the way round the front to hold everything in. Ivory pages hang from the spine like doors:
each dubby chord swings one out towards the crowd, and it's drawn slowly back. The thread slips a hole every beat.
The drop pulls it clean out in one long bright run round the frame, and the pages don't fall. They hang loose, each
kick slapping one flat against the front and each snare lifting it away, hinged on a different side every time,
while a big tea-stained sheet turns over slowly in the middle and the bass swells the claret ribs."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, inside, turned

API = 1
SONG = {"title": "Strung Out - Calibre Remix", "artist": "Calyx & TeeBee, Calibre", "bpm": 172, "seconds": 392}
SWATCHES = {"ivory": "#ffe0a0", "tea": "#d98a3a", "claret": "#c4082e", "linen": "#ffc67a", "air": "#a8908a"}
HINGES = ((0, 1, 0, 1), (2, 3, 2, 3), (0, 2, 1, 3), (3, 0, 2, 1))    # left, right, top, bottom: a set for each scene
AWAY = np.pi / 2


def setup(cube):
    g = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (g.x, g.y, g.z))
    flat = np.abs(y) >= np.abs(x)
    # Once round the front from the top of the spine: 0 to 8, two for each side
    lap = np.where(flat, np.where(y > 0, x + 1, 5 - x), np.where(x > 0, 3 - y, 7 + y))
    return {"hero": Hero("stab", 300, 1600), "score": Score(), "xyz": np.stack((x, y, z), 1),
            "deep": 1 - z, "side": (x + 1, 1 - x, 1 - y, y + 1), "y": y, "lap": np.clip(lap, 0, 7.99).astype(np.float32),
            "front": (z > 0.80).astype(np.float32),
            "spine": ((x < -0.74) & (z > 0.74)).astype(np.float32),
            "posts": ((np.abs(x) > 0.74) & (np.abs(z) > 0.74)).astype(np.float32),
            "lean": np.array([0.35, 0.75, 1.1, 1.4]), "push": np.zeros(4), "next": 0,
            "leaf": np.full(4, AWAY), "goal": np.full(4, AWAY), "glow": np.zeros(4), "hinge": [0, 1, 0, 1],
            "leafs": 0, "slip": 0.0, "slack": 0.0, "pull": 99.0, "run": np.zeros(cube.n, np.float32),
            "turn": np.array([0.3, 0.2]), "swell": 0.0, "rest": 9.0}


def leaf(st, hinge, angle, thick):
    """A page hanging on one side of the front: 0 is flat against the front, a quarter turn is folded right back."""
    d, deep = st["side"][hinge], st["deep"]
    ca, sa = np.float32(np.cos(angle)), np.float32(np.sin(angle))
    return inside(np.abs(deep * ca - d * sa) - thick, 0.03) * (d * ca + deep * sa > 0.1)


def render(f, rgb):
    st, c = f.state, f.colour
    s = st["score"].follow(f, st["hero"])
    h, ear = st["hero"], s.ear
    beats = f.dt / s.span
    if f.discontinuity:
        st["run"][:] = 0
        st["glow"][:] = 0
        st["pull"] = 99.0
    heard = min(1.0, f.energy * 4)
    near = float(np.clip(s.togo / 16, 0.0, 1.0))
    dim = 0.25 + 0.75 * near
    goal = 1.0 if s.since < 20 else float(s.drive > 0.6 and (s.drops > 0 or s.opened > 128))
    st["slack"] += (goal - st["slack"]) * (1 - np.exp(-beats / 1.0))
    if s.drop:
        st["pull"], st["slack"] = 0.0, 1.0
        st["glow"][:] = 0
    st["pull"] = min(99.0, st["pull"] + beats)
    loose = st["slack"]
    st["swell"] += (ear.rumble - st["swell"]) * (1 - np.exp(-beats / 0.15))

    # Claret ribs: on the spine while the book holds, on every post once it doesn't, fatter with the bass
    ribs = np.abs((st["y"] * 2.5) % 1.0 - 0.5) < 0.10 + 0.24 * st["swell"]
    where = np.maximum(st["spine"], st["posts"] * loose * (0.35 + 0.5 * st["front"]))
    rgb += (ribs * where * (0.22 + 0.68 * st["swell"]) * heard * dim)[:, None] * c["claret"]

    # Bound: a chord swings the next page out to the front, and the spine draws it slowly back
    st["rest"] += beats
    if h.note and st["rest"] > 1.9:                       # one page at a time, two a bar at most
        st["rest"] = 0.0
        st["push"][st["next"] % 4] = 1.0
        st["next"] += 1
    st["push"] *= np.exp(-beats / 1.5)
    if loose < 0.98:
        fan = np.zeros_like(rgb)
        for k in range(4):
            p = float(st["push"][k])
            swing = st["lean"][k] * (1 - np.sin(min(p * 1.3, 1.0) * AWAY)) + 0.02
            shine = np.clip((0.17 if k == 2 else -0.08) + 0.68 * p, 0, 0.76) * (1 - loose) * heard * dim
            page = leaf(st, 0, swing, 0.10) * shine
            np.maximum(fan, page[:, None] * (c["ivory"] * p + c["tea"] * (1 - p)), out=fan)
        rgb += fan

    # Loose: the kick slaps a page flat on the front, the snare lifts it off again
    names = HINGES[s.scene % 4]
    if loose > 0.5 and st["pull"] > 3:
        if ear.kick:
            k = st["leafs"] % 4
            st["hinge"][k], st["leaf"][k], st["goal"][k], st["glow"][k] = names[k], AWAY, 0.0, 1.0
        if ear.snap:
            k = st["leafs"] % 4
            st["leafs"] += 1
            st["goal"][k] = AWAY
            st["glow"][k] = max(st["glow"][k], 0.8)
            if s.drops >= 2:                                  # later a second page crosses it from the far side
                j = (k + 2) % 4
                st["hinge"][j], st["leaf"][j], st["goal"][j], st["glow"][j] = names[(k + 1) % 4], 0.0, AWAY, 0.8
    st["leaf"] += (st["goal"] - st["leaf"]) * (1 - np.exp(-beats / np.where(st["goal"] < 0.1, 0.16, 0.7)))
    st["glow"] *= np.exp(-beats / 1.5)
    if loose > 0.02:
        for k in range(4):
            if st["glow"][k] > 0.12:
                page = leaf(st, st["hinge"][k], st["leaf"][k], 0.11) * st["glow"][k] * loose * heard * dim
                rgb *= (1 - 0.8 * page)[:, None]
                rgb += page[:, None] * (c["ivory"] if k % 2 == 0 else 0.6 * c["ivory"] + 0.4 * c["tea"])

        # One big sheet turning over in warm grey air, quicker on the chords
        st["turn"] += beats * np.array([0.10, 0.065]) * (1 + 2.0 * h.level)
        sheet = turned(st["xyz"], yaw=st["turn"][0], pitch=1.2 + 0.5 * np.sin(st["turn"][1]), roll=st["turn"][1])
        on = inside(np.abs(sheet[:, 1]) - 0.17, 0.03)
        rgb += (on * (0.40 + 0.35 * h.level) * loose * heard * dim)[:, None] * (0.5 * c["tea"] + 0.5 * c["air"])
    rgb *= s.light

    # The thread, last so it stays on top. Whole stitches round the front, one hole further on each beat.
    if ear.beat:
        st["slip"] += 1
    crawl = st["slip"] / 8
    held = (1 - loose) * heard * s.hero_light
    if held > 0.02:
        stitch = np.abs((st["lap"] * 1.5 - crawl) % 1.0 - 0.5) < 0.13 + 0.06 * h.level
        rgb += (stitch * st["front"] * (0.45 + 0.45 * h.level) * held)[:, None] * c["linen"]

    # Pulled out: one long bright run, twice round the front, then a loose end that keeps wandering round it
    run = st["run"]
    run *= np.exp(-beats / (7.0 if st["pull"] < 6 else 1.6))
    if st["pull"] < 6:
        a, b = (16 * min(1.0, max(0.0, v) / 5) ** 0.8 for v in (st["pull"] - beats, st["pull"]))
    else:
        a = st.get("end", 0.0)
        b = a + beats * (0.35 + 1.3 * h.level)
    st["end"] = b % 8
    if loose > 0.5:
        gone = (st["lap"] - a + 0.15) % 8 < (b - a) + 0.30
        np.maximum(run, gone * st["front"], out=run)
        lit = np.clip(run * 1.3 - 0.3, 0, 1) * loose * heard * s.hero_light * (1.0 if st["pull"] < 6 else 0.8)
        rgb *= (1 - 0.9 * lit)[:, None]
        rgb += lit[:, None] * c["linen"]
