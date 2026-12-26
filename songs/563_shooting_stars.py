"""A clear night with meteors, every one on the same slant: thin mint and silver scratches that only ever travel
right, down and forward along single strips, gone before you can point. At the drop a lilac star plunges down one
post and stops dead halfway. It hangs there while the shower streams past, flaring with every note of the riff and
throwing a thin glint across the other posts, then it falls upwards and burns in the corner it came from. On the
next drop the whole sky runs backwards: the scratches climb, and two stars hang at opposite posts.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Shooting Stars", "artist": "Bag Raiders", "bpm": 125, "seconds": 235}
SWATCHES = {"mint": "#58ffc0", "silver": "#cfe0ff", "lilac": "#a040ff", "core": "#e2b8ff", "night": "#28489a"}
MOST = 46
# The slant: along x, down y, along z. Corner numbers hold one bit for each (x 4, y 2, z 1).
TOP, AXES = 2, (4, 2, 1)
POSTS = (7, 2, 6, 3)                                  # the top corner of each post, opposite ones side by side


def setup(cube):
    run = np.zeros(cube.n, int)
    for i, part in enumerate(cube.runs):
        run[part] = i
    lanes = {}
    for a in range(8):
        for bit in AXES:
            if (a ^ TOP) & bit:
                continue                              # it would go against the slant
            pixels, along = cube.route(a, a ^ bit)
            keep = ~cube.corners[pixels]
            pixels, along = pixels[keep], along[keep]
            lanes[a, a ^ bit] = [(pixels[run[pixels] == r], along[run[pixels] == r].astype(np.float32))
                                 for r in np.unique(run[pixels])]
    at = Place(cube)
    sky = np.flatnonzero(at.grain > 0.991)
    return {"hero": Hero("lead", 300, 1400), "score": Score(), "xyz": cube.xyz.astype(np.float32), "lanes": lanes,
            "rng": cube.rng, "sky": sky, "phase": cube.rng.random(len(sky)) * 6.28, "falling": [], "owed": 0.0,
            "clock": 0.0, "turn": 0, "flare": 0.0, "wait": 9.0, "sweep": 0.0, "corner": cube.corner,
            "tops": cube.corner_xyz, "post": np.flatnonzero(cube.posts), "burn": np.zeros(8), "hung": 0.0}


def send(st, speed, tail, tint, whole=False):
    """One more scratch: a corner to start from and the edges it'll take, always with the slant."""
    rng = st["rng"]
    if len(st["falling"]) >= MOST:
        return
    order = rng.permutation(3)
    here = TOP
    skip = 0 if whole else int(rng.integers(0, 2))
    if skip:
        here ^= AXES[order[0]]
    path = []
    for k in order[skip:]:
        there = here ^ AXES[k]
        lane = st["lanes"][here, there]
        path.append(lane[int(rng.integers(len(lane)))])
        here = there
    st["falling"].append([0.0, speed * rng.uniform(0.85, 1.2), tail, tint, path])


def star(st, c, rgb, top, y, size, flare, power):
    """A hard bright middle with long thin spikes up and down the post, and a glint level with it all round."""
    xyz, post = st["xyz"], st["post"]
    x, _, z = st["tops"][top]
    p = xyz[post]
    side = np.maximum(np.abs(p[:, 0] - x), np.abs(p[:, 2] - z)) < 0.4
    away = np.abs(p[:, 1] - np.float32(y))
    middle = side * np.clip((size - away) / 0.03, 0, 1)
    heart = side * np.clip((0.35 * size - away) / 0.03, 0, 1)
    spike = side * np.clip(1 - away / (size + 0.12 + 0.60 * flare), 0, 1) ** 2
    glint = ~side * np.clip((0.09 - away) / 0.02, 0, 1) * flare
    rgb[post] += (np.outer(middle * 0.85, c["lilac"]) + np.outer(heart, c["core"]) + np.outer(spike * 0.9 + glint * 0.8, c["lilac"])).astype(np.float32) * np.float32(power)


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    if f.discontinuity:
        st["falling"].clear()
        st.update(clock=0.0, owed=0.0, hung=0.0)
        st["burn"][:] = 0
    b = 0.0 if f.freeze else f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    wild = s.storm > 0.5
    back = (s.drops > 0 and s.drops % 2 == 0) != f.reverse   # the second time, the sky runs backwards
    st["wait"] += b
    st["clock"] += b
    st["sweep"] += b
    if s.drop:
        st["clock"] = 0.0
        st["falling"].clear()
        for k in range(12):                           # and the shower breaks with it
            send(st, 1.6, 1.0, k % 3 == 0, whole=True)
    if h.note:
        st["flare"] = 1.0
    st["flare"] *= np.exp(-b / 0.35)
    st["burn"] *= np.exp(-b / 1.6)

    # --- a few fixed stars, so the dark has some depth ---
    glow = 0.13 + 0.10 * np.sin(st["phase"] + st["sweep"] * 0.7)
    rgb[st["sky"]] += np.outer(glow * alive, c["silver"] * 0.6 + c["night"]).astype(np.float32)

    # --- who falls next ---
    if alive > 0.2 and b:
        if wild:
            if s.scene % 2 and s.since > 1:           # every other scene they come in volleys, one a half bar
                if ear.beat and ear.beats % 2 == 0:
                    for k in range(15):
                        send(st, 1.5, 1.0, k % 3 == 0, whole=True)
            else:
                st["owed"] += 8.0 * b
                while st["owed"] >= 1:
                    st["owed"] -= 1
                    send(st, 1.35, 0.85, st["rng"].random() < 0.35)
        elif (h.note or ear.snap) and st["wait"] > (0.45 if s.drive > 0.5 else 0.95):
            st["wait"] = 0.0
            for k in range(2 if s.drive > 0.5 else 1):
                send(st, 1.5, 1.2, st["rng"].random() < 0.5, whole=True)
    for one in st["falling"]:
        one[0] += one[1] * b
        head, _, tail, tint, path = one
        shade = c["silver"] if tint else c["mint"]
        for k, (pixels, along) in enumerate(path):
            if back:                                  # the same road, walked from its far end
                k, along = len(path) - 1 - k, 1 - along
            if not k - 0.05 < head < k + 1 + tail:
                continue
            late = head - k - along
            on = (late >= 0) & (late < tail)
            light = on * (np.clip(1 - late / tail, 0, 1) ** 1.4 * 0.85 + (late < 0.10) * 0.5)
            rgb[pixels] += np.outer(light * alive, shade).astype(np.float32)
    st["falling"] = [x for x in st["falling"] if x[0] < len(x[4]) + x[2]]
    if wild:
        rgb *= np.float32(1 - 0.30 * h.level)         # the shower makes room for the riff
    rgb *= np.float32(s.light)

    # --- the star that stops ---
    st["hung"] += (wild - st["hung"]) * (1 - np.exp(-b / (0.1 if wild else 1.5)))
    power = st["hung"] * alive * s.hero_light
    cycle, part = divmod(st["clock"], 16)
    st["turn"] = turn = int(cycle) % 4
    # Opposite posts hold different heights, so it never reads as a ring
    pair = (POSTS[turn], POSTS[turn ^ 1])[:2 if s.drops > 1 and s.drops % 2 == 0 else 1]
    for j, top in enumerate(pair):
        stop = 0.28 if j == 0 else -0.42
        begin, end = (-1.1, 1.1) if back else (1.1, 1.1)
        if part < 0.35:                               # a plunge, and no easing at all at the end of it
            y = begin + (stop - begin) * part / 0.35
        elif part < 12:
            y = stop
        else:
            y = stop + (end - stop) * min(1.0, ((part - 12) / 1.75) ** 2.5)
        landed = part > 13.75
        if landed and wild:
            st["burn"][top] = max(st["burn"][top], 0.55 + 0.45 * st["flare"])
        shock = np.exp(-max(0.0, part - 0.35) / 0.5) if part >= 0.35 else 0.0
        if power > 0.02 and not landed:
            size = 0.20 + 0.08 * h.level + 0.20 * shock
            star(st, c, rgb, top, y, size, max(st["flare"], shock), power)
            going = part < 0.35 or part > 12.4
            if going:                                 # a solid tail behind it while it travels
                x, _, z = st["tops"][top]
                p = st["xyz"][st["post"]]
                low, high = sorted((y, begin if part < 0.35 else stop))
                tail = (np.maximum(np.abs(p[:, 0] - x), np.abs(p[:, 2] - z)) < 0.4) & (p[:, 1] > low) & (p[:, 1] < high)
                rgb[st["post"]] += np.outer(tail * np.float32(0.6 * power), c["lilac"])
    # Before the drop it's only a corner that answers the tune
    if not wild and s.drops:
        top = POSTS[turn]
        st["burn"][top] = max(st["burn"][top], 0.7 * h.level * h.shine)
    for top in np.flatnonzero(st["burn"] > 0.03):
        rgb[st["corner"][top]] += (c["lilac"] * np.float32(st["burn"][top] * alive * s.hero_light)).astype(np.float32)
