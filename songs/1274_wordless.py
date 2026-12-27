"""A type foundry that only casts blanks. Each note taps a bead of quicksilver at the top of the near post. It runs
down, drops into the slot at the foot and cools to a dull lead slug with no letter on it, and the slugs shuffle along
the floor in front of the crowd, up the other front post and back over the top: a whole line saying nothing. Kicks
knock the whole line hot again and each snare flushes it with ink.

The drop prints it. In the last bars only one slug is left, hopping on the beat. Then the front is black and three thick
silver slugs are stamped on it, wet indigo ink squeezed out wide along their edges, and every beat adds another: at
alternate heights on the two posts, sliding in from alternate sides on the rails. A full page is cleared and the next
starts on the other post. Between pages the press runs away, slugs rolling up the front without a stop, or the bare platen
bounces on the posts. Snares ink the rails behind. The second drop's silver is inked over, and a drop that follows
close on another opens with the press already running away."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Wordless", "artist": "Noisia/Halogenix", "bpm": 172.0, "seconds": 346}
SWATCHES = {"silver": "#d6ecff", "lead": "#4a5870", "ink": "#2b14ff", "wet": "#8a6bff"}
LINES = 8  # slugs to an edge in the queue
PRESS = 6  # thick slugs to a page
ORDER = np.array([3, 0, 4, 5, 2, 1])  # when each line is stamped: spread out first, top and bottom are the rails
LOOP = ((5, 1), (1, 3), (3, 7), (7, 6), (6, 4), (4, 5))  # the front first


def setup(cube):
    corner = np.asarray(cube.corner_xyz) * 0.885  # the middle of each truss
    x, y, z = cube.xyz.T.astype(np.float32)
    best, along = np.full(cube.n, 0.30), np.full(cube.n, -9.0)
    for i, (a, b) in enumerate(LOOP):
        way = corner[b] - corner[a]
        long = np.linalg.norm(way)
        way = way / long
        gap = cube.xyz - corner[a]
        far = gap @ way
        off = np.linalg.norm(gap - np.clip(far, 0, long)[:, None] * way, axis=1)
        here = off < best
        best[here], along[here] = off[here], i + np.clip(far[here] / long, 0, 1)
    idx = np.flatnonzero(z > 0.95)
    v = np.clip((1.33 - y[idx]) / 2.66, 0, 0.999) * PRESS
    front = {"idx": idx, "line": v.astype(int), "v": v, "u": np.clip((x[idx] + 1.33) / 2.66, 0, 0.999) * PRESS,
             "rail": np.abs(y[idx]) > 0.94, "right": x[idx] > 0, "end": np.where(y[idx] > 0, 0, PRESS - 1)}
    track = np.flatnonzero(along >= 0)
    post = np.flatnonzero((x > 0.95) & (z > 0.95))
    posts = np.flatnonzero((np.abs(x) > 0.95) & (np.abs(z) > 0.95))
    return {"hero": Hero("lead", 300, 760), "bass": Hero("bass", 45, 260), "score": Score(),
            "track": track, "along": along[track] * LINES, "post": post, "fall": (1.33 - y[post]) / 2.66,
            "rails": np.flatnonzero((np.abs(y) > 0.95) & (z < 0.95)), "roll": 0.0, "snap": 0.0, "kick": 0.0,
            "posts": posts, "post_y": y[posts], "pair": ((x * z) > 0)[posts],
            "front": front, "ago": 999.0, "run": False, "beads": [], "count": 0, "feed": 0.0, "clock": 0.0,
            "born": np.full(64, -99.0), "last": 9.0, "slot": 0.0, "tap": 0.0,
            "sheet": 0, "row": 0, "platen": 0.0, "goal": 0.5, "squeeze": 0.0}


def slug(core, lip, c, silver, ink, inked):
    """Colours of a slug: a silver face with wide wet indigo edges."""
    face = c["silver"] + (c["wet"] - c["silver"]) * inked
    return face * (core * silver)[:, None] + (c["ink"] + c["wet"] * 0.25) * (lip * ink)[:, None]


def page(st, rgb, row, since, c, power, squeeze, inked, only=False):
    """The front, black, with the first ``row`` slugs stamped on it, or only the last of them."""
    p = st["front"]
    turn = ORDER[np.where(p["right"] ^ bool(st["sheet"] % 2), PRESS - 1 - p["line"], p["line"])]
    turn = np.where(p["rail"], ORDER[p["end"]], turn)
    there = turn == (row - 1) % PRESS if only else turn < row
    fresh = turn == (row - 1) % PRESS
    # Down the posts a slug is a band. Along a rail it's a long one, and slides in from one side.
    slide = np.where(fresh, 1 - (1 - min(1.0, since / 0.35)) ** 2, 1.0)
    u = np.where((p["end"] > 0) ^ bool(st["sheet"] % 2), PRESS - p["u"], p["u"])
    off = np.where(p["rail"], np.abs(u - (4.65 * slide - 2.4)) / 4.8, np.abs(p["v"] % 1 - 0.5))
    core = np.clip((0.15 - off) * 40, 0, 1) * there
    lip = np.clip((0.42 - off) * 40, 0, 1) * (off >= 0.15) * there
    hot = fresh * np.exp(-since / 0.5)
    light = slug(core, lip, c, 0.40 + 0.60 * hot, 0.70 + 0.30 * np.maximum(hot, squeeze), inked)
    rgb[p["idx"]] = np.maximum(rgb[p["idx"]], light * power)


def web(st, rgb, c, power, squeeze, snap):
    """The press running away: slugs roll up the front without stopping."""
    p = st["front"]
    off = np.abs((p["v"] / 2 + st["roll"]) % 1 - 0.5)
    edge = 0.32 + 0.05 * squeeze
    core = np.clip((0.11 - off) * 50, 0, 1)
    lip = np.clip((edge - off) * 50, 0, 1) * (off >= 0.11)
    light = slug(core, lip, c, 0.50 + 0.50 * st["kick"], 0.80 + 0.20 * st["kick"], snap)
    rgb[p["idx"]] = np.maximum(rgb[p["idx"]], light * power)


def render(f, rgb):
    st, c = f.state, f.colour
    h, bass = st["hero"], st["bass"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    bass.hear(f.audio, ear, f.dt, s.span)
    if f.discontinuity:
        st["beads"], st["count"], st["feed"] = [], 0, 0.0
        st["born"][:] = -99.0
        st["clock"] = 0.0
    st["clock"] += beats
    st["last"] += beats
    alive = min(1.0, 3 * f.energy)
    storm = s.storm > 0.5
    calm = s.drive < 0.5 and not storm
    second = s.drops > 0 and s.drops % 2 == 0
    if s.drop:
        st["run"] = st["ago"] < 100                      # hard on the heels of the last one
    st["ago"] = s.since
    order = (1, 0, 3, 2) if st["run"] else (2, 3, 1, 0) if second else (0, 1, 2, 3)
    last = s.togo < 16 and s.since > 20                  # the bars before a drop: one slug and nothing else
    scene = -2 if last else order[s.scene % 4] if storm else -1
    casting = scene == -1
    st["snap"] = 1.0 if ear.snap and not calm else st["snap"] * np.exp(-beats / 0.35)
    st["kick"] = 1.0 if ear.beat and not calm else st["kick"] * np.exp(-beats / 0.4)
    st["roll"] += beats * (0.25 + 0.75 * st["kick"])  # it lurches on each beat
    st["squeeze"] = max(st["squeeze"] * np.exp(-beats / 0.45), bass.level * bass.on)

    # --- the caster ---------------------------------------------------------------
    tap = (h.note or (ear.snap and not calm)) and casting
    if tap and st["last"] > 0.95:
        st["last"], st["tap"] = 0.0, 1.0
        st["beads"] = st["beads"][-4:] + [0.0]
    st["tap"] *= np.exp(-beats / 0.5)
    st["slot"] *= np.exp(-beats / 0.7)
    takes = 1.6 if calm else 1.0
    beads = [b + beats / takes for b in st["beads"]]
    for b in beads:
        if b >= 1:
            st["count"] += 1
            st["born"][st["count"] % 64] = st["clock"]
            st["slot"] = 1.0
    st["beads"] = [b for b in beads if b < 1]
    st["feed"] += (st["count"] - st["feed"]) * (1 - np.exp(-beats / 0.16))
    if casting:
        power = alive * s.hero_light
        run = np.zeros(len(st["post"]))
        for b in st["beads"]:
            head = 0.06 + 0.98 * b ** 1.8
            behind = head - st["fall"]
            tail = 0.10 + 0.42 * b  # it stretches as it speeds up
            run = np.maximum(run, (behind > -0.045) * np.clip(1 - behind / tail, 0, 1) ** 1.3)
        run = np.maximum(run, (st["fall"] < 0.13) * (0.16 + 0.84 * max(st["tap"], 0.7 * h.level * h.on)))
        run = np.maximum(run, (st["fall"] > 0.88) * st["slot"])
        rgb[st["post"]] += c["silver"] * (run * power)[:, None]
        n = st["feed"] + 1 - st["along"] * 1.0 + 0.0
        which = np.round(n).astype(int)
        there = (np.abs(n - which) < 0.33) & (which >= 1) & (which <= st["count"]) & (which > st["count"] - 20)
        age = np.where(there, st["clock"] - st["born"][which % 64], 99.0)
        heat = np.exp(-age / 3.5)
        glow = (0.55 if calm else 0.85) * s.light * alive
        rgb[st["track"]] += (c["lead"] * (there * glow)[:, None]
                             + c["silver"] * (there * np.maximum(heat, 0.75 * st["kick"]) * alive * s.hero_light * 0.9)[:, None]
                             + c["ink"] * (there * st["snap"] * glow)[:, None])

    # --- the press ----------------------------------------------------------------
    if s.drop:
        st["sheet"], st["row"], st["platen"], st["goal"] = 0, 3, 0.0, 0.0
    elif (storm or last) and ear.beat:
        st["row"] += 1
        st["goal"] = (0.62, -0.55, 0.05, -0.72, 0.45, -0.2)[ear.beats % 6]
        if st["row"] > PRESS + 4:                        # a full page is struck again for a bar, then cleared
            st["row"], st["sheet"] = 3, st["sheet"] + 1
    st["platen"] += (st["goal"] - st["platen"]) * (1 - np.exp(-beats / 0.12))
    squeeze, since = st["squeeze"], f.audio.beat
    if last:
        page(st, rgb, st["row"], since, c, alive * s.hero_light * 0.8, 0.0, 0.0, only=True)
    elif scene in (0, 2):
        stain = max(0.75 * second, 0.7 * st["snap"] * (scene == 2))
        page(st, rgb, st["row"], since, c, alive, squeeze, stain)
    elif scene == 1:
        web(st, rgb, c, alive, squeeze, 0.7 * st["snap"])
    elif scene == 3:
        # The bare platen: a thick black bar on the posts, wide ink at its lips and silver only beyond that
        off = np.abs(st["post_y"] - st["platen"] * np.where(st["pair"], 1, -1)) - 0.36
        wide = 0.30 + 0.16 * squeeze
        lips = np.clip(off * 30, 0, 1) * np.clip((wide - off) * 30, 0, 1)
        sheen = np.clip((off - wide) * 30, 0, 1) * np.clip((wide + 0.17 - off) * 30, 0, 1)
        rgb[st["posts"]] = slug(sheen, lips, c, 0.45 + 0.55 * st["kick"], 1.0, 0.0) * alive
    if storm and not last:                               # the snare inks everything behind the page
        rgb[st["rails"]] = np.maximum(rgb[st["rails"]], (c["ink"] + c["wet"] * 0.3) * (0.7 * st["snap"] * alive))
    np.clip(rgb, 0, 1, out=rgb)
