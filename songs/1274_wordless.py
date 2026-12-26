"""A type foundry that only casts blanks. Each note taps a bead of quicksilver at the top of the near post. It runs
down, drops into the slot at the foot and cools to a dull lead slug with no letter on it, and the slugs shuffle along
the floor in front of the crowd, up the other front post and back over the top: a whole line saying nothing. Kicks
knock the whole line hot again and each snare flushes it with ink.

The drop prints it. A bright silver page is set on the front of the cube, and every beat stamps one more line of solid
black blanks across it, wet indigo ink squeezing out along the edges, spread out at first and then filling in, until only slits and the silver corners are left.
Then a clean page slides in. Between pages the press runs away, blank lines rolling up the front without a stop while
the caster pours a slug a beat, or the bare platen bounces on the posts and snares ink the rails. The second drop starts with two pages fed in opposite directions, and its silver is inked over."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Wordless", "artist": "Noisia/Halogenix", "bpm": 172.0, "seconds": 346}
SWATCHES = {"silver": "#d6ecff", "lead": "#4a5870", "ink": "#2b14ff", "wet": "#8a6bff"}
LINES = 8  # to a page, and slugs to an edge
ORDER = np.array([7, 0, 3, 5, 1, 4, 6, 2])  # when each line is printed: spread out first, so it's striped at once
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
    pages = []
    for depth, side in ((z, x), (x, -z), (-z, -x), (-x, z)):  # front, right, back, left
        idx = np.flatnonzero(depth > 0.95)
        v = np.clip((1.33 - y[idx]) / 2.66, 0, 0.999) * LINES
        u = np.clip((side[idx] + 1.33) / 2.66, 0, 0.999) * LINES
        pages.append({"idx": idx, "line": v.astype(int), "v": v, "u": u,
                      "body": (np.abs(v % 1 - 0.5) < 0.37), "slit": np.abs(u % 1 - 0.5) > 0.40,
                      "rail": np.abs(y[idx]) > 0.94, "margin": (np.abs(side[idx]) > 1.28) & (np.abs(y[idx]) > 0.94),
                      "edge": np.clip(1 - np.abs(np.abs(v % 1 - 0.5) - 0.37) / 0.16, 0, 1)})
    track = np.flatnonzero(along >= 0)
    post = np.flatnonzero((x > 0.95) & (z > 0.95))
    posts = np.flatnonzero((np.abs(x) > 0.95) & (np.abs(z) > 0.95))
    return {"hero": Hero("lead", 300, 760), "bass": Hero("bass", 45, 260), "score": Score(),
            "track": track, "along": along[track] * LINES, "post": post, "fall": (1.33 - y[post]) / 2.66,
            "rails": np.flatnonzero(np.abs(y) > 0.95), "roll": 0.0, "snap": 0.0, "kick": 0.0,
            "posts": posts, "post_y": y[posts], "pair": ((x * z) > 0)[posts],
            "pages": pages, "beads": [], "count": 0, "feed": 0.0, "clock": 0.0,
            "born": np.full(64, -99.0), "last": 9.0, "slot": 0.0, "tap": 0.0,
            "press": 9.0, "sheet": 0, "row": 0, "page_age": 0.0, "platen": 0.0, "goal": 0.5, "squeeze": 0.0}


def page(st, rgb, sheet, row, since, c, power, squeeze, inked, upward):
    """One silver page with the first ``row`` lines printed."""
    p = st["pages"][sheet % 4]
    line = ORDER[LINES - 1 - p["line"] if upward else p["line"]]
    printed = p["body"] & (line < row) & ~(p["rail"] & p["slit"])
    fresh = line == row - 1
    bed = np.where(p["margin"], 0.95, 0.55) * ~(printed & ~p["margin"])
    turn = np.clip((st["page_age"] * 2.4 * LINES - p["u"]) * 1.5, 0, 1)  # the sheet slides in from one side
    bed = bed * turn * power
    tone = c["silver"] + (c["wet"] * 0.8 - c["silver"]) * inked
    light = tone * bed[:, None]
    # Ink squeezed out along the newest line, a trace of it on the older ones
    ooze = p["edge"] * (fresh * (0.35 + 1.1 * squeeze) * np.exp(-since / 1.6) + 0.45 * (line < row - 1))
    light += c["ink"] * (ooze * power * 1.3)[:, None]
    light += c["wet"] * (fresh * p["edge"] * squeeze * power * 0.6)[:, None]
    rgb[p["idx"]] = np.maximum(rgb[p["idx"]], light)


def web(st, rgb, sheet, c, power, squeeze, snap):
    """The press running away: blank black lines roll up the page without stopping."""
    p = st["pages"][sheet % 4]
    v = (p["v"] / 2 + st["roll"]) % 1
    d = np.abs(v - 0.5) - (0.20 + 0.10 * squeeze)  # below 0 is a black slug
    lit = np.clip(d / 0.02, 0, 1)
    lip = np.clip(1 - np.abs(d) / 0.07, 0, 1)
    light = (c["silver"] + (c["wet"] - c["silver"]) * snap) * (lit * 0.8 * power)[:, None]
    light += c["ink"] * (lip * power * (0.4 + squeeze))[:, None]
    rgb[p["idx"]] = np.maximum(rgb[p["idx"]], light)


def render(f, rgb):
    st, c = f.state, f.colour
    h, bass = st["hero"], st["bass"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    bass.hear(f.audio, ear, f.dt, s.span)
    if f.discontinuity:
        st["beads"], st["count"], st["feed"], st["press"] = [], 0, 0.0, 9.0
        st["born"][:] = -99.0
        st["clock"] = 0.0
    st["clock"] += beats
    st["last"] += beats
    st["press"] += beats
    st["page_age"] += beats
    alive = min(1.0, 3 * f.energy)
    storm = s.storm > 0.5
    calm = s.drive < 0.5 and not storm
    second = s.drops > 0 and s.drops % 2 == 0
    scene = ((2, 0, 1, 3) if second else (0, 1, 2, 3))[s.scene % 4] if storm else -1
    casting = scene in (-1, 1)
    st["snap"] = 1.0 if ear.snap and not calm else st["snap"] * np.exp(-beats / 0.35)
    st["kick"] = 1.0 if ear.beat and not calm else st["kick"] * np.exp(-beats / 0.4)
    st["roll"] += beats * (0.25 + 0.75 * st["kick"])  # it lurches on each beat
    st["squeeze"] = max(st["squeeze"] * np.exp(-beats / 0.45), bass.level * bass.on)

    # --- the caster ---------------------------------------------------------------
    tap = ear.beat if scene == 1 else (h.note or (ear.snap and not calm)) and casting
    if tap and st["last"] > (0.7 if scene == 1 else 0.95):
        st["last"], st["tap"] = 0.0, 1.0
        st["beads"] = st["beads"][-4:] + [0.0]
    st["tap"] *= np.exp(-beats / 0.5)
    st["slot"] *= np.exp(-beats / 0.7)
    takes = 0.7 if scene == 1 else 1.6 if calm else 1.0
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
        there = (np.abs(n - which) < 0.33) & (which >= 1) & (which <= st["count"]) & (which > st["count"] - (30 if scene == 1 else 20))
        age = np.where(there, st["clock"] - st["born"][which % 64], 99.0)
        heat = np.exp(-age / (6.0 if scene == 1 else 3.5))
        glow = (0.55 if calm else 0.85) * s.light * alive
        rgb[st["track"]] += (c["lead"] * (there * glow)[:, None]
                             + c["silver"] * (there * np.maximum(heat, 0.75 * st["kick"]) * alive * s.hero_light * 0.9)[:, None]
                             + c["ink"] * (there * st["snap"] * glow)[:, None])

    # --- the press ----------------------------------------------------------------
    if s.drop:
        st["press"], st["sheet"], st["row"], st["page_age"], st["platen"], st["goal"] = 0.0, 0, 3, 0.5, 0.0, 0.0
    elif storm and ear.beat:
        st["row"] += 1
        st["goal"] = (0.62, -0.55, 0.05, -0.72, 0.45, -0.2)[ear.beats % 6]
        if st["row"] > LINES + 1:
            st["row"], st["page_age"] = 1, 0.0
            st["sheet"] = (st["sheet"] + 1) % 3
    st["platen"] += (st["goal"] - st["platen"]) * (1 - np.exp(-beats / 0.12))
    squeeze, since = st["squeeze"], f.audio.beat
    if scene in (0, 2):
        power = alive * (0.80 + 0.20 * np.exp(-since / 0.3))
        stain = max(0.75 * (second and scene == 0), 0.7 * st["snap"])
        page(st, rgb, 0, st["row"], since, c, power, squeeze, stain, False)
        # Its twin is on another face each time, and in the second scene it's fed the other way
        page(st, rgb, 1 + st["sheet"], st["row"], since, c, power * 0.75, squeeze, 0.9 if scene == 2 else 0.0, scene == 2)
    elif scene == 1:
        web(st, rgb, 0, c, alive, squeeze, st["snap"])
        web(st, rgb, 2, c, alive * 0.6, squeeze, st["snap"])
    if scene == 3 or st["press"] < 2.0:
        # The bare platen: a thick black bar on the posts, silver only near it, ink at its lips
        place = st["platen"] * np.where(st["pair"], 1, -1)
        off = np.abs(st["post_y"] - place) - (0.42 if scene == 3 else 0.16 + 0.35 * min(1.0, st["press"]))
        bar = off > 0
        lips = bar * np.clip(1 - off / (0.10 + 0.22 * squeeze), 0, 1)
        sheen = bar * np.clip(1.3 - off / 0.62, 0, 1) * (1 - lips)
        show = alive * (1.0 if scene == 3 else np.clip(2 - st["press"], 0, 1))
        light = c["silver"] * (sheen * 0.85 * show)[:, None] + (c["ink"] + c["wet"] * 0.6) * (lips * show)[:, None]
        rgb[st["posts"]] = np.maximum(rgb[st["posts"]] * (1.0 if scene != 3 else 0.0), light)
        if scene == 3:
            rgb[st["rails"]] = np.maximum(rgb[st["rails"]], (c["ink"] + c["wet"] * 0.4) * (0.9 * st["snap"] * alive))
    np.clip(rgb, 0, 1, out=rgb)
