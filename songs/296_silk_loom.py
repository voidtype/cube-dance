"""A silk loom. The strips on the four posts are the warp, thirty-two fine jade threads standing upright in the
dark. Each lead note throws the shuttle, an ivory sliver that shoots round the frame at the height of the work,
and each pass packs one more emerald row on to the cloth growing up from the floor. The kick is the beater,
knocking the fresh edge down.

At the drop every other thread is lifted, odd ones up and even ones down, and in the gap between them the finished cloth
shows what was woven into it all along: a tall lozenge on each post, cut into threads that slide apart and close
again as the sheds change over. Every eight bars the silk is handled another way: the shed, a bolt of cloth pulled loose and billowing
through the cube, then wound round it as a ribbon. The second drop has two cloths, jade and gold, crossing. In the breakdown
one long fold of silk hangs in the air and the lead runs along its edge.
"""
import numpy as np

from cube_dance.program import Knob
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Green Silk", "artist": "Mohican Sun", "bpm": 174.0, "seconds": 245}
SWATCHES = {"jade": "#19c98a", "emerald": "#00a63a", "deep": "#00573d", "ivory": "#fff6d8", "gold": "#e8b830"}
KNOBS = {"sheen": Knob(1.0, 0.3, 1.4), "flow": Knob(1.0, 0.2, 2.0)}
ROWS = 24
ROW = 2.7 / ROWS


def add(rgb, tone, much):
    """Add a colour, touching only the lights that get any."""
    lit = np.flatnonzero(much > 0.004)
    rgb[lit] += np.asarray(tone, np.float32) * much[lit, None].astype(np.float32)


def hard(d, soft=0.025):
    return np.clip(0.5 - d / (2 * soft), 0, 1)


def setup(cube):
    at = Place(cube)
    x, y, z = cube.xyz.T.astype(np.float32)
    thread = np.zeros(cube.n, int)
    for q in range(4):  # number the threads of each post going round it
        runs = [r for r in cube.runs if at.post[r.start] and at.quarter[r.start] == q]
        runs.sort(key=lambda r: np.arctan2(z[r].mean() - 1.15 * np.sign(z[r.start]), x[r].mean() - 1.15 * np.sign(x[r.start])))
        for i, r in enumerate(runs):
            thread[r] = i
    around = at.around.astype(np.float32)
    row = np.clip(np.floor((y + 1.35) / ROW), 0, ROWS - 1).astype(int)
    weave = ((y + 1.35) / ROW % 1 < 0.66).astype(np.float32)  # a gap between the rows
    return {"hero": Hero("lead", 290, 900), "score": Score(fade=True), "at": at, "x": x, "y": y, "z": z,
            "odd": thread % 2 == 1, "first": at.post & (thread % 2 == 0), "around": around,
            "off_post": np.abs((around * 4) % 1 - 0.5) / 4, "row": row, "weave": weave,
            "rows": 1.0, "packed": 1, "shuttles": [], "side": 1, "beater": 9.0, "shed": 0.0, "flow": 0.0, "rate": 0.2}


def fold(st, w, lean):
    """Metres to a loose sheet of silk: two slow waves through a sheet across the cube."""
    x, y, z = st["x"], st["y"], st["z"]
    across, along = x * np.float32(np.cos(lean)) + z * np.float32(np.sin(lean)), z * np.float32(np.cos(lean)) - x * np.float32(np.sin(lean))
    return y - 0.90 * np.sin(1.7 * across - float(w)) - 0.42 * np.sin(2.3 * along + float(1.37 * w))


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, y, at, around = s.ear, st["y"], st["at"], st["around"]
    beats = f.dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["shuttles"], st["packed"], st["rows"] = [], 1, 1.0
    storm = float(s.storm) if s.drops else 0.0
    rest = float((1 - s.drive) * np.clip(s.calm / 8, 0, 1)) if s.drops else 0.0
    loom = max(0.0, 1 - 1.4 * storm) * (1 - rest)
    st["flow"] += way * beats * k["flow"] * (0.22 + 0.22 * ear.thump * s.drive)
    st["beater"] = 0.0 if ear.beat and ear.beats % 2 == 0 else st["beater"] + beats

    # --- the lead throws the shuttle ---
    if h.note:
        st["side"] = -st["side"]
        st["packed"] += 1
        if st["packed"] > ROWS * 0.72:  # off the loom, and start again
            st["packed"] = 1
        st["shuttles"] = st["shuttles"][-2:] + [[0.0, st["side"], 0.125 + 0.25 * (st["packed"] % 4), 2 * h.pitch - 1]]
    st["rows"] += (st["packed"] - st["rows"]) * (1 - np.exp(-beats / 0.5))

    # --- the loom: threads, cloth and the beater ---
    edge = -1.35 + ROW * st["rows"]
    if loom > 0.01:
        breath = 0.5 + 0.5 * np.sin(0.35 * st["flow"] * 6.28 + 9.0 * at.lane)
        add(rgb, c["jade"], st["first"] * (y > edge) * loom * alive * (0.13 + 0.16 * breath + 0.18 * h.shine))
        cloth = hard(y - edge) * st["weave"]
        twill = 0.45 + 0.55 * ((st["row"] + (around * 48).astype(int)) % 4 < 2)
        add(rgb, c["emerald"], cloth * twill * loom * alive * 0.42)
        # The beater comes down the threads and knocks the last row home
        drop = edge + 0.75 * max(0.0, 1 - st["beater"] / 0.5) ** 2
        add(rgb, c["gold"], at.post * hard(np.abs(y - float(drop)) - 0.03) * loom * alive * s.drive * max(0.0, 1 - st["beater"] / 1.6) * 0.8)

    # --- the breakdown: one fold hanging in the air ---
    if rest > 0.01:
        d = fold(st, 1.1 * st["flow"] * 1.6, 0.5)
        add(rgb, c["deep"], hard(np.abs(d) - 0.34) * rest * alive * 0.55)
        add(rgb, c["jade"], hard(np.abs(d - 0.30) - 0.06) * rest * alive * k["sheen"] * 0.85)
        run = hard(np.abs(d - 0.30) - 0.11)
        near = np.clip(1.4 - 5 * np.abs((around - st["flow"] * 0.25 - 0.5 * h.pitch + 0.5) % 1 - 0.5), 0, 1)
        add(rgb, c["ivory"], run * near * float(h.shine * rest * alive * s.hero_light))

    # --- the drop ---
    if storm > 0.02:
        act = s.scene % 3 if s.since < 900 else 0
        twice = s.drops > 1
        much = storm * alive * k["sheen"]
        # The shed opens on the drop and changes over every two beats
        goal = 1.0 if ear.beats // 2 % 2 == 0 else -1.0
        st["shed"] += (goal - st["shed"]) * (1 - np.exp(-beats / 0.22))
        opened = float(np.clip(s.since / 1.5, 0, 1))
        if act == 0:
            # One tall lozenge woven down each post, cut into eight threads that slide past each other
            lift = np.where(st["odd"], np.float32(0.34), np.float32(-0.34)) * float(st["shed"] * opened)
            v = (y + lift) / 1.35 + float(0.5 + 0.12 * st["flow"])
            v -= np.floor(v) + 0.5
            post = np.abs(v) * 3.0 + st["off_post"] / 0.052
            # and one along each rail, the roof's and the floor's drawn apart
            slide = np.where(y > 0, np.float32(1), np.float32(-1)) * float(0.028 * st["shed"] * opened)
            g = around + slide
            rail = np.abs(g - np.rint(4 * g) / 4) / 0.042
            shape = np.where(at.post, post, rail) + 9.0 * at.corner
            sheen = 0.72 + 0.28 * np.sin(6.283 * (around - float(st["flow"]) * 0.8) + 2 * y)
            body = hard(shape - 1.0, 0.04)
            heart = hard(shape - 0.42, 0.04)
            add(rgb, c["jade"], (body - heart) * much * sheen * (0.75 + 0.25 * ear.thump))
            add(rgb, c["gold"] if twice else c["emerald"], heart * much * 0.85)
        elif act == 1:
            for i in range(1 + twice):
                d = fold(st, (3.2 if i == 0 else -2.6) * st["flow"], 0.4 + 1.5 * i)
                width = 0.36 + 0.08 * ear.thump
                slope = np.clip(0.5 + d / (2 * width), 0, 1)  # bright along the top, falling to shade
                add(rgb, c["gold"] if i else c["jade"], hard(np.abs(d) - width) * (0.18 + 0.82 * slope**2) * much)
        else:
            for i in range(1 + twice):
                turn = (around * (1 - 2 * i) + y * 0.42 - float(st["flow"]) * 0.42) % 1
                body = hard(np.abs(turn - 0.5) - 0.15, 0.01)
                hem = hard(np.abs(np.abs(turn - 0.5) - 0.13) - 0.02, 0.01)
                stripe = 0.35 + 0.65 * (st["row"] % 3 == 0)
                add(rgb, c["gold"] if i else c["emerald"], body * stripe * much * 0.75)
                add(rgb, c["jade"], hem * much * 0.8)
        if s.since < 2.5:  # the lifted threads snap taut
            up = -1.35 + 2.8 * min(1.0, s.since / 1.2)
            taut = at.post * np.where(st["odd"], y < up, -y < up) * np.exp(-s.since / 0.8)
            add(rgb, c["ivory"], taut * alive * 0.6)

    # --- the shuttle, over everything ---
    rgb *= (1 - 0.35 * float(h.shine)) * s.light
    for one in st["shuttles"]:
        one[0] += beats
        if one[0] > 1.7:
            continue
        height = float(edge * loom + (1 - loom) * 0.85 * one[3])
        gone = one[0] / 1.1 * 0.5  # half way round and out
        behind = (one[1] * (around - one[2]) - gone + 0.5) % 1 - 0.5
        head = hard(np.abs(behind) - 0.035, 0.006)
        tail = np.clip(1 + behind / 0.22, 0, 1) * (behind < 0)
        level = hard(np.abs(y - height) - 0.10)
        floor = (~at.post) * (np.abs(y - (1.15 if height > 0.3 else -1.15)) < 0.25)  # along the rails between posts
        path = np.maximum(level, floor)
        fade = float(np.clip((1.7 - one[0]) / 0.6, 0, 1) * alive * s.hero_light)
        add(rgb, c["ivory"], path * head * fade * 1.2)
        add(rgb, c["jade"] * 0.6 + c["ivory"] * 0.4, path * tail**2 * fade * 0.55)
