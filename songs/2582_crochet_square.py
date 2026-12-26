"""A crochet blanket with no intention of stopping. Two silver hooks start in the middle of the front floor and work
outward stitch by stitch, a skip for every sung syllable: sunflower round the floor, coral up the low posts, mint up the
high ones, violet round the ceiling, while the oldest rows unravel behind them. Kicks puff up the even stitches, snares the odd.
At the drop the blanket is flung open: square within square runs from the middle of every edge into the corners, one row a
beat, and the snare tucks it in with cream knots. Later it becomes a patchwork of eight granny squares, then a shaken sheet."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "We Can Have It All - Sigma Remix", "artist": "Danny Byrd", "bpm": 175.0, "seconds": 337}
SWATCHES = {"sun": "#ffb400", "coral": "#ff3b30", "mint": "#19e896", "violet": "#7a2cff", "silver": "#e4f0ff", "cream": "#ffe2b0"}


def setup(cube):
    g = Place(cube)
    x, y, z = (np.asarray(v, np.float32) for v in (g.x, g.y, g.z))
    ax, ay, az = np.abs(x), np.abs(y), np.abs(z)
    # Floor and ceiling: how far round from the middle of the front, 0 to 1 at the middle of the back
    side = ax > az
    half = np.where(side, 1 + (1 - z), np.where(z > 0, ax, 3 + (1 - ax))) / 4
    flat = ay > 0.72
    row = np.where(flat, np.where(y > 0, 3, 0), np.where(y > 0, 2, 1))
    climb = np.where(y > 0, y, y + 0.72) / 0.72
    order = row + np.clip(np.where(flat, half, climb), 0, 0.999)
    # Stitches: scallops, wide on the outer rail and pinched on the inner one
    cell = np.where(flat, half * 20, climb * 4)
    deep = np.where(flat, (1 - ay) / 0.28, (1 - np.maximum(ax, az)) / 0.28)
    puff = np.abs(cell % 1 - 0.5) + 0.14 * np.clip(deep, 0, 1)
    third = np.minimum(np.minimum(ax, ay), az)  # along any edge, 0 in its middle
    sign = np.where((x > 0) ^ (y > 0) ^ (z > 0), 1.0, -1.0)
    # Once round the front frame, clockwise from the bottom left
    loop = np.where(ay > ax, np.where(y > 0, 1 + (x + 1) / 2, 3 + (1 - x) / 2), np.where(x > 0, 2 + (1 - y) / 2, (y + 1) / 2)) % 4
    f32 = lambda v: np.asarray(v, np.float32)
    return {"hero": Hero("voice", 260, 1300), "score": Score(), "order": f32(order), "even": np.floor(cell).astype(int) % 2 == 0,
            "puff": f32(puff), "row": row, "third": f32(third), "sign": f32(sign), "loop": f32(loop), "front": z > 0.68,
            "x": x, "y": y, "z": z, "arm": f32(g.arm), "gap": f32(g.gaps.min(axis=1)), "work": 0.25, "hook": 0.0, "hook_to": 0.0,
            "kick": 0.0, "snare": 0.0, "throw": 0.0, "to": 0.0, "k_gap": 9.0, "s_gap": 9.0}


def render(f, rgb):
    q, c = f.state, f.colour
    h = q["hero"]
    s = q["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        q.update(work=0.25, hook=0.0, hook_to=0.0, throw=0.0, to=0.0)
    alive = min(1.0, 4 * f.energy)
    # One puff for each main hit, so quick breaks swell and don't flicker
    for name, gap, hit in (("kick", "k_gap", ear.kick or ear.beat and s.drive > 0.3), ("snare", "s_gap", ear.snap)):
        q[gap] += beats
        if hit and q[gap] > 1.6:
            q[name], q[gap] = 1.0, 0.0
        else:
            q[name] *= np.exp(-beats / 0.55)
    kick, snare = q["kick"], q["snare"]
    yarn = np.stack([c[k] for k in ("sun", "coral", "mint", "violet")])
    storm = float(np.clip((s.storm - 0.42) / 0.1, 0, 1))
    build = float(np.clip(s.togo / 8, 0.12, 1)) if s.togo < 8 else 1.0

    # --- working the blanket, round by round
    q["work"] += (beats * (0.035 + 0.05 * s.drive) + 0.07 * h.note) * (alive > 0.1)
    work = q["work"]
    if storm < 0.99:
        behind = (work - q["order"]) % 4  # how long ago each stitch was made
        done = behind < min(work, (1.0 + 0.75 * s.drive) * build)
        grow = np.where(q["even"], 0.29 + 0.15 * kick, 0.29 + 0.15 * snare)
        glow = np.where(q["even"], 0.55 + 0.45 * kick, 0.55 + 0.45 * snare)
        stitch = (q["puff"] < grow) & done
        lap = ((work - behind) // 4).astype(int)  # each lap of the cube shifts the colours by one
        rgb += yarn[(q["row"] + lap) % 4] * (stitch * glow * (alive * (1 - storm)))[:, None]

    # --- flung open
    if ear.beat:
        q["to"] += 0.5
    q["throw"] += (q["to"] - q["throw"]) * (1 - np.exp(-beats / 0.22))
    if storm > 0.01:
        go, kind = q["throw"], (s.scene + max(0, s.drops - 1)) % 3
        if kind == 0:  # square within square, out from the middle of every edge, the front first
            far = q["third"] * 1.7 + (1 - q["z"]) * 0.8
        elif kind == 1:  # eight granny squares, neighbours opening and closing against each other
            far = q["gap"] * 3.6 * q["sign"]
        else:  # held by its hem and shaken
            far = q["y"] * 1.5 + 0.9 * np.sin(2.6 * q["x"] + 1.57 * go) + 0.5 * q["z"]
        rows = far - go
        which = np.floor(rows)
        part = rows - which
        wide = 0.29 + 0.09 * kick + 0.04 * ear.rumble
        body = (part < wide) * (0.8 + 0.2 * kick)
        body = body * np.where(part < 0.07, 0.35, 1.0)  # a darker seam where the rows join
        if s.since < 3:
            body = body * (q["third"] + 0.4 * (1 - q["z"]) < 0.5 + 1.1 * s.since) * 1.3
        rgb += yarn[which.astype(int) % 4] * (body * storm * alive)[:, None]
        knot = (q["arm"] < 0.30) * (snare * storm * alive)
        rgb *= (1 - 0.6 * knot)[:, None]
        rgb += c["cream"] * (0.55 * knot)[:, None]
    rgb *= s.light

    # --- the hook, quick and silver, always on top
    shine = (0.45 + 0.55 * h.level) * s.hero_light * alive
    if storm < 0.99:
        lead = np.abs((q["order"] - work + 2) % 4 - 2)
        m = np.clip(3 - lead / 0.045, 0, 1) * (1 - storm) * shine
        rgb *= (1 - m)[:, None]
        rgb += c["silver"] * m[:, None]
    q["hook_to"] += 0.5 * h.note + 0.12 * beats
    q["hook"] += (q["hook_to"] - q["hook"]) * (1 - np.exp(-beats / 0.25))
    if storm > 0.01:
        m = np.zeros_like(q["y"])
        for k in (0.0, 2.0):
            back = (q["hook"] + k - q["loop"]) % 4
            m += np.where(back < 0.16, 1.0, np.clip(1 - back / 0.6, 0, 1) * 0.5)
        m = np.minimum(m, 1) * q["front"] * shine * storm
        rgb *= (1 - m)[:, None]
        rgb += c["silver"] * m[:, None]
