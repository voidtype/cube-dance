"""A spider waiting. A silver web with dew on it is spun one patient strand at a time round the front of the
cube, then nothing: one violet dot sits still in the top corner. Each note of the lead tugs a far strand, and
the tug runs down the thread to the dot, which twitches.

Before the drop only the dot is left, then not even that. At the drop it is suddenly somewhere else, huge,
legs out, and the web shudders away from it. It never walks there: every second beat it has already pounced.
Then it hunts a white fly round the frame, then sits at the top and reels the silk in. After the second drop
there turn out to be two of them.

While the bass is there the web thickens: round hoops of silk grow out from the spider over every side of the
cube, as thick as the bass is loud, jumping outward on each kick, and the snare shakes the dew loose at the front.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Patience (Original Mix)", "artist": "Feed Me", "bpm": 128, "seconds": 379}
SWATCHES = {"silver": "#c4d6ff", "violet": "#8f1fff", "eye": "#e6b8ff", "fly": "#fffbe8"}
HOME = 0.5  # places on the front ring are 0 to 4 beams, clockwise from the middle of the top beam
LEAPS = (2.0, 1.5, 2.5, 1.0, 2.0, 3.0, 1.5, 2.5)


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    big = np.maximum(np.abs(x), np.abs(y)) + 1e-6
    px, py = x / big, y / big
    ring = np.where(py >= 0.999, px / 2, np.where(px >= 0.999, 1 - py / 2, np.where(py <= -0.999, 2 - px / 2, 3 + py / 2))) % 4
    # Which strips carry the web: two on each front beam, the crosses in the front corners, one on each side beam
    longs, sides, crosses = {}, {}, []
    for part in cube.runs:
        if cube.corners[part.start]:
            if cube.diagonals[part.start] and z[part].mean() > 0.9:
                crosses.append(part)
        elif part.stop - part.start > 40:
            e, depth = int(at.edge[(part.start + part.stop) // 2]), float(np.ptp(z[part]))
            if depth > 0.8:
                sides.setdefault(e, []).append(part)
            elif z[part].mean() > 0.7:
                longs.setdefault(e, []).append(part)
    for group in (longs, sides):
        for parts in group.values():
            parts.sort(key=lambda p: -float(at.radius[p].mean() + 0.5 * z[p].mean()))
    order = [p[0] for p in longs.values()] + crosses[::2] + [p[1] for p in longs.values() if len(p) > 1]
    order += crosses[1::2] + [p[0] for p in sides.values()]
    web = np.concatenate([np.arange(p.start, p.stop) for p in order])
    strand = np.concatenate([np.full(p.stop - p.start, i) for i, p in enumerate(order)])
    along = np.concatenate([np.linspace(0, 1, p.stop - p.start) for p in order])
    count = np.concatenate([np.arange(p.stop - p.start) for p in order])
    return {
        "hero": Hero("lead", 330, 1100), "score": Score(), "ring": ring.astype(np.float32),
        "deep": ((1 - z) / 2).astype(np.float32), "front": np.flatnonzero(z > 0.7), "gait": at.run % 2,
        "web": web, "strand": strand.astype(np.float32), "along": along.astype(np.float32),
        "dew": (count % 14 < 2).astype(np.float32), "glint": at.grain[web], "many": len(order),
        "weight": 0.0, "hoop": 0.0, "hoops": 0.0, "bead": np.flatnonzero((z > 0.7) & (at.grain > 0.72)),
        "spun": 0.0, "here": HOME, "tugs": [], "way": 1, "twitch": 0.0, "waves": [], "leap": 0, "beats": 0,
        "fly": 2.0, "dash": 0.0, "reel": 0.0, "shake": 0.0, "time": 0.0, "thump": 0.0, "scene": -1, "size": 0.0,
    }


def apart(ring, place):
    """Signed way round the front ring from a place, -2 to 2 beams."""
    return (ring - place + 2) % 4 - 2


def render(f, rgb):
    s, c = f.state, f.colour
    h = s["hero"]
    sc = s["score"].follow(f, h)
    ear = sc.ear
    if f.discontinuity:
        s["tugs"].clear(), s["waves"].clear()
        s.update(spun=0.0, here=HOME, twitch=0.0, shake=0.0, scene=-1, size=0.0)
    step = f.dt / sc.span
    alive = min(1.0, 4 * f.energy)
    s["time"] += step
    s["thump"] = 1.0 if ear.beat else float(s["thump"] * np.exp(-step / 0.4))
    s["twitch"] = float(s["twitch"] * np.exp(-step / 0.5))
    s["shake"] = float(s["shake"] * np.exp(-step / 1.1))
    hunting = sc.storm > 0.5 and sc.drops > 0
    scene = sc.scene % 3 if hunting else -1
    pair = hunting and sc.drops >= 2

    # --- where the spider is
    if hunting:
        s["spun"] = float(s["many"])
        s["beats"] += int(ear.beat)
        new = scene != s["scene"]
        if sc.drop or scene == 0 and (new or ear.beat and s["beats"] % 2 == 0):
            s["here"] = 0.0 if sc.drop else (s["here"] + LEAPS[s["leap"] % len(LEAPS)]) % 4  # already there
            s["leap"] += 1
            s["waves"] = s["waves"][-2:] + [[0.0, s["here"]]]
            s["shake"], s["twitch"] = 1.0, 1.0
        elif scene == 1:
            if new:
                s["fly"] = (s["here"] + 1.2) % 4
            if h.note:
                s["dash"] = 1.0
            s["dash"] = float(s["dash"] * np.exp(-step / 0.4))
            s["fly"] = (s["fly"] + step * (0.35 + 0.9 * s["dash"])) % 4
            gap = (s["fly"] - s["here"]) % 4
            s["here"] = (s["here"] + max(0.0, gap - 0.5) * min(1.0, step * 1.6)) % 4
            if ear.beat and s["beats"] % 8 == 0:  # it strikes, and misses
                s["waves"] = s["waves"][-2:] + [[0.0, s["here"]]]
                s["shake"], s["twitch"] = 0.7, 1.0
        elif scene == 2 and new:
            s["here"], s["shake"] = 0.0, 1.0
            s["waves"] = s["waves"][-2:] + [[0.0, 0.0]]
    else:
        s["here"] = HOME
        full = sc.drops > 0 or sc.calm > 4  # a web that was there before we came
        s["spun"] = min(float(s["many"]), s["spun"] + step * alive * (3.0 if full else 0.17))
    s["scene"] = scene
    here = s["here"]
    if h.note:
        s["way"] = -s["way"]
        s["tugs"] = s["tugs"][-4:] + [[0.0, s["way"], 1.1 + 0.85 * min(1.0, max(0.0, h.pitch))]]
        if hunting:
            s["twitch"] = max(s["twitch"], 0.7)

    # --- the web: dim thread, bright dew
    web, along = s["web"], s["along"]
    ring, deep = s["ring"], s["deep"]
    ringw, deepw = ring[web], deep[web]
    off = apart(ringw, here)
    far = np.abs(off)
    if pair:
        far = np.minimum(far, 2 - far)  # the other one is always straight across
    far = far + deepw
    done = np.clip((s["spun"] - s["strand"] - along) * 30, 0, 1)
    glint = 0.5 + 0.5 * np.sin(0.5 * s["time"] + 6.283 * s["glint"])
    busy = sc.drive * (1 - sc.storm)
    light = (0.09 + s["dew"] * (0.30 + 0.5 * glint)) * (1 + 0.6 * busy * s["thump"])
    light = light * (0.45 if hunting else 1.0)
    # The shudder: each strand hums like a string, its bright parts and still parts changing places
    if s["shake"] > 0.03:
        hum = np.sin(6.283 * 3 * along) * float(np.cos(np.pi * s["time"] * 2))
        light = light + (hum > 0.25) * (s["shake"] * 0.75)
    for wave in s["waves"]:
        wave[0] += step
        reach = 2.3 * wave[0]
        light = light + (np.abs(far - reach) < 0.13) * (1.1 * max(0.0, 1 - wave[0] / 1.4))
    s["waves"] = [w for w in s["waves"] if w[0] < 1.4]
    if scene == 2:  # reeling in: hoops of silk drawn to the spider, faster on every kick
        s["reel"] += step * (0.35 + 0.5 * s["thump"])
        light = light + ((far + s["reel"]) % 0.5 < 0.13) * 0.85
    # The silk hoops: over the whole cube, thicker with the bass, a jump outward on each kick
    full = min(1.0, max(0.0, (ear.rumble - 0.15) / 0.2)) * min(1.0, max(0.0, (f.energy - 0.3) / 0.3))
    s["weight"] += (full - s["weight"]) * (1 - float(np.exp(-step / (0.3 if full > s["weight"] else 2.0))))
    s["hoop"] += 0.25 * ear.kick + 0.04 * step
    s["hoops"] += (s["hoop"] - s["hoops"]) * (1 - float(np.exp(-step / 0.12)))
    narrow = 1 - 0.85 * min(1.0, max(0.0, (10 - sc.togo) / 8))  # it all but goes just before a drop
    silk = s["weight"] * narrow * (1.0 if hunting else 0.75)
    if silk > 0.03:
        out = np.abs(apart(ring, here))
        if pair:
            out = np.minimum(out, 2 - out)
        out = out + deep
        thick = 0.13 + 0.24 * ear.rumble + 0.10 * s["thump"]
        hoop = np.clip((thick - np.abs((out * 2 - s["hoops"]) % 1.0 - 0.5) * 2) * 10, 0, 1)
        hoop *= np.clip((0.6 + 6 * s["spun"] / s["many"] - out) * 10, 0, 1)  # only as far as it has been spun
        on = np.flatnonzero(hoop > 0.02)
        tone = c["silver"] * (0.7 - 0.45 * sc.storm) + c["violet"] * (0.15 + 0.6 * sc.storm)
        rgb[on] += tone * (hoop[on] * silk * (0.45 + 0.4 * s["thump"]))[:, None]
        rgb[s["bead"]] += c["silver"] * (0.9 * ear.crack * silk)
    tip = np.clip(1 - np.abs(s["spun"] - s["strand"] - along) * 14, 0, 1) * (s["spun"] < s["many"] - 0.01)
    rgb[web] += c["silver"] * (light * done * alive)[:, None]
    rgb[web] += c["eye"] * (tip * alive * 1.2)[:, None]
    rgb *= sc.light * (1 - 0.3 * h.level)

    # --- the tugs, running down the thread to the spider, or away from it while it hunts
    front = s["front"]
    offs = apart(ring[front], here)
    for tug in s["tugs"]:
        tug[0] += step
        spot = 2.0 * tug[0] if hunting else tug[2] - 1.5 * tug[0]
        if not hunting and spot <= 0.05 and tug[0] < 9:
            tug[0], s["twitch"] = 99.0, 1.0
        elif 0.05 < spot < 2:
            reach = np.abs(offs) if hunting else offs * tug[1]
            lit = np.clip(2 - np.abs(reach - spot) / 0.06, 0, 1)
            rgb[front] += c["silver"] * (lit * sc.hero_light * alive * (0.8 if hunting else 1.3))[:, None]
    s["tugs"] = [t for t in s["tugs"] if t[0] < 2]

    # --- the spider: a dot while it waits, legs and all when it hunts
    goal = 1.0 if hunting else 0.0
    s["size"] += (goal - s["size"]) * (1.0 if hunting else 1 - float(np.exp(-step / 2)))
    size, twitch = float(s["size"]), s["twitch"]
    near = np.abs(offs)
    if pair:
        near = np.minimum(near, 2 - near)
    body = np.clip((0.07 + 0.07 * size + 0.02 * twitch - near) * 40, 0, 1)
    reach = 0.16 + 0.42 * size * (0.7 + 0.3 * twitch) + 0.10 * twitch
    step_on = (s["gait"][front] == s["beats"] % 2) if hunting else True
    leg = (near > 0.17) & (near < reach + 0.09 * size * step_on) & (np.abs(near - 0.36) > 0.03)
    shown = max(size, twitch * 0.8)
    glow = (body * (0.75 + 0.45 * twitch) + leg * shown * (0.55 + 0.45 * twitch)) * sc.hero_light * alive
    quiet = 1 - np.maximum(body, leg * shown) * (sc.hero_light * alive)
    rgb[front] = rgb[front] * quiet[:, None] + c["violet"] * glow[:, None] + c["eye"] * (body * twitch * 0.5 * sc.hero_light)[:, None]

    if scene == 1:  # the fly
        gap = np.abs(apart(ring[front], s["fly"]))
        rgb[front] += c["fly"] * (np.clip((0.09 + 0.05 * s["dash"] - gap) * 40, 0, 1) * alive * 1.2)[:, None]
