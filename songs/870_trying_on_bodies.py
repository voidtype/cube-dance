"""A lonely ghost trying on bodies. It's only an outline, pale blue and hollow: two thin sides and two
caps, with nothing in between. With the voice it slips over one post, too long or too short for it, shivers,
gives up, and squeezes along a rail to try the next, leaving a torn wisp behind. At the drop the outline
runs out both ways until all four posts are wearing it, and a slow gold heartbeat, lub-dub, finally starts
inside. In the second drop the blood goes round the whole frame, and in the third the ghost itself is gold.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "I'm Not Alone (CamelPhat Extended Remix)", "artist": "Calvin Harris", "bpm": 123, "seconds": 364}
SWATCHES = {"ghost": "#74c4ff", "wisp": "#1b55d8", "gold": "#ffae12", "blood": "#ff5a00"}


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    side = np.where(np.abs(x) >= np.abs(z), np.where(x < 0, 0, 2), np.where(z > 0, 1, 3))
    along = np.choose(side, [(z + 1) / 2, (x + 1) / 2, (1 - z) / 2, (1 - x) / 2])
    u = ((side + along) % 4).astype(np.float32)
    post = at.post | at.corner
    which = np.round(u).astype(int) % 4
    top = y > 0
    # One line through all four posts: up, across the top, down, across the floor, up, ...
    way = np.full(cube.n, -50.0, np.float32)
    h = (y + 1) / 2
    for k in range(4):
        here = post & (which == k)
        way[here] = 2 * k + (h[here] if k % 2 == 0 else 1 - h[here])
        rail = ~post & (side == k) & (top == (k % 2 == 0))
        way[rail] = 2 * k + 1 + along[rail]
    # Each face of an edge has two strips. One is the ghost's side, the other what's inside it.
    ax, ay, az = np.abs(cube.xyz).T
    here = lambda v: (v > 0.99) & (v < 1.15)
    rim = np.where(post, here(ax) | here(az), here(ay) | here(np.where(side % 2 == 0, ax, az)))
    return {
        "hero": Hero("voice", 240, 1100), "score": Score(), "way": way, "h": h.astype(np.float32), "post": post, "which": which,
        "rim": rim.astype(bool), "rail": ~post, "u": u, "side": side, "top": top, "grain": at.grain, "along": along,
        "mid": 0.5, "long": 0.7, "to": 0.5, "want": 0.7, "tries": 0, "stay": 9.0, "wisp": 0.5, "pulse": 9.0,
        "warm": 0.0, "blood": 0.0, "beat": 0, "shake": 0.0,
    }


def outline(place, low, high, rim, cap=0.045):
    """A hollow body from low to high: thin sides, solid ends."""
    within = np.clip((np.minimum(place - low, high - place)) / 0.012 + 0.5, 0, 1)
    ends = np.minimum(place - low, high - place) < cap
    return within * np.where(ends, 1.0, 0.8 * rim)


def render(f, rgb):
    g, c = f.state, f.colour
    h = g["hero"]
    s = g["score"].follow(f, h)
    ear, beats, storm = s.ear, f.dt / s.span, s.storm
    if not s.drops and f.track:
        storm = 0.0
    if f.discontinuity:
        g["warm"], g["pulse"], g["mid"], g["to"], g["wisp"] = 0.0, 9.0, 0.5, 0.5, 0.5
    alive = min(1.0, 3 * f.energy)
    act = max(0, s.drops - 1) % 3
    way = g["way"]

    # --- trying one on --------------------------------------------------------------
    g["stay"] += beats
    if (h.note and g["stay"] > 3 or g["stay"] > 7.9) and alive > 0.2 and not f.freeze:
        g["stay"] = 0.0
        g["tries"] += 1
        g["to"] += -2.0 if f.reverse else 2.0
        misfit = (0.62, 1.36, 0.45, 1.18, 0.8)[g["tries"] % 5]
        g["want"] = misfit
        g["shake"] = 1.0
    if g["to"] >= 8 and g["mid"] >= 7.9 or g["to"] < 0:
        turn = 8 if g["to"] >= 8 else -8
        for key in ("to", "mid", "wisp"):
            g[key] -= turn
    going = 1 - np.exp(-beats / 0.42)
    g["mid"] += (g["to"] - g["mid"]) * going
    far = min(1.0, abs(g["to"] - g["mid"]))
    # It has to squeeze thin to get along a rail, then swells to try the size
    g["long"] += (g["want"] * (1 - 0.55 * far) - g["long"]) * (1 - np.exp(-beats / 0.25))
    g["wisp"] += (g["mid"] - g["wisp"]) * (1 - np.exp(-beats / 1.1))
    g["shake"] *= np.exp(-beats / 1.6)
    wobble = 0.05 * np.sin(2 * np.pi * f.t / s.span / 2) * (0.3 + g["shake"]) + 0.03 * h.level
    place = (way - g["mid"] + 4) % 8 - 4
    place = np.where(way < -9, -99.0, place)

    alone = (1 - storm) * alive
    if alone > 0.02:
        back = (g["mid"] - g["wisp"])
        if abs(back) > 0.05:  # torn off as it leaves
            gone = -place * np.sign(back)
            torn = (gone > g["long"] / 2) & (gone < abs(back) + g["long"] / 2) & (g["grain"] > 0.35 + 0.6 * gone / (abs(back) + 0.7))
            rgb += c["wisp"] * (torn * alone * 0.8)[:, None]

    # --- the heart. Nothing before the first drop. ---------------------------------------
    g["pulse"] += beats
    if s.drop:
        g["beat"], g["pulse"] = 0, 0.0
    elif ear.beat:
        g["beat"] += 1
        if g["beat"] % (2 if act < 2 else 1) == 0 or s.drive < 0.4:
            g["pulse"] = 0.0
    if s.drops:
        g["warm"] = max(g["warm"], storm)
    g["warm"] *= np.exp(-beats / 40)
    p = g["pulse"]
    dub = p - 0.5
    lub = np.exp(-p / 0.34) + (0.72 * np.exp(-dub / 0.42) if dub > 0 else 0.0)
    lub = min(1.0, lub)
    hollow = ~g["rim"]
    centre = np.abs(g["h"] - 0.52)
    scene = (s.scene + act) % 4

    if storm > 0.02:
        # The outline runs both ways round the line until every post has one
        spread = 0.5 + 4 * min(1.0, s.since / 1.5)
        first = 2 * np.round((g["mid"] - 0.5) / 2) + 0.5
        reach = np.abs((way - first + 4) % 8 - 4) < spread
        breath = 0.05 + 0.035 * lub + 0.02 * np.sin(g["which"] * 1.7 + f.t / s.span)
        worn = g["post"].copy()
        if scene == 2:  # two at a time, the other two left empty
            worn &= g["which"] % 2 == (ear.beats // 4) % 2
        body = outline(g["h"], breath, 1 - breath, g["rim"], 0.07) * worn * reach
        ghost = c["ghost"] if act < 2 else c["gold"]
        heart = c["gold"] if act < 2 else c["ghost"]
        deep = c["blood"] if act < 2 else c["wisp"]
        rgb += ghost * (body * storm * (0.72 + 0.35 * h.level))[:, None]
        if s.since < 2:  # the caps that run along the rails to get there
            edge = np.abs(np.abs((way - first + 4) % 8 - 4) - spread) < 0.13
            rgb += ghost * (edge * 1.0)[:, None]
        size = 0.09 + 0.33 * lub
        beatlight = worn * hollow * (centre < size)
        core = beatlight * (centre < 0.45 * size)
        rgb += deep * (beatlight * storm * (0.35 + 0.75 * lub))[:, None]
        rgb += heart * (core * storm * (0.3 + 0.9 * lub))[:, None]
        if act >= 1 or scene in (1, 3):  # blood, pushed out into the rails by each beat
            g["blood"] = p
            run = np.minimum(g["along"], 1 - g["along"]) * 2  # from the posts to the middle of a rail
            front = 1.25 * p
            level = g["rail"] & (g["top"] if scene == 1 else ~g["top"] if scene == 3 else True)
            slug = level & (run < front) & (run > front - 0.34)
            rgb += deep * (slug * storm * 1.0)[:, None]
            rgb += heart * (level & (np.abs(run - front) < 0.07))[:, None] * storm
        if scene == 3:  # its hands: caps tapping up and down the empty middle
            hand = np.abs(g["h"] - (0.5 + 0.36 * np.where(g["which"] % 2, 1, -1) * np.cos(np.pi * (ear.beats + 0.0)))) < 0.03
            rgb += ghost * (hand * worn * storm * ear.thump)[:, None]
    rgb *= s.light

    # --- the ghost ------------------------------------------------------------------------
    if alone > 0.02:
        half = g["long"] / 2
        lean = wobble + (0.16 if g["tries"] % 2 else -0.13) * (1 - far)
        body = outline(place, lean - half, lean + half, g["rim"], 0.05 * f.size)
        rgb *= (1 - (np.abs(place - lean) < half) * alone)[:, None]
        rgb += c["ghost"] * (body * alone * s.hero_light * (0.7 + 0.5 * h.level))[:, None]
        if g["warm"] > 0.02:  # it remembers
            ember = hollow * (np.abs(place - lean) < 0.05 + 0.09 * lub)
            rgb += c["gold"] * (ember * alone * g["warm"] * (0.3 + 0.7 * lub) * s.hero_light)[:, None]
