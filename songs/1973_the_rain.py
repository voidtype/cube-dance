"""Tap dancing in a downpour. Thin pewter rain runs down the posts, more of it the harder the track goes,
and a pair of lemon toe-taps works along the wet front floor edge: each stab and clap lands one, left then right, and
splashes a small crown. At the drop he stamps: the whole floor edge goes lemon and the rain is knocked
back up the posts, hangs under the roof as a row of beads for a beat, then lets go and falls in time. That
bar repeats, and he shows off: dancing on the ceiling, on both at once, then up the front posts."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "The Rain", "artist": "Calvin Harris", "bpm": 129, "seconds": 276}
SWATCHES = {"pewter": "#7f8fa8", "slate": "#26324a", "lemon": "#fff01e", "bead": "#e4f1ff", "wet": "#173a63"}
STEPS = (-0.55, 0.35, -0.15, 0.75, -0.80, 0.10, -0.40, 0.55)  # where the feet land, left and right in turn


def setup(cube):
    g = Place(cube)
    rng = cube.rng
    # a rain lane for every strip on a post, two drops to a lane, each with its own pace
    lane = rng.random((len(cube.runs), 3))[g.run].astype(np.float32)
    bead = np.abs((np.where(np.abs(g.x) < np.abs(g.z), g.x, g.z) * 5.5) % 1.0 - 0.5) < 0.27
    return {"hero": Hero("stab", 320, 1500), "score": Score(), "at": g, "lane": lane, "fall": 0.0, "bead": bead,
            "feet": [], "n": 0, "wet": 0.0, "bar": 0, "clock": 0.0, "quiet": 9.0, "last": [-0.55, 0.35], "stamp": 0.0,
            "front": g.z > 0.8, "upright": (g.post | g.corner)}


def path_of(g, scene):
    """The dance floor as a line: place along it and height above it."""
    if scene == 1:
        return g.x, 1 - g.up
    if scene == 3:  # up the walls: along is height, and the crown spreads out along the rails
        return g.y, (1 - np.abs(g.x)) / 2
    return g.x, g.up


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["feet"] = []
    alive = min(1.0, 3 * f.energy)
    drive = 1.0 if s.since < 4 else s.drive
    storm = float(np.clip(s.storm * 1.6 - 0.45, 0, 1)) if s.drops else 0.0
    dance = storm > 0.3
    scene = (s.scene + (s.drops - 1)) % 4 if dance else 0
    hush = 1.0 if s.togo > 8 or s.since < 2 else 0.30 + 0.70 * s.togo / 8
    st["wet"] += ((0.25 + 0.75 * drive) * alive - st["wet"]) * (1 - np.exp(-beats / 3))
    lane = st["lane"]

    # --- the bar: 0 stamp and up, 1 hang, 2-4 fall --------------------------------------------------
    if s.drop:
        st["bar"], st["clock"], st["stamp"] = 0, 0.0, 1.0
    elif ear.beat:
        st["bar"] = (st["bar"] + 1) % 4
        st["clock"] = 0.0
        if dance and st["bar"] == 0:
            st["stamp"] = 1.0
    else:
        st["clock"] = min(0.999, st["clock"] + beats)
    st["stamp"] *= np.exp(-beats / 0.45)
    at = st["bar"] + st["clock"]

    if not dance:
        # --- rain, falling --------------------------------------------------------------------------
        st["fall"] += beats * (0.32 + 0.22 * drive)
        long = 0.10 + 0.13 * drive
        rgb_rain = np.zeros(f.cube.n, np.float32)
        for k in range(2):
            p = (g.up + st["fall"] * (0.8 + 0.5 * lane[:, k]) + lane[:, 2 - k] * 3) % 1.25
            on = (p < long) & (lane[:, k] < 0.25 + 0.75 * st["wet"])
            rgb_rain += on * (1 - 0.6 * p / long)
        rgb += c["pewter"] * (np.minimum(rgb_rain, 1) * st["upright"] * (0.35 + 0.65 * alive) * (0.65 + 0.45 * ear.air))[:, None]
        # the roof drips in the gaps, and the kick shivers along it
        drip = st["bead"] & (g.y > 0.84) & (np.abs(g.x * 1.3 + 0.4 * g.z) < 0.25 + 1.2 * ear.thump) & ~st["upright"]
        rgb += c["bead"] * (drip * drive * alive * 0.55)[:, None]
    else:
        # --- the rain goes back up, hangs, and falls in time ----------------------------------------------
        way = 1 - g.up if scene == 1 else g.up  # on the ceiling, everything is the other way up
        if at < 1:  # knocked up, packed tight
            head = 1.15 * (1 - (1 - at) ** 2.2)
            d = head - way - 0.16 * lane[:, 0]
            on = (d > 0) & (d < 0.50) & st["upright"]
            rgb += c["bead"] * (on * (1 - 1.5 * np.clip(d, 0, 0.5)) * 1.0)[:, None]
        hang = np.clip(at / 0.7 - 0.6, 0, 1) * (1 if at < 2 else max(0.0, 1 - (at - 2) / 1.4))
        if hang > 0:  # beads all the way round under the roof, swaying, and dripping off the post tops
            sag = 0.86 - 0.10 * np.clip(at - 1, 0, 1)
            up = np.where(way > sag, 1.0, 0.0)
            still = st["bead"] | (st["upright"] & (lane[:, 1] < 0.65))
            rgb += c["bead"] * (up * still * hang * (0.70 + 0.35 * ear.thump))[:, None]
        if at > 1.9:  # and down, a sheet of streaks on each beat, thinner each time
            for k in range(2):
                gone = at - 2 - k * 0.95
                if gone < -0.1:
                    continue
                front = 1.0 - 1.15 * np.clip(gone, 0, 2) ** 1.4
                d = way - front - 0.30 * lane[:, k]
                on = (d > 0) & (d < 0.42) & st["upright"]
                rgb += c["pewter"] * (on * (1.25 - 1.7 * d))[:, None]
        rgb *= 0.55 + 0.45 * storm
        # the stamp: the whole floor edge at the front, and a lemon shock running back along the sides
        ground = way < 0.09
        shock = np.clip(1.3 - at * 1.6, 0, 1)
        run = 1 - g.z < 0.25 + 3.2 * min(at, 1.0)
        rgb += c["lemon"] * (ground * run * shock * (0.35 + 0.65 * st["front"]))[:, None]

    # --- the wet floor -------------------------------------------------------------------------------------
    shine = np.sin(9 * g.x + 5 * g.z + 1.1 * f.t) + np.sin(14 * g.x - 8 * g.z - 1.7 * f.t)
    pool = (g.up < 0.09) & (shine > 0.35 - 0.6 * ear.rumble * drive)
    rgb += c["wet"] * (pool * (0.55 + 0.6 * ear.rumble) * st["wet"])[:, None]

    rgb *= (1 - 0.30 * h.shine) * hush * s.light

    # --- the feet ---------------------------------------------------------------------------------------------
    st["quiet"] += beats
    hit = (h.note or ear.snap or (ear.beat and drive > 0.4)) and st["quiet"] > 0.20 and alive > 0.1
    if hit:
        st["n"] += 1
        st["quiet"] = 0.0
        foot = st["n"] % 2
        spot = STEPS[(st["n"] + (st["n"] // 16) * 3) % 8]
        big = 1.0 if ear.beat or ear.snap else 0.72
        st["last"][foot] = spot
        st["feet"] = st["feet"][-3:] + [[0.0, spot, big, foot]]
    b_all = (0.35 + 0.65 * hush) * s.hero_light * alive
    along, high = path_of(g, scene)
    if scene == 3:
        sole = st["front"] & st["upright"]
    else:
        sole = st["front"] & (high < 0.09)
    zones = [(along, high, sole, 1.0)]
    if scene == 2:  # on the floor and the ceiling at once, mirrored
        zones.append((-g.x, 1 - g.up, st["front"] & (g.up > 0.91), 1.0))
    busy = 0.75 + 0.45 * drive
    for a, up, ground, k in zones:
        # both shoes always there, so there's someone to watch
        for foot in (0, 1):
            shoe = ground & (np.abs(a - st["last"][foot]) < 0.115)
            if scene == 3:
                shoe &= g.x * (1 if foot else -1) > 0
            rgb[shoe] = np.maximum(rgb[shoe], c["lemon"] * (0.55 * b_all * k))
        for one in st["feet"]:
            t = one[0]
            gone = max(0.0, 1 - t / 0.9)
            tap = ground & (np.abs(a - one[1]) < (0.22 if dance else 0.16) * (0.6 + 0.5 * one[2]))
            if scene == 3:
                tap &= g.x * (1 if one[3] else -1) > 0
            rgb[tap] = np.maximum(rgb[tap], (c["lemon"] * 0.8 + c["bead"] * 0.3 * (t < 0.12)) * (gone * b_all * k))
            # the crown: two walls of water running out from the foot, and up the posts when they get there
            far = np.abs(a - one[1]) + (0.0 if scene == 3 else 1.5 * up)
            ring = 0.16 + 1.25 * one[2] * busy * (1 - (1 - min(1.0, t / 0.9)) ** 2)
            crown = st["front"] & (far < ring) & (far > ring - (0.26 if dance else 0.19)) & ((up < 0.62) if scene != 3 else True)
            rgb += (c["bead"] * 0.75 + c["lemon"] * 0.25) * (crown * gone * b_all * 0.95 * k)[:, None]
    for one in st["feet"]:
        one[0] += beats
    st["feet"] = [o for o in st["feet"] if o[0] < 0.9]
    np.clip(rgb, 0, 1, out=rgb)
