"""Lady Macbeth's gown, sewn with a thousand beetle wings. She stands still in the dark, with two copper plaits hanging
down the front posts, and hard glints of emerald and bronze run down the folds from shoulder to hem.
They crawl the way beetles do, a scuttle and a stop. The kick makes them lurch and sends a ripple up the skirt that
opens their wing cases, the snare flashes gold across the shoulders, and the growl of the bass brings more of them out.
Before a drop they all drain away and only the plaits are left. The drop is the dress lifting off her: a rattling cloud
leaves the hem for the top, swarms round the posts, closes as a spiked crown, then runs at itself across the front."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Scarabs", "artist": "Ed Rush", "bpm": 174, "seconds": 313}
SWATCHES = {"emerald": "#00d060", "bronze": "#d8620a", "gold": "#ffb428", "peacock": "#007c9c", "copper": "#a83410"}
FALL = 5.0  # metres down a fold: from the middle of a top bar, down a post, to the middle of a floor bar


def setup(cube):
    x, y, z = np.asarray(cube.xyz, np.float32).T
    at = Place(cube)
    post = (np.abs(x) > 0.96) & (np.abs(z) > 0.96)
    out = np.where(np.abs(x) > np.abs(z), np.abs(z), np.abs(x))
    fold = np.where(post, 1.15 + 1.35 - y, np.where(y > 0, out, 3.85 + 1.15 - out)).astype(np.float32)
    lane = at.run // 2  # beetles are two strips wide
    count = int(lane.max()) + 1
    rng = cube.rng
    front = z > 0.95
    braid = np.flatnonzero(front & post & (y > -0.62) & (np.abs(x) < 1.2))
    weave = (np.sin((y[braid] + 1.4) * 17 + np.where(z[braid] > 1.15, 0, np.pi)) > -0.25)
    return {"hero": Hero("bass", 55, 260), "score": Score(), "fold": fold, "lane": lane, "at": at, "x": x, "y": y, "post": post,
            "front": front.astype(np.float32), "high": (y > 0.96).astype(np.float32), "hem": (y + 1.35) / 2.7,
            "pace": rng.uniform(0.75, 1.3, count), "start": rng.uniform(0, 40, count) + 60, "gone": np.zeros(count),
            "side": rng.integers(0, 2, count) * 2 - 1, "chance": rng.random(1021).astype(np.float32),
            "sheen": rng.random(1021).astype(np.float32), "braid": braid, "weave": weave.astype(np.float32),
            "clock": 0.0, "lurch": 0.0, "ripples": [], "wings": 0.0, "turn": 0.0, "more": 0.0, "thin": 0.0, "spike": 0.0, "n": 0}


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, min(0.5, f.dt / s.span)
    alive = min(1.0, 3 * f.energy)
    fold, y, lane, front = st["fold"], st["y"], st["lane"], st["front"]
    if f.discontinuity:
        st["ripples"].clear()
        st["n"] = 0
    busy = float(np.clip(1.4 * s.drive - 0.2, 0, 1))
    storm = s.storm * busy if s.since > 8 else s.storm
    hold = float(np.clip((s.togo - 2) / 10, 0, 1))
    lift = s.since if s.since < 8 else 99.0
    scene = s.scene % 3 if s.storm > 0.5 else 0
    if s.drops % 2 == 0 and s.storm > 0.5:
        scene = (scene + 1) % 3  # the next drop closes the crown first

    # --- what the sounds do ------------------------------------------------------------------
    if ear.beat and busy > 0.3:
        st["n"] += 1
    if ear.kick and busy > 0.2 and hold > 0.2:
        st["lurch"] = 1.0
        st["ripples"] = st["ripples"][-2:] + [0.0]
    if ear.snap and busy > 0.2 and hold > 0.2:
        st["wings"] = 1.0
    if h.note and busy > 0.3:  # half of them change their minds
        st["side"] = -st["side"] if s.storm > 0.5 and scene != 2 else st["side"]
        st["spike"] = 1.0
    st["lurch"] *= np.exp(-step / 0.5)
    st["wings"] *= np.exp(-step / 0.45)
    st["spike"] *= np.exp(-step / 0.8)
    st["more"] += (h.level - st["more"]) * (1 - np.exp(-step / 0.25))
    st["turn"] += step / (16 if storm > 0.5 else 48)

    # A scuttle and a stop, four times a beat
    was = st["clock"]
    st["clock"] += step * (1.0 + 1.0 * busy)
    legs = [np.floor(v) + min(1.0, 2.6 * (v % 1.0)) for v in (was * 2, st["clock"] * 2)]
    crawl = (legs[1] - legs[0]) * (0.13 + 0.10 * busy + 0.14 * storm) + step * 0.7 * st["lurch"] * busy
    way = np.ones(len(st["pace"])) if storm < 0.4 else st["side"] if scene != 2 else np.full(len(st["pace"]), -1.0)
    if lift < 4:
        way, crawl = np.full(len(st["pace"]), -1.0), step * 2.2  # up and off
    st["gone"] = (st["gone"] + crawl * way * st["pace"]) % 1021.0

    # --- how thick the swarm is, everywhere ------------------------------------------------------
    around = st["at"].around
    ripple = np.zeros(f.cube.n, np.float32)
    for k in range(len(st["ripples"])):
        st["ripples"][k] += step
        far = FALL - 2.6 * st["ripples"][k]  # up from the hem
        np.maximum(ripple, np.clip(1.6 - np.abs(fold - far) / 0.34, 0, 1), out=ripple)
    st["ripples"] = [v for v in st["ripples"] if v < 2.0]

    # The gown: sparse at the shoulders, crowded at the hem, and mostly on the side we see
    # and it's sewn on as she wakes: a few in the first bars, a gownful after twelve
    sewn = 1.0 if s.drops or f.track and (f.track.progress or 0) > 0.15 else min(1.0, 0.3 + st["n"] / 48)
    slow = 0.5 + 0.5 * np.sin(2 * np.pi * (around - st["turn"]))
    gown = (0.10 + 0.30 * (1 - st["hem"]) + 0.16 * slow) * (0.55 + 0.45 * front)
    gown = gown * (0.75 + 0.75 * busy) + (0.14 + 0.24 * st["more"]) * busy
    gown = gown * sewn
    if storm > 0.02:
        if scene == 0:  # it winds up the four posts
            wind = (around * 2 + 0.42 * y - 2 * st["turn"]) % 1.0
            cloud = 0.08 + 0.90 * (wind < 0.42 + 0.16 * st["more"]) * (0.45 + 0.55 * st["post"]) + 0.08 * front
        elif scene == 1:  # the crown: a full ring, and spikes that stab down with the bass
            spike = 0.96 - (0.55 + 1.5 * st["spike"]) * (0.55 + 0.45 * ((lane + st["n"]) % 2))
            cloud = 0.07 + 0.93 * np.maximum(st["high"], y > spike) * (0.75 + 0.25 * front)
        else:  # two armies run at each other and meet in the middle of the front
            beat = (st["n"] % 4 + 1) / 4
            near = 1.45 * (1.15 - beat) + 0.1
            meet = np.abs(np.abs(st["x"]) - near) < 0.42
            cloud = 0.09 + 0.88 * (meet & ~st["post"]) + 0.62 * (st["post"] & ((fold * 0.8 + 2 * st["turn"] * 4) % 1.0 < 0.5))
        cloud = cloud * (0.80 + 0.35 * st["more"])
        thick = gown + (cloud - gown) * min(1.0, storm)
    else:
        thick = gown
    if lift < 8:  # the dress comes off: a cloud leaves the hem and packs in at the top
        front_edge = FALL - 1.75 - 1.6 * lift
        cloud = np.where(fold > front_edge, 1.0, 0.05)
        mix = np.clip((8 - lift) / 3, 0, 1)
        thick = thick + (cloud - thick) * mix
    st["thin"] += ((0.12 + 0.88 * hold) - st["thin"]) * (1 - np.exp(-step / 0.5)) if lift > 2 else 1 - st["thin"]
    thick = thick * st["thin"] + 0.25 * ripple * busy * hold

    # --- the beetles -----------------------------------------------------------------------------
    place = fold / 0.80 - (st["gone"] + 0)[lane] + st["start"][lane] + 1021
    cell = np.floor(place)
    along = place - cell
    who = (cell.astype(int) * 37 + lane * 101) % 1021
    here = st["chance"][who] < thick
    size = 0.44 + 0.30 * ripple + 0.34 * st["wings"] * st["high"] * busy + 0.12 * storm
    body = here & (along < size)
    shell = body & (np.abs(along - 0.5 * size) > 0.022)  # the line down between the wings
    head = body & (along > size - 0.11)
    tail = here & ~body

    # Each one turns green, blue or bronze with the light as she moves
    tilt = (st["sheen"][who] + 0.35 * y + 2.0 * st["turn"] + 0.25 * along) % 1.0
    swarm = min(1.0, storm + (lift < 8)) * (0.38 * np.clip((thick - 0.45) * 5, -1, 1))  # the cloud is green, strays are bronze
    tilt = np.clip(tilt - swarm, 0, 1)
    green = np.where(tilt < 0.58, 1.0, 0.0)
    blue = np.where((tilt >= 0.58) & (tilt < 0.72), 1.0, 0.0)
    brown = 1 - green - blue
    bright = shell * (0.62 + 0.20 * ear.rumble * busy + 0.25 * storm) + tail * 0.07
    rgb += c["emerald"] * (green * bright)[:, None] + c["peacock"] * (blue * bright)[:, None] + c["bronze"] * (brown * bright * 1.1)[:, None]
    glint = head * (0.40 + 0.25 * busy) + body * (0.45 * ripple + 0.7 * st["wings"] * st["high"]) * busy
    rgb += c["gold"] * np.clip(glint, 0, 1)[:, None]
    # The cloth under them, almost black
    rgb += c["peacock"] * (0.10 * (1 - 0.5 * storm) * (0.4 + 0.6 * front) * hold)[:, None]
    rgb *= alive * (s.light if s.storm > 0.5 or s.togo < 2 else max(s.light, 0.35))

    # --- the plaits: two of them, to the knee, on the front ------------------------------------------
    quiet = max(1 - busy, 1 - hold) * (1 - (lift < 8))
    if quiet > 0.02:
        i = st["braid"]
        sway = 0.75 + 0.25 * np.sin(2.2 * y[i] + 2 * np.pi * st["clock"] / 8)
        rgb[i] *= 1 - 0.8 * quiet
        rgb[i] += (c["copper"] * 0.7 + c["gold"] * 0.3) * (st["weave"] * sway * quiet * alive * max(0.3, s.hero_light) * (0.55 + 0.45 * h.level))[:, None]
