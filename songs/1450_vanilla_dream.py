"""A soft-serve machine. A thick cream rope comes down from a nozzle that circles the roof and lays
itself up the posts in slanting coils, each thinner than the last, on a biscuit-brown wafer of
biscuit tiles. Every note of the tune lets go a run of raspberry sauce. In a breakdown all that is left is
one pink scoop sliding down one post. At the drop the machine is stuck open: solid cream pours off the roof,
down whole posts and out across the floor, one corner after another, with a chocolate flake stabbed in at a
slant. The second drop pours raspberry from the opposite corner, the third pours both at once."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, turned, box, inside

API = 1
SONG = {"title": "Vanilla Dream", "artist": "Command Strange", "bpm": 174, "seconds": 331}
SWATCHES = {"cream": "#ffd98a", "biscuit": "#b24a06", "sauce": "#ff0a3c", "flake": "#8a2400", "ripple": "#ff2f78"}
TURNS = 2.0      # coils from the wafer to the tip
DRIPS = 10


def nth(f, s):
    """Which drop this is: the deck knows how many choruses went by, otherwise count what was heard."""
    song = f.track
    if song is None or not song.phrases or song.elapsed is None:
        return max(1, s.drops), False
    was, n, total = "", 0, 0
    for p in song.phrases:
        if p.kind == "chorus" and was != "chorus":
            total += 1
            n += p.time <= song.elapsed + 0.5
        was = p.kind
    return max(1, n), n == total and total > 1


def setup(cube):
    at = Place(cube)
    x, y, z = cube.xyz.T
    along = np.where(np.abs(x) > np.abs(z), z, x)
    up, around = at.up.astype(np.float32), at.around.astype(np.float32)
    floor = (up <= 0.07) | (up < 0.3) & ~(at.post | at.corner)
    body = ~floor & (up < 0.94) & ((up < 0.3) | at.post | at.corner)
    height = np.clip((up - 0.07) / 0.87, 0, 1) * TURNS
    cross = np.floor((along + 1.35) / 0.3 + 0.5) % 3 == 0  # three big tiles on each side
    pours = []  # off the roof, down a post, out over the floor: metres from the top of the post
    for q in range(4):
        px, pz = (1, -1, -1, 1)[q] * 1.35, (1, 1, -1, -1)[q] * 1.35
        out = np.abs(x - px) + np.abs(z - pz)
        tall = (np.abs(x - px) < 0.4) & (np.abs(z - pz) < 0.4)
        way = np.where(tall, 1.35 - y, np.where(y > 0.95, -out, 2.6 + out))
        idx = np.flatnonzero((tall | (y > 0.95) | (y < -0.95)) & (way > -0.95) & (way < 3.75))
        pours.append((idx, way[idx].astype(np.float32)))
    return {
        "hero": Hero("lead", 300, 1100), "score": Score(), "xyz": cube.xyz.astype(np.float32),
        "up": up, "around": around, "body": body.astype(np.float32), "height": height.astype(np.float32),
        "roof": (up >= 0.94).astype(np.float32), "wafer": (floor & cross).astype(np.float32),
        "quarter": at.quarter, "lane": at.lane.astype(np.float32),
        "pours": pours, "ages": np.full(4, 99.0), "next_pour": 0, "wait": 0.0, "nth": 1, "scoop": 0.0, "laid": 0.0, "turn": 0.0, "calm": False, "curl": 0.0, "flake": 9.0, "speed": 0.0, "squeeze": 0.0,
        "drip": np.full(DRIPS, 9.0), "post": np.zeros(DRIPS, int), "next": 0,
    }


def render(f, rgb):
    v, c = f.state, f.colour
    h = v["hero"]
    s = v["score"].follow(f, h)
    if f.discontinuity:
        v.update(laid=0.0, calm=False, flake=9.0, speed=0.0)
        v["drip"][:] = 9.0
        v["ages"][:] = 99.0
    way = 0.0 if f.freeze else -1.0 if f.reverse else 1.0
    beats = f.dt / s.span
    ease = lambda now, to, b: now + (to - now) * (1 - np.exp(-beats / b))
    alive = min(1.0, 4 * f.energy)
    storm = s.storm > 0.6
    ripple = v["nth"] % 3 == 2

    # --- how much rope has been laid -------------------------------------------
    calm = s.drive < 0.4 and not storm
    if calm and not v["calm"]:
        v["laid"] = 0.0                                     # a fresh wafer
    v["calm"] = calm
    if s.drop:
        v["laid"], v["flake"] = TURNS + 1, 0.0
        v["nth"], v["next_pour"], v["wait"] = nth(f, s)[0], 0, 0.0
        v["ages"][:] = 99.0
    v["flake"] += beats
    v["laid"] = min(TURNS + 1, v["laid"] + beats / 20 * alive)
    quiet = calm and s.calm > 4 and s.opened >= 32       # a breakdown, not the intro
    show = 0.0 if quiet or storm else 1.0
    laid = v["laid"]
    v["speed"] = ease(v["speed"], (0.125 if storm else 0.03) * (laid > TURNS), 1.5)
    v["turn"] = (v["turn"] + v["speed"] * beats * (-way if ripple else way)) % 1.0
    v["squeeze"] = ease(v["squeeze"], s.ear.thump, 0.12)

    # --- wafer -----------------------------------------------------------------
    rgb += (v["wafer"] * alive * show * (0.30 + 0.25 * s.ear.thump))[:, None] * c["biscuit"]

    # --- the swirl: a slanting coil round the posts --------------------------------
    if show:
        lean = -v["around"] if ripple and storm else v["around"]
        wind = v["height"] - (lean - v["turn"]) % 1.0            # whole numbers are the middle of the rope
        coil = np.round(wind)
        off = np.abs(wind - coil)
        order = coil + (lean - v["turn"]) % 1.0                  # which part was laid first
        thick = (0.27 - 0.06 * v["height"]) * (0.78 + 0.32 * v["squeeze"])
        rope = np.clip((thick - off) / 0.03, 0, 1) * v["body"] * (order < laid)
        fresh = np.clip(1 - (laid - order) * 2.2, 0, 1) * (laid < TURNS + 0.9)
        level = (0.26 + 0.04 * s.drive + 0.6 * fresh) * show
        round_ = 1 - 0.55 * np.square(off / np.maximum(thick, 0.05))  # fat in the middle, like a rope
        rgb += (rope * level * round_ * alive)[:, None] * c["cream"]

    # --- nozzle and the falling strand, or the finished curl -------------------------
    ahead = (laid + v["turn"]) % 1.0
    if quiet:
        pass
    elif laid < TURNS:
        near = np.abs((v["around"] - ahead + 0.5) % 1.0 - 0.5)
        rgb += (v["roof"] * (near < 0.055) * alive)[:, None] * c["cream"] * 0.9
        strand = v["body"] * (near < 0.05) * (v["height"] > laid - ahead)
        rgb += (strand * alive)[:, None] * c["cream"] * 0.75
    else:
        wobble = 0.05 * np.sin(2 * np.pi * v["turn"] * 4) + 0.03 * v["squeeze"]
        tail = (v["around"] + v["turn"] * (1 if ripple else -1) + wobble) % 1.0
        curl = v["roof"] * (tail < 0.34) * (0.25 + 0.75 * tail / 0.34)
        rgb += (curl * alive * 0.45 * show)[:, None] * c["cream"]

    # --- a breakdown: one pink scoop sliding down one post, then the next post -----------------
    if quiet:
        v["scoop"] += beats / 16
        at = 1.15 - 1.3 * (v["scoop"] % 1.0)
        there = v["quarter"] == int(v["scoop"]) % 4
        scoop = there * v["body"] * np.clip((0.12 - np.abs(v["up"] - at)) / 0.015, 0, 1)
        rgb += (scoop * alive * (0.6 + 0.4 * h.level))[:, None] * c["ripple"]

    # --- the flake, stabbed in at a slant ----------------------------------------------
    if storm and v["flake"] < 900:
        sink = 1.7 * np.exp(-v["flake"] / 0.28)
        side = -1 if ripple else 1
        p = turned(v["xyz"], yaw=0.35 * side, roll=0.60 * side,
                   at=(side * (0.45 + 0.6 * sink), 0.75 + 0.85 * sink, 0.0))
        choc = inside(box(p, 0.24, 1.15, 2.2), 0.012)
        rgb *= (1 - choc)[:, None]
        ridge = 0.55 + 0.45 * (np.floor(p[:, 1] / 0.07) % 2)
        rgb += (choc * ridge * (1 + 0.6 * np.exp(-v["flake"] / 1.5)))[:, None] * c["flake"]

    # --- the drop: solid pours, one corner after another ------------------------------------
    v["ages"] += beats * abs(way)
    if storm and s.drops:
        v["wait"] -= beats
        if v["wait"] <= 0:
            order = ((0, 1, 3, 2), (2, 3, 1, 0), (1, 0, 2, 3))[(v["nth"] - 1) % 3]
            k = v["next_pour"]
            v["next_pour"] += 1
            v["ages"][order[k % 4]] = 0.0
            v["wait"] = 8.0 if k else 0.01 if v["nth"] % 3 == 0 else 1.0  # the second corner follows at once
    for q in np.flatnonzero(v["ages"] < 24):
        idx, path = v["pours"][q]
        old = v["ages"][q]
        front = 6.5 * old if old < 0.4 else 2.6 + 1.15 * (1 - np.exp(-(old - 0.4) / 2.5))
        tail = -1.0 + 0.8 * max(0.0, old - 12)               # the nozzle shuts and the end runs off
        order = {2: ("ripple", "cream"), 0: ("cream", "ripple")}.get(v["nth"] % 3, ("cream", "cream"))
        tone = c[order[q % 2 if v["nth"] % 3 == 0 else int(q == 0)]]
        swell = 0.78 + 0.22 * np.sin(2 * np.pi * (path / 1.8 - 0.5 * old))  # thick waves going down
        on = (path < front) & (path > tail)
        rgb[idx] = np.where(on[:, None], tone * (swell * (0.8 + 0.2 * v["squeeze"]) * alive)[:, None], rgb[idx])

    rgb *= s.light

    # --- raspberry sauce, one run for each note, on top of everything -----------------------
    if h.note:
        k = v["next"] = (v["next"] + 1) % DRIPS
        v["drip"][k], v["post"][k] = 0.0, (v["post"][k - 1] + 1 + (h.pitch > 0.5)) % 4
    v["drip"] += beats * abs(way)
    glow = np.zeros(len(rgb), np.float32)
    for k in np.flatnonzero(v["drip"] < 3.4) if not quiet else ():
        if storm and v["ages"][v["post"][k]] > 14:           # only down a post that's being poured on
            continue
        t = v["drip"][k]
        head = 1.0 - 0.30 * t + 0.02 * t * t                # slows down as it goes
        run = (v["quarter"] == v["post"][k]) * (v["up"] > head) * (v["up"] < head + 0.07 + 0.03 * t) * v["body"]
        np.maximum(glow, run * min(1.0, (3.4 - t) / 1.2), out=glow)
    glow *= s.hero_light * (0.7 + 0.3 * h.level)
    rgb *= (1 - glow)[:, None]
    rgb += glow[:, None] * c["sauce"]
