"""A skyline under construction. Two tower cranes swing long cyan arms over the top of the cube and lower indigo storeys onto the
four posts, one a bar, while small headlamps and tail lights go by in the streets below. By the drop the towers are full, and
every storey turns out to be a synth key: the tune is played on the buildings in hot magenta. Later whole floors ring all the way
round, and the skyline jumps like a meter. In the breakdown the city empties window by window and is built again. The second
drop swaps the neon over, and a second city hangs from the sky and answers the first.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Synth City", "artist": "Dimension", "bpm": 174, "seconds": 253}
SWATCHES = {"block": "#4636ff", "crane": "#00e5ff", "key": "#ff1fa0", "window": "#ffb347", "white": "#ffffff", "tail": "#ff1408"}
KNOBS = {"keys": Knob(1.0, 0, 1.4), "city": Knob(1.0, 0.2, 1.5)}
PADS = {"chord": Pad("fire", "key")}
ORDER = (1, 0, 2, 3)  # the front tower first
N = 8  # storeys


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    walk = (np.where(z >= np.abs(x), (x / 1.35 + 1) / 2, np.where(x > np.abs(z), 1 + (1 - z / 1.35) / 2,
                     np.where(-z >= np.abs(x), 2 + (1 - x / 1.35) / 2, 3 + (z / 1.35 + 1) / 2))) % 4).astype(np.float32)
    post = np.flatnonzero((np.abs(x) > 0.96) & (np.abs(z) > 0.96))
    high = np.clip((y[post] + 1.35) / 2.7 * N, 0, N - 0.001)
    storey, part = high.astype(int), high % 1.0
    tower = np.round(walk[post]).astype(int) % 4
    top = np.flatnonzero((y > 0.96) & ~((np.abs(x) > 0.96) & (np.abs(z) > 0.96)))
    street = np.flatnonzero((y < -0.96) & ~((np.abs(x) > 0.96) & (np.abs(z) > 0.96)))
    roof = np.flatnonzero(y > 0.96)
    # Lit windows: short bits of a storey, each with its own bedtime
    cell = (tower * 1000 + storey * 10 + (part * 3).astype(int) * 3 + (np.abs(x[post]) > 1.17) + 2 * (np.abs(z[post]) > 1.17))
    odds = cube.rng.random(4200).astype(np.float32)
    return {"hero": Hero("lead", 380, 1250), "score": Score(), "at": Place(cube), "post": post, "high": high, "storey": storey,
            "wall": (part < 0.80).astype(np.float32), "part": part, "tower": tower, "street": street, "sw": walk[street],
            "roof": roof, "rw": walk[roof], "top": top, "bed": odds[cell % 4200],
            "clock": 0.0, "bar": -1, "built": np.zeros(4), "tall": np.zeros(4), "land": np.full(4, 9.0), "jib": np.array([0.0, 2.0]),
            "site": 1, "count": 0, "keys": [], "n": 0, "road": 0.0, "stormed": False, "meter": np.zeros(4), "mute": 9.0}


def verse(f, s):
    """Which drop this is. The deck knows even if we were mixed in late."""
    song, n, was = f.track, 0, False
    if song and song.phrases and song.elapsed is not None:
        for p in song.phrases:
            if p.time > song.elapsed + 0.1:
                break
            now = p.kind == "chorus"
            n += now and not was
            was = now
    return max(n, s.drops)


def turn(now, to):
    return (to - now + 2) % 4 - 2


def render(f, rgb):
    st, c, k, a, dt = f.state, f.colour, f.knob, f.audio, f.dt
    h, s = st["hero"], st["score"].follow(f, st["hero"])
    ear, alive, beats = s.ear, min(1.0, 3 * f.energy), dt / s.span
    way = -1 if f.reverse else 1
    if f.discontinuity:
        st["keys"].clear()
        st["built"][:] = 0
        st["count"], st["stormed"] = 0, False
        # Mixed in late? Then the building work is well under way
        if f.track and f.track.next_phrase and f.track.next_phrase_in is not None and f.track.elapsed and f.track.elapsed > 8:
            st["count"] = 16
            st["built"][:] = 4
    st["clock"] += beats
    st["clock"] += ((a.beat - st["clock"] + 0.5) % 1.0 - 0.5) * 0.12
    if s.drop:
        st["clock"] = a.beat if a.beat < 0.5 else a.beat - 1
    clock = max(0.0, st["clock"])
    storm, act = s.storm > 0.6 and s.drops > 0, verse(f, s)
    quiet = s.drive < 0.45 and s.since > 20
    if st["stormed"] and not storm and quiet:  # everybody goes home, and tomorrow it's all to do again
        st["stormed"], st["count"] = False, 0
        st["built"][:] = 0
    if storm:
        st["stormed"] = True
        st["built"][:] = N
    post, storey, tower, wall = st["post"], st["storey"], st["tower"], st["wall"]
    second = act >= 2
    base, neon, arm = (c["crane"], c["crane"], c["key"]) if second and storm else (c["block"], c["key"], c["crane"])
    scene = (s.scene + (1 if second else 0)) % 3

    # --- the cranes: over to the next site in two beats, then the load goes down for two ---
    bar, p = int(clock // 4), clock % 4
    fresh = bar != st["bar"]
    st["bar"] = bar
    st["land"] += beats
    building = not storm and st["built"].min() < N and alive > 0.3
    if fresh and building:
        if st["count"]:
            st["built"][st["site"]] = min(N, st["built"][st["site"]] + 1)
            st["land"][st["site"]] = 0.0
        st["site"] = ORDER[st["count"] % 4]
        st["count"] += 1
    if storm and scene != 0:
        st["jib"] += np.array([1, -1]) * beats * (0.5 if scene == 1 else 0.25) * way
    else:
        goal = np.array([st["site"], (st["site"] + 2) % 4], float) if building else np.array([clock / 16, 2 + clock / 16])
        pull = 1 - np.exp(-beats / (0.45 if building else 2.0))
        st["jib"] += np.array([turn(st["jib"][i], goal[i]) for i in (0, 1)]) * pull
    lattice = (st["rw"] * 13 % 1.0 < 0.62).astype(np.float32)
    light = np.zeros((len(st["roof"]), 3), np.float32)
    for i in (0, 1) if storm else (0,):  # one crane until the drop
        back = (st["rw"] - st["jib"][i] + 2) % 4 - 2
        back = back * (1 if i == 0 else -1)
        jib = ((back < 0.07) & (back > -0.92)) * lattice
        weight = (back < -0.92) & (back > -1.04)
        much = alive * k["city"] * (0.75 if not storm or scene else 0.45)
        light[jib > 0] += arm * much
        light[weight] += c["white"] * much
        blink = 0.5 + 0.5 * np.cos(np.pi * clock / 2 + i * np.pi)
        light[np.abs(back) < 0.075] += c["tail"] * (blink**3 * alive)
    rgb[st["roof"]] += light

    # --- the towers ---
    st["tall"] += (st["built"] - st["tall"]) * (1 - np.exp(-beats / (0.12 if st["built"].sum() >= st["tall"].sum() else 5.0)))
    tall = st["tall"][tower]
    up = (storey < np.round(tall)) * wall
    if storm:
        dim = 0.065 + 0.05 * (storey % 2)
    else:
        dim = (0.20 + 0.28 * s.drive) * (0.7 + 0.3 * ear.thump) * np.where(storey >= np.round(tall) - 2, 1.0, 0.22)  # only the new floors are lit
    rgb[post] += base * (up * dim * alive * k["city"])[:, None]
    landed = np.exp(-st["land"] / 0.7)[tower] * (storey == np.round(tall) - 1) * wall
    rgb[post] += c["white"] * (landed * 0.8 * alive * (not storm))[:, None]
    if not storm:
        late = 0.90 if not quiet else 0.80 + 0.015 * min(12.0, s.calm / 8)
        lamp = (st["bed"] > late) * wall * (storey < np.round(tall) + (2 if quiet else 0))
        rgb[post] += c["window"] * (lamp * (0.75 + 0.25 * np.sin(clock * 0.4 + 60 * st["bed"])) * 0.8 * alive)[:, None]
    if building and p > 1.4:  # the load on its cable
        drop = np.clip((p - 1.4) / 2.6, 0, 1)
        foot = N - (N - st["built"][st["site"]]) * drop * drop
        here = tower == st["site"]
        load = here & (st["high"] >= foot) & (st["high"] < foot + 0.85)
        cable = here & (st["high"] >= foot + 0.85) & (st["part"] * 4 % 1.0 < 0.35)
        rgb[post[load]] = c["block"] * 0.9 + 0.12
        rgb[post[cable]] = c["crane"] * 0.45

    # --- the streets ---
    st["road"] += beats * way * (0.10 if not storm else 0.22) * (0.35 if quiet else 1)
    gap = 1.0 if not storm else 0.5
    one, two = (st["sw"] - st["road"]) % gap, (-st["sw"] - st["road"] + 0.2) % gap
    lane = alive * (0.55 if not storm else 0.8)
    rgb[st["street"][one < 0.05]] += c["white"] * lane
    rgb[st["street"][two < 0.07]] += c["tail"] * lane
    if storm:  # the bass comes up through the road in slabs
        slab = (st["sw"] * 6 % 1.0 < 0.36) ^ (ear.beats % 2 == 1)
        rgb[st["street"]] += base * (slab * ear.rumble * (0.25 + 0.55 * ear.thump) * alive)[:, None]
    if s.since < 2:  # the drop: power on, floor by floor from the street, in one beat
        front = 1 + s.since * N * 1.3
        rgb[post] += neon * ((storey <= front) * wall * np.exp(-np.maximum(front - storey, 0) / 6) * 1.1)[:, None]

    rgb *= 1 - (0.25 + 0.2 * (not storm)) * h.shine
    if storm and scene == 2:  # the skyline as a meter
        want = np.array([ear.voice, ear.thump, ear.crack, ear.air])
        st["meter"] += (want - st["meter"]) * np.where(want > st["meter"], 1 - np.exp(-dt / 0.03), 1 - np.exp(-beats / 0.5))
        level = 1 + np.round(st["meter"] * (N - 1))[tower]
        rows = N - 1 - storey if second else storey
        rgb[post] += base * ((rows < level) * wall * 0.45 * alive)[:, None]
        rgb[post] += neon * ((rows == level - 1) * wall * 0.7 * alive)[:, None]
    rgb *= s.light

    # --- the hero: a key for every note. Quiet spells in the tune leave the keys to the drums ---
    st["mute"] = 0.0 if h.note else st["mute"] + beats
    note = h.note or st["mute"] > 0.9 and storm and (ear.kick or ear.snap)
    if note or f.pad["chord"].pressed:
        n = st["n"] = st["n"] + 1
        key = int(round(h.pitch * 5) + (0, 2, 4, 1, 3, 2)[n % 6]) % N
        both = f.pad["chord"].pressed or storm and scene == 1
        st["keys"] = st["keys"][-4:] + [[0.0, key, -1 if both else ORDER[n % 4], n]]
        st["mute"] = 0.0
    # While they're building, a note only lights a floor that's there
    glow = k["keys"] * s.hero_light * alive
    for one in st["keys"]:
        held = one is st["keys"][-1] and h.on
        one[0] += beats * (0.35 if held else 1.0)
        if one[0] > 3:
            continue
        key, where = one[1], one[2]
        if not storm:
            key = key % max(1, int(round(st["tall"][where])))
            if st["tall"][where] < 0.6:
                where = ORDER[0]
        hit = (storey == key) if where < 0 else (storey == key) & (tower == where)
        if storm and scene == 0 and one[0] < 0.8:  # struck hard enough to light the floor below too
            hit = hit | (storey == key - 1) & (tower == where)
        if storm and where >= 0:  # the tower opposite plays along: the same floor, or from the sky down
            hit = hit | (storey == (N - 1 - key if second else key)) & (tower == (where + 2) % 4)
            if second:
                hit = hit | (storey == N - 1 - key) & (tower == where)
        bright = np.exp(-one[0] / (1.0 if storm else 1.1)) * glow
        idx = post[hit & (wall > 0)]
        hot = np.exp(-one[0] / 0.15)
        rgb[idx] *= 1 - min(1.0, bright)
        rgb[idx] += (neon if not second or not storm else c["key"]) * bright + c["white"] * (0.75 * hot * bright)
    f.light("chord", c["key"], 0.3 + 0.7 * ear.thump)
