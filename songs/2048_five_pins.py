"""Picking a lock, very tenderly. Five fat brass pins sit crooked along the top front edge. A silver pick comes up
the left post and noses along to one of them, with a heavy white-blue slug of light sliding along the floor beneath it,
and every soft note eases that pin a little straighter, until it sits with a blue glint. The right post is the wrench: it
fills with steel a fifth at a time. Then one slips, and all but one fall and land on the floor.

At the drop the four posts are the big pins: all of them stand up white at once, and the slug shoots round the floor and
knocks them down one by one to an amber stump. The stumps stay lit while the barrel turns: that whole top edge, small
pins and all, swings round the cube in heavy quarter turns with a click at each stop. Later the five pins are five wheels
of a combination, turning until their notches line up and flash blue, and after that the bolts shoot across, one edge at
a time. In the second drop the slug strikes from the opposite side and two barrels turn against each other.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Tenderly", "artist": "Disclosure", "bpm": 128.0, "seconds": 304}
SWATCHES = {"brass": "#ffa020", "steel": "#aebfd0", "glint": "#2f8dff", "ice": "#d5efff", "slug": "#6fb4ff"}
KNOBS = {"brass": Knob(1.0, 0.2, 1.5), "glint": Knob(1.0, 0.2, 1.5)}
PADS = {"slip": Pad("fire", "steel")}
SLOT = np.array([-0.88, -0.44, 0.0, 0.44, 0.88], np.float32)
CROOK = np.array([0.13, -0.10, 0.15, -0.14, 0.11], np.float32)  # how far each sits from its place
ORDER = (2, 0, 3, 1, 4)     # the order they give in
PACES = np.array([1, -2, 3, -1, 2])  # eighths of a turn each beat, for the wheels


def setup(cube):
    x, y, z = cube.xyz.astype(np.float32).T
    near = np.abs(x[:, None] - SLOT)
    top, front, foot = np.abs(y - 1.3) < 0.12, np.abs(z - 1.3) < 0.12, np.abs(y + 1.3) < 0.12
    at = Place(cube)
    post, ring = np.flatnonzero(at.post | at.corner), np.flatnonzero(y < -0.95)
    u, v = (np.clip(x / 1.3, -1, 1) + 1) / 2, (np.clip(z / 1.3, -1, 1) + 1) / 2
    # once round the floor, 0 at the front left corner, a quarter for each side
    lap = np.choose(np.stack((1 - v, 1 - u, v, u)).argmin(axis=0), (u, 2 - v, 3 - u, 3 + v)) / 4 % 1.0
    # Each corner's lacing belongs to the posts, so the edges stay thin
    return {
        "hero": Hero("voice", 330, 1000), "score": Score(), "at": at,
        "x": x, "y": y, "slot": near, "pin": near.argmin(1), "from": near.min(1),
        "edge": np.flatnonzero((y > 0.95) & (z > 0.95)), "floor": np.flatnonzero((y < -0.95) & (z > 0.95)),
        "post": post, "ring": ring, "lap": lap[ring].astype(np.float32), "postlap": (np.round(lap[post] * 4) / 4 % 1.0).astype(np.float32),
        "left": np.flatnonzero((x < -0.95) & (z > 0.95) & (np.abs(y) < 1.0)),
        "right": np.flatnonzero((x > 0.95) & (z > 0.95) & (np.abs(y) < 1.3)),
        "turn": np.arctan2(y, z) / (2 * np.pi) - 0.125,  # round the barrel, 0 at the top front edge
        "depth": np.maximum(np.abs(y), np.abs(z)),
        "beats": 0.0, "lift": np.zeros(5, np.float32), "set": np.zeros(5, bool), "glow": np.zeros(5, np.float32),
        "tip": -1.3, "nudge": 0.0, "tries": 0, "rest": 0.0, "fell": np.full(5, 9.0, np.float32), "click": 0.0,
        "line": 0.0, "spin": np.zeros(5), "was": -1,
    }


def ease(x):
    """A heavy quarter turn: slow to give, quick through the middle, a stop."""
    x = np.clip(x, 0, 1)
    return x * x * x * (x * (6 * x - 15) + 10)


def gap(a, b):
    return np.abs((a - b + 0.5) % 1.0 - 0.5)


def knock(f, rgb, s, two, punch, alive):
    """The four posts stand up as white pins and the slug goes round the floor and fells them, one a beat and a half.
    What's left of each is an amber stump, which stays for the whole drop."""
    st, c, q = f.state, f.colour, s.since
    post, g = st["post"], st["at"]
    lap, up = st["postlap"], g.up[post]
    start, way = (0.5, -1.0) if two else (0.0, 1.0)      # the second time from the far corner, the other way round
    turn = (lap - start) * way % 1.0
    rank = np.round(turn * 4).astype(int) % 4            # the order the slug comes to them in
    hit = 1.0 + 1.5 * rank
    fall = np.clip((q - hit) / 0.45, 0, 1) ** 2          # it topples quicker and quicker
    stump = 0.30 + 0.05 * punch
    tall = 1.06 - (1.06 - stump) * fall
    here = up < tall
    white = fall < 0.02
    flash = np.exp(-np.maximum(q - hit, 0) / 0.6) * (q > hit)
    if q < 8:
        rgb[post] += c["ice"] * (here * white * (1.1 * alive))[:, None]
    down = here * ~white if q < 8 else here
    rgb[post] += c["brass"] * (down * (0.62 + 0.25 * punch + 0.4 * flash) * alive)[:, None]
    rgb[post] += c["ice"] * (here * ~white * (up > tall - 0.07) * (0.9 * (1 - fall) + 0.35) * alive)[:, None]
    if q < 8:                                            # the slug itself, and the streak behind it
        place = start + way * np.clip((q - 1.0) / 6.0, -0.04, 0.84)
        d = ((st["lap"] - place) * way + 0.5) % 1.0 - 0.5
        slug = np.abs(d) < 0.05
        streak = np.clip(1 + d / 0.22, 0, 1) * (d < 0) * (q > 1) * 0.55
        ring = st["ring"]
        rgb[ring] = np.where(slug[:, None], 0, rgb[ring])
        rgb[ring] += c["slug"] * ((slug * 1.1 + streak * ~slug) * alive)[:, None] + c["ice"] * (slug * 0.25 * alive)[:, None]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    if f.discontinuity or s.drop:
        st["fell"][:] = 9.0
        st["beats"], st["was"] = 0.0, -1
        if not s.drop:
            st["lift"][:], st["set"][:] = 0, False
    st["beats"] += step
    if ear.beat:
        st["beats"] += (round(st["beats"]) - st["beats"]) * 0.5
    t = max(0.0, st["beats"])
    alive = min(1.0, 0.2 + 4 * f.energy)
    st["glow"] *= np.exp(-step / 1.2)
    st["click"] *= np.exp(-step / 0.45)
    st["nudge"] = 1.0 if h.note else st["nudge"] * np.exp(-step / 0.5)
    st["line"] *= np.exp(-step / 1.0)
    brass, glint = f.knob["brass"], f.knob["glint"]
    turning = s.drops > 0 and s.calm < 5

    if not turning:
        # --- the pick at work
        lift, done = st["lift"], st["set"]
        st["fell"] += step
        st["rest"] = max(0.0, st["rest"] - step)
        todo = [k for k in ORDER if not done[k]]
        if f.pad["slip"].pressed:
            st["rest"] = 0.0
        if todo and st["rest"] <= 0:
            k = todo[0]
            there = abs(st["tip"] - SLOT[k]) < 0.05
            st["tip"] += (SLOT[k] - st["tip"]) * (1 - np.exp(-step / 0.7))
            if there:
                push = step * (0.05 + (0.8 if s.togo < 12 else 0.0)) + (0.27 if h.note else 0.0)
                lift[k] = min(1.0, lift[k] + push * (f.energy > 0.02))
            if lift[k] >= 1:
                last = len(todo) == 1
                if last and st["tries"] % 2 == 0 and s.togo > 20 or f.pad["slip"].pressed:
                    # It slips. All but one let go
                    keep = ORDER[0]
                    gone = np.arange(5) != keep
                    st["fell"][gone] = 0.12 * np.arange(5)[gone]
                    lift[gone], done[gone] = 0, False
                    st["tries"] += 1
                    st["rest"] = 3.0
                else:
                    done[k], st["glow"][k], st["click"] = True, 1.0, 1.0
                    st["rest"] = 0.8 if not last else 10.0
        elif not todo and st["rest"] <= 0:  # open, and nobody turned it. Back to the start
            lift[:], done[:] = 0, False
            st["tries"] += 1
            st["tip"] = -1.3
        e, x = st["edge"], st["x"][st["edge"]]
        shiver = 0.018 * np.sin(23 * t + 2 * np.arange(5)) * (1 - done) * (st["nudge"] > 0.2)
        at = SLOT + CROOK * (1 - lift) + shiver
        half = 0.12 + 0.07 * lift
        off = np.abs(x[:, None] - at)
        body = np.clip((half - off) * 40 + 0.5, 0, 1)
        tone = (0.85 + 0.25 * lift) * (1 - 0.6 * done)
        rgb[e] += c["brass"] * (body @ tone.astype(np.float32) * brass * alive)[:, None]
        rgb[e] += c["glint"] * (body @ (done * (0.55 + 0.25 * ear.thump) + 0.9 * st["glow"]).astype(np.float32) * glint * alive)[:, None]
        rgb[e] += c["ice"] * (body @ (st["glow"] ** 2).astype(np.float32) * glint)[:, None]
        # What fell lands on the floor under where it was, and rolls to a stop
        fell = st["fell"]
        landed = (np.clip((fell - 0.7) * 20, 0, 1) * np.exp(-np.maximum(fell - 0.7, 0) / 1.6)).astype(np.float32)
        if landed.max() > 0.02:
            e2 = st["floor"]
            roll = SLOT + 0.10 * np.sin(4 * fell) * np.exp(-fell / 2)
            rgb[e2] += c["brass"] * ((np.abs(st["x"][e2][:, None] - roll) < 0.17) @ landed * 1.1)[:, None]
        # The wrench: steel up the right post, a fifth for each that's sitting
        r = st["right"]
        full = -1.3 + 2.6 * float(done.sum()) / 5
        rgb[r] += c["steel"] * ((st["y"][r] < full) * (0.50 + 0.5 * st["click"] + 0.15 * ear.thump * s.drive) * alive)[:, None]
        bite = np.abs(st["y"][r] - (-1.3 + 2.6 * (done.sum() + 0.5) / 5)) < 0.05
        rgb[r] += c["steel"] * (bite * 0.45 * st["nudge"] * alive)[:, None]
        rgb *= s.light
        # The pick, up the left post and along to its tip
        # The slug: a third of the floor, sliding under the tip of the pick
        e3 = st["floor"]
        slug = np.abs(st["x"][e3] - 0.75 * st["tip"]) < 0.46
        rgb[e3] = np.where(slug[:, None], 0, rgb[e3])
        rgb[e3] += c["slug"] * (slug * (0.70 + 0.35 * st["nudge"]) * alive * s.hero_light)[:, None]
        thin = 0.45 + 0.5 * st["nudge"]
        rgb[st["left"]] += c["steel"] * (thin * 0.55 * alive * s.hero_light)
        shaft = (x < st["tip"]) * (body.sum(1) < 0.3)
        tip = np.abs(x - st["tip"]) < 0.07
        rgb[e] += c["steel"] * ((shaft * thin * 0.4 + 0.2 * tip) * alive * s.hero_light)[:, None]
        rgb[e] += c["ice"] * (tip * (0.55 + 0.6 * st["nudge"]) * alive * s.hero_light)[:, None]
        return

    # --- it turns
    st["lift"][:], st["set"][:], st["tip"] = 0, False, -1.3
    st["rest"] = 2.0
    scene = s.scene % 3
    song = f.track
    two = s.drops >= 2 or bool(song and song.duration and song.elapsed > 0.45 * song.duration)
    knock(f, rgb, s, two, punch=max(ear.thump, st["click"]), alive=alive)
    if s.since < 8:
        rgb *= max(s.light, float(s.since < 1))
        return
    x, turn, depth = st["x"], st["turn"], st["depth"]
    pins = np.clip((0.15 - st["from"]) * 40 + 0.5, 0, 1)
    ends = np.abs(x) > 1.2
    punch = max(ear.thump, st["click"])
    way = -1 if f.reverse else 1
    if scene == 0:
        # The barrel: a quarter turn every two beats. Its keyway shows on the two end faces
        q = int(t // 2)
        go = ease((t % 2) / 1.0)
        if q != st["was"]:
            st["was"] = q
        if (t % 2) >= 0.9 and st["line"] < 0.1 and (t % 2) < 1.1:
            st["click"], st["line"] = 1.0, 1.0
        at = way * (q + go) / 4
        for k in range(2 if two else 1):
            a = at if k == 0 else 0.5 - at
            d = gap(turn, a)
            bar = d * depth < 0.030
            tail = np.clip(1 - ((turn - a) * -way % 1.0) / 0.17, 0, 1) * ends * (go < 0.98)
            rgb += c["brass"] * ((bar * (1 - pins) * (0.75 + 0.45 * punch) + 0.75 * tail) * brass)[:, None]
            rgb += c["glint"] * (bar * pins * ~ends * (0.7 + 0.5 * punch) * glint)[:, None]
            rgb += c["ice"] * (bar * pins * ~ends * (0.15 + 0.7 * st["nudge"]))[:, None]
        # The stop it hits: the four corners of both end faces, on the click
        rgb += c["steel"] * (ends * (gap(turn * 4, 0.0) < 0.09) * st["line"] * 0.8)[:, None]
    elif scene == 1:
        # The combination: five wheels, a bright notch on each, all home on every eighth beat
        lap = t % 8
        inside = lap < 7
        place = PACES * (int(min(lap, 7)) + ease(min(lap, 7) % 1 * 1.6)) / 4 * way if inside else np.zeros(5)
        home = not inside
        if home and st["line"] < 0.05:
            st["line"] = 1.0
        a = np.asarray(place, np.float32)[st["pin"]]
        wheel = (st["from"] < 0.13) * ~ends
        notch = wheel * (gap(turn, a) < 0.10)
        notch2 = wheel * (gap(turn, a + 0.5) < 0.10) if two else 0 * notch
        rgb += c["brass"] * (wheel * (0.42 + 0.15 * ear.thump) * brass)[:, None]
        rgb += (c["glint"] if home else c["ice"]) * (np.maximum(notch, notch2) * (0.75 + 0.45 * punch))[:, None]
        # The frame they sit in: both end faces, dull, and lit steel when they line up
        rgb += c["steel"] * (ends * (0.05 + 0.75 * st["line"] * home))[:, None]
        if home:
            line = (gap(turn, 0.0) < 0.05) * ~ends
            rgb += c["glint"] * (line * 0.9 * glint)[:, None]
    else:
        # The bolts: each of the four long edges shoots across on its beat and is drawn back
        lap = t % 4
        which = np.round(turn * 4).astype(int) % 4
        since = (lap - which) % 4
        out = np.clip(since / 0.30, 0, 1) - np.clip((since - 1.9) / 0.9, 0, 1) ** 2
        flip = np.where(which % 2 == 1, -1, 1) if two else 1
        head = -1.36 + 2.72 * out
        there = x * flip
        bolt = ~ends * (there < head)
        rgb += c["brass"] * (bolt * (0.65 + 0.35 * np.exp(-since)) * brass)[:, None]
        rgb += c["ice"] * (~ends * (np.abs(there - head) < 0.10) * 1.0)[:, None]
        hit = np.exp(-np.maximum(since - 0.3, 0) / 0.35) * (since > 0.28)
        rgb += c["glint"] * ((there > 1.15) * hit * (gap(turn * 4, 0) < 0.3) * 1.1 * glint)[:, None]
    rgb *= s.light
