"""A stair in the dark with one step missing. The cube's edges make one endless flight: tread, riser, tread,
riser, eight edges cut into 32 hard blocks. In the intro only the step just ahead of the beat shows, bone
white, turns hazard yellow as the foot lands on it, and is gone. The missing one is two red ticks to jump
over. In the breakdown the treads come loose and only their front edges show. The voice carries a lamp up
the stairwell from post to post, and treads exist only where its light reaches. Later there are two lamps.

A drop lands as one giant step on each post, four heights like a bar chart you could climb, one of them
missing (the second time it hangs from the ceiling in rungs). Then the floor gives way: a black and yellow
striped hatch swings open on one top edge and you fall down the stairwell, treads tearing up past you on
the posts with one post always missing. Every bass note kicks a tread out: a red block that tumbles down a
post and lands on the floor. Later scenes run the flight at double time over holes, then slam two hatches
in turn. The second drop is upside down: the hatch is in the floor, blocks fall up, and the whole
stairwell hangs crooked in violet and red. The last drop has both giant stairs at once, red from the floor
and violet from the ceiling, bone white where they cut each other."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Watch Your Step", "artist": "Bensley/flowanastasia", "bpm": 174, "seconds": 207}
SWATCHES = {"bone": "#FFE9C8", "hazard": "#FFB000", "red": "#FF1E0A", "violet": "#4A12D0"}

LOOP = (0, 4, 6, 7, 5, 1, 3, 2)  # tread, riser, tread, riser... through every corner and home again
POSTS = ((-1, -1), (1, -1), (1, 1), (-1, 1))


def setup(cube):
    steps, ticks = [], []
    for i, a in enumerate(LOOP):
        px, along = cube.route(a, LOOP[(i + 1) % 8])
        u = along * 4
        for k in range(4):
            part = u - k
            steps.append(px[(part > 0.10) & (part < 0.90)])
            ticks.append(px[(np.abs(part - 0.09) < 0.07) | (np.abs(part - 0.91) < 0.07)])
    x, y, z = (cube.xyz / 1.3).T.astype(np.float32)
    at = Place(cube)
    side = np.full(cube.n, -1)
    for q, (a, b) in enumerate(POSTS):
        side[(np.abs(x - a) < 0.32) & (np.abs(z - b) < 0.32)] = q
    post = side >= 0
    return {"bass": Hero("bass", 60, 260), "voice": Hero("voice", 280, 1200), "score": Score(), "at": at,
            "steps": steps, "ticks": ticks, "x": x, "y": y, "z": z, "side": np.maximum(side, 0), "post": post,
            "up": (y + 1) / 2, "rng": cube.rng, "walk": 0.0, "beats": 0, "fall": 0.0, "speed": 0.0,
            "blocks": [], "turn": 0, "drift": 0.0, "climb": 0, "glow": 0.0, "lamp": 0.0, "land": np.zeros(4), "sway": 0.0, "rest": 99.0, "act": 0, "again": 0}


def hatch(st, side, angle, floor=False):
    """A striped door as wide as the cube, hinged on one edge. 0 is shut and 1 hangs down the side."""
    flat = (st["x"], -st["z"], -st["x"], st["z"])[side % 4]
    wide = (st["z"], st["x"], st["z"], st["x"])[side % 4]
    out, down = 1 - flat, (1 + st["y"]) if floor else (1 - st["y"])
    c, s = np.cos(angle * np.pi / 2), np.sin(angle * np.pi / 2)
    along, off = out * c + down * s, out * s - down * c
    on = (np.abs(off) < 0.19) & (along > -0.12) & (along < 2.15)
    stripe = np.mod((along + wide) * 1.6, 1.0) < 0.5
    return on & stripe


def swing(b):
    """Drop open, overshoot, settle. b is beats since it was let go."""
    return float(np.clip(1.0 - np.cos(min(b / 0.55, 1) * np.pi / 2) + 0.18 * np.sin(max(b - 0.55, 0) * 7)
                         * np.exp(-max(b - 0.55, 0) * 2.5), 0, 1.2)) if b > 0 else 0.0


def walk(f, rgb, st, where, power, missing, trail=3, hot="hazard", hard=False):
    """The foot is on a whole number on each beat. The next step shows half a beat early."""
    c = f.colour
    n, part = int(np.floor(where)), where % 1.0
    for back in range(trail, -1, -1):
        k = (n - back) % 32
        if k % 16 != missing % 16:
            fade = power * (1.0 if back == 0 else (0.95 - 0.3 * back if hard else 0.75 * (1 - part / 2) / back))
            rgb[st["steps"][k]] += c[hot if back == 0 else "violet"] * fade
    ahead = (n + 1) % 32
    if ahead % 16 == missing % 16:
        rgb[st["ticks"][ahead]] += c["red"] * power
    elif part > 0.45:
        rgb[st["steps"][ahead]] += c["bone"] * power * 0.75


def shaft(st, fall, lean, count=2.0, thick=0.42):
    """Treads going past on the four posts, each a quarter of a turn on from the last."""
    u = st["up"] * count + st["side"] / 4 * count / 2 + lean - fall
    part = np.mod(u, 1.0)
    return st["post"] & (part < thick), st["post"] & (part < 0.12)


def giant(st, first, hanging=False, missing=3):
    """One solid stair filling the cube: a post to each step, the missing one only a stub."""
    order = (st["side"] - first) % 4
    tall = np.array([1.0, 0.76, 0.52, 0.28], np.float32)
    tall[missing] = 0.10
    up = 1 - st["up"] if hanging else st["up"]
    top = tall[order] * 1.06
    on = st["post"] & (up < top)
    return on, on & (up > top - 0.14)


def render(f, rgb):
    st, c = f.state, f.colour
    h, v = st["bass"], st["voice"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    v.hear(f.audio, ear, f.dt, s.span)
    if f.discontinuity:
        st["blocks"].clear()
        st["land"][:] = 0
        st.update(rest=99.0, act=0, again=0)
    if s.drop:  # only a real breakdown turns the stair over. A drop inside a chorus adds to it.
        if st["rest"] > 32:
            st["act"], st["again"] = st["act"] + 1, 0
        else:
            st["again"] += 1
        st["rest"] = 0.0
    if s.drops and s.storm < 0.6:  # beats away from the chorus, even if the drums carry on
        st["rest"] += beats
    alive = min(1.0, 4 * f.energy)
    if ear.beat:
        st["beats"] += 1
    # The walk keeps time between beats and is pulled onto each one as it's heard
    if alive > 0.1:
        goal = st["beats"] + min(float(f.audio.beat), 0.98)
        gap = goal - st["walk"]
        st["walk"] = goal if abs(gap) > 1.5 else max(st["walk"], goal)
    n = st["beats"]
    missing = (5 + 7 * (n // 16)) % 16
    second = st["act"] > 0 and st["act"] % 2 == 0
    storm = s.storm if s.drops else 0.0
    scene = s.scene % 4 if storm > 0.2 else 0
    st["sway"] += beats
    calm = float(np.clip((s.calm - 6) / 6, 0, 1))

    # --- the breakdown: treads hang loose in a slow spiral and the voice climbs them -------------
    if calm > 0:
        st["drift"] += beats / 24
        lit, nose = shaft(st, st["drift"], 0.0, 2.0, 0.34)
        rgb[nose] += c["violet"] * 0.55 * calm * alive
        if v.note:
            st["climb"] += 1
            st["glow"] = 1.0
        st["glow"] = max(st["glow"] * np.exp(-beats / 1.6), 0.8 * v.level if v.on else 0.0)
        st["lamp"] += (st["climb"] - st["lamp"]) * (1 - np.exp(-beats / 0.35))
        for k in range(2 if st["act"] else 1):  # a new syllable carries the lamp to the next post
            turn = (0.5 + (st["lamp"] if k == 0 else -st["lamp"]) + 2 * k) * np.pi / 2
            high = 1 - 1.8 * abs((st["lamp"] / 7 + st["sway"] / 48 + 0.5 * k) % 2 - 1)
            far = np.sqrt((st["x"] - 1.35 * np.cos(turn)) ** 2 + (st["z"] - 1.35 * np.sin(turn)) ** 2
                          + (st["y"] - high) ** 2)
            rgb[lit & (far < 1.05)] = c["violet"] * calm * alive
            rgb[lit & (far < 0.62)] = c["red" if k else "bone"] * (0.4 + 0.6 * st["glow"]) * calm * alive
            rgb[~lit & (np.abs(far - 0.62) < 0.05)] = c["hazard"] * (0.3 + 0.7 * st["glow"]) * calm * alive
        # and it leaves its footprint on one tread of the flight
        rgb[st["steps"][(3 * st["climb"]) % 32]] += c["bone"] * 0.9 * st["glow"] * calm

    # --- the walk: before the drop, and again whenever the storm lets go -------------------------
    foot = (1 - calm) * (1 - min(1.0, 1.5 * storm)) * alive
    if foot > 0.02:
        walk(f, rgb, st, st["walk"], foot, missing)
        if s.opened > 16:  # someone is on the other flight
            walk(f, rgb, st, st["walk"] + 16, 0.8 * foot, missing, hot="red" if s.drops else "bone")

    # --- the drop --------------------------------------------------------------------------------
    way = -1.0 if second else 1.0
    if storm > 0.03:
        power = storm * alive
        # A chorus about to drop again: the stair is taken away in lumps, two beats each
        if s.togo < 8 and s.since > 4:
            power *= int(s.togo / 2) * 0.2
        # Falling isn't smooth: each beat throws you further down
        st["speed"] = 0.22 + 0.95 * ear.thump
        st["fall"] += beats * st["speed"] * way * (1.6 if s.since < 4 else 1.0)
        first, main = (c["violet"], c["red"]) if second else (c["bone"], c["hazard"])
        bar = s.since if s.since < 900 else float(st["walk"])
        if scene in (0, 3):
            lean = 0.45 * st["x"] * np.sin(st["sway"] / 5) if second else 0.0
            lit, nose = shaft(st, st["fall"], lean, 2.0 if scene == 0 else 3.0)
            gone = n // 2 * (3 if second else 1) % 4
            lit, nose = lit & (st["side"] != gone), nose & (st["side"] != gone)
            rgb[lit] += first * (0.30 + 0.45 * ear.thump) * power
            rgb[nose] += main * 0.8 * power
        if scene == 0 or scene == 2 or s.since < 8:
            # One hatch, let go every four beats, or two taking turns
            every = 2 if scene == 2 else 4
            b = bar % every
            which = int(bar // every)
            door = which if scene == 2 else which // 2
            angle = swing(b) if b < every - 0.5 else 1 - (b - every + 0.5) * 2
            under = second != (scene == 2 and which % 2 == 1)
            on = hatch(st, door, angle, under)
            rgb[on] = main * (0.75 + 0.25 * ear.thump) * power
            if scene == 2 or second and st["again"]:  # in the end floor and ceiling both let go
                on = hatch(st, door + 2, 1 - angle if scene == 2 else angle, not under)
                rgb[on] = first * 0.7 * power
        if scene == 1 or scene == 3:
            # Running, two steps to a beat, and the stair is coming apart
            for k in range(4 if scene == 1 else 2):
                walk(f, rgb, st, way * 2 * st["walk"] % 32 + k * (8 if scene == 1 else 16), 0.9 * power,
                     missing, 2, "red" if second and k % 2 else "hazard", hard=True)

        # The giant stair: how every drop lands, and where a long chorus ends up
        late = storm > 0.7 and s.togo > 8 and (s.scene >= 4 or st["again"] > 0 and s.since >= 16)
        if s.since < 4 or late:
            step = int(bar // 2) if s.since < 4 else int(bar // 4)
            both = second and st["again"] > 0
            on, nose = giant(st, step, second and not both)
            if second and not both:  # the upside-down one is all rungs with gaps to fall through
                on &= np.mod(st["up"] * 5, 1.0) < 0.66
            rgb[st["post"]] *= 0.0 if s.since < 4 else 0.35
            land = c["bone"] if s.since < 0.75 else main
            rgb[on] = land * power
            rgb[nose] = c["bone"] * power
            if both:
                hung, _ = giant(st, 1 - step, True)
                rgb[hung & ~on] = c["violet"] * power
                rgb[hung & on] = c["bone"] * power
    if s.togo < 8 and not calm and s.since > 4:  # mind the gap: only the missing steps are marked
        for k in (missing, missing + 16):
            rgb[st["ticks"][k]] = c["red"] * alive

    rgb *= s.light

    # --- the hero: a bass note kicks a tread out, and it tumbles down a post ---------------------
    if h.note and storm > 0.2:
        st["turn"] += 1
        q = (st["turn"] * (3 if second else 1)) % 4
        st["blocks"] = st["blocks"][-3:] + [[q, 0.95 - 0.35 * h.pitch, 0.0]]
    keep = []
    for q, high, speed in st["blocks"]:
        speed += 0.9 * beats
        high -= speed * beats
        if high > 0.02:
            keep.append([q, high, speed])
            up = 1 - st["up"] if second else st["up"]
            on = st["post"] & (st["side"] == q) & (np.abs(up - high) < 0.11)
            rgb[on] = (c["bone"] if second else c["red"]) * s.hero_light
        else:
            st["land"][q] = 1.0
    st["blocks"] = keep
    st["land"] *= np.exp(-beats / 0.35)
    for q in np.flatnonzero(st["land"] > 0.05):  # it hits the floor and splits along both edges
        a, b = POSTS[q]
        level = (st["y"] > 0.88) if second else (st["y"] < -0.88)
        out = np.abs(st["x"] - a) + np.abs(st["z"] - b)
        reach = 0.25 + 0.9 * (1 - st["land"][q])
        on = level & (np.abs(out - reach) < 0.16)
        rgb[on] = (c["bone"] if second else c["red"]) * st["land"][q] * s.hero_light
    np.clip(rgb, 0, 1, out=rgb)
