"""The yellow hillside tram that won't wait for anyone.

A stubby canary tram climbs along its rail: over the cobbles across the bottom of the front, straight up a
front post, back along the roof and away uphill behind, with the next one already coming in. Under it stand tall
whitewashed arches that light up under the piano, chord by chord. Passengers hang off the running boards as bright
dots of cobalt, coral and leaf, bobbing on the beat. Slow dark shapes amble on to the line, and it brakes with a ding
of its lamp. On the big sung call they jump aside, left, right, left, and the trams go through at full tilt with the
passengers flung right out behind, while blue and white tiles flip over along the street.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Mas Que Nada", "artist": "Sergio Mendes & Brasil '66", "bpm": 177.96, "seconds": 156}
SWATCHES = {"canary": "#ffd000", "lime": "#f4ead8", "cobalt": "#1446ff", "coral": "#ff5038", "leaf": "#12b24a",
            "lamp": "#fff6b0"}
LINE = (1, 5, 7, 3, 2, 6)  # corners in the order the rail reaches them, three edges of it across the front
GAP = 2.6                  # edges from one tram to the next, so the front always has one
RIDERS = ((-0.30, "cobalt"), (-0.10, "coral"), (0.11, "leaf"), (0.31, "cobalt"))


def setup(cube):
    at = Place(cube)
    # How far along the line each light is, painted on a strip first. Off the line it's -9.
    line = np.full(cube.n, -9.0, np.float32)
    for i in reversed(range(len(LINE) - 1)):
        idx, along = cube.route(LINE[i], LINE[i + 1])
        line[idx] = i + along
    # Arches: a leg up each post and a shoulder at the top of it, each face's own pair
    shoulder = (at.y > 0.7) & ((np.abs(at.x) > 0.45) & (np.abs(at.z) > 0.45))
    arch = at.post | shoulder | at.corner
    leg = (at.x > 0) * 1 + (at.z < 0) * 2
    return {
        "hero": Hero("voice", 300, 1300), "piano": Hero("stab", 350, 1900), "score": Score(fade=False), "at": at,
        "line": line, "rail": np.flatnonzero(line > -1), "flat": np.linspace(-GAP / 2, GAP / 2, 520, dtype=np.float32), "arch": arch, "leg": leg, "front": at.z > 0.7,
        "face": np.where(at.z > 0.7, 1.0, 0.35).astype(np.float32),
        "tile": (np.floor((at.x + 1) * 3.999) + np.floor((at.z + 1) * 3.999)).astype(int),
        "went": 0.6, "speed": 0.2, "strike": np.zeros(4), "turn": 0, "bob": 0.0, "bobs": 1.0, "fling": 0.0,
        "ding": 0.0, "dog": 1.4, "jump": 0.0, "away": 1.0, "call": 0.0, "step": 0.0, "steps": 0, "swap": 0.0,
    }


def render(f, rgb):
    st, c, at = f.state, f.colour, f.state["at"]
    h, piano = st["hero"], st["piano"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    piano.hear(f.audio, ear, f.dt, s.span)
    line, face = st["line"], st["face"]
    alive = min(1.0, 3 * f.energy)
    storm = s.drops > 0 and s.storm > 0.6

    def fade(name, length):
        st[name] *= np.exp(-beats / length)

    def ease(name, to, length):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / length))

    fade("ding", 1.0), fade("step", 0.9), fade("call", 3.0)
    st["strike"] *= np.exp(-beats / 0.9)
    if piano.note:  # each chord lights the next pair of legs, front first
        st["turn"] += 1
        a = st["turn"] % 2
        st["strike"][[a, 3 - a]] = 1.0
    if ear.beat:
        st["steps"] += 1
        if st["steps"] % 2 == 0:
            st["bobs"] *= -1
            st["step"] = 1.0
    if h.note:
        st["call"] = 1.0
    ease("bob", st["bobs"], 0.25)
    pace = 2 * abs(st["bob"])  # 0 as they change over

    # --- the tram's day: amble, brake, ding, off again. In the chorus nothing stops it. ------------
    trip = st["went"] % GAP
    ahead = (st["dog"] - trip) % GAP  # to what's standing on the line
    blocked = not storm and ahead < 0.62
    want = 0.52 if storm else 0.0 if blocked else 0.20 + 0.06 * s.drive
    if blocked and st["steps"] % 4 == 0 and ear.beat:
        st["ding"] = 1.0
        st["jump"] += 1
        if st["jump"] >= 2:  # dinged twice: it gets the idea and wanders further up
            st["jump"], st["dog"] = 0.0, (st["dog"] + 1.1) % GAP
    ease("speed", want, 0.5)
    st["went"] += beats * st["speed"]
    st["dog"] = (st["dog"] + beats * 0.015) % GAP
    ease("fling", float(storm), 0.8)
    if s.drop:
        st["ding"] = 1.0

    # --- the arches ------------------------------------------------------------------------------
    hit = st["strike"][st["leg"]]
    level = 0.10 + 0.75 * hit
    if storm:  # left, right, left: a whole side of the street jumps out of the way
        ease("swap", st["bobs"], 0.2)
        level = level * (0.35 + 0.65 * ((at.x * st["swap"]) > 0))
    rgb += c["lime"] * (st["arch"] * level * face * alive * 0.85)[:, None]

    # --- the street: tiles that turn over on every other beat ---------------------------------------
    flip = (st["tile"] + st["steps"] // 2) % 2 == 0
    low = at.y < -0.7
    street = low & flip
    rgb *= np.where(low, 0.25, 1.0)[:, None]
    rgb += c["cobalt"] * (street * face * alive * ((0.30 if not storm else 0.55) + 0.6 * st["step"]))[:, None]
    if storm:
        roof = (at.y > 0.7) & ~flip
        scene = s.scene % 2
        rgb += (c["leaf"] if scene else c["coral"]) * (roof * face * alive * (0.35 + 0.6 * ear.crack))[:, None]
        rgb += c["lime"] * (low & ~flip)[:, None] * (0.30 * alive * face * st["step"])[:, None]

    # --- the rail, and whoever is standing on it ------------------------------------------------------
    on = line > -1
    place = (line - st["went"]) % GAP  # 0 at a tram's middle, going up ahead of it
    place = np.where(place > GAP / 2, place - GAP, place)
    lamp = np.clip(1 - place / 0.75, 0, 1) * (place > 0) * (0.25 + 1.1 * st["ding"])
    rgb += c["lamp"] * (on * lamp * alive * 0.55)[:, None]
    if not storm:
        dog = np.abs((line - st["dog"] + GAP / 2) % GAP - GAP / 2) < 0.13
        rgb *= np.where(on & dog, 0.0, 1.0)[:, None]

    # --- the tram ----------------------------------------------------------------------------------
    # Painted flat along one gap of rail, then laid on the frame. In the chorus a second one runs in the gap.
    flat = st["flat"]
    paint, keep = np.zeros((len(flat), 3), np.float32), np.ones(len(flat), np.float32)
    clatter = 0.012 * np.sin(6.283 * 8 * st["went"])
    fling = st["fling"]
    for k in range(1 + storm):
        p = flat if k == 0 else flat % GAP - GAP / 2  # half a gap away
        half = 0.235 + 0.06 * fling
        body = np.abs(p + clatter) < half
        windows = (np.abs(np.abs(p + clatter) - 0.09) < 0.028) & body
        keep[(p > -0.42 - 0.62 * fling) & (p < 0.44)] = 0.05
        paint += c["canary"] * (body * np.where(windows, 0.10, 1.0) * (0.85 + 0.25 * st["step"]))[:, None]
        paint += c["lamp"] * ((np.abs(p - half - 0.02) < 0.022) * (0.6 + 0.8 * st["ding"]))[:, None]
        # The passengers: bobbing outside its two ends, and flung out behind when it runs
        for i, (seat, tone) in enumerate(RIDERS):
            spot = (0.32 + 0.09 * (i % 2)) * (1 if seat > 0 else -1) + 0.035 * st["bob"] * (1 if i % 2 else -1)
            spot += (-0.40 - 0.17 * i - 0.05 * pace - spot) * fling
            dot = np.abs(p - spot) < 0.036 + 0.022 * fling + 0.012 * st["call"]
            paint += c[tone] * (dot * (0.8 + 0.5 * st["call"]))[:, None]
    rail = st["rail"]
    cell = np.clip(((place[rail] + GAP / 2) * len(flat) / GAP).astype(int), 0, len(flat) - 1)
    rgb[rail] = rgb[rail] * keep[cell][:, None] + paint[cell] * alive

    # --- the call: every sung note throws colour across both front posts -----------------------------
    rgb *= 1 - 0.25 * h.shine * (1 - st["fling"])
    if st["call"] > 0.05:
        # A hoop round the front that opens from the middle of the posts, with each voice on its own side
        high = np.abs(at.y - (0.9 * h.pitch - 0.3))
        hoop = np.abs(high - 0.55 * (1 - st["call"])) < 0.075 + 0.05 * h.level
        legs = at.post & st["front"] & hoop & ~(on & (np.abs(place) < 0.5))
        tone = np.where((at.x > 0)[:, None], c["coral"], c["leaf"])
        rgb *= np.where(legs, 0.1, 1.0)[:, None]
        rgb += tone * (legs * st["call"] * alive * 1.1)[:, None]
    rgb *= s.light
