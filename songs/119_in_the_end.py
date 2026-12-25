"""Dominoes, a clock and a wrecking ball. Ivory keys stand dark on two facing sides; each piano note
tips one over, so a phrase runs along the top, down the posts and across the floor. The next phrase
is played on the other two sides.

Intro: just the keys and a little slate-blue rain that rings on the ground. Verses: the cube is a
clock on its side, a hand ticking round front and back once a beat, leaving blue hours behind it.
Breakdown: the hand becomes a pendulum, hung from the top, that climbs the posts as it swings.
The beat before a chorus the clock stops. Then it all falls down: red towers stand on
three corners, white-hot for an instant, and drop to the floor one after another. The fourth corner stays
dark. In the first chorus they're stairs, in the second two tall ones and a stump, in the
third two tall ones and a middling one.
After that whole sides of the cube tip like giant dominoes, slamming flat on the beat, while the
clock's weight swings from corner to corner as a blue ball. Only where ball and domino overlap is
there ivory. Each slam knocks amber sparks loose that skid along the frame and stop. One domino in
the first chorus, two that crash together in the second, and the clock's hands running wild in the third.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, Walkers, ball, inside, skin

API = 1
SONG = {"title": "In the End", "artist": "Linkin Park", "bpm": 105.13, "seconds": 216}
SWATCHES = {"ivory": "#ffeccb", "rust": "#e0260a", "amber": "#ff7a1c", "slate": "#1d56c8", "rain": "#7db4ff"}
KNOBS = {"piano": Knob(1.0, 0, 1.5), "rain": Knob(0.8, 0, 1.5), "clock": Knob(1.0, 0, 1.5), "fall": Knob(1.0, 0.2, 1.4)}
PADS = {"topple": Pad("fire", "rust"), "strike": Pad("fire", "ivory")}
KEYS = 12  # four along the top, four down the post, four across the floor
TICKS = 16


def setup(cube):
    at = Place(cube)
    x, y, z, up = at.x, at.y, at.z, at.up
    # How far along its side each light is, going round, so all four sides match
    along = np.where(np.abs(x) > np.abs(z), np.sign(x) * z, -np.sign(z) * x) * 0.5 + 0.5
    rail = np.abs(y) > 0.9
    way = np.where(rail, np.where(y > 0, along, 1 + 1 + along), 1 + (1 - up)) * 4
    key = np.clip(way.astype(int), 0, KEYS - 1)
    return {
        "hero": Hero("lead", 450, 1200), "score": Score(), "at": at,
        "key": key, "in": np.clip(way - key, 0, 1), "rail": rail, "along": along,
        "hour": np.arctan2(x, y) / (2 * np.pi) % 1.0,
        "swing": np.arctan2(x, 1.02 - y),  # angle seen from a pivot at the top
        # Angle round each floor edge: 0 is that side upright, 1 is that side flat on the floor
        "tip": [np.arctan2(1 - v, y + 1.0001) / (np.pi / 2) for v in (z, x, -z, -x)],
        "tilt": np.zeros(KEYS), "heat": np.zeros(KEYS), "ember": np.zeros(KEYS), "next": 0, "quiet": 9.0,
        "tick": 0, "hand": 0.125, "wake": np.zeros(TICKS), "clock": 0.0, "pend": 0.0, "drip": 0.0,
        "ripple": 9.0, "side": 0, "shown": 0.0, "fell": 9.0, "slam": 0.0, "heap": 0.0, "snap": 0.0, "stop": 1.0, "crash": 99.0,
        "woken": 0.0, "first": 0.0, "age": 0.0, "turn": 1,
        "xyz": cube.xyz.astype(np.float32), "pair": (np.abs(x) > np.abs(z)).astype(int),
        "where": np.zeros(KEYS, int), "sparks": Walkers(cube, 5),
    }


def ease(now, goal, dt, slow):
    return now + (goal - now) * (1 - np.exp(-dt / slow))


def render(f, rgb):
    s, c, k, dt = f.state, f.colour, f.knob, f.dt
    h, g = s["hero"], s["at"]
    m = s["score"].follow(f, h)
    ear, span = m.ear, m.span
    beats = dt / span
    if f.discontinuity:
        for name in ("tilt", "heat", "ember", "wake"):
            s[name][:] = 0
        s.update(next=0, slam=0.0, heap=0.0, fell=9.0, crash=99.0, woken=0.0, first=0.0, age=0.0)
    alive = min(1.0, 4 * f.energy)
    storm = float(np.clip(2.5 * m.storm - 1.5, 0, 1))
    # The piano is alone until the band comes in, clearly louder than the first few beats were
    if alive > 0.2:
        s["age"] += beats
    if s["age"] < 8:
        s["first"] = h.loudest
    band = m.drops > 0 or s["age"] > 48 or s["age"] > 8 and h.loudest > 1.7 * s["first"]
    s["woken"] = ease(s["woken"], float(band), dt, 0.4)
    calm = float(np.clip(1 - 1.6 * m.drive, 0, 1)) if m.drops else 0.0
    if calm > 0.5:  # listen harder when it's quiet, so the last piano is heard too
        h.loudest *= np.exp(-dt / 5)
        h.full *= np.exp(-dt / 6)
    sparse = max(calm, 1 - s["woken"])
    act = max(1, (m.drops - 1) % 3 + 1)
    s["snap"] = 1.0 if ear.snap else s["snap"] * np.exp(-beats / 0.35)
    # The clock stops for the last beat before a chorus
    s["stop"] = ease(s["stop"], 0.0 if m.togo < 1 else 1.0, dt, 0.03)

    # --- rain, and the rings it leaves on the floor
    s["drip"] += beats * 0.55
    s["ripple"] += beats
    if ear.beat or s["ripple"] > 4:
        s["ripple"] = 0.0
    if storm < 0.95:
        drop = (s["drip"] * (0.8 + 0.4 * g.lane) + 7 * g.lane) % 1.0
        tail = (g.up - 1.15 * (1 - drop**1.6)) * 1.0
        wet = np.where(tail > 0, np.exp(-tail / 0.10), 0) * ~s["rail"] * (g.lane * 37 % 1 < 0.55)
        wet = wet * (0.6 * sparse + 0.10 * (1 - sparse)) * (1 - storm)
        ring = np.exp(-np.square((g.arm - s["ripple"] * 0.8) / 0.13)) * np.exp(-s["ripple"] / 0.8) * (g.up < 0.05)
        rgb += c["rain"] * ((wet + 0.45 * ring * (1 - storm)) * k["rain"] * alive)[:, None]

    # --- the clock: a hand that ticks, and the hours it has knocked over
    if ear.beat:
        s["turn"] = -1 if m.drops % 2 else 1  # after the first chorus, time runs backwards
        s["tick"] += s["turn"]
        s["wake"][(s["tick"] + 2) % TICKS] = 1.0
    wild = storm * (act == 3)
    s["wake"] *= np.exp(-beats / 1.8)
    goal = (s["tick"] + 2) / TICKS
    if s["hand"] < goal - 1 or s["hand"] > goal + 1:
        s["hand"] = goal
    s["hand"] = ease(s["hand"], goal, dt, 0.09 * span)
    s["clock"] += beats / 4
    face = (1 - calm) * (1 - storm) * alive * k["clock"] * s["woken"]
    if face > 0.01:
        dial = s["hour"]
        if m.scene % 2:  # every other eight bars the back of the clock runs the other way
            dial = np.where(g.z < 0, (1 - dial) % 1.0, dial)
        hour = np.floor(dial * TICKS + 0.5).astype(int) % TICKS
        clean = np.abs((dial * TICKS + 0.5) % 1 - 0.5) < 0.40
        rgb += c["slate"] * (np.clip(1.5 * s["wake"][hour] - 0.5, 0, 1) * clean * face * 0.85)[:, None]
        off = np.abs((dial - s["hand"] + 0.5) % 1 - 0.5)
        rgb += c["amber"] * (np.clip(2.2 - off * 55, 0, 1) * face * (0.55 + 0.45 * ear.thump))[:, None]
        # The snare knocks the opposite end of the hand
        rgb += c["rust"] * (np.clip(3.0 - np.abs(off - 0.5) * 40, 0, 1) * face * s["snap"] * 0.9)[:, None]
    if wild > 0.01:
        off = (s["clock"] * 2 - s["hour"] * 2) % 1.0
        rgb += c["slate"] * (np.clip((0.12 - off) * 40, 0, 1) * wild * 0.9)[:, None]

    # --- the pendulum, once the first chorus has fallen
    s["pend"] += beats
    hang = calm * (m.drops > 0) * alive * (1 - storm) * k["clock"]
    if hang > 0.01:
        where = 1.05 * np.sin(np.pi * s["pend"] / 4)
        gap = np.abs(s["swing"] - where)
        low = g.up < 0.93
        lag = np.abs(s["swing"] - 1.05 * np.sin(np.pi * (s["pend"] - 0.55) / 4))
        rgb += c["slate"] * (np.exp(-np.square(lag / 0.17)) * low * hang * 0.6)[:, None]
        rgb += c["amber"] * (np.exp(-np.square(gap / 0.10)) * low * hang * 1.0)[:, None]

    # --- it all falls down: whole sides of the cube tip over
    s["fell"] += beats
    long = 4.0 if m.scene % 2 == 0 else 2.0  # beats for a side to go over
    s["crash"] += beats
    if m.drop or f.pad["strike"].pressed:
        s["crash"], s["fell"], s["slam"], s["heap"] = 0.0, -2.0, 1.0, 1.0
    if storm > 0.3 and ear.beat and s["fell"] > long - 0.35 or f.pad["topple"].pressed:
        s["fell"], s["slam"] = 0.0, 1.0
        s["side"] += 1
        s["heap"] = 1.0
    s["slam"] *= np.exp(-beats / 0.45)
    s["heap"] *= np.exp(-beats / 3.0)
    s["shown"] = 1.0 if f.pad["topple"].pressed else max(0.0, s["shown"] - beats / 6)
    size = max(storm, min(1.0, 2.5 * s["shown"]))
    struck = np.zeros(g.n)  # where a domino is, for the ball to hit
    if size > 0.01 and s["crash"] > 1.8:
        lean = min(1.0, max(0.0, s["fell"]) / long) ** 2.4
        sides = [s["side"] % 4] if act == 1 else [s["side"] % 2, s["side"] % 2 + 2]
        for i, side in enumerate(sides):
            gone = lean - s["tip"][side]
            front = np.clip(1.9 - np.abs(gone) * 26, 0, 1)
            swept = np.clip(gone * 30, 0, 1) * np.clip((0.24 - gone) * 14, 0, 1)  # as thick as a domino
            struck = np.maximum(struck, swept)
            tone = c["rust"] if i == 0 else c["slate"] if act == 2 else c["amber"]
            rgb += tone * (swept * size * k["fall"] * 0.95)[:, None]
            rgb += c["ivory"] * (front * size * k["fall"] * 0.9 * min(1.0, 14 * lean))[:, None]
    if size > 0.01:
        # The weight of the clock swings corner to corner, two beats each way
        far = np.sin(np.pi * s["fell"] / 2 + np.pi / 2)
        flip = -1 if m.scene % 2 else 1
        weight = ball(s["xyz"] - np.array([1.05 * far, 0.55 * far * far - 0.75, 1.05 * far * flip], np.float32), 0.85)
        solid = inside(weight)
        shown = size * min(1.0, max(0.0, s["crash"] - 1.8)) * k["fall"]
        rgb += c["slate"] * ((0.80 * solid * (1 - struck) + 0.45 * skin(weight, 0.07)) * shown)[:, None]
        rgb += c["ivory"] * (solid * struck * shown)[:, None]
    if s["crash"] < 2.0:
        # Three towers of hard storeys, each on its own corner. They stand for half a beat, then give way.
        t = s["crash"]
        hot = np.exp(-t / 0.35)
        rgb *= min(1.0, t / 2) ** 2
        for j in range(3):
            fallen = max(0.0, t - 0.5 - 0.35 * j)
            top = ((0.36, 0.69, 1.02), (1.02, 0.36, 1.02), (1.02, 0.69, 1.02))[act - 1][j] - 1.3 * fallen**2
            landed = top < 0.10
            top = max(top, 0.10)
            mine = g.quarter == (j + m.drops) % 4
            storeys = np.abs((top - g.up) / 0.33 % 1 - 0.5) < 0.41  # they come down in one piece
            block = np.clip((top - g.up) * 40, 0, 1) * mine * (storeys | landed)
            tone = c["amber"] if landed else c["rust"] * (1 - 0.7 * hot) + c["ivory"] * 0.7 * hot
            rgb += tone * (block * alive)[:, None]
            edge = np.clip(2.2 - np.abs(g.up - top + 0.03) * 40, 0, 1) * mine * (not landed)
            rgb += c["ivory"] * (edge * alive * 0.9)[:, None]
    if size > 0.01:
        # Sparks, knocked loose by each slam, skid along the frame and stop
        s["sparks"].move(beats * (0.06 + 1.3 * s["heap"] ** 2))
        dots = s["sparks"].light(0.22).max(axis=1)
        rgb += (c["amber"] * (0.35 + 0.65 * s["heap"]) * size) * dots[:, None]

    rgb *= (1 - (0.50 - 0.12 * storm) * h.shine * min(1.0, s["crash"] / 2)) * m.light * (0.05 + 0.95 * s["stop"])

    # --- the piano: every note tips the next key
    s["quiet"] += beats
    if h.note:
        if s["quiet"] > 3 or s["next"] >= KEYS:  # stand them all up again
            s["next"] = 0
            s["tilt"][:] = 0
            s["where"][:] = 1 - s["where"][0]  # the next phrase is on the other two sides
            s["ember"][:] *= 0.3
        s["quiet"] = 0.0
        i = s["next"]
        s["heat"][i] = s["ember"][i] = 1.0
        s["tilt"][i] = 0.01
        s["next"] += 1
    tilt = s["tilt"]
    tilt[tilt > 0] = np.minimum(1.0, tilt[tilt > 0] + beats * 5)
    hold = np.ones(KEYS)
    if h.on and s["next"]:
        hold[s["next"] - 1] = 0
    s["heat"] *= np.exp(-beats / (0.38 - 0.18 * storm) * hold)
    s["ember"] *= np.exp(-beats / 2.2)
    key, inner = s["key"], s["in"]
    slab = np.clip((0.16 + 0.76 * tilt[key] ** 2 - inner) * 14, 0, 1) * np.clip(inner * 30, 0, 1)
    slab = slab * (s["pair"] == s["where"][key])
    play = k["piano"] * alive * m.hero_light
    standing = 0.10 * (1 - storm) * (tilt[key] == 0)
    rgb += c["ivory"] * (slab * (standing + 1.35 * s["heat"][key]) * play)[:, None]
    rgb += c["slate"] * (slab * np.clip(1.4 * s["ember"][key] - 0.4, 0, 1) * (0.40 - 0.30 * storm) * play)[:, None]
    f.light("topple", c["rust"], 0.2 + 0.8 * storm)
