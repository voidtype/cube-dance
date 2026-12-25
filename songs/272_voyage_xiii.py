"""A small ship leaves a planet, stretches the stars into lines, and crashes into somewhere odd.

Intro: the banded copper limb of a huge planet sinks out of the frame while a lone white ship hops between the
thirteen marks of its chart, one hop a note. When the bass comes in, one engine lights a single edge, then its twin catches with a square of red fire behind it; when the bass
steps up, four hard lines draw themselves one after the other, then break into dashes. Drop: out of silence an acid
green world slams most of the way across the frame, shrinks into one corner and wears a pink ring; each bass note
clicks its stripes round and throws a thin shell of light off it. It gains a second ring, then a black moon that
eats it. The heavy half-time part is a dead star that swallows the lines. Breakdown: engines off, one red post
fills as the last one empties, and a red sheet turns through the dark. Second drop: two worlds, green and pink, collide, white where they overlap.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, inside, turned

API = 1
SONG = {"title": "Voyage XIII", "artist": "", "bpm": 0, "seconds": 190}
SWATCHES = {"copper": "#ff6a1c", "hull": "#e8f6ff", "ion": "#2f7dff", "redshift": "#ff1e2c",
            "acid": "#8dff1a", "pink": "#ff2f9c", "deep": "#1a1466"}
COURSE = (2, 0, 1, 2, 0)  # which way we travel on each leg


class Weight:
    """The bass drum and sub, not levelled, so a real drop can be told from a bass line coming in."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.low = self.mid = self.usual = self.ever = self.clock = 0.0
        self.past, self.wait, self.first = [], 9.0, 1e9
        self.hold = self.hush = 0.0
        self.came = ""   # on the frame it happens: "return" after a gap, "step" up, or "boom"
        self._last = ""

    def hear(self, wave, dt):
        self.came = ""
        if dt <= 0 or wave is None or len(wave) < 64:
            return self
        mono = np.asarray(wave).mean(axis=1)
        spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono)))) / len(mono)
        cut = 1 + int(125 * len(mono) / 4410)
        low, mid = (float(np.sqrt(np.square(v).sum())) for v in (spec[1:cut], spec[2 * cut:]))
        self.clock += dt
        self.wait += dt
        self.low += (low - self.low) * (1 - np.exp(-dt / (0.02 if low > self.low else 0.06)))
        self.mid += (mid - self.mid) * (1 - np.exp(-dt / 0.12))
        self.usual += (mid - self.usual) * (1 - np.exp(-dt / 2.5))
        known = self.clock - self.first > 3  # the first bass of all is an arrival, not a drop
        self.ever = max(self.low, self.ever * np.exp(-dt / 300))
        self.past = [v for v in self.past if self.clock - v[0] < 2.4] + [(self.clock, self.low)]
        lately = max((v for t, v in self.past if self.clock - t > 0.10), default=0.0)
        beat = [v for t, v in self.past if self.clock - t < 0.9]
        real = self.low > 0.12 * self.ever and self.low > 0.35 * self.usual
        steady = min(beat) / (max(beat) + 1e-5) if real or max(beat) > 0.12 * self.ever else 0.0
        self.hold += ((steady > 0.38) - self.hold) * (1 - np.exp(-dt / 0.25))
        if real and self.low > 0.8 * self.mid:
            self.first = min(self.first, self.clock)
        self.hush = 0.0 if real else self.hush + dt
        boom = known and self.low > 1.7 * lately and self.low > 0.62 * self.ever and self.low > 2 * self.usual
        if real and boom and (self.wait > 1.5 or self._last != "boom" and self.wait < 0.3):
            self.came = "boom"
        elif real and self.wait > 1.5 and self.low > 3 * max((v for t, v in self.past if 0.1 < self.clock - t < 0.9), default=9):
            self.came = "return"
        elif real and self.wait > 1.5 and self.hold > 0.7 and self.low > 1.28 * lately:
            self.came = "step"
        if self.came:
            self._last, self.wait = self.came, 0.0
        return self


# Where the journey is: whether we've landed, how many legs and landings so far, beats since things happened
FRESH = {"landed": False, "legs": 0, "voyage": 0, "wide": False, "star": False, "age": 99.0, "aged": 0.0, "held": 0.0,
         "away": 99.0, "drums": 0.0, "peak": 0.0, "bare": 1.0, "drift": 0.0, "swell": 0.0, "lit": 99.0, "jump": 99.0, "world": 0.0, "cruise": 0.0, "pull": 0.0}


def setup(cube):
    at, rng = Place(cube), cube.rng
    p = np.asarray(cube.xyz, np.float32)
    n = np.stack((at.x, at.y, at.z), 1).astype(np.float32)
    # The edges that run along each axis: both of the other coordinates are out at the side
    ways = [np.minimum(np.abs(n[:, (a + 1) % 3]), np.abs(n[:, (a + 2) % 3])) > 0.72 for a in range(3)]
    side = [2 * (n[:, (a + 1) % 3] > 0) + (n[:, (a + 2) % 3] > 0) for a in range(3)]
    # Thirteen marks spread over the frame, each as far as it can be from the ones before
    marks = [int(rng.integers(cube.n))]
    gap = np.linalg.norm(p - p[marks[0]], axis=1)
    for _ in range(12):
        marks.append(int(gap.argmax()))
        gap = np.minimum(gap, np.linalg.norm(p - p[marks[-1]], axis=1))
    where = p[marks]
    # Fly to the nearest mark not yet visited, so the hops read as a course
    course, left = [0], set(range(1, 13))
    while left:
        nxt = min(left, key=lambda j: float(np.linalg.norm(where[j] - where[course[-1]])))
        course.append(nxt)
        left.discard(nxt)
    where = where[course]
    near = np.linalg.norm(p[:, None] - where[None], axis=2)
    return {"hero": Hero("bass", 45, 260), "tune": Hero("lead", 300, 1400), "score": Score(), "weight": Weight(), "p": p, "cols": [p[:, k].copy() for k in range(3)], "n": n, "ways": ways,
            "side": side, "marks": np.clip(1.5 - near / 0.10, 0, 1).astype(np.float32), "chart": where, "mark": 0, "ship": where[0].copy(),
            "trail": [], "climb": 0.0, "fly": 0.0, "gates": [], "long": 0.2, "turn": 0.0, "home": 0, "hop": 9.0,
            "shells": [], "step": 0, "stripe": 0.0, "swing": 0.0, "other": 1, **FRESH}


def reach(cols, spot, r=0.0):
    """Metres from every light to a ball of this size, column by column because that's quicker."""
    x, y, z = (c - np.float32(v) for c, v in zip(cols, spot))
    return np.sqrt(x * x + y * y + z * z) - np.float32(r)


def render(f, rgb):
    m, c = f.state, f.colour
    h, p, n, cols, w = m["hero"], m["p"], m["n"], m["cols"], m["weight"]
    s = m["score"].follow(f, h)
    ear = s.ear
    beats = 0.0 if f.freeze else f.dt / s.span
    way = -1 if f.reverse else 1
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        w.reset()
        m.update(FRESH, trail=[], gates=[], shells=[], climb=0.0, hop=9.0)
    if f.dt > 0:
        m["tune"].hear(f.audio, ear, f.dt, s.span)
    w.hear(f.audio.wave, f.dt)

    # --- where we are, from the weight of the bass -------------------------------------------
    m["age"] += beats
    m["aged"] += beats
    m["hop"] += beats
    m["turn"] += way * beats
    m["long"] += (h.level - m["long"]) * (1 - np.exp(-beats / 0.12))
    gone = w.hush / s.span  # beats without any bass
    m["held"] = m["held"] + beats if w.hold > 0.5 else 0.0
    m["drums"] = m["drums"] + beats if w.hold < 0.5 and not gone else 0.0
    m["away"] = 0.0 if m["landed"] else m["away"] + beats
    m["peak"] = max(m["peak"] * np.exp(-beats / 24), w.low / (w.ever + 1e-6)) if gone < 1 else 0.0
    if w.came == "boom" or m["drums"] > 9 and not m["landed"]:
        if m["away"] > 20:
            m["voyage"], m["aged"] = m["voyage"] + 1, 0.0
        m["landed"], m["star"], m["age"], m["hop"], m["shells"] = True, False, 0.0, 9.0, []
        m["home"], m["other"] = (1, 4) if m["voyage"] % 2 else (5, 4)
    elif w.came == "return":
        m["legs"], m["wide"], m["age"] = m["legs"] + 1, False, 0.0
        m["hop"], m["home"] = 0.0, m["home"] ^ 5
    elif w.came == "step" and not m["landed"]:
        m["legs"], m["wide"], m["age"], m["fly"] = m["legs"] + 1, True, 0.0, 0.0
    # A real drop on the voyage is the jump: all four lines at once, white, with the fire behind them
    m["jump"] += beats
    if s.drop and not m["landed"] and not m["star"] and gone < 1 and m["legs"]:
        m["wide"], m["age"], m["jump"] = True, 2.6, 0.0
    # An engine has to warm up: its twin and the fire catch on the sixth beat after the bass comes back
    m["lit"] = 99.0 if m["wide"] else m["lit"] + beats
    if w.came == "return":
        m["lit"] = -99.0
    if m["lit"] < 0 and m["age"] > 5 and ear.beat:
        m["lit"] = 0.0
    if m["landed"] and (gone > 5 or m["held"] > 12):
        m["landed"], m["star"], m["age"], m["wide"] = False, gone < 5, 9.0, False  # no slam on the way out
    if not m["landed"]:
        m["star"] = gone < 5 and (m["star"] or m["voyage"] > 0 and m["age"] > 0.7 and m["peak"] > 0.47)
    for name, on in (("world", m["landed"]), ("cruise", not m["landed"] and not m["star"] and gone < 1.0),
                     ("pull", m["star"] and gone < 1.0)):
        m[name] += (on - m[name]) * (1 - np.exp(-beats / (0.04 if on else 0.25)))
    world_on, cruise, pull = m["world"], m["cruise"] * alive, m["pull"] * alive
    calm = 1 - max(world_on, m["pull"])
    if m["age"] < 3:
        s.light = s.hero_light = 1.0  # it has landed, whatever the deck thinks
    note = h.note if not gone else m["tune"].note
    if note:
        m["mark"] = (m["mark"] + way) % 13
        m["step"] += way

    # --- leaving: the banded limb of the home planet, sinking below the frame -------------------
    m["climb"] = min(1.0, m["climb"] + beats / 64)
    if m["voyage"] == 0 and m["climb"] < 1 and calm > 0.02:
        lean = 0.6 + 0.5 * np.sin(m["turn"] / 24)
        away = reach(cols, (1.1 * np.sin(lean), -2.9 - 1.9 * m["climb"], 1.1 * np.cos(lean)), 3.4)
        band = (away < -0.18) * (away > -1.3) * ((away * 3.4) % 1.0 < 0.3)
        rgb += c["copper"] * ((1.0 * (np.abs(away) < 0.06) + 0.30 * band) * calm * alive)[:, None]

    # --- the chart: thirteen marks, those already passed are brighter ----------------------
    if calm > 0.02 and not m["wide"]:
        done = np.where(np.arange(13) <= m["mark"], 0.8, 0.12)
        rgb += c["ion"] * ((m["marks"] @ done.astype(np.float32)) * calm * alive * (1 - 0.6 * cruise))[:, None]

    # --- engines off: the light of one far sun crosses the frame. It climbs one whole post while it leaves
    # the last one, so there's always one solid line to follow, and more sound makes it wider
    adrift = m["legs"] + m["voyage"] > 0 and gone > 0.8 and not m["landed"]
    m["drift"] += (adrift - m["drift"]) * (1 - np.exp(-beats / (0.5 if adrift else 0.08)))
    if m["drift"] > 0.02:
        leg, part = divmod(m["turn"] / 8, 1.0)
        rise, posts = (n[:, 1] + 1) / 2, m["ways"][1]
        order = (0, 1, 3, 2)  # round the cube, not across it
        now, then = order[int(leg) % 4], order[int(leg - 1) % 4]
        up = min(1.0, part * 2) * 1.1
        climb = posts * ((m["side"][1] == now) & (rise < up) | (m["side"][1] == then) & (rise > up))
        # When the music swells, the post across the cube fills from the top to meet it
        swell = f.energy > (0.5 if m["swell"] > 0.5 else 0.62) and gone > 5
        m["swell"] += (swell - m["swell"]) * (1 - np.exp(-beats / 0.3))
        across = posts * (m["side"][1] == 3 - now) * (rise > 1 - 1.05 * m["swell"]) * (m["swell"] > 0.05)
        climb = np.maximum(climb, across)
        tip = posts * (m["side"][1] == now) * (np.abs(rise - up) < 0.05)
        rgb += (c["redshift"] * climb[:, None] + c["hull"] * tip[:, None]) * (m["drift"] * alive)

    # One thin sheet turns through the dark and only shows where it cuts the frame
    if m["voyage"] > 0 and gone > 2 and not m["landed"]:
        q = turned(p, m["turn"] / 14, 0.9 + 0.3 * np.sin(m["turn"] / 20), 0.0)
        cut = (np.abs(q[:, 1]) < 0.05 + 0.13 * m["swell"]) * min(1.0, (gone - 2) / 4) * alive
        rgb += c["redshift"] * cut[:, None]

    # --- the voyage: light pulled into lines ------------------------------------------------
    a = COURSE[m["legs"] % 5]
    u = (n[:, a] * (1 if m["legs"] % 2 else -1) + 1) / 2
    lane, ways = m["side"][a], m["ways"][a]
    m["fly"] += way * beats * (0.35 + 0.55 * m["long"])
    if cruise > 0.02:
        if m["wide"] and m["age"] < 4.5:  # the bass steps up: four lines, one after the other
            front = np.clip(m["age"] * 1.8 - 0.8 * lane, 0, 1.05)
            line, nose = ways * (u < front), ways * (np.abs(u - front) < 0.05)
            rgb += c["ion"] * (1.2 * line * cruise)[:, None] + c["hull"] * (1.2 * (nose + (0.9 if m["jump"] < 3 else 0.25) * line) * cruise)[:, None]
            if m["jump"] < 3:
                rgb += c["redshift"] * ((u < 0.09) * cruise * 1.2)[:, None]
        else:
            behind = (m["fly"] + 0.5 * (lane % 3 == 0) - u * 0.7) % 1.0
            length = 0.10 + 0.62 * m["long"]
            streak = ways * (behind < length)
            if m["wide"]:  # then they break into dashes, finer the longer it lasts
                cuts = 2 + min(5, int(m["age"] // 6))
                streak = streak * ((u * cuts - 1.5 * m["fly"]) % 1.0 < 0.66)
            else:  # one engine on one edge
                streak = streak * (lane == m["legs"] % 4)
                # The engine: one whole edge that never goes out, then its twin across the cube, so every side has one
                caught = m["lit"] >= 0
                burn = caught and m["lit"] < 4
                beam = ways * ((lane == m["legs"] % 4) * (u < 0.15 + 3 * m["age"])
                               | caught * (lane == 3 - m["legs"] % 4) * (u < 0.15 + 3 * m["lit"]))
                rgb += (c["ion"] * (0.75 + 0.35 * m["long"]) + c["hull"] * 0.6 * burn) * (beam * cruise)[:, None]
                if burn:  # it catches with a square of fire behind us, which burns for a bar
                    rgb += c["redshift"] * ((u < 0.09) * cruise * 1.2)[:, None]
            old = np.clip(behind / length, 0, 1)[:, None]
            tint = c["hull"] * (old < 0.15) + c["ion"] * ((old >= 0.15) & (old < 0.6)) + c["redshift"] * (old >= 0.6)
            sucked = np.clip(w.mid / (w.usual + 1e-6) * 2 - 0.8, 0.1, 1)  # the top drops out: hold your breath
            rgb += tint * (streak * cruise * sucked * (0.7 + 0.5 * m["long"]))[:, None]
        # Gates: a square across our path, thrown back by a kick
        if ear.kick and m["wide"] and m["age"] > 4 and (not m["gates"] or m["gates"][-1] > 0.45):
            m["gates"] = m["gates"][-1:] + [0.0]
        m["gates"] = [g + beats / 1.6 for g in m["gates"] if g < 1.05]
        for g in m["gates"]:
            rgb += c["ion"] * ((np.abs(1 - g - u) < 0.06) * cruise * (1 - 0.5 * g))[:, None]

    # --- the dead star: a black ball in a copper ring that swallows the lines ----------------------
    if pull > 0.02:
        v = m["turn"] / 9
        hole = np.array([1.3 * np.sin(v), 0.9 * np.cos(v * 0.7), 1.3 * np.cos(v)])
        gap = reach(cols, hole, 0.95 + 0.35 * m["long"])
        pulled = (gap * 1.1 + m["turn"] * 0.5) % 1.0 < 0.36  # shells of light falling in
        shell = pulled * (gap > 0.22) * np.clip(1.25 - gap * 0.42, 0, 1) * (ways if m["legs"] % 2 else ~ways)
        rgb += (c["ion"] * (gap > 0.9)[:, None] + c["redshift"] * (gap <= 0.9)[:, None]) * (shell * pull * 1.1)[:, None]
        rgb += c["copper"] * ((np.abs(gap) < 0.18) * pull * (0.7 + 0.5 * m["long"]))[:, None]
        rgb += c["hull"] * ((np.abs(gap - 0.03) < 0.03) * pull * 0.8)[:, None]

    # --- somewhere odd ---------------------------------------------------------------------
    if world_on > 0.02:
        act = int(m["aged"] // 32)
        pair = m["voyage"] % 2 == 0  # the second landing is a collision
        if ear.beat and m["age"] > 6 and ear.beats % (16 if act % 2 == 0 else 8) == 0 and m["hop"] > 6:
            m["hop"] = 0.0
            if pair:
                m["home"], m["other"] = m["home"] ^ m["other"], {1: 4, 4: 2, 2: 1}[m["other"]]
            else:
                m["home"] = (m["home"] + 7 if ear.beats % 32 else m["home"] ^ 5) % 8
        grow = 1 - np.exp(-(m["hop"] + 0.1) * 3.5)
        slam = 1.0 if m["age"] < 1.5 else float(np.exp(-(m["age"] - 1.5) * 0.7))
        # The bass stops for good: the worlds sink to their outlines. A gap between two notes doesn't blink
        m["bare"] += ((gone < 1.5) - m["bare"]) * (1 - np.exp(-beats / (0.1 if gone < 1.5 else 0.6)))
        bare = m["bare"]
        m["stripe"] += (m["step"] * 0.31 - m["stripe"]) * (1 - np.exp(-beats / 0.08))
        m["swing"] += ((1 if m["step"] % 2 else -1) - m["swing"]) * (1 - np.exp(-beats / 0.15))
        here = np.asarray(f.cube.corner_xyz[m["home"]], np.float32)
        far = reach(cols, here)
        if pair:
            size = (1.5 + 0.3 * m["swing"]) * grow + 0.2 * m["long"] + 0.55 * slam
        else:
            size = (1.2 + 0.5 * m["long"]) * grow + 1.4 * slam
        world = far - size
        solid = m["age"] < 2  # it hits as one hard block, then the stripes open
        stripe = np.ones(len(p), bool) if solid else (far * 2.6 + m["stripe"]) % 1.0 < 0.6
        body = (world < 0) * (0.06 + 0.94 * stripe)
        edge = np.abs(world) < 0.05
        skyline = world > 0.06  # everything that isn't a world
        both = None
        if pair:
            there = np.asarray(f.cube.corner_xyz[m["home"] ^ m["other"]], np.float32)
            far2 = reach(cols, there)
            world2 = far2 - (1.5 - 0.3 * m["swing"]) - 0.2 * m["long"] - 0.55 * slam
            stripe2 = np.ones(len(p), bool) if solid else (far2 * 2.6 - m["stripe"]) % 1.0 < 0.6
            both = (world < 0) & (world2 < 0)
            rgb += c["pink"] * ((world2 < 0) * ~both * (0.06 + 0.94 * stripe2) * bare * world_on)[:, None]
            edge = edge | (np.abs(world2) < 0.05)
            body = body * ~both
            skyline = skyline & (world2 > 0.06)
        elif act >= 2:  # a black moon crosses in front and eats it
            v = m["turn"] / 8 * np.pi
            dark = reach(cols, here * (1 - 0.35) + 0.9 * np.array([np.sin(v), np.cos(v), np.sin(v + 2)]), 0.75)
            body = body * (dark > 0)
            rgb += c["copper"] * ((np.abs(dark) < 0.05) * (world < 0.3) * world_on)[:, None]
        rgb += c["acid"] * (body * bare * world_on)[:, None]
        if both is not None:
            rgb += c["hull"] * (both * bare * world_on)[:, None]
        rgb += c["hull"] * (edge * world_on * (0.35 + 0.45 * bare))[:, None]
        # Its ring: a tilted sheet, white where it cuts through a world
        halo = c["ion"] if pair else c["pink"]
        width = 0.07 + 0.08 * ear.thump + 0.10 * slam
        rings = [turned(p, m["turn"] / 9, 0.75 + 0.35 * np.sin(m["turn"] / 16), 0.0)]
        if act >= 1:
            rings.append(turned(p, -m["turn"] / 7, -0.9, 0.4))
        for q in rings:
            ring = np.abs(q[:, 1]) < width
            rgb += halo * (ring * skyline * bare * world_on)[:, None] + c["hull"] * (ring * ~skyline * bare * 0.4)[:, None]
        # Each bass note throws a thin shell off the world, and it runs away along the frame
        if h.note and m["age"] > 1.5 and (not m["shells"] or m["shells"][-1] > 0.5):
            m["shells"] = m["shells"][-2:] + [0.0]
        m["shells"] = [g + 1.5 * beats for g in m["shells"] if g < 3.2]
        for g in m["shells"]:
            rgb += halo * ((np.abs(world - g) < 0.09) * skyline * world_on * (1 - g / 4))[:, None]

    rgb *= s.light

    # --- the ship: hops to the next mark on every note, with a thin burning wake --------------
    goal = m["chart"][m["mark"]]
    m["ship"] = m["ship"] + (goal - m["ship"]) * (1 - np.exp(-beats / 0.10))
    if beats > 0:
        m["trail"] = m["trail"][-13:] + [m["ship"].copy()]
    show = (1 - 0.35 * world_on) * s.hero_light * min(1.0, 1.5 * alive) * (m["age"] > 1 or not m["landed"])
    if show > 0.02 and m["trail"]:
        loud = h.level if not gone else m["tune"].level
        size = 0.24 + 0.16 * loud
        wake = np.zeros(len(p), np.float32)
        for i, spot in enumerate(m["trail"][:-1:3]):
            wake = np.maximum(wake, inside(reach(cols, spot, 0.12)) * (i + 1) / 6)
        body = inside(reach(cols, m["ship"], size))
        rgb *= (1 - np.maximum(body, 0.8 * (reach(cols, m["ship"], size + 0.18) < 0)) * show)[:, None]
        rgb += c["redshift"] * (wake * show)[:, None] + c["hull"] * (body * show * (0.8 + 0.4 * loud))[:, None]
