"""The golden gun is put together out of a pen, a lighter and a cufflink. Three slim gold pieces glide in along the
three edges of a front corner (and of the one across the front, in the mirror) and click home with a white spark, then
the whole gun jumps to the other diagonal every eight beats. As a build runs out the gold sinks to a third, only the
glint and the laser are left, and the last beat is black. The breakdown is the hall of mirrors: one silver pane revolves in the dark while a red
laser dot hunts round the front, and the voice polishes the pane. When the music comes back after a hush the lamps
go on across the front. The drop is a single shot: a gold shell leaves a front corner, and the whole front stands lit
for eight beats, blue mirrors above and gold below. One bullet runs the edges, an edge a beat, and
every wall it hits shows as a square mirror with a glint sliding over it. Bass notes throw sparks off the bullet and
light its tracer. Every kick is the recoil, slamming amber up the front from the floor, and every snare cracks the mirror
from the top. Then its reflection joins in, then a silhouette stands up and is shot to pieces on the snares,
and at last the mirrors multiply the bullet by four. The second drop starts with the mirrors already doubled.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, slab, turned

API = 1
SONG = {"title": "Scaramanga - feat. Mortlock", "artist": "Calyx & TeeBee, Calyx, TeeBee, Mortlock", "bpm": 172, "seconds": 270}
SWATCHES = {"gold": "#ffa500", "deep": "#a84a00", "spark": "#fff2cc", "mirror": "#3f6cff", "sight": "#ff0018"}
KNOBS = {"tracer": Knob(1.0, 0.3, 2.0), "mirrors": Knob(1.0, 0, 1.5)}
PADS = {"shoot": Pad("fire", "gold"), "shatter": Pad("fire", "mirror")}
PACE = 60 / 172
AXES = (4, 2, 1)
GUNS = (3, 1, 7, 5)  # the front corners where the gun gets built, with the one diagonally across
RING = (1, 3, 7, 5)  # round the front, for the laser


def add(rgb, amount, colour):
    """Add light only where there is some: most of the cube is dark."""
    idx = np.flatnonzero(amount > 0.004)
    rgb[idx] += colour * amount[idx, None]


class Weight:
    """Hears the sub come back after a stretch without it: that's the drop, with or without a deck."""

    def __init__(self):
        self.drops = 0
        self.clear()

    def clear(self):
        self.fast = self.long = self.mids = self.full = 0.0
        self.heard, self.light, self.since, self.drop, self.heavy = 0.0, 0.0, 999.0, False, 0.0
        self.tone = self.usual = self.least = 0.0  # the music without the bass: now, normally, and in the last hush
        self.booms, self.boom, self.back, self.rest = 0, 0.0, False, 0.0
        self.black = False
        self.raged = False  # full weight has been heard since the music last jumped
        self.hits, self.top, self.peak = 0, 0.0, 0.0  # big hits in this quiet part, and the loudest one

    def follow(self, wave, dt, span, also=False):
        if wave is not None and len(wave) >= 64 and dt > 0:
            mono = np.asarray(wave).mean(axis=1)
            spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono)), 1024)) / len(mono)
            low, mid = (float(np.sqrt(np.square(part).sum())) for part in (spec[8:31], spec[31:400]))
            self.fast += (low - self.fast) * (1 - np.exp(-dt / 0.22))
            self.long += (self.fast - self.long) * (1 - np.exp(-dt / 4.0))
            self.mids += (mid - self.mids) * (1 - np.exp(-dt / 1.5))
            self.full = max(self.fast, self.full * np.exp(-dt / 240))
            self.tone += (mid - self.tone) * (1 - np.exp(-dt / 0.35))
            self.usual = max(self.mids, self.usual * np.exp(-dt / 40))
            self.least = min(self.tone, self.least * np.exp(dt / 8)) if self.least else self.tone
        # The tempo can be heard as 129 or 86. This song is 172, so take whichever reading comes closest
        beats = dt / min((span * k for k in (1.0, 0.5, 0.75, 1.5, 2.0)), key=lambda v: abs(np.log(v / PACE)))
        self.boom, self.rest = self.boom + beats, self.rest + beats
        if self.boom > 8 and self.fast > 1.9 * self.long and self.fast > 0.35 * self.mids:
            self.hits, self.peak, self.top = self.hits + 1, max(self.peak, self.top), 0.0
            self.boom, self.booms = 0.0, self.booms + 1  # one of the big single hits that count out the quiet parts
        self.heard, self.since = self.heard + beats, min(999.0, self.since + beats)
        thin = self.fast < 0.42 * self.full or self.fast < (1.2 if self.light > 24 else 0.75) * self.mids
        self.light = self.light + beats if thin else max(0.0, self.light - 3 * beats)
        back = self.fast > 1.7 * self.long and self.fast > 0.55 * self.full and self.fast > 1.4 * self.mids
        self.top = max(self.top, self.fast)
        if self.light < 24:
            self.hits, self.top, self.peak = 0, 0.0, 0.0
        # The drums may come back well before the full bass does: that's more low end than any of the single hits
        early = self.hits > 2 and self.fast > max(1.25 * self.peak, 1.7 * self.long, 0.32 * self.full, 0.8 * self.mids)
        self.drop = bool(self.since > 24 and (also or self.heard > 12 and self.light > 6 and (back or early)))
        self.back = bool(self.raged and self.light > 6 and self.rest > 40 and self.least < 0.45 * self.usual and self.tone > 1.4 * self.least)
        if self.back:
            self.rest, self.least = 0.0, self.tone
            self.boom = self.boom if self.boom < 8 else 0.0
        if self.drop:
            self.since, self.light = 0.0, 0.0
            self.drops += 1
        goal = float(not thin) if self.since > 8 else 1.0
        self.raged = self.raged or self.heavy > 0.95 and self.long > 0.5 * self.full
        # A build is counted from its last big hit: 1 when it has all but run out
        run = np.clip((self.boom - 11) / 5, 0, 1) * (1 - 0.6 * np.clip((self.boom - 34) / 4, 0, 1)) if self.booms else 0.0
        hush = np.clip(1.5 - 2.5 * self.tone / max(self.usual, 1e-6), 0, 1) if self.usual else 0.0
        self.spent = float(max(run, hush))
        waiting = self.booms and self.rest > 34 and 31.8 < self.boom < 33.6
        self.black = bool(waiting or self.black and self.boom < 1)  # and on until it's clear whether that was the shot
        self.heavy += (goal - self.heavy) * (1 - np.exp(-beats / (0.5 if goal > self.heavy else 4.0)))
        return self


def setup(cube):
    rng, path, at, last = cube.rng, [], 1, 1
    while len(path) < 96 or at != 1:  # one long walk that turns at every corner and ends where it began
        axis = int(rng.choice([k for k in range(3) if k != last]))
        path.append((at, at ^ AXES[axis], axis))
        at, last = at ^ AXES[axis], axis
    p = Place(cube)
    # Broken glass: every strip is cut into pieces about a hand long, each with its own moment to go
    bit = (p.run * 97 + np.floor((cube.xyz.sum(axis=1) + 4) / 0.17).astype(int) * 31) % 997
    return {"hero": Hero("bass", 60, 260), "voice": Hero("voice"), "score": Score(), "weight": Weight(), "at": p, "path": path,
            "luck": rng.random(997).astype(np.float32)[bit], "xyz": cube.xyz.astype(np.float32),
            "hall": np.flatnonzero((np.abs(cube.xyz[:, 2]) > 0.92) & ((np.abs(cube.xyz[:, 1]) > 0.92) | (np.abs(cube.xyz[:, 0]) > 0.92))),
            "front": np.flatnonzero(cube.xyz[:, 2] > 0.92), "ends": np.flatnonzero(np.abs(cube.xyz[:, 2]) > 0.92), "crack": 0.0,
            "clock": 0.0, "shot": 99.0, "lamp": 99.0, "dim": 0.0, "from": 0, "panes": [], "shards": 99.0, "sparks": [], "kick": 0.0,
            "built": 0, "side": 0, "click": 0.0, "glow": 0.0}


def gun(f, rgb, st, turn, beat, gold, glint):
    """Three pieces slide to a corner and to the one opposite, then it all jumps to the other diagonal and back.
    Returns how many are home."""
    c, home = f.colour, 0
    first = GUNS[turn % 4] ^ (4 if 16 <= beat < 24 else 0)
    pieces = ((0, 0.62, 0.0), (1, 0.30, 4.0), (2, 0.13, 8.0))  # pen, lighter, cufflink
    for axis, long, starts, corner in ((*piece, k) for piece in pieces for k in (first, first ^ 6)):
        go = np.clip((beat - starts) / 4.0 if beat < 16 else beat % 8 / 0.8, 0, 1)
        idx, along = f.cube.route(corner, corner ^ AXES[axis])
        near = (1 - go * go * (3 - 2 * go)) * (1 - long)  # how far its near end still has to go
        body = (along >= near) & (along <= near + long)
        tip = body & (along > near + long - 0.045)
        cut = body & (np.abs(along - near - long * 0.62) < 0.018)  # a dark seam, so it reads as an object
        shade = 1.0 if go >= 1 else 0.8 if go > 0 else 0.35  # waiting, gliding, home
        rgb[idx] += c["gold"] * ((body & ~cut) * gold * shade)[:, None]
        rgb[idx] += c["spark"] * (tip * gold * 0.8)[:, None]
        if beat >= 12:  # it's whole: a glint runs down the barrel on every beat until it goes off
            rgb[idx] += c["spark"] * (body & (np.abs(along - 0.75 * (beat % 1)) < 0.06))[:, None] * glint
        home += go >= 1
    for corner in (first, first ^ 6):
        rgb[f.cube.corner[corner]] += c["spark"] * (st["click"] * gold)
    return home // 2


def blaze(f, rgb, st, t, corner, power, high):
    """The whole front lit from one corner within a beat, held for eight: mirrors above, gold below."""
    c, g, near = f.colour, st["at"], st["front"]
    hold = power * np.clip((11 - t) / 3, 0, 1)
    if hold <= 0.01:
        return
    lit = g.gaps[near, corner] < 1.9 * t + 0.2
    seam = ((g.x[near] + 0.6 * g.up[near]) * 1.6 - 0.25 * st["clock"]) % 1 > 0.10  # dark joints slide along the glass
    top = g.up[near] > high
    rgb[near[lit]] *= 1 - 0.75 * min(1.0, hold)  # over what's there, so blue stays blue and gold stays gold
    rgb[near[lit & seam & top]] += c["mirror"] * (0.85 * hold)
    rgb[near[lit & seam & ~top]] += c["gold"] * (0.75 * hold)


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    s = st["score"].follow(f, st["hero"])
    h, voice, ear, xyz = st["hero"], st["voice"], s.ear, st["xyz"]
    voice.hear(f.audio, ear, f.dt, s.span)
    db = 0.0 if f.freeze else f.dt / s.span
    if f.discontinuity:
        st["panes"], st["sparks"], st["shot"], st["shards"], st["lamp"] = [], [], 99.0, 99.0, 99.0
    before = int(st["clock"])
    st["clock"] += db
    if ear.beat:
        st["clock"] += 0.4 * (round(st["clock"]) - st["clock"])
        before = min(before, int(st["clock"]))
    clock = st["clock"]
    st["shot"] += db
    st["shards"] += db
    st["lamp"] += db
    st["kick"] = 1.0 if ear.kick else st["kick"] * np.exp(-db / 0.35)
    st["crack"] = 1.0 if ear.snap else st["crack"] * np.exp(-db / 0.4)
    st["click"] *= np.exp(-db / 0.45)
    st["glow"] += (h.level - st["glow"]) * (1 - np.exp(-f.dt / 0.05))
    alive = min(1.0, 3 * f.energy)
    w = st["weight"]
    if f.discontinuity:
        w.clear()
    w.follow(f.audio.wave, f.dt, s.span, s.drop and f.track is not None)
    if w.drop or f.pad["shoot"].pressed:
        st["shot"], st["from"] = 0.0, int(clock)
        st["panes"], st["sparks"] = [], []
        muzzle = f.cube.corner_xyz[st["path"][st["from"] % len(st["path"])][0]]
        st["side"] = int(muzzle[2] < 0)  # the gun always goes off at the front, where the crowd is
    elif w.back:
        st["lamp"], st["side"] = 0.0, 0
    st["dim"] += (w.spent - st["dim"]) * (1 - np.exp(-db / (0.4 if w.spent < st["dim"] else 1.5)))
    storm = w.heavy
    scene = (int(w.since // 32) + (w.drops >= 2)) % 4
    shooting = storm > 0.35 or st["shot"] < 8

    # --- putting the gun together ---------------------------------------------------
    calm = np.clip(1.4 - 2 * storm, 0, 1)
    if calm > 0.01 and not shooting:
        turn, beat = int(clock // 32), clock % 32
        light = alive * calm * (0.05 if w.black else 1.0)
        low = light * (1 - 0.70 * st["dim"])  # the gold goes down as the build runs out, the glint and the laser don't
        home = gun(f, rgb, st, turn, beat, low * (0.75 + 0.45 * st["kick"]), light)
        if home > st["built"] or beat >= 16 and int(clock) != before and int(beat) % 8 == 0:
            st["click"] = 1.0
        st["built"] = home
        # --- the hall of mirrors, only when the beat is away
        quiet = np.clip((s.calm - 4) / 8, 0, 1) * low
        hunting = max(quiet, light * st["dim"])
        if quiet > 0.01:
            pane = turned(xyz, yaw=clock * np.pi / 16, roll=np.pi / 2)
            sheet = inside(slab(pane, 0.06 + 0.08 * voice.level), 0.015)
            add(rgb, sheet * (quiet * (0.35 + 0.65 * voice.level)), c["mirror"])
        if hunting > 0.01:
            leg = int(clock / 4) % 12  # one and a half times round, then back the other way
            a, b = (RING[k % 4] for k in ((leg, leg + 1) if leg < 6 else (12 - leg, 11 - leg)))
            idx, along = f.cube.route(a, b)
            hunt = clock / 4 % 1
            hunt = hunt + 0.10 * np.sin(2 * np.pi * hunt * 2)  # it hesitates, then moves on
            rgb[idx] += c["sight"] * (np.abs(along - hunt) < 0.08)[:, None] * min(1.0, 1.6 * hunting)
        blaze(f, rgb, st, st["lamp"], 1, alive * calm, 0.35)

    # --- the shot ---------------------------------------------------------------------
    if shooting:
        power = alive * max(storm, float(st["shot"] < 8))
        path = st["path"]
        n, head = int(clock), clock % 1
        if n != before or w.drop:
            a, b, axis = path[(n - 1) % len(path)]
            wall = xyz[:, axis] * (1 if (b ^ st["side"]) & AXES[axis] else -1)
            st["panes"] = st["panes"][-1:] + [[0.0, wall > 1.12, axis]]
        others = [k for k in range(3)]
        fresh = float(np.exp(-w.since / 12)) if w.since < 900 else 0.0  # after the shot the mirrors stay lit, one more each beat
        if fresh > 0.05 and st["shot"] >= 8:  # until then only the front is lit, with the dark behind it
            hall = st["hall"]
            stripe = ((xyz[hall, 1] + xyz[hall, 0] * 0.6) * 1.5 - clock * 0.975) % 2 > 0.9
            rgb[hall[stripe]] += c["mirror"] * (0.80 * fresh * power)
        for pane in st["panes"]:
            pane[0] += db
            if pane[0] < 1.6:
                u, v = (k for k in others if k != pane[2])
                slide = (xyz[:, u] + xyz[:, v]) / 2.6 - (-1.3 + 2.0 * pane[0])
                glint = np.abs(slide) < 0.20
                frame = pane[1] * (0.09 + 1.0 * glint) * np.clip(1.6 - pane[0], 0, 1)
                add(rgb, frame * (power * f.knob["mirrors"] * (0.5 if scene == 2 else 0.85)), c["mirror"])
        # the recoil slams up from the floor on the kick, and the snare cracks the mirror from the top
        near = st["ends"] if scene == 3 else st["front"]
        up = g.up[near]
        if st["kick"] > 0.28:
            hit = near[up < 0.60 * st["kick"] - 0.02]
            rgb[hit] += (c["deep"] * 0.6 + c["gold"] * 0.4) * (power * 0.85 * st["kick"])
        if st["crack"] > 0.28:
            hit = near[(up > 0.92 - 0.50 * st["crack"]) & (st["luck"][near] < 0.62)]
            rgb[hit] += (c["mirror"] * 0.6 + c["spark"] * 0.4) * (power * 0.9 * st["crack"])
        # a man in the middle of it all: he is only there on the two posts and the bar across his shoulders
        if scene == 2:
            who = int(clock // 16) % 2
            man = g.post & (g.quarter % 2 == who) & (g.up < 0.80) | (g.up > 0.93) & (np.abs(g.x + (1 - 2 * who) * g.z) < 0.55)
            if ear.snap and st["shards"] > 1.5:
                st["shards"] = 0.0
            gone = np.clip(st["shards"] / 1.5, 0, 1)
            add(rgb, man * (st["luck"] < gone) * power, c["deep"])
        if f.pad["shatter"].pressed or 28 < w.since < 900 and w.since % 32 > 31 and st["shards"] > 6:
            st["shards"] = 0.0
        if st["shards"] < 2.5:
            t = st["shards"]
            fly = np.abs(st["luck"] * 1.8 - t) < 0.16
            add(rgb, fly * (power * np.exp(-t / 1.5)), c["mirror"] * 0.5 + c["spark"] * 0.5)
        # sparks where the bullet was when the bass bit
        a, b, axis = path[n % len(path)]
        a, b = a ^ st["side"], b ^ st["side"]
        here = f.cube.corner_xyz[a] + (f.cube.corner_xyz[b] - f.cube.corner_xyz[a]) * head
        if h.note:
            st["sparks"] = st["sparks"][-3:] + [[0.0, np.linalg.norm(xyz - here, axis=1)]]
        # the bullet, and as many reflections as there are mirrors
        flips = {0: (0,), 1: (0, 7), 2: (0,), 3: (0, 4, 1, 5)}[scene]
        rgb *= s.light
        if st["shot"] < 11:
            blaze(f, rgb, st, st["shot"], path[st["from"] % len(path)][0] ^ st["side"], power, 0.55 - 0.15 * st["kick"])
        for one in st["sparks"]:
            one[0] += db
            if one[0] < 1.0:
                r = 0.12 + 0.75 * one[0]
                spark = (np.abs(one[1] - r) < 0.07) * (st["luck"] < 0.7 - 0.5 * one[0])
                add(rgb, spark * ((1 - one[0]) * power * 1.1), c["gold"])
        for flip in flips:
            real = flip == 0
            for back in range(4):
                if n - back < st["from"]:
                    break
                a, b, _ = path[(n - back) % len(path)]
                idx, along = f.cube.route(a ^ flip ^ st["side"], b ^ flip ^ st["side"])
                behind = head + back - along
                on = (behind >= 0) & (behind < 2.8)
                tail = on * np.exp(-behind / ((0.65 + 0.9 * fresh if real else 0.40) * f.knob["tracer"])) * (0.45 + 0.85 * st["glow"])
                tail *= tail > 0.14  # it ends, rather than fading over half the frame
                nose = on & (behind < 0.10 * f.size)
                tone, tip = (c["gold"], c["spark"]) if real else (c["mirror"] * 0.8, c["mirror"])
                rgb[idx] += (tone * tail[:, None] + tip * (nose * 1.3)[:, None]) * power * s.hero_light
        # muzzle flash: a hard gold shell leaves the gun
        if st["shot"] < 2.2:
            t = st["shot"]
            a = path[st["from"] % len(path)][0] ^ st["side"]
            far = g.gaps[:, a]
            add(rgb, (np.abs(far - 0.95 * t) < 0.17) * (np.exp(-t / 1.6) * 1.2), c["gold"])
            add(rgb, (far < 0.48) * (np.exp(-t / 0.3) * 1.2), c["spark"])
    else:
        rgb *= s.hero_light
    f.light("shoot", c["gold"], 0.3 + 0.7 * st["kick"])
    f.light("shatter", c["mirror"], 0.3 + 0.7 * ear.crack)
