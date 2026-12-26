"""A candle snuffer the size of a bell, and flames that don't want to go out.

Thin yellow flames burn up the front posts and along the rails, jumping on every kick. A cone of dull
silver tilts along the top on its long handle, its shadow always getting there first. It comes down over a
flame, the rim glows, and a grey thread climbs out when it lifts. One flame ducks and springs back. For a
drop the cone becomes the size of the cube and slams to the floor: everything above the rim is spun metal,
and the light is squeezed out underneath, frantic, heaving the rim up on each kick. Later the rim rolls
round like a dropped coin with the light spilling from its high side.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Killing the Light - Icicle Remix", "artist": "Black Sun Empire/Inne Eysermans/Icicle",
        "bpm": 172, "seconds": 326}
SWATCHES = {"silver": "#8d9cb4", "flame": "#ffb910", "hot": "#fff0b0", "wax": "#ff6a00", "smoke": "#56606e"}
STATIONS = np.array([-1.18, 0.0, 1.18], np.float32)
VISITS = (0, 2, 1, 2, 0, 1, 0, 2)  # where the snuffer goes
DUCKS = (3, 6)                     # and when the flame gets away


class Clock:
    """Beats as heard, running on by itself when they stop."""

    def __init__(self):
        self.n, self.ph, self.new = 0, 0.0, False

    def step(self, hit, beats):
        self.ph += beats
        self.new = bool(hit and self.ph > 0.5 or self.ph >= 1.3)
        if self.new:
            self.n += 1
            self.ph = 0.0 if hit else self.ph - 1.0
        return self.n + min(self.ph, 1.0)


def smooth(v):
    v = min(1.0, max(0.0, v))
    return v * v * (3 - 2 * v)


def setup(cube):
    X, Y, Z = (np.array(v, np.float32) for v in cube.xyz.T)
    g = Place(cube)
    xf, zf = np.where(Z < 0, -X, X), np.abs(Z)  # the back is the front seen in a mirror
    front = zf > 0.95
    near = [((np.abs(xf - at) < (0.42 if k == 1 else 0.34)) & front) for k, at in enumerate(STATIONS)]
    cast = [(np.exp(-np.abs(xf - at) / 0.45) * front).astype(np.float32) for at in STATIONS]
    turn = np.arctan2(np.abs(Z) - 1.18, np.abs(X) - 1.18).astype(np.float32)  # which side of its post a light is on
    return {"hero": Hero("bass"), "score": Score(), "g": g, "X": X, "Y": Y, "Z": Z, "xf": xf, "zf": zf,
            "up": g.up.astype(np.float32), "around": g.around.astype(np.float32), "near": [np.flatnonzero(v) for v in near], "floor": np.flatnonzero(front & (g.up < 0.2)),
            "cast": cast, "turn": turn,
            "chord": (6.28 * g.lane).astype(np.float32),
            "handle": ((Y > 1.0) & front).astype(np.float32),
            "clock": Clock(), "from": 0.0, "span": 8.0, "visit": 0, "struck": False,
            "high": np.array([0.6, 0.5, 0.6]), "smoke": np.full(3, 99.0), "heat": 0.0, "ring": 9.0,
            "rim": 1.4, "roll": 0.0, "lick": 0.0, "big": 0.0}


def place_of(visit, u):
    """Where the snuffer is along the front, for a visit and how far through it."""
    if u >= 1:
        visit, u = visit + 1, u - 1
    a, b = STATIONS[VISITS[(visit - 1) % 8]], STATIONS[VISITS[visit % 8]]
    go = smooth(u / 0.36)
    return a + (b - a) * go, np.sin(np.pi * go) * 0.6 * np.sign(b - a)


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    X, Y, Z, up, xf, zf = st["X"], st["Y"], st["Z"], st["up"], st["xf"], st["zf"]
    if f.discontinuity:
        st["smoke"][:] = 99.0
        st["heat"], st["big"] = 0.0, 0.0
    clock = st["clock"]
    if s.drop:
        clock.n, clock.ph, st["from"], st["visit"], st["rim"] = 0, 0.0, 0.0, 0, 1.4
    pos = clock.step(ear.beat and not s.drop, beats)
    alive = min(1.0, 3 * f.energy)
    st["lick"] = (st["lick"] + dt * (0.7 + 1.5 * h.level * s.drive)) % 1000
    t = st["lick"]
    st["heat"] *= np.exp(-beats / 1.2)
    st["ring"] += beats * 2.4
    if ear.snap and s.drive > 0.4 and st["ring"] > 1.2:
        st["ring"] = 0.0

    # The big snuffer has the choruses. Every third stretch of one goes back to the candles.
    want = float(s.storm > 0.62 and s.scene % 3 != 2)
    st["big"] += (want - st["big"]) * (1 - np.exp(-dt / (0.02 if s.since < 1 else 0.25)))
    big = st["big"]

    if big < 0.98:
        # --- the small snuffer's rounds ---
        if pos - st["from"] >= st["span"] or pos < st["from"]:
            st["from"], st["visit"], st["struck"] = pos if pos < st["from"] else st["from"] + st["span"], st["visit"] + 1, False
            st["span"] = 4.0 if s.drive > 0.5 else 8.0
        u = min(1.0, (pos - st["from"]) / st["span"])
        visit = st["visit"]
        here, ducks = VISITS[visit % 8], visit % 8 in DUCKS
        if u >= 0.5 and not st["struck"]:
            st["struck"], st["heat"], st["ring"] = True, 1.0, 0.0
            st["smoke"][here] = -1.2 if not ducks else 99.0
        st["smoke"] += beats
        down = smooth((u - 0.36) / 0.14) ** 2 * (1 - smooth((u - 0.76) / 0.22))
        cx, tilt = place_of(visit, u)
        shade_x, _ = place_of(visit, u + 0.2)

        # --- flames ---
        jump = 0.40 + 0.20 * ear.thump * s.drive + 0.14 * h.level
        for k in range(3):
            goal = jump * (1.0 if s.drive > 0.5 or k == 2 else 0.45)
            if s.togo < 32 and k != 2:
                goal *= max(0.1, s.togo / 32 - 0.25)
            if s.togo < 4:
                goal *= 0.45
            if k == here:
                if ducks and 0.33 < u < 0.86:
                    goal = 0.10
                elif not ducks and 0.46 < u < 0.90:
                    goal = 0.0
                elif ducks and u >= 0.86:
                    goal = 1.15
            high = st["high"][k]
            st["high"][k] = high = high + (goal - high) * (1 - np.exp(-dt / (0.03 if goal > high else 0.07)))
            if high < 0.02:
                continue
            i = st["near"][k]
            tall, phase = up[i], st["chord"][i]
            if k == 1:
                tongue = high + 0.25 + 0.2 * np.sin(8 * xf[i] + 11 * t + phase) - 2.2 * np.abs(xf[i])
                depth, core = np.clip(tongue * 6, 0, 1) * (tall < 0.5), np.clip(1 - 4 * np.abs(xf[i]), 0, 1)
            else:
                tongue = high + 0.10 * np.sin(13 * tall - 13 * t + phase) * (0.4 + high)
                depth, core = np.clip((tongue - tall) * 14, 0, 1), np.clip(1.2 - np.abs(tall / high - 0.35) * 2.4, 0, 1)
            rgb[i] += (c["flame"] + (c["hot"] - c["flame"]) * core[:, None]) * (0.95 * depth)[:, None]
        # the bass is melted wax, pushed along the floor
        i = st["floor"]
        wax = np.clip(np.sin(4.2 * xf[i] - 5 * t) * 1.6 - 0.75 + 0.7 * h.level, 0, 1)
        rgb[i] += c["wax"] * (wax * (0.2 + 0.7 * h.level) * s.drive)[:, None]
        # the shadow gets there first
        shade = np.clip((0.80 - np.abs(xf - shade_x)) * 8, 0, 1) * (zf > 0.5)
        rgb *= (1 - 0.88 * shade * (Y > -1.0))[:, None]

        # --- grey threads ---
        for k in range(3):
            age = st["smoke"][k]
            if 0 < age < 9:
                head = min(1.05, age * 0.30)
                i = st["near"][k]
                thread = np.clip(1.6 - np.abs(np.sin(0.5 * (st["turn"][i] - 7 * up[i] + 5 * t))) * 2.8, 0, 1)
                mask = np.clip((head - up[i]) * 10, 0, 1)
                rgb[i] += c["smoke"] * (mask * thread * 1.1 * min(1.0, (9 - age) / 4))[:, None]
        if s.togo < 16:
            rgb *= 0.45 + 0.55 * s.togo / 16
        if s.drive < 0.5:  # a breakdown is nearly all smoke
            thread = np.clip(1.5 - np.abs(np.sin(0.5 * (st["turn"] - 6 * up + 2.5 * t))) * 2.2, 0, 1) * (0.5 + 0.5 * np.sin(5 * up - 4 * t + 2 * xf))
            rgb += c["smoke"] * (thread * (1 - s.drive) * 0.9 * alive)[:, None]

        # --- the snuffer ---
        px, py, pz = xf - cx, Y - (2.35 - 1.85 * down), zf - 1.18
        ca, sa = np.cos(tilt), np.sin(tilt)
        deep, side = -(py * ca - px * sa), px * ca + py * sa
        width = np.hypot(side, pz)
        body = np.clip((0.16 + 0.42 * deep - width) * 14, 0, 1) * (deep > 0) * (deep < 1.55)
        turned = ((deep * 5.5 - 0.5 * pos) % 1.0 < 0.36)
        rim = np.clip(1.6 - np.abs(deep - 1.50) / 0.07, 0, 1) * (width < 0.95)
        rgb *= (1 - body)[:, None]
        rgb += c["silver"] * (body * (0.06 + 0.70 * turned) * (0.8 + 0.5 * ear.crack))[:, None]
        rgb += (c["silver"] * 0.8 + (c["hot"] * 1.2 - c["silver"] * 0.8) * min(1.0, st["heat"] * 1.4)) * rim[:, None]
        rgb += c["silver"] * (st["handle"] * (xf * (1 if cx <= 0 else -1) > cx * (1 if cx <= 0 else -1)) * (Y > 1.33) * 0.42)[:, None]
        # a snare rings the metal: light runs out along the frame from the cone
        if st["ring"] < 4:
            gone = np.abs(xf - cx) + 1.1 - np.minimum(zf, 1.1) + 0.5 * (1.3 - Y)
            hoop = np.clip(1.5 - np.abs(gone - st["ring"]) / 0.10, 0, 1)
            rgb += c["silver"] * (hoop * (1 - st["ring"] / 4) * s.drive * 1.1)[:, None]
        rgb *= (1 - big) * (0.35 + 0.65 * alive)

    if big > 0.02:
        # --- one snuffer over the whole cube ---
        fall = max(0.0, 1.4 - 4.2 * s.since)  # the slam
        shove = -0.92 + 0.45 * max(0.0, 1 - s.since / 24) + 0.40 * h.level + 0.42 * ear.thump * (s.since > 2)
        st["rim"] += (max(shove, fall) - st["rim"]) * (1 - np.exp(-dt / (0.03 if shove > st["rim"] else 0.09)))
        coin = s.scene % 3 == 1 or s.drops == 2 and s.scene % 3 == 0
        st["roll"] = (st["roll"] + beats * 0.25 * (0.6 + 0.8 * h.level)) % 1.0
        lean = 0.0
        if coin:
            a = 2 * np.pi * st["roll"]
            lean = 0.62 * (X * np.sin(a) + Z * np.cos(a)) + 0.10
        edge = st["rim"] + lean
        gap = edge - Y  # above 0 is the light, below is metal
        rush = np.sin(100.53 * st["around"] - 13 * t + 9 * up) + np.sin(144.51 * st["around"] + 17 * t + st["chord"] * 0.5)
        leak = np.clip(gap * 16, 0, 1) * np.clip(0.30 + 0.85 * rush + 1.3 * np.clip(0.25 - np.abs(gap), 0, 1), 0, 1)
        white = np.clip(1.1 - np.abs(gap) * 2.6, 0, 1)
        out = (c["flame"] + (c["hot"] - c["flame"]) * white[:, None]) * (leak * 1.05)[:, None]
        metal = np.clip(-gap * 16, 0, 1)
        lathe = ((Y * 2.6 - 0.25 * pos) % 1.0 < 0.22) * 0.55
        glint = np.clip(1 - np.abs((2 * st["around"] - 0.125 * pos + 0.12 * Y) % 1.0 - 0.5) * 11, 0, 1) * 0.9
        out += c["silver"] * (metal * (lathe * (0.8 + 0.4 * ear.crack) + glint))[:, None]
        line = np.clip(1.7 - np.abs(gap) / 0.06, 0, 1)
        out += c["hot"] * (line * (0.65 + 0.35 * h.level))[:, None]
        rgb += out * big * (0.35 + 0.65 * alive)
    rgb *= 0.35 * s.light + 0.65 * s.hero_light if s.light < 0.99 else 1.0
