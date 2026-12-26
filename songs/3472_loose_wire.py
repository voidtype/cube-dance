"""A tower with no part touching another. It starts as one or two ivory struts floating in the frame, held by thin
striped wires, and another is added every sixteen bars. Each kick winds one wire a quarter turn and hauls its strut
from one end of its edge to the other, the snare makes them all jolt, and the wires go from slate blue to violet to a
thin screaming white while the struts shiver and draw in.
When the music pulls back before a drop, everything goes but one taut white wire along the top of the front, humming.
The drop lets it go: a loose end races round the frame, the whole tower flares rose and lies down flat on the floor, and
in four beats it picks itself up, built another way: standing posts, then a stack of beams, then a leaning corner.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Tension and Release v16 mixdown 2", "artist": "", "bpm": 124.0, "seconds": 402}
SWATCHES = {"ivory": "#ffe6b8", "slate": "#4a70a8", "violet": "#7a28ff", "scream": "#e8f0ff", "rose": "#ff3868"}


# The order the struts are added in, for each way of building it. 0 and 2 are the front posts, 1 and 3 the front
# rails, 4 and 5 the back posts, 6 to 9 the sides: bottom left, bottom right, top left, top right.
BUILDS = ((0, 2, 5, 1, 4, 3), (3, 1, 8, 9, 6, 7), (2, 3, 7, 1, 9, 0), (1, 0, 8, 2, 3, 4))


class Landing:
    """Hears weight land: a jump in the bass (``big``) or only in the loudness, or the bass back after a rest.

    The song's own sudden steps are often not a breakdown and a drop, so this listens for the step itself.
    """

    def __init__(self, jump=1.8, share=0.6, stir=1.8, rest=999, back=0.5, gap=16, floor=0.1):
        self.want = (jump, share, stir, rest, back, gap, floor)
        self.clear()

    def clear(self):
        self.now, self.usual, self.top = np.zeros(2), np.zeros(2), np.full(2, 1e-3)
        self.heard = self.quiet = self.was = self.beats = 0.0
        self.since, self.count, self.hit, self.big = 999.0, 0, False, False

    def hear(self, f, beats):
        jump, share, stir, rest, back, gap, floor = self.want
        if f.discontinuity:
            self.clear()
        dt, wave, self.hit = f.dt, f.audio.wave, False
        if dt <= 0:
            return self
        new = np.array([f.audio.bass, f.energy]) * 0.4
        if wave is not None and len(wave) >= 64:
            mono = np.asarray(wave).mean(axis=1)
            total = np.cumsum(mono)
            new = np.sqrt([np.square((total[16:] - total[:-16]) / 16).mean(), np.square(mono).mean()])
        self.heard += dt
        self.beats += beats
        self.since = min(999.0, self.since + beats)
        self.now = np.maximum(np.minimum(new, self.now + (new - self.now) * (1 - np.exp(-dt / 0.03))), self.now * np.exp(-dt / 0.5))
        if self.heard < 2:
            self.usual = self.now.copy()
        low, loud = self.now
        big = low > floor and (low > share * self.top[0] and low > jump * self.usual[0] or self.quiet > rest and low > back * self.top[0])
        again = 1 < self.since < gap and low > 1.7 * self.was and big       # that was only the pick-up
        if self.heard > 2 and (self.since > gap and (big or loud > max(0.03, stir * self.usual[1])) or again):
            self.hit, self.big, self.since, self.was = True, bool(big), 0.0, low
            self.count += 1
        self.quiet = 0.0 if low > back * self.top[0] else self.quiet + beats
        if self.since < 4:
            self.was = max(self.was, low)
        self.usual = self.usual + (self.now - self.usual) * (1 - np.exp(-dt / 2.5))
        self.top = np.maximum(self.top * np.exp(-dt / 300), self.usual)
        return self


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1).astype(np.float32)
    axis = np.abs(p).argmin(axis=1)                             # which way this edge runs
    along = p[np.arange(cube.n), axis]
    x, y, z = p.T
    # Six struts: the four edges of the front, and the two back posts
    strut = np.full(cube.n, -1)
    strut[(axis == 1) & (z > 0)] = np.where(x[(axis == 1) & (z > 0)] < 0, 0, 2)
    strut[(axis == 0) & (z > 0)] = np.where(y[(axis == 0) & (z > 0)] > 0, 1, 3)
    strut[(axis == 1) & (z < 0)] = np.where(x[(axis == 1) & (z < 0)] < 0, 4, 5)
    deep = axis == 2
    strut[deep] = 6 + (x[deep] > 0) + 2 * (y[deep] > 0)
    post = np.abs(x) > np.abs(y)
    loop = np.where(post, np.where(x < 0, (y + 1) / 2, 2 + (1 - y) / 2),
                    np.where(y > 0, 1 + (x + 1) / 2, 3 + (1 - x) / 2)) % 4
    # Wires are wound in turn round the front; the back one goes with its twin
    wire = np.where(x < 0, np.where(y > 0, 1, 0), np.where(y > 0, 2, 3))
    out = np.abs(p - np.where(p >= 0, 1, -1)).sum(axis=1)       # how far along the wire from its corner
    return {"hero": Hero("stab"), "score": Score(), "along": along, "strut": strut, "y": y,
            "loop": loop.astype(np.float32), "wire": wire, "out": out.astype(np.float32), "ring": np.abs(z) > 0.8,
            "turn": np.zeros(4), "to": np.zeros(4), "hit": np.zeros(4), "count": 0, "tight": 0.0, "kick": 0.0, "snare": 0.0,
            "stab": 0.0, "slip": 99.0, "side": np.array([1.0, -1, -1, 1, -1, 1, 1, -1, -1, 1]), "place": np.zeros(10),
            "land": Landing(2.4, 0.85, 99, gap=12, floor=0.3), "build": 0, "there": np.zeros(10), "loud": 0.0, "norm": 0.0, "taut": 0.0, "held": 0.0, "fell": 0,
            "line": (axis == 0) & (z > 0) & (y > 0), "big": False, "t": 0.0, "last": 0, "scene": 0, "rosy": 0.0, "long": 0.5}


def ease(v):
    v = min(1.0, max(0.0, v))
    return v * v * (3 - 2 * v)


def slip_over(st):
    return not (st["big"] and st["slip"] < 16)


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st.update(slip=99.0, last=s.opened // 64, scene=s.scene, tight=0.0, rosy=0.0, build=0, taut=0.0, loud=0.0, norm=0.0, fell=0)
    alive = min(1.0, 4 * f.energy)
    st["t"] += beats
    st["slip"] += beats
    st["hit"] *= np.exp(-beats / 0.55)
    st["kick"] *= np.exp(-beats / 0.30)
    st["snare"] *= np.exp(-beats / 0.30)
    st["stab"] *= np.exp(-beats / 0.40)
    if ear.kick or ear.beat and s.drive > 0.7:
        if st["kick"] < 0.4:
            k = st["count"] % 4
            st["count"] += 1
            st["to"][k] += 0.5
            st["hit"][k] = 1.0
            st["side"][k] *= -1                                 # and its strut is hauled to the other end
            st["side"][4 + (st["count"] % 6)] *= -1
        st["kick"] = 1.0
    if ear.snap:
        st["snare"] = 1.0
    if h.note:
        st["stab"] = 1.0
    st["turn"] += (st["to"] - st["turn"]) * (1 - np.exp(-beats / 0.25))
    kick, snare, drive = st["kick"], st["snare"], s.drive

    # How tight it is, and when it lets go
    land = st["land"].hear(f, beats)
    storm = st["fell"] > 0 and drive > 0.5
    if land.hit and slip_over(st):
        st.update(slip=0.0, big=True, tight=0.0, rosy=1.0, scene=0, last=s.opened // 64, taut=0.0)
        st["fell"] += 1
        st["build"] = st["fell"] % len(BUILDS)
    elif s.opened // 64 != st["last"]:                          # one wire slips, and there's another strut
        st.update(slip=0.0, big=False, tight=0.0, rosy=max(st["rosy"], 0.5), last=s.opened // 64)
        st["scene"] += 1
        if st["fell"] and st["scene"] % 2 == 0:
            st["build"] = 1 + st["build"] % (len(BUILDS) - 1)
    # The music pulling back: hold one wire until it lands
    loud = land.now[1]
    st["loud"] = max(loud, st["loud"] * np.exp(-beats / 1.0))
    st["norm"] = st["loud"] if land.heard < 2 else st["norm"] + (st["loud"] - st["norm"]) * (1 - np.exp(-beats / 16))
    pulled = land.beats > 48 and st["loud"] < 0.66 * st["norm"] and st["slip"] > 24
    keep = st["taut"] > 0.5 and st["loud"] < 1.1 * st["norm"] and st["slip"] > 24 and land.since > 24 and st["held"] < 24
    st["taut"] += (float(pulled or keep) - st["taut"]) * (1 - np.exp(-beats / 0.25))
    taut = st["taut"]
    st["held"] = st["held"] + beats if taut > 0.5 else 0.0       # and never for more than six bars
    if drive < 0.5:
        goal = 0.25 + 0.75 * min(1.0, s.calm / 40)
    else:
        goal = 0.15 + 0.85 * (s.opened % 64) / 64
        goal *= 0.75 if storm else 1.0
    if s.togo < 8:
        goal = 1.0
    st["tight"] += (goal - st["tight"]) * (1 - np.exp(-beats / 2.0))
    st["rosy"] *= np.exp(-beats / 24)
    tight, slip, big = st["tight"], st["slip"], st["big"]
    loose = float(np.exp(-max(0.0, slip - (4 if big else 1)) / 3)) if slip < 40 else 0.0

    # The struts: shorter and harder as it winds up, sailing out when it goes
    want = 0.46 - 0.18 * tight + 0.08 * kick * drive + 0.06 * st["stab"]
    want = max(want, 1.05 * loose)
    st["long"] += (want - st["long"]) * (1 - np.exp(-beats / 0.12))
    one = np.arange(10)
    side = np.where(one % 2, 1, -1)
    st["place"] += (st["side"] - st["place"]) * (1 - np.exp(-beats / 0.45))
    room = max(0.0, 0.95 - st["long"]) * (1 - 0.35 * tight)
    slide = st["place"] * room + side * 0.12 * snare * drive
    slide = slide + 0.05 * tight**2 * np.sin(st["t"] * 2 * np.pi * 1.5 + 2.1 * one)      # the shiver
    k = st["strut"]
    many_up = min(6, (4 if storm and st["fell"] > 1 else 2) + st["scene"])
    there = np.zeros(10)
    there[list(BUILDS[st["build"]][:many_up])] = 1.0
    if big and slip < 5:
        there[:] = 1.0                                          # all of it goes down together
    st["there"] += (there - st["there"]) * (1 - np.exp(-beats / 0.3))
    here = (k >= 0) * st["there"][k]
    part = (k >= 0) & (np.abs(st["along"] - slide[k]) < st["long"]) & (here > 0.3)
    shade = c["ivory"] * (1 - st["rosy"]) + c["rose"] * st["rosy"]
    hush = min(1.0, max(0.0, (s.calm - 2) / 6)) * (1 - ear.drive)
    bright = (0.62 + 0.15 * tight + 0.22 * snare * drive + 0.15 * st["stab"]) * (1 - 0.55 * hush)

    # The wires: stripes that screw round, closer and thinner the tighter it gets
    w = st["wire"]
    many = 2.5 + 2.5 * tight
    stripe = ((st["out"] * many - st["turn"][w]) % 1 < 0.38 - 0.14 * tight) & ((here > 0.3) | st["ring"] & (st["hit"][w] > 0.25))
    if tight < 0.5:
        tint = c["slate"] + (c["violet"] - c["slate"]) * (2 * tight)
    else:
        tint = c["violet"] + (c["scream"] - c["violet"]) * (2 * tight - 1) ** 2
    wound = st["hit"][w]
    lit = ~part * stripe * (0.34 + 0.25 * tight + 0.45 * wound * max(drive, 0.3)) * (1 - 0.6 * loose) * (1 - 0.5 * hush)
    # The one just wound is lit through, not only striped
    lit = np.maximum(lit, (here > 0.3) * ~part * np.clip(wound * 2 - 0.4, 0, 1) * (st["out"] < 0.7) * 0.45 * drive)
    rgb += (shade * (bright * part)[:, None] + tint * lit[:, None]) * (1 - taut)
    if taut > 0.02:                                             # one wire, humming
        hum = 0.72 + 0.28 * np.sin(st["along"] * 22 - st["t"] * 2 * np.pi * 2) * np.cos(st["t"] * np.pi)
        rgb += c["scream"] * (st["line"] * hum * taut * 0.8)[:, None]

    # The big one lies down flat, and gets up again
    if big and slip < 8.5:
        down = ease((slip - 0.5) / 1.0) - ease((slip - 4.0) / 4.0)
        lid = 1.15 - 1.95 * down                                 # everything above this has fallen
        y = st["y"]
        rgb *= (y < lid)[:, None]
        heap = (y < lid) * down
        rgb += c["rose"] * (1.1 * heap * (0.75 + 0.25 * kick))[:, None]
        rgb += c["ivory"] * (0.9 * (np.abs(y - lid) < 0.07) * (down > 0.02))[:, None]
        rgb += c["rose"] * (0.95 * max(0.0, 1 - slip / 3) * (y < lid))[:, None]
    rgb *= s.light * alive

    # The loose end
    if slip < 2.2:
        head = 4.0 * slip
        back = (head - st["loop"]) % 4
        whip = st["ring"] * (back < min(head, 1.3)) * np.clip(1 - back / 1.3, 0, 1)
        whip = whip * min(1.0, 2.2 - slip)
        rgb *= (1 - 0.7 * whip)[:, None]
        rgb += c["scream"] * (1.3 * whip * s.hero_light)[:, None]
