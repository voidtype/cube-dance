"""A pull-back toy car and the working week. A tomato-red block is dragged backwards along the front
floor edge, five stiff clicks, a ratchet tick lit over it for each day, its yellow spring squeezed
tighter inside. In the breakdown the spring is all there is: one huge coil on the four posts, pressed
towards the floor. The drop lets go: the coil bursts upwards and the car laps the front face, up the
post, upside down along the roof and down again, lurching on every kick, while the frame's springs
bounce under it. Then doughnuts, red and blue nose to tail with smoke winding up, a head-on race, and it's wound
up and flung again bar by bar. The second drop starts on the ceiling. Snares burn tyre marks into
opposite corners, and the bass is the headlamp, a hard beam thrown ahead of the car on every note.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "WKND", "artist": "Camo & Krooked", "bpm": 174, "seconds": 264}
SWATCHES = {"tomato": "#ff2408", "spring": "#ffc000", "lamp": "#fff2cc", "rival": "#0a50ff", "chalk": "#7f9cc8"}
KNOBS = {"speed": Knob(1.0, 0.3, 1.6), "lamp": Knob(1.0, 0, 1.4)}
PADS = {"let go": Pad("fire", "tomato"), "wind": Pad("hold", "spring")}

LONG = 0.62  # of the car, in edges
FRONT = ((1, 5, 7, 3), (5, 1, 3, 7))  # laps of the front face from the floor, one each way
OVER = ((3, 7, 5, 1), (7, 3, 1, 5))  # and from the roof
CROSS = ((1, 7), (5, 3))  # opposite corners of the front


class Car:
    """A nose position along an endless lap of edges."""

    def __init__(self, road):
        self.start(road)

    def start(self, road, nose=0.5):
        self.road, self.nose = tuple(road), nose

    def legs(self, cube, back, behind=0):
        """(lights, how far behind the nose) from one edge ahead to ``back`` behind it.
        ``behind`` is 1 for the same lap on the far face."""
        first, last = int(np.floor(self.nose - back)), int(np.floor(self.nose)) + 1
        for k in range(first, last + 1):
            n = len(self.road)
            idx, along = cube.route(self.road[k % n] ^ behind, self.road[(k + 1) % n] ^ behind)
            yield idx, self.nose - (k + along)


class Weight:
    """Hears the full beat come back after a lighter stretch, in songs whose big parts aren't marked."""

    def __init__(self):
        self.heavy, self.light_for, self.since, self.count, self.full = False, 0.0, 999.0, 0, 0.0

    def follow(self, f, s):
        ear, beats = s.ear, f.dt / s.span
        if f.discontinuity:
            self.__init__()
        self.since += beats
        self.light_for = self.light_for + beats if ear.drive < 0.6 else 0.0 if ear.drive > 0.72 and self.heavy else self.light_for
        back = not self.heavy and self.light_for > 8 and ear.drive > 0.72 and ear.beat and s.togo > 8
        if self.heavy and self.light_for > 6 and self.since > 20:
            self.heavy = False
        # Cued straight into the middle of a loud part: nothing came back, but it's plainly here
        self.full = self.full + beats if ear.drive > 0.9 and f.energy > 0.3 else 0.0
        here = not self.heavy and self.full > 8 and ear.beat and s.togo > 90
        fired = s.drop or back or here
        if fired:
            self.heavy, self.light_for, self.since = True, 0.0, 0.0
            self.count += 1
        return fired


def setup(cube):
    g = Place(cube)
    return {"hero": Hero("bass", 60, 300), "score": Score(), "weight": Weight(), "at": g, "car": Car(FRONT[0]), "rival": Car(FRONT[1]),
            "beat": 0, "wound": 0.0, "scene": -1, "spin": 0.0, "beam": 0.0,
            "coil": 0.0, "burst": 99.0, "side": 0, "marks": [], "cross": 0}


def draw_car(f, rgb, car, paint, wound, skid, glow=1.0, behind=0):
    c = f.colour
    for idx, d in car.legs(f.cube, LONG + skid, behind):
        body = (d > 0) & (d < LONG)
        if body.any():
            i, q = idx[body], d[body] / LONG
            glass = (q > 0.20) & (q < 0.30)
            nose = q < 0.07
            # the spring sits in the back half: five turns, pressed towards the back as it's wound
            w = (q - 0.36 - 0.34 * wound) / (0.58 - 0.34 * wound)
            turn = (w > 0) & (w < 1) & (w * 5 % 1.0 < 0.5)
            tone = np.where(turn[:, None], c["spring"] * (0.75 + 0.5 * wound), paint * 0.95)
            tone = np.where(nose[:, None], c["lamp"], tone) * (~glass)[:, None]
            rgb[i] = tone * glow
        if skid > 0.05:
            t = (d - LONG - 0.04) / skid
            mark = (t > 0) & (t < 1) & (d * 5 % 1.0 < 0.62)
            rgb[idx] += paint * (mark * (1 - np.clip(t, 0, 1)) * 0.75 * glow)[:, None]


def coil(rgb, g, c, height, glow, thick=0.34):
    """Seven turns of a square spring on the posts, from the floor to ``height``."""
    h = g.up - 0.02
    turn = h / max(height, 0.05) * 7 - g.around  # it climbs one turn for each time round
    on = (h > 0) & (turn > -0.5) & (turn < 6.5) & (turn % 1.0 < (thick + 0.2 * (height < 0.4)))
    rgb += c["spring"] * (on & (g.post | g.corner))[:, None] * glow


def doughnut(rgb, g, c, spin, upside, smoke, puff):
    """Four cars nose to tail round one ring, red and blue, and their smoke winding away from it."""
    up = 1 - g.up if upside else g.up
    turn = (spin - g.around) % 1.0 * 4
    lag = turn % 1.0  # 0 at a nose, 1 at the next one
    body = (up < 0.24) & (lag < 0.62)
    # Each trail climbs one step for every car that has gone by, higher as the scene goes on
    climb = (up - 0.24) / 0.2 - lag
    trail = (up > 0.24) & (climb % 1.0 < 0.42) & (up < 0.3 + 0.75 * smoke)
    rgb += c["chalk"] * (trail * (0.45 + 0.55 * puff) * (1.1 - 0.6 * up))[:, None]
    red = turn.astype(int) % 2 == 0
    rgb[body & red], rgb[body & ~red] = c["tomato"], c["rival"]
    rgb[(up < 0.24) & (lag < 0.1)] = c["lamp"]


def ratchet(f, rgb, car, days, thump):
    """Five short bars along the edge across from the car, one lit for each day."""
    idx, along = f.cube.route(car.road[0] ^ 2, car.road[1] ^ 2)
    slot = (along - 0.14) / 0.144
    cell, part = np.floor(slot), slot % 1.0
    bar = (part < 0.62) & (cell >= 0) & (cell < 5)
    rgb[idx] += f.colour["chalk"] * (bar * (0.07 + 0.38 * (cell < days) + 0.55 * (cell == days - 1) * max(thump, 0.35)))[:, None]


def lamp(f, rgb, g, s, bearing, floor, open_, level):
    """The headlamp: a hard wedge of light across the floor plan, on the far side of the cube."""
    gap = np.abs((g.around - bearing + 0.5) % 1.0 - 0.5)
    on = (gap < 0.02 + 0.055 * open_) & (np.abs(g.up - floor) > 0.2) & g.post
    rgb[on] = np.maximum(rgb[on], f.colour["lamp"] * level)


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span * f.knob["speed"]
    if f.discontinuity:
        st["marks"], st["burst"] = [], 99.0
    w = st["weight"]
    let_go = w.follow(f, s) or f.pad["let go"].pressed
    if let_go:
        st["burst"] = 0.0
        st["scene"] = -1
    st["burst"] += f.dt / s.span
    st["beam"] = max(st["beam"] * np.exp(-f.dt / (0.55 * s.span)), 1.0 if h.note else 0.0, 0.6 * h.level * h.on)
    if ear.beat:
        st["beat"] += 1
    beat = st["beat"] % 8
    second = w.count % 2 == 0 and w.count > 0
    car = st["car"]
    raging, part = w.heavy, int(min(w.since, 900) // 32)
    calm = s.calm > 6 and not raging

    if raging:
        scene = (part + (1 if second else 0)) % 4
        laps = OVER if second else FRONT
        rival = st["rival"]
        if scene != st["scene"]:
            st["scene"] = scene
            car.start(laps[part % 2], 0.3)
            rival.start(laps[1 - part % 2], 0.3)
            st["marks"] = []
        # The springs under the frame: every kick squashes them and lights them up
        if scene != 1:
            coil(rgb, g, c, 1.08 - 0.5 * ear.thump, 0.22 + 0.55 * ear.thump, 0.3)
        lurch = step * (0.34 + 0.9 * ear.thump)
        if scene in (0, 2):
            car.nose += lurch
            draw_car(f, rgb, car, c["tomato"], 0.7 * ear.thump, 0.0, 0.6, behind=1)
            draw_car(f, rgb, car, c["tomato"], 0.7 * ear.thump, 2.2 if scene == 0 else 1.2)
            if scene == 2 or second:
                rival.nose += step * (0.34 + 0.9 * ear.crack)
                draw_car(f, rgb, rival, c["rival"], 0.3, 1.2)
        elif scene == 1:
            st["spin"] = (st["spin"] + lurch * 0.5) % 1.0
            doughnut(rgb, g, c, st["spin"], second, min(1.0, 0.3 + (w.since % 32) / 16), ear.thump)
        else:
            # Wound up for five beats and flung round the front for three, the other way each time
            if ear.beat and beat == 0:
                st["side"] += 1
                car.start(laps[st["side"] % 2], 0.98)
            if beat < 5:
                aim = 0.98 - 0.075 * (beat + 1)
                car.nose += (aim - car.nose) * (1 - np.exp(-f.dt / 0.03))
                st["wound"] = (beat + 1) / 5
                ratchet(f, rgb, car, beat + 1, ear.thump)
            else:
                car.nose += step * 1.15
                st["wound"] = max(0.0, st["wound"] - step * 0.5)
            skid = 0.0 if beat < 5 else 2.4
            draw_car(f, rgb, car, c["tomato"], st["wound"], skid, 0.6, behind=1)
            draw_car(f, rgb, car, c["tomato"], st["wound"], skid)
        # Every snare burns a pair of tyre marks into opposite corners of the front
        if ear.snap:
            st["cross"] = 1 - st["cross"]
            st["marks"] = st["marks"][-2:] + [[0.0, spot] for spot in CROSS[st["cross"]]]
    else:
        st["scene"] = -1
        # The week: five clicks back along the front floor edge, then it slips forward and starts again
        if car.road != FRONT[0] or car.nose > 1.05:
            car.start(FRONT[0], 0.98)
        days = min(5, beat + 1)
        aim = 0.98 - 0.068 * days if beat < 7 else 0.98
        shake = 0.006 * np.sin(f.t * 60) * (4 < beat < 7) * ear.rumble
        car.nose += (aim - car.nose) * (1 - np.exp(-f.dt / (0.035 if beat < 7 else 0.10))) + shake * min(1, f.dt * 60)
        st["wound"] += ((days / 5 if beat < 7 else 0.0) - st["wound"]) * (1 - np.exp(-f.dt / 0.05))
        dim = 1.0 if not calm else 0.0
        if dim:
            draw_car(f, rgb, car, c["tomato"], st["wound"], 0.0)
            ratchet(f, rgb, car, days, ear.thump)
            if s.opened > 32 or w.count:  # the shadow of a second car, wound up behind
                m = f.cube.route(0, 4)
                q = m[1] - (aim - 0.6)
                rim = ((np.abs(q) < 0.02) | (np.abs(q - LONG) < 0.02))
                rgb[m[0]] += c["rival"] * (rim * (0.4 + 0.6 * ear.crack))[:, None]
        else:
            # Only the spring is left, and it's being pressed to the floor
            squeeze = np.clip(s.calm / 64, 0, 0.55)
            if s.togo < 32:
                squeeze = max(squeeze, 1 - s.togo / 32)
            st["coil"] += (squeeze - st["coil"]) * (1 - np.exp(-f.dt / 0.4))
            breathe = 0.03 * np.sin(TAU * f.t / (8 * s.span)) + 0.05 * h.level
            coil(rgb, g, c, np.clip(1.0 - 0.82 * st["coil"] + breathe, 0.12, 1.1), 0.4 + 0.5 * st["coil"], 0.45)

    if f.pad["wind"].held:
        coil(rgb, g, c, 0.35, 0.8)

    for mark in st["marks"]:
        mark[0] += f.dt / s.span
        gap = g.gaps[:, mark[1]]
        two = (np.abs(gap - 0.13) < 0.032) | (np.abs(gap - 0.25) < 0.032)
        rgb += c["chalk"] * (two * 0.8 * np.exp(-mark[0] / 0.9))[:, None]

    # Let go: the coil bursts open, up past the roof
    if st["burst"] < 5:
        q = st["burst"]
        tall = 0.18 + 1.5 * (1 - np.exp(-q * 1.6)) + 0.22 * np.sin(q * 5) * np.exp(-q)
        coil(rgb, g, c, tall, 1.0 * np.clip(1.25 - q / 4, 0, 1))

    rgb *= s.light
    # The headlamp, thrown to the posts ahead of the car
    level = st["beam"] * f.knob["lamp"] * s.hero_light
    if level > 0.03:
        if raging and st["scene"] == 1:
            lamp(f, rgb, g, s, st["spin"] + 0.5, 1.0 if second else 0.0, st["beam"], level * 0.9)
        elif not calm:
            for idx, d in car.legs(f.cube, 0.0):
                ahead = -d
                reach = 0.12 + 0.75 * st["beam"]
                ray = (ahead > 0.03) & (ahead < reach)
                rgb[idx] = np.maximum(rgb[idx], c["lamp"] * (ray * level * (1.0 - 0.75 * np.clip(ahead / reach, 0, 1)))[:, None])
        else:  # in the calm it runs once up the coil
            on = np.abs((g.up - f.t / (8 * s.span)) % 1.0) < 0.03 + 0.05 * st["beam"]
            rgb += c["lamp"] * ((on & g.post) * level * 0.6)[:, None]
    np.clip(rgb, 0, 1, out=rgb)
