"""Heaven's disco, with the moon for a mirrorball. The voice and the sax are one rose ribbon that ties
itself along the frame: it only travels while they sound, every note leaps it forward and leaves a white
bead, and at each corner a high note takes it up and a low one down. Around it, eight bars each: cloud
steps climb the posts one tread a beat, a crescent moon of square mirrors drifts through the frame, and
two long gold beams swing from opposite corners, from edge to edge. Without a beat only the ribbon and the thinnest crescent are left.
On the first drop the whole moon rises through the cube, a globe of turning mirrors with a gold rim.
On the second it comes down from above and a dark twin crosses it, an eclipse, so the moon wanes and is reborn inside a burning ring.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball, inside, skin

API = 1
SONG = {"title": "Could Heaven Ever Be Like This", "artist": "Idris Muhammad", "bpm": 123.04, "seconds": 518}
SWATCHES = {"rose": "#ff2468", "bead": "#ffe2d0", "gold": "#ff9d14", "pearl": "#b9d2ff", "dusk": "#3a35e8"}
KNOBS = {"ribbon": Knob(1.0, 0.0, 1.4), "mirrors": Knob(1.0, 0.2, 1.4), "turning": Knob(1.0, 0.0, 2.5)}
PADS = {"moon": Pad("fire", "pearl"), "beams": Pad("hold", "gold")}
POSTS = (0, 1, 5, 4)  # the bottom corners in walking order, as x and z signs
TAU = 2 * np.pi


class Ribbon:
    """A line that draws itself along the edges and picks its way by the pitch of the notes."""

    def __init__(self, cube, start, rng):
        self.cube, self.rng, self.start = cube, rng, start
        self.clear()

    def clear(self):
        self.age = np.full(self.cube.n, 99.0, np.float32)
        self.bead = np.full(self.cube.n, 99.0, np.float32)
        self.a, self.b, self.p, self.came = self.start, self.start ^ 4, 0.0, 4

    def turn(self, pitch, middle):
        """At a corner: up for a high note, down for a low one, else along a rail, never back."""
        up = bool(self.b & 2)
        if self.came != 2 and (pitch > middle) != up:
            way = 2
        else:
            way = {4: 1, 1: 4}.get(self.came) or int(self.rng.choice((1, 4)))
        self.a, self.b, self.came = self.b, self.b ^ way, way

    def draw(self, edges, note, pitch, middle, beats):
        self.age += beats
        self.bead += beats
        left = min(edges, 1.0)
        while left > 1e-5:
            pixels, along = self.cube.route(self.a, self.b)
            to = min(1.0, self.p + left)
            i, j = np.searchsorted(along, (self.p - 0.02, to))
            self.age[pixels[i:j]] = 0.0
            left -= to - self.p
            self.p = to
            if to >= 1.0:
                self.turn(pitch, middle)
                self.p = 0.0
        if note:
            pixels, along = self.cube.route(self.a, self.b)
            i, j = np.searchsorted(along, (self.p - 0.07, self.p + 0.07))
            self.bead[pixels[i:j]] = 0.0


def setup(cube):
    at = Place(cube)
    post = np.full(cube.n, -1)
    signs = np.sign(cube.corner_xyz)
    for k, corner in enumerate(POSTS):
        post[at.post & (at.x * signs[corner][0] > 0) & (at.z * signs[corner][2] > 0)] = k
    return {"hero": Hero("voice", 300, 1000), "score": Score(fade=False), "at": at, "xyz": cube.xyz.astype(np.float32),
            "post": post, "tile": cube.rng.random((12, 24)).astype(np.float32),
            "one": Ribbon(cube, 0, cube.rng), "two": Ribbon(cube, 7, cube.rng),
            "middle": 0.5, "tread": 0, "treads": np.full(5, 9.0), "spin": 0.0, "clock": 0.0, "rise": 99.0,
            "near": np.argmin(np.stack([np.abs(at.x - signs[c][0]) + np.abs(at.z - signs[c][2]) for c in POSTS]), 0)}


def moon(st, at, r, spin, sparkle):
    """A mirrorball: square facets, some of them catching the light, all turning together."""
    p = st["xyz"] - np.asarray(at, np.float32)
    d = np.sqrt(np.square(p).sum(1))
    lat = np.clip(((p[:, 1] / np.maximum(d, 1e-3) + 1) * 6).astype(int), 0, 11)
    lon = ((np.arctan2(p[:, 2], p[:, 0]) / TAU + spin) * 24 % 24).astype(int) % 24
    glint = (st["tile"][lat, lon] + sparkle + 0.13 * lat) % 1.0
    return d - r, np.where(glint > 0.66, 1.0, np.where(glint > 0.5, 0.16, 0.0)).astype(np.float32)


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    beats = f.dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["one"].clear(), st["two"].clear()
        st["treads"][:] = 9.0
        st["rise"] = 99.0
    st["clock"] += beats * way * k["turning"] * (0.3 + 0.7 * alive)
    clock = st["clock"]
    if s.drop or f.pad["moon"].pressed:
        st["rise"] = 0.0
    st["rise"] = min(999.0, st["rise"] + beats)
    great = st["rise"] < (64 if s.drops >= 2 else 32)
    second = s.drops >= 2
    busy = s.drive > 0.45
    scene = s.scene % 4 if busy else 9
    dim = 1 - 0.4 * h.shine * (0.6 if great else 1.0)
    light = np.zeros((g.n, 3), np.float32)
    thump = np.exp(-3 * f.audio.beat) if busy else 0.0

    if s.ear.beat and busy:
        st["spin"] += way / 24  # the mirrors turn by one facet on every beat
        st["tread"] += 1
        st["treads"] = np.roll(st["treads"], 1)
        st["treads"][0] = 0.0
    st["treads"] += beats
    spin = st["spin"] + clock / 96

    # The moon: whole after a drop, else a crescent cut out by its own shadow
    if great:
        up = min(1.0, st["rise"] / 6)
        y = (2.1 if second else -2.1) * (1 - up) ** 2  # it rises the first time and comes down the second
        r = 1.83 + 0.10 * thump
        d, facets = moon(st, (0.0, y, 0.0), r, spin, 0.0)
        lit = inside(d) * facets
        rim = skin(d, 0.13 + 0.45 * np.exp(-st["rise"] / 1.2))
        if second:
            # The dark twin crosses, back and forth, with fire along its edge
            a = clock * TAU / 32
            shade = ball(st["xyz"] - np.array([1.9 * np.cos(a), 0.5 * np.sin(2 * a), 1.9 * np.sin(a)], np.float32), 1.55)
            lit = lit * (1 - inside(shade))
            rim = np.maximum(rim * (shade > 0), skin(shade, 0.16))
        light += (lit * (0.55 + 0.45 * thump) * k["mirrors"])[:, None] * c["pearl"]
        light += rim[:, None] * c["gold"]
    elif scene in (1, 3, 9):
        a = clock * TAU / 64
        at = np.array([0.9 * np.cos(a), 0.55 * np.sin(a * 2), 0.9 * np.sin(a)], np.float32)
        d, facets = moon(st, at, 1.35, spin, 0.0)
        off = 0.35 if scene == 9 else 0.75
        shade = ball(st["xyz"] - at - off * np.array([np.cos(3 * a), 0.3, np.sin(3 * a)], np.float32), 1.35)
        lit = np.maximum(d, -shade)
        level = 0.65 + 0.35 * thump if scene != 9 else 0.35 * (0.3 + 0.7 * alive)
        light += (inside(lit) * (0.25 + 0.75 * facets) * level * k["mirrors"])[:, None] * c["pearl"]
        light += (skin(d, 0.07) * (shade > 0) * level)[:, None] * c["dusk"]

    # Cloud steps: a tread a beat up the four posts, a puff of cloud where each stair ends
    if not great and scene in (0, 3):
        for n, age in enumerate(st["treads"]):
            step = st["tread"] - n
            if age > 4 or step < 0:
                continue
            leg, high = step % 4, (step // 4 + step) % 5 if scene == 0 else 4 - step % 5
            glow = (1.0 if n == 0 else 0.42 * (1 - age / 4.5)) * (0.75 + 0.25 * np.exp(-age))
            tread = (st["near"] == leg) & (np.abs(g.up * 5 - high - 0.5) < 0.47)
            light += (tread * (glow))[:, None] * (c["pearl"] * 0.8 if high in (0, 4) else c["dusk"] * 0.8 + c["pearl"] * 0.3)

    # Two long gold beams from opposite corners. They swing across a face and dwell along each edge they meet
    if (scene == 2 and not great) or great and st["rise"] > 16 or f.pad["beams"].held:
        q = clock / 4
        part, turn = int(np.floor(q)) % 3, q % 1.0
        turn = np.clip(1.6 * turn - 0.3, 0, 1)
        turn = turn * turn * (3 - 2 * turn) * np.pi / 2
        aim = np.zeros(3, np.float32)
        aim[part], aim[(part + 1) % 3] = np.cos(turn), np.sin(turn)
        for corner in (2, 5):  # a top one and the bottom one facing it
            home = f.cube.corner_xyz[corner]
            p = st["xyz"] - home * 1.06
            to = -np.sign(home) * aim
            along = p @ to
            wide = np.sqrt(np.maximum(np.square(p).sum(1) - along**2, 0)) - (0.13 + (0.14 + 0.08 * thump) * along)
            light += (inside(wide, 0.03) * (along > 0) * (0.7 + 0.3 * thump))[:, None] * c["gold"]

    rgb += light * dim * (0.25 + 0.75 * alive)
    rgb *= s.light

    # The ribbon, last and brightest
    if h.note:
        st["middle"] += (h.pitch - st["middle"]) * 0.2
    move = (0.20 * h.on * (0.5 + h.level) * beats + 0.13 * h.note) * (way != 0)
    ribbons = (st["one"], st["two"]) if second else (st["one"],)
    for n, ribbon in enumerate(ribbons):
        ribbon.draw(move, h.note, h.pitch if n == 0 else 1 - h.pitch, st["middle"] if n == 0 else 1 - st["middle"], beats)
        long = 5.0 if n == 0 else 3.0
        body = np.clip(1 - ribbon.age / long, 0, 1) ** 1.3 * (0.35 + 0.65 * h.shine)
        bead = np.clip(1.4 * (1 - ribbon.bead / 2.5), 0, 1)
        cover = np.maximum(np.minimum(1, body * 2.5), bead)[:, None]
        rgb *= 1 - 0.95 * cover * min(1.0, k["ribbon"])
        rgb += (body[:, None] * c["rose"] * 1.1 * (1 - bead[:, None]) + bead[:, None] * c["bead"]) * k["ribbon"] * s.hero_light
    np.clip(rgb, 0, 1, out=rgb)
