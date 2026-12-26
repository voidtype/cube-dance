"""Heaven's disco, with the moon for a mirrorball. The voice and the sax are one rose ribbon that ties
itself along the frame: it only travels while they sound, every note leaps it forward and leaves a white
bead, and at each corner a high note takes it up and a low one down. Around it, eight bars each: cloud
steps climb the posts one tread a beat, a crescent moon of square mirrors drifts through the frame, and
long gold beams swing from corner to corner. Each time round there is more of them: one beam, then two that
meet, and the moon goes from pearl to gold. Without a beat only the ribbon, the thinnest crescent and a few
glints off its mirrors are left.
The first drop is a half moon: one side of the cube slams on in mirrors, the other is black, and it flips a
quarter turn on each beat before it fills. The second is an eclipse: a burning ring round a dark disc, with
one diamond corner. Later that ring meets a second one, and then the moon comes back in two metals.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, Walkers, ball, inside, skin

API = 1
CROWD_TURN = 3  # its best side faces the crowd
SONG = {"title": "Could Heaven Ever Be Like This", "artist": "Idris Muhammad", "bpm": 123.04, "seconds": 518}
SWATCHES = {"rose": "#ff2468", "bead": "#ffe2d0", "gold": "#ff9d14", "pearl": "#b9d2ff", "dusk": "#3a35e8"}
KNOBS = {"ribbon": Knob(1.0, 0.0, 1.4), "mirrors": Knob(1.0, 0.2, 1.4), "turning": Knob(1.0, 0.0, 2.5)}
PADS = {"moon": Pad("fire", "pearl"), "beams": Pad("hold", "gold")}
POSTS = (0, 1, 5, 4)  # the bottom corners in walking order, as x and z signs
BEAMS = ((2, 5), (7, 0), (3, 4), (6, 1))  # a top corner and the bottom one facing it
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
    return {"hero": Hero("voice", 300, 1000), "score": Score(), "at": at, "xyz": cube.xyz.astype(np.float32),
            "post": post, "tile": cube.rng.random((12, 24)).astype(np.float32),
            "one": Ribbon(cube, 0, cube.rng), "two": Ribbon(cube, 7, cube.rng),
            "middle": 0.5, "glints": Walkers(cube, 5), "tread": 0, "treads": np.full(5, 9.0), "spin": 0.0, "clock": 0.0, "rise": 99.0,
            "near": np.argmin(np.stack([np.abs(at.x - signs[c][0]) + np.abs(at.z - signs[c][2]) for c in POSTS]), 0)}


def moon(st, at, r, spin, more=0.0):
    """A mirrorball: square facets, some of them catching the light, all turning together."""
    p = st["xyz"] - np.asarray(at, np.float32)
    d = np.sqrt(np.square(p).sum(1))
    lat = np.clip(((p[:, 1] / np.maximum(d, 1e-3) + 1) * 6).astype(int), 0, 11)
    lon = ((np.arctan2(p[:, 2], p[:, 0]) / TAU + spin) * 24 % 24).astype(int) % 24
    glint = (st["tile"][lat, lon] + 0.13 * lat) % 1.0
    return d - r, np.where(glint > 0.66 - more, 1.0, np.where(glint > 0.5, 0.16, 0.0)).astype(np.float32)


def sheet(st, yaw, high):
    """Metres from every light to a flat sheet through the middle, the way it faces given as a turn and a height."""
    flat = np.sqrt(1 - high * high)
    return st["xyz"] @ np.array([flat * np.cos(yaw), high, flat * np.sin(yaw)], np.float32)


def snap(beats, every):
    """Counts up by one every so many beats, with a quick hard move and then a rest."""
    q = beats / every
    return max(0.0, np.floor(q) - (1 - min(1.0, (q % 1.0) * every / 0.6)) ** 3)


def render(f, rgb):
    st, k = f.state, f.knob
    c = {name: np.asarray(f.colour[name], np.float32) for name in SWATCHES}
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
    second = s.drops >= 2
    busy = s.drive > 0.45
    great = st["rise"] < (128 if second else 32) and (busy or st["rise"] < 16)
    part2 = int(st["rise"] // 32) if second and great else -1  # eclipse, two rings, two metals, rings and beams
    act = (2 + s.scene // 4) % 4 if s.drops else min(s.scene // 4, 3)  # each time round the verse scenes there is more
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

    # The moon: after a drop a great one, else a crescent cut out by its own shadow
    rise = st["rise"]
    if great and part2 in (-1, 2):
        # Half a moon, hard on one side and black on the other. It flips on the beat, then fills
        hit = np.exp(-(rise if part2 < 0 else rise % 32) / 2.5)
        fresh = rise if part2 < 0 else rise % 32
        punch = np.exp(-2.2 * (fresh % 1.0)) if fresh < 4 else 0.25 * thump
        yaw = 0.8 + TAU / 4 * (snap(fresh, 1) if fresh < 4 else 3 + snap(fresh - 4, 4) + 1)
        edge = sheet(st, yaw, 0.45)
        fill = 2.4 * np.clip((fresh - 8) / 16, 0, 1) if part2 < 0 else 0.0
        d, facets = moon(st, (0.0, 0.0, 0.0), 1.86 + 0.5 * punch, spin, 0.45 * hit)
        whole = inside(d) * facets
        near = inside(-edge - fill)
        light += (whole * near * (0.7 + 0.3 * max(punch, thump)) * k["mirrors"])[:, None] * (c["pearl"] + (c["bead"] - c["pearl"]) * hit)
        if part2 == 2:
            light += (whole * (1 - near) * (0.7 + 0.3 * thump))[:, None] * c["gold"]
        light += skin(edge + fill, 0.16)[:, None] * c["gold"]
    elif great:
        # The burning ring round the eclipse, and one diamond corner that jumps on the bar
        fresh = rise % 32
        burst = np.exp(-rise / 1.6)
        turn = snap(rise, 4)
        one = np.abs(sheet(st, TAU / 8 + turn * TAU / 4, 0.577))
        ring = inside(one - 0.20 - 0.45 * burst - 0.10 * thump)
        core = inside(one - 0.05 - 0.38 * burst)
        light += ring[:, None] * c["gold"] * (0.75 + 0.25 * thump)
        light += core[:, None] * (c["bead"] - 0.6 * c["gold"])
        if part2 == 0:
            # The dark twin crosses in front of the mirrors and only its edge is seen
            a = clock * TAU / 32
            shade = ball(st["xyz"] - np.array([1.9 * np.cos(a), 0.5 * np.sin(2 * a), 1.9 * np.sin(a)], np.float32), 1.55)
            if rise > 8:
                d, facets = moon(st, (0.0, 0.0, 0.0), 1.83 + 0.1 * thump, spin)
                light += (inside(d) * (1 - inside(shade)) * facets * (1 - ring) * (0.5 + 0.5 * thump) * k["mirrors"])[:, None] * c["pearl"]
                light += (skin(shade, 0.14) * (1 - ring))[:, None] * c["dusk"]
        else:
            # A second ring leans the other way and turns against the first. Where they meet it's white
            two = np.abs(sheet(st, -snap(rise + 2, 4) * TAU / 4, -0.35))
            other = inside(two - 0.20 - 0.10 * thump)
            light += (other * (1 - ring))[:, None] * c["dusk"]
            light[(other * ring) > 0.5] = c["bead"]
        size = 0.42 + 0.6 * burst + 0.22 * thump
        gem = f.cube.corner_xyz[(7, 1, 4, 2)[int(rise // 4) % 4]]
        light = np.maximum(light, inside(ball(st["xyz"] - gem, size))[:, None] * c["bead"])
    elif scene in (1, 3, 9):
        a = clock * TAU / 64
        at = np.array([0.9 * np.cos(a), 0.55 * np.sin(a * 2), 0.9 * np.sin(a)], np.float32)
        d, facets = moon(st, at, 1.35, spin)
        off = 0.35 if scene == 9 else 0.75
        shade = ball(st["xyz"] - at - off * np.array([np.cos(3 * a), 0.3, np.sin(3 * a)], np.float32), 1.35)
        lit = np.maximum(d, -shade)
        level = 0.65 + 0.35 * thump if scene != 9 else 0.6 * (0.3 + 0.7 * alive)
        light += (inside(lit) * (0.12 + 0.88 * facets) * level * k["mirrors"])[:, None] * (c["gold"] if act in (1, 3) and busy else c["pearl"])
        light += (skin(d, 0.07) * (shade > 0) * level)[:, None] * c["dusk"]

    # Glints off the mirrors wander along the frame when the beat is away
    if way:
        st["glints"].move(beats * 0.14)
    if not busy and not great:
        light += (st["glints"].light(0.17).max(axis=1) * 0.8)[:, None] * c["pearl"]

    # Cloud steps: a tread a beat up the four posts, a puff of cloud where each stair ends
    if not great and scene in (0, 3):
        for n, age in enumerate(st["treads"]):
            step = st["tread"] - n
            if age > 4 or step < 0:
                continue
            leg, high = step % 4, (step // 4 + step) % 5 if scene == 0 else 4 - step % 5
            glow = (1.0 if n == 0 else 0.55 * (1 - age / 4.5)) * (0.75 + 0.25 * np.exp(-age))
            tread = (st["near"] == leg) & (np.abs(g.up * 5 - high - 0.5) < 0.47)
            light += (tread * np.float32(glow))[:, None] * (c["pearl"] * 0.8 if high in (0, 4) else c["dusk"] * 0.8 + c["pearl"] * 0.3)
            if act >= 2 and n < 3:  # later a golden stair goes the other way, on the post across
                tread = (st["near"] == (leg + 2) % 4) & (np.abs(g.up * 5 - (4 - high) - 0.5) < 0.47)
                light += (tread * np.float32(glow))[:, None] * c["gold"]

    # Two long gold beams from opposite corners. They swing across a face and dwell along each edge they meet
    if (scene == 2 and not great) or great and (rise > 16 and not second or part2 == 3) or f.pad["beams"].held:
        q = clock / 4
        part, turn = int(np.floor(q)) % 3, q % 1.0
        turn = np.clip(1.6 * turn - 0.3, 0, 1)
        turn = turn * turn * (3 - 2 * turn) * np.pi / 2
        aim = np.zeros(3, np.float32)
        aim[part], aim[(part + 1) % 3] = np.cos(turn), np.sin(turn)
        pair = BEAMS[int(q // 2) % 4 if great else act]
        for corner in pair[:1] if act == 0 and not great and not second else pair:
            home = f.cube.corner_xyz[corner]
            p = st["xyz"] - home * 1.06
            to = -np.sign(home) * aim
            along = p @ to
            wide = np.sqrt(np.maximum(np.square(p).sum(1) - along**2, 0)) - (0.13 + (0.14 + 0.08 * thump) * along)
            beam = inside(wide, 0.03) * (along > 0)
            both = beam * (light.max(axis=1) > 0.3)  # white where it falls on something lit
            light += (beam * (0.7 + 0.3 * thump))[:, None] * c["gold"]
            light += both[:, None] * c["pearl"] * 0.7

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
