"""The old phone game, with a flute. One jade snake made of square blocks turns hard corners on the frame,
eats ruby pellets and grows; every flute note is a pale lump that travels down its body.

Just before a drop it holds its breath: the skin goes dim and only the head and the pellet stay bright. In the
drop it has filled the frame, bites its own tail and blinks out block by block. A new one hatches.
Then the scenes take turns: the game at double speed, cobras standing up on the posts to sway at the flute,
two snakes hunting the same pellet, and one long python winding round the whole cube. In a breakdown there
is only a woven basket on the floor and a single cobra rising out of it.
"""
import numpy as np
from cube_dance.program import Knob
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Snake Charmer", "artist": "Bag Raiders", "bpm": 123, "seconds": 241}
SWATCHES = {"jade": "#00d45c", "moss": "#04602c", "sand": "#d08a2a", "ruby": "#ff1450", "eye": "#fff3c8"}
KNOBS = {"flute": Knob(1.0, 0.2, 1.4), "basket": Knob(1.0, 0, 1.5)}
CELLS = 9  # blocks on an edge
LOOP = (1, 5, 7, 3, 2, 6, 4, 0)  # once round every corner, along both front rails
EDGES = tuple(zip(LOOP, LOOP[1:] + LOOP[:1])) + ((3, 1),)  # and the tail hangs down the last front post
TURNS = (4, 2, 1)


class Snake:
    def __init__(self, rng, corner, turn, length):
        self.rng, self.was = rng, corner
        self.at, self.to, self.step = corner, corner ^ turn, 0
        self.length, self.clock = length, 0.0
        self.body = [(self.at, self.to, 0)]
        self.lumps = []

    def crawl(self, blocks, food):
        """Go on by this many blocks. True if it ate."""
        ate = False
        self.clock += blocks
        self.lumps = [v + blocks * 2.2 for v in self.lumps if v < self.length]
        while self.clock >= 1:
            self.clock -= 1
            self.step += 1
            if self.step >= CELLS:
                came, self.at, self.step = self.at, self.to, 0
                ways = [self.at ^ d for d in TURNS if self.at ^ d != came]
                if {self.at} & set(food[:2]):
                    want = food[1] if self.at == food[0] else food[0]
                    self.to = want if want in ways else ways[0]
                else:
                    far = [min(bin(w ^ food[0]).count("1"), bin(w ^ food[1]).count("1")) + 0.6 * (1 - (w & 1)) for w in ways]
                    self.to = ways[int(np.argmin(np.array(far) + 0.5 * self.rng.random(2)))]
            self.body.insert(0, (self.at, self.to, self.step))
            ate = ate or same(self.body[0], food)
        del self.body[int(self.length):]
        return ate


def same(a, b):
    return a == b or (a[0], a[1], a[2]) == (b[1], b[0], CELLS - 1 - b[2])


def setup(cube):
    blocks = {}
    for a in range(8):
        for d in TURNS:
            idx, along = cube.route(a, a ^ d)
            u = along * CELLS
            for k in range(CELLS):
                blocks[a, a ^ d, k] = idx[(u >= k + 0.09) & (u < k + 0.91)]
    g = Place(cube)
    p = cube.xyz.astype(np.float32)
    side = np.zeros(cube.n)
    for q in range(4):  # which side of its own post a light is on, as an angle
        on = g.post & (g.quarter == q)
        off = p[on][:, [0, 2]] - p[on][:, [0, 2]].mean(axis=0)
        side[on] = np.arctan2(off[:, 1], off[:, 0])
    weave = (np.floor((p[:, 0] + p[:, 2] + 6) / 0.16) + np.floor((p[:, 1] + 3) / 0.13)) % 2 < 1
    rng = cube.rng
    return {
        "hero": Hero("lead", 400, 1050), "score": Score(), "at": g, "p": p, "blocks": blocks, "side": side,
        "basket": (p[:, 1] < -1.02) & weave, "rng": rng, "food": (5, 7, 4), "one": Snake(rng, 1, 4, 11),
        "two": Snake(rng, 7, 2, 11), "out": rng.random(9 * CELLS), "rise": 0.0, "pitch": 0.5, "sway": 0.0,
        "wind": 0.0, "post": 0, "gulp": 9.0,
    }


def feed(st):
    a, turn = int(st["rng"].integers(8)), TURNS[int(st["rng"].integers(3))]
    if st["rng"].random() < 0.85:  # most pellets are on the four edges the crowd looks straight at
        a, turn = a | 1, turn if turn != 1 else 2 * int(st["rng"].integers(1, 3))
    st["food"] = (a, a ^ turn, int(st["rng"].integers(2, CELLS - 2)))


def draw(rgb, st, snake, skin, dark, eye, light):
    n = len(snake.body)
    for i in range(n - 1, -1, -1):
        idx = st["blocks"][snake.body[i]]
        lump = any(abs(v - i) < 0.8 for v in snake.lumps)
        if i == 0 or lump:
            rgb[idx] = eye * light
        else:
            rgb[idx] = (skin if i % 3 else dark) * (light * (1 - 0.45 * i / n))


def cobra(rgb, st, g, post, top, light, c, hood):
    """It stands on one post, wound round it and wriggling, with its hood out along the rails."""
    p, mine = st["p"], g.quarter == post
    level = g.y * 0.5 + 0.5
    body = np.flatnonzero(mine & g.post & (level < top) & (np.cos(st["side"] - level * 8 + st["sway"]) > -0.2))
    band = (level[body] * 14) % 1 < 0.78
    rgb[body] += (c["jade"] * light)[None] * band[:, None]
    head = np.flatnonzero(mine & g.post & (np.abs(level - top) < 0.05))
    rgb[head] = c["eye"] * light
    if hood > 0.05:
        reach = np.maximum(1 - np.abs(g.x), 1 - np.abs(g.z))
        wide = np.flatnonzero((p[:, 1] > 1.05) & (reach < 0.7 * hood) & mine)
        rgb[wide] += c["sand"] * (hood * light)


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["one"], st["two"] = Snake(st["rng"], 1, 4, 11), Snake(st["rng"], 7, 2, 11)
    one, two = st["one"], st["two"]
    alive = min(1.0, 3 * f.energy)
    resting = s.drive < 0.4 and s.calm > 3
    scene = (s.scene + (1 if s.drops >= 2 else 0) + (1 if s.drops >= 3 else 0)) % 4 if s.storm > 0.5 and s.drops else 0
    if s.togo < 16:
        scene = 0  # every build is the game
    st["sway"] += beats * np.pi / 2
    st["wind"] += beats
    st["gulp"] += beats
    st["pitch"] += (h.pitch - st["pitch"]) * (1 - np.exp(-beats / 0.15))
    if h.note:
        one.lumps, two.lumps = (one.lumps + [0.0])[-5:], (two.lumps + [0.0])[-5:]
    if ear.beat and ear.beats % 8 == 0:
        st["post"] = (st["post"] + 1) % 4
    if s.drop:
        st["one"], st["two"] = one, two = Snake(st["rng"], 1, 4, 22), Snake(st["rng"], 7, 2, 22)
        feed(st)

    # The basket it lives in
    rgb += (c["sand"] * ((0.22 + 0.33 * ear.thump * s.drive) * f.knob["basket"] * (0.3 + 0.7 * alive)))[None] * st["basket"][:, None]

    if s.since < 12:
        # It has filled the frame. Teeth meet tail, and it goes out in blocks.
        rgb *= 0.3
        bite = s.since * 26  # the shock runs back down the body
        for i in range(9 * CELLS):
            idx = st["blocks"][(*EDGES[i // CELLS], i % CELLS)]
            left = 5.0 + 6.8 * st["out"][i] - s.since
            if left < 0 or 0.25 < left < 0.5:
                continue
            if s.since < 1 and min(i, abs(8 * CELLS - i)) < 3:
                rgb[idx] = c["ruby"]
            elif abs(i - bite) < 3:
                rgb[idx] = c["eye"]
            else:
                rgb[idx] = (c["jade"] if i % 3 else c["moss"]) * (0.85 + 0.15 * ear.thump)
        rgb *= s.light
        return

    if resting:
        # One cobra comes up with the tune
        st["rise"] += (0.30 + 0.62 * st["pitch"] * h.shine - st["rise"]) * (1 - np.exp(-beats / 1.2))
        rgb *= s.light
        cobra(rgb, st, g, st["post"] % 2, st["rise"], s.hero_light * (0.55 + 0.45 * h.shine) * f.knob["flute"], c, h.shine)
        return

    if scene == 1:
        # Cobras on two posts across from each other, all their height from the flute
        st["rise"] += (0.38 + 0.55 * st["pitch"] + 0.12 * ear.thump - st["rise"]) * (1 - np.exp(-beats / 0.25))
        for k in (0, 2):
            cobra(rgb, st, g, (st["post"] + k) % 4, min(0.97, st["rise"]), s.light, c, max(h.shine, 0.5 * ear.crack))
        return
    if scene == 3:
        # The python: one thick coil with hard scales, squeezing on the beat
        turn = (g.around * 1.0 + st["wind"] / 16 - (g.y * 0.5 + 0.5) * 1.5) % 1
        wide = 0.24 - 0.07 * ear.thump
        scale = np.floor((g.around * 1.0 + g.y * 0.75) * 28 - st["wind"] * 2) % 3
        coil = turn < wide
        rgb[coil & (scale > 0)] = c["jade"] * (0.6 + 0.4 * ear.thump)
        rgb[coil & (scale == 0)] = c["sand"] * 0.8
        rgb += (c["eye"] * h.shine * f.knob["flute"])[None] * (np.abs(turn - wide / 2) < 0.03)[:, None]
        rgb *= s.light
        return

    # The game. Fuller and faster as a chorus comes.
    pace = 4.0 if s.drops and s.storm > 0.5 else 2.0
    if s.togo < 16:
        pace, one.length = 4.5, max(one.length, 8 + 52 * (1 - s.togo / 16))
    a, b = one.crawl(beats * pace, st["food"]), False
    if scene == 2:
        b = two.crawl(beats * pace, st["food"])
    if a or b:
        eater = one if a else two
        eater.length = min(34, eater.length + 3) if s.togo > 16 else eater.length
        eater.lumps.append(0.0)
        st["gulp"] = 0.0
        feed(st)
    rgb[st["blocks"][st["food"]]] = c["ruby"] * (0.45 + 0.55 * max(ear.thump, ear.beats % 2)) * alive
    if scene == 2:
        draw(rgb, st, two, c["sand"], c["sand"] * 0.4, c["eye"], alive)
    breath = float(np.clip(s.togo - 7.5, 0.3, 1.0))  # it holds its breath for the last bars before a drop
    draw(rgb, st, one, c["jade"] * breath, c["moss"] * breath, c["eye"] * min(1.0, f.knob["flute"]), alive * (0.8 + 0.2 * h.shine))
    if st["gulp"] < 0.5:
        rgb[g.corner & (g.near == one.at)] += c["ruby"] * (1 - 2 * st["gulp"])
    rgb *= s.light if s.togo > 8 else max(s.light, s.hero_light)
