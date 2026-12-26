"""The box whose only job is to switch itself off. A chrome lever sits in the middle of the front top
edge. The voice flicks it and apricot light runs out along the frame, each syllable a hotter pulse in it.
Then a small black finger with a green glove tip comes round the corner, eating the light as it goes, pushes
the lever back and sneaks home. It gets quicker and crosser with every go.

Drop: all four levers go over at once and apricot runs down every post, only ever to halfway, where it stops
dead. Then hand and lever fight on every skip of the beat, moving to other sides every eight bars, and in the
second drop there are hands at both ends. There's a second lever under the front floor edge: while the drums play the
kick throws the upper levers and the snare the lower ones, and the light runs half way up to meet the light
coming down. The bass is a plum glow shut inside the box, all along the floor. Breakdown: the box sulks. Its lid lifts
a crack when the voice sings, and four fingertips drum on the floor edge, waiting.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "04 Artful Dodger - Please Don't Turn Me On", "artist": "", "bpm": 130.01, "seconds": 223}
SWATCHES = {"apricot": "#ff7a26", "hot": "#ffd2a0", "chrome": "#d4e6ff", "glove": "#00d49a", "plum": "#4a0c6e"}
LEVER = 1.5  # how far the finger has to reach: along one side, then half the next
# Which levers go over, two for each side: even numbers up on the roof, odd ones under the floor. The front is 0 and 1
KICKS = ((0, 4), (0, 2), (0, 2, 6), (1, 5))
SNAPS = ((1, 5), (1, 7), (1, 5), (0, 2, 6))
HALF = 1.0   # how far the light may run: half an edge, then half a post


class Switch:
    """One lever and the finger that hates it."""

    def __init__(self):
        self.on, self.age, self.reach, self.glow, self.tip, self.lean = False, 99.0, 0.0, 0.0, 0.0, -1.0
        self.pulses, self.stir = [], 0.0

    def flick(self):
        self.on, self.age, self.reach, self.glow, self.pulses = True, 0.0, 0.06, 1.0, []
        self.stir = 1.0

    def step(self, beats, stay, dash, pace, home, fade=0.10):
        self.age += beats
        self.stir *= np.exp(-beats / 3)
        goal = home
        if self.on:
            self.reach = min(HALF, self.reach + pace * beats)
            if self.age > stay:
                goal = LEVER
                if self.tip >= LEVER - 0.01:
                    self.on, self.age, goal = False, 0.0, home
        else:
            self.glow *= np.exp(-beats / fade)
        rate = beats * (LEVER - home) / (dash if goal == LEVER else 2.0 * dash)
        self.tip += float(np.clip(goal - self.tip, -rate, rate))
        self.lean += ((1.0 if self.on else -1.0) - self.lean) * (1 - np.exp(-beats / 0.05))
        self.pulses = [p + 1.6 * beats for p in self.pulses if p < HALF]


def setup(cube):
    x, y, z = np.clip(cube.xyz01, 0, 1).T
    sides = []
    # Each side as if it were the front: a along it, b towards it. Upright, then tipped over.
    for a, b in ((x, z), (1 - z, x), (1 - x, 1 - z), (z, 1 - x)):
        for up in (y, 1 - y):
            line = up > 0.86
            far = np.abs(a - 0.5) + (1 - up) + (1 - b)
            far[up < 0.14] = 9  # the opposite rail is a longer way round
            arms = []
            for q in (a, 1 - a):  # a finger from either end
                p = np.full(cube.n, 9.0, np.float32)
                along = line & (q > 0.86)
                p[along] = b[along]
                p[along & (z > 0.86) & (b is not z)] = 9  # hands of the side levers never lie over the front
                front = line & (b > 0.86)
                p[front] = 1 + (1 - q[front])
                arms.append(p)
            rail = line & (b > 0.86)
            i = np.flatnonzero((far < 1.05) | (arms[0] < 1.55) | (arms[1] < 1.55) | rail)
            sides.append({"i": i, "far": far[i].astype(np.float32), "arms": [q[i] for q in arms], "rail": rail[i],
                          "a": (a - 0.5)[i].astype(np.float32)})
    floor = (y < 0.14) & (z > 0.86)
    ground = np.flatnonzero(y < 0.14)
    middle = np.minimum(np.abs(x - 0.5), np.abs(z - 0.5))[ground].astype(np.float32)
    return {"hero": Hero("voice", 260, 1300), "score": Score(), "at": Place(cube), "side": sides, "x": x, "y": y,
            "box": [Switch() for _ in range(8)], "goes": 0, "hits": 0, "last": 9.0, "ground": ground, "middle": middle, "bass": 0.0, "floor": floor, "drum": np.zeros(4),
            "rattle": 0.0, "lid": 0.0}


def draw(f, out, side, box, voice, hands, rattle, light, show):
    c, far = f.colour, side["far"]
    rgb = out[side["i"]]
    if box.glow > 0.02 and box.reach > 0:
        lit = np.clip((box.reach - far) / 0.02, 0, 1)
        front = lit * np.clip(1 - (box.reach - far) / 0.09, 0, 1)
        pulse = np.zeros_like(far)
        for p in box.pulses:
            pulse += np.clip(1 - np.abs(far - p) / 0.10, 0, 1)
        pulse *= lit
        rgb += c["apricot"] * (lit * box.glow * (0.62 + 0.4 * voice) * light)[:, None]
        rgb += c["hot"] * ((0.5 * front + 0.75 * np.minimum(pulse, 1)) * box.glow * light)[:, None]
    for p in side["arms"][:hands]:
        if box.tip > 0.03:
            arm = p < box.tip
            tip = arm & (p > box.tip - 0.13)
            rgb[arm] = c["glove"] * (0.035 * light)
            rgb[tip] = c["glove"] * (0.95 * light)
            nail = arm & (p > box.tip - 0.16) & ~(p > box.tip - 0.13)
            rgb[nail] = 0
    # The lever, over to one side or the other, in its slot
    rail, a = side["rail"], side["a"]
    slot = rail & (np.abs(a) < 0.17)
    rgb[slot] = c["plum"] * (0.35 * light * show)
    knob = rail & (np.abs(a - 0.095 * box.lean - 0.03 * rattle) < 0.075)
    rgb[knob] = c["chrome"] * light * show
    out[side["i"]] = rgb


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["box"] = [Switch() for _ in range(8)]
        st["goes"] = 0
    alive = min(1.0, 4 * f.energy)
    st["last"] += beats
    st["rattle"] *= np.exp(-beats / 0.12)
    boxes, side = st["box"], st["side"]
    fight = s.storm > 0.6 and s.drive > 0.4
    sulk = s.drops > 0 and s.drive < 0.45 and s.since > 8
    st["lid"] += (float(sulk) - st["lid"]) * (1 - np.exp(-beats / 0.8))
    heard = f.energy > 0.08
    hands, act = 1, 0
    busy = heard and s.drive > 0.4 and not s.since < 1.9  # the drums are playing, chorus or not

    if s.drop:
        for b in boxes[::2]:
            b.flick()
        st["last"] = 0.0
    burst = s.since < 1.9  # the drop's own two beats: all four levers

    if busy and not burst:
        if fight:
            act = (s.scene + 2 * (s.drops > 1)) % 4
            hands = 2 if s.drops > 1 else 1
            kicks, snaps = KICKS[act], SNAPS[act]
        else:  # before the chorus the lever on the front rail is left to the voice, and more join every eight bars
            kicks, snaps = (((1,), ()), ((1,), (2, 6)), ((1, 5), (2, 6)))[min(2, s.opened // 32)]
        late = ear.beat and st["last"] > 1.4  # nothing hit for a while, so go on with the beat
        if ear.kick or ear.snap or late:
            st["hits"] += 1
            st["last"] = 0.0
            who = snaps if ear.snap and not ear.kick or late and st["hits"] % 2 else kicks
            for k in who:
                if boxes[k].age > 0.42 or not boxes[k].on and boxes[k].glow < 0.3:
                    boxes[k].flick()
    if fight and not burst:
        for b in boxes:
            b.step(beats, 0.40, 0.18, 3.0, 1.16, 0.28)
    elif burst:
        for b in boxes:
            b.step(beats, 1.35, 0.3, 1.5, 0.9)
    else:
        quick = min(1.0, st["goes"] / 7)  # crosser every time
        b = boxes[0]
        rest = 5.0 - 4.2 * quick
        if not b.on and b.age > rest and heard and not sulk and b.tip < 0.05 and (h.note or ear.beat and b.age > rest + 2):
            b.flick()
            st["goes"] += 1
        b.step(beats, 3.0 - 2.3 * quick, 2.2 - 1.8 * quick, 0.4 + 0.9 * quick, 0.0)
        for b in boxes[1:]:
            b.step(beats, 0.45, 0.2, 2.4, 1.16, 0.28)
    if h.note:
        st["rattle"] = 1.0
        for b in boxes:
            if b.on:
                b.pulses = b.pulses[-2:] + [0.0]

    # The bass, shut inside: a plum bar on the floor edge that spreads from the middle, on every side
    st["bass"] += (ear.rumble - st["bass"]) * (1 - np.exp(-beats / (0.06 if ear.rumble > st["bass"] else 0.25)))
    shut = st["ground"][st["middle"] < 0.05 + 0.42 * st["bass"]]
    rgb[shut] += c["plum"] * ((0.55 + 0.75 * st["bass"]) * s.drive * alive * s.light * (1 - st["lid"]))

    if st["lid"] > 0.02:  # sulking: a crack under the lid, and drumming fingertips
        k, y = st["lid"], st["y"]
        gap = np.abs(y - 0.80) < 0.015 + 0.085 * h.level
        rgb += c["apricot"] * (gap * k * alive * (0.25 + 0.75 * h.shine) * s.hero_light)[:, None]
        st["drum"] *= np.exp(-beats / 0.35)
        step = int(f.audio.beat * 4) % 4 if ear.beats % 2 else -1
        if step >= 0:
            st["drum"][step] = 1.0
        for i in range(4):
            tap = st["floor"] & (np.abs(st["x"] - 0.29 - 0.14 * i) < 0.045)
            rgb[tap] += c["glove"] * ((0.10 + 0.8 * st["drum"][i]) * k * alive * s.light)

    light = max(0.25, alive) * s.hero_light
    for i, b in enumerate(boxes):
        show = 1.0 if i == 0 else min(1.0, 3 * b.stir)
        if show > 0.15 or b.glow > 0.02:
            much = light if fight or i == 0 else 0.75 * light
            draw(f, rgb, side[i], b, h.level, hands, st["rattle"] if not b.on else 0.0, much, show)
    np.clip(rgb, 0, 1, out=rgb)
