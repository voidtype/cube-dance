"""The skeleton of a snake. One thick line of bone-white vertebrae ratchets along the truss, a notch a
beat, and rows of ribs hang off it on both sides, every rib following the last one round the corners.
The voice is the skull at its head: the jaw drops open with each word, and the word runs down the
ribs as one red-hot pair. When the beat goes away the spine goes dark and only loose ribs drift by.

The drop straightens the spine in a jolt. It stands bolt upright in one post while the ribs slam out
flat on both sides, two faces of the cube thrown open like a book, then stand there shaking with the
kick. It keeps snapping to other posts, lies down along the roof, sheds its skin as two snakes, and by
the second drop there are two spines, back to back, with their ribs locked together.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "BACKBONE", "artist": "Chase & Status/Stormzy", "bpm": 176, "seconds": 166}
SWATCHES = {"bone": "#fff1d2", "old": "#c98f4e", "marrow": "#ff1a12"}
KNOBS = {"ribs": Knob(1.0, 0.3, 1.4), "crawl": Knob(1.0, 0.3, 2.0)}
PADS = {"jolt": Pad("fire", "bone")}
POSTS = ((5, 7), (1, 3), (0, 2), (4, 6))              # floor corner and roof corner
LAID = ((3, 7), (2, 6), (7, 6), (3, 2))               # the roof edges it lies down along


def setup(cube):
    snakes = []
    for start, turn in ((5, 1), (2, 2)):
        snakes.append({"legs": [[start, start ^ (4, 2, 1)[turn]]], "first": 0, "head": 0.6})
    return {"hero": Hero("voice", 250, 1400), "score": Score(), "snakes": snakes, "slam": 99.0, "pose": -1,
            "words": [], "jaw": 0.0, "bend": 0.0}


def sides(a, b):
    """The two ways off an edge, to the edges running next to it."""
    return [d for d in (4, 2, 1) if d != a ^ b]


def grow(cube, snake):
    a, b = snake["legs"][-1]
    ways = [d for d in (4, 2, 1) if d != a ^ b]
    old = {frozenset(leg) for leg in snake["legs"][-3:]}
    ways = [d for d in ways if frozenset((b, b ^ d)) not in old] or ways
    snake["legs"].append([b, b ^ int(ways[int(cube.rng.integers(len(ways)))])])
    if len(snake["legs"]) > 5:
        snake["legs"].pop(0)
        snake["first"] += 1


def render(f, rgb):
    st, c, k, cube = f.state, f.colour, f.knob, f.cube
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        st["words"].clear()
    way = 0 if f.freeze else 1
    alive = min(1.0, 3 * f.energy)
    run, storm = s.drive, s.storm
    bone, old, marrow = c["bone"], c["old"], c["marrow"]
    voice = h.level * h.shine
    st["jaw"] += (voice - st["jaw"]) * (1 - np.exp(-dt / 0.04))
    jaw = st["jaw"]
    if h.note:
        st["words"] = st["words"][-3:] + [0.0]
    st["words"] = [w + beats * 2.2 for w in st["words"] if w < 7]     # in ribs from the skull
    thump = ear.thump * run

    def put(idx, colour, amount):
        """Add light, but only touch the lights that get any."""
        some = np.flatnonzero(amount > 0.004)
        rgb[idx[some]] += np.outer(amount[some], colour).astype(np.float32)

    def hot(number):
        """How much each rib, counted from the skull, is lit by a word on its way down."""
        glow = np.zeros(np.shape(number), np.float32)
        for word in st["words"]:
            glow = np.maximum(glow, (np.abs(number - np.floor(word)) < 0.5) * (1 - word / 9))
        return glow

    def upright(top, bottom, age, flip=0.0, power=1.0, flat=True):
        """A straight spine from its skull at ``top``, with ribs thrown out along both sides."""
        idx, down = cube.route(top, bottom)
        shake = 0.16 * np.exp(-age / 0.9) * np.cos(9 * age) + 0.07 * thump
        # vertebrae: hard blocks with a dark joint between them
        joint = (down * 13 + 0.5) % 1.0
        block = (joint > 0.30) * np.clip((age * 3.5 - down) * 20, 0, 1)
        neck = 0.13 + 0.17 * jaw
        block = block * (down > neck)
        put(idx, bone, block * (0.62 + 0.38 * thump) * alive * power)
        put(idx, marrow, (joint < 0.30) * (down > neck) * (0.45 + 0.55 * ear.rumble) * alive * power)
        # the skull, and the jaw hanging open below it
        skull = (down < 0.115) + (down > neck - 0.035) * (down < neck)
        put(idx, bone, skull * (0.45 + 0.75 * jaw) * alive * s.hero_light * power)
        for d in sides(top, bottom):
            idx, down = cube.route(top ^ d, bottom ^ d)
            spread = np.clip(age * 2.4, 0.02, 1) * (1 - shake)
            place = (down - 0.5) / spread + 0.5
            number = np.round(place * 7 - 0.5 + flip)
            bar = (np.abs(place * 7 - 0.5 + flip - number) * spread < 0.21) & (number >= 0) & (number <= 6)
            warm = hot(number)
            put(idx, (old * 0.35 + bone * 0.45), bar * (1 - warm) * alive * k["ribs"] * power * (0.75 + 0.45 * thump))
            put(idx, (marrow + bone * 0.06), bar * warm * 1.2 * alive * s.hero_light)
            # slammed flat: both ends shoot out along the frame, then break up into ribs
            for end in (top, bottom) if flat else ():
                idx, out = cube.route(end, end ^ d)
                reach = np.clip(age * 3.2, 0, 1)
                solid = (out < reach) & (out > 0.1)
                rib = ((out * 7) % 1.0 < 0.40)
                whole = np.exp(-max(0.0, age - 0.5) / 0.7)
                put(idx, bone, solid * np.where(rib, 0.30 + 0.65 * whole + 0.25 * thump, whole) * alive * k["ribs"] * power)

    def crawl(snake, speed, power, long=2.1, colour=bone):
        """The whole skeleton sliding along its path, ribs on the edges either side of it."""
        # It ratchets: most of the way in the first third of the beat
        push = 0.35 + 2.0 * ear.thump if run > 0.5 else 1.0
        snake["head"] += way * beats * speed * push * k["crawl"]
        while snake["head"] > snake["first"] + len(snake["legs"]):
            grow(cube, snake)
        head = snake["head"]
        for i, (a, b) in enumerate(snake["legs"]):
            idx, along = cube.route(a, b)
            behind = head - (snake["first"] + i + along)
            if behind.min() > long or behind.max() < -0.02:
                continue
            on = (behind > 0) & (behind < long)
            taper = np.clip((long - behind) / 0.8, 0, 1)
            fixed = (snake["first"] + i + along) * 12 % 1.0        # joints stay put as light slides through
            neck = 0.12 + 0.15 * jaw
            block = on & (behind > neck) & (fixed > 0.28)
            show = (0.12 + 0.88 * run) * power
            put(idx, colour, block * taper * (0.5 + 0.35 * thump) * show * alive)
            skull = on & ((behind < 0.10) | (behind > neck - 0.035) & (behind < neck))
            put(idx, bone, skull * (0.55 + 0.65 * jaw) * alive * power * s.hero_light)
            for j, d in enumerate(sides(a, b)):
                idx, along = cube.route(a ^ d, b ^ d)
                behind = head - (snake["first"] + i + along)
                ripple = 0.035 * np.sin(5 * behind - 2 * st["bend"] + 3 * j)
                spot = (behind - 0.24 + ripple) / 0.155           # each rib follows the one before it
                number = np.round(spot)
                size = 0.10 + 0.13 * np.sin(np.pi * np.clip(behind / long, 0, 1))
                bar = (np.abs(spot - number) < size) & (number >= 0) & (behind < long)
                warm = hot(number)
                put(idx, (old * 0.5 + colour * 0.45), bar * (1 - warm) * alive * power * k["ribs"] * (0.6 + 0.35 * thump))
                put(idx, (marrow + bone * 0.06), bar * warm * 1.2 * alive * s.hero_light)

    st["bend"] += way * beats * 0.4
    st["slam"] += beats
    jolt = s.drop or f.pad["jolt"].pressed
    since = ear.beats - s._began
    # From the second drop on the order changes, so no two are alike
    scene = (0, 2, 1, 3)[(s.scene + 2 * (s.drops % 2 == 0) * (s.scene > 0)) % 4]
    if jolt:
        st["slam"] = 0.0
        # The first drop stands up in the front corner. The next has a spine on each side, back to back
        st["pose"] = s.drops % 2 == 0 if s.drop else st["pose"] + 1
    if storm > 0.5 or st["slam"] < 6:
        change = 8 if scene != 3 else 16
        if ear.beat and s.since > 4 and since % change == 0:
            st["pose"] += 1
            st["slam"] = 0.0
        age, pose = st["slam"], st["pose"]
        if scene == 2:                                          # two snakes, loose and fast
            crawl(st["snakes"][0], 0.42, 1.0)
            crawl(st["snakes"][1], 0.36, 0.75, 1.5, old)
        else:
            a, b = LAID[pose % 4] if scene == 1 else POSTS[pose % 4][::-1]
            if pose % 2 and scene == 0 and s.since > 4:
                a, b = b, a                                     # it can stand on its head
            upright(a, b, age)
            if scene == 3 or s.drops >= 2 and scene == 0:                      # back to back, ribs locked together
                far = sum(sides(a, b))
                upright(b ^ far, a ^ far, age, 0.5, 0.8, False)
    else:
        first = s.opened < 16 and not s.drops
        crawl(st["snakes"][0], 0.16 + 0.07 * min(1.0, s.opened / 64), 0.72, 1.3 if first else 2.1)
    rgb *= s.light
    f.light("jolt", bone, 0.3 + 0.7 * storm)
