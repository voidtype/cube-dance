"""Three broken neon signs, bent round the cube's frame as giant letters: a lipstick-pink L, an acid-green G
and a cold violet M, each on its own side with its own corners. LIES, GREED, MISERY.

The hero is the current. In the verses the voice feeds it: each phrase strikes the next sign, gas creeping in
from both ends of the glass, and every syllable pushes it brighter. At the start only the L tries, and fails.
In a breakdown the glass is dead: a last thread of gas wanders through one sign while its brackets smoulder.

On the drop the three words slam on in three beats, and then they short out. A white burn eats the tube both
ways from the fault, leaving bare metal that cools from orange to red to black while sparks drop down the posts
and skid along the floor. The growling bass chops the glass still ahead of the burn into buzzing pieces.
Later scenes and the next drops change the accident: a sign torn off its bracket swings through the cube, lit
only where it cuts the frame; then the signs short into each other and one arc drags the wrong colours round
all three.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, skin, turned

API = 1
SONG = {"title": "06 - Lies Greed Misery (Dirtyphonics remix)", "artist": "", "bpm": 175, "seconds": 290}
SWATCHES = {"lies": "#ff0a5c", "greed": "#8dff00", "misery": "#4a22ff", "arc": "#d8ecff", "ember": "#ff4a00"}
KNOBS = {"neon": Knob(1.0, 0, 1.5), "burn": Knob(1.0, 0, 1.5), "sparks": Knob(1.0, 0, 1.5)}
PADS = {"short": Pad("fire", "arc"), "blackout": Pad("hold", "ember")}
NAMES = ("lies", "greed", "misery")
H = 1.26
# Each letter as one bent tube, read from outside its own side of the cube
LETTERS = (
    [(-H, H, H), (-H, -H, H), (H * .8, -H, H)],                                            # L, the front
    [(H, H, -H), (H, H, H), (H, -H, H), (H, -H, -H), (H, -.1, -H)],                        # G, the right
    [(H * .8, -H, -H), (H * .8, H, -H), (0, .3, -H), (-H, H, -H), (-H, -H, -H)],           # M, the back
)
SPARKS = 10


def bend(xyz, points):
    """The lights on a bent tube: which they are, how far along it (0-1), and how far off its middle."""
    points = np.array(points, np.float32)
    best, along, done = np.full(len(xyz), 9.0), np.zeros(len(xyz)), 0.0
    for a, b in zip(points[:-1], points[1:]):
        long = np.linalg.norm(b - a)
        k = np.clip((xyz - a) @ (b - a) / long**2, 0, 1)
        gap = np.linalg.norm(xyz - a - k[:, None] * (b - a), axis=1)
        near = gap < best
        best[near], along[near] = gap[near], done + k[near] * long
        done += long
    on = np.flatnonzero(best < 0.27)
    return on, (along[on] / done).astype(np.float32), best[on].astype(np.float32)


def setup(cube):
    tubes = [bend(cube.xyz, p) for p in LETTERS]
    top = [(-H, H, -H), (H, H, -H)]
    bar = bend(cube.xyz, top)  # the M's crossbar, filled from both posts
    idx, u, off = tubes[2]
    new = ~np.isin(bar[0], idx)
    tubes[2] = (np.r_[idx, bar[0][new]], np.r_[u, 0.29 + 0.38 * (1 - bar[1][new])].astype(np.float32), np.r_[off, bar[2][new]])
    return {
        "voice": Hero("voice", 300, 1300), "bass": Hero("bass"), "score": Score(), "at": Place(cube),
        "tubes": tubes, "rng": cube.rng, "xyz": cube.xyz.astype(np.float32),
        "heat": np.zeros(cube.n, np.float32),
        "gas": np.zeros(3), "power": np.zeros(3), "burn": np.full(3, 9.0), "fault": np.array([.5, .5, .5]),
        "now": 0, "rest": 0.0, "held": 0.0, "flow": 0.0, "push": 0.0, "swing": 0.0, "arc": 0.0, "beat": 0, "zap": 0.0,
        "p": np.full((SPARKS, 3), 9.0, np.float32), "v": np.zeros((SPARKS, 3), np.float32), "life": np.zeros(SPARKS), "next": 0, "tries": 0, "order": 1,
        "low": np.flatnonzero((cube.xyz[:, 1] < -1) | Place(cube).post),
    }


def throw(st, k, count):
    """Sparks from sign k's fault. They fall down the nearest post and skid along the floor."""
    idx, u, _ = st["tubes"][k]
    here = st["xyz"][idx[np.abs(u - st["fault"][k]).argmin()]]
    for _ in range(count):
        i = st["next"]
        st["next"] = (i + 1) % SPARKS
        post = np.sign(here + 1e-3) * H
        if st["rng"].random() < .4:  # some jump to the post beside it
            post[st["rng"].choice([0, 2])] *= -1
        st["p"][i] = (post[0], max(here[1], .2) + st["rng"].uniform(-.3, .5), post[2])
        st["v"][i] = (0, st["rng"].uniform(-1, .7), 0)
        st["life"][i] = 1.0


def strike(st, k, burning, count=4):
    st["now"], st["held"] = k, 0.0
    st["gas"][k], st["power"][k] = 0.0, 1.0
    st["burn"][k] = 0.0 if burning else 9.0
    st["fault"][k] = st["rng"].uniform(.2, .8)
    if burning:
        throw(st, k, count)


def render(f, rgb):
    st, c = f.state, f.colour
    voice, bass = st["voice"], st["bass"]
    s = st["score"].follow(f, voice)
    ear, span = s.ear, s.span
    bass.hear(f.audio, ear, f.dt, span)
    way = 0.0 if f.freeze else 1.0
    beats, alive = way * f.dt / span, min(1.0, 3 * f.energy)
    heat, rng = st["heat"], st["rng"]
    if f.discontinuity:
        heat[:] = 0
        st["life"][:] = 0
        st["gas"][:] = st["power"][:] = 0
        st["burn"][:] = 9.0
        st["tries"] = 0
    raging = s.storm > 0.6 and s.drive > .4
    dead = s.calm > 6 and not raging
    first = not s.drops and st["tries"] < 4
    st["held"] += beats
    st["rest"] = 0.0 if voice.on else st["rest"] + beats
    st["push"] = 1.0 if voice.note else st["push"] * np.exp(-beats / .7)
    st["zap"] = 1.0 if bass.note else st["zap"] * np.exp(-beats / .45)
    accident = (max(s.drops, 1) - 1 + max(s.scene, 0)) % 3 if raging else -1
    slam = s.since < 4 and s.drops > 0

    # --- who's lit ------------------------------------------------------------------
    if s.drop:
        st["beat"] = 0
        st["power"][:] = 0
        heat[:] = 0
        st["order"] = 1 if s.drops % 2 else -1  # the second time it's read backwards
        for k in range(3):
            strike(st, k, False)
        st["now"], st["gas"][:] = 1 - st["order"], .6
    elif ear.beat:
        st["beat"] += 1
        n = st["beat"]
        if slam and n < 3:
            strike(st, 1 + (n - 1) * st["order"], False)
            st["gas"][st["now"]] = .6
        elif slam and n == 3:  # all three blow
            for k in range(3):
                strike(st, k, True, 5)
        elif accident == 0 and n % 2 == 0:
            strike(st, (n // 2) % 3, True)
        elif accident == 1 and n % 8 == 0:
            strike(st, (n // 8) % 3, False)
        elif accident == 2 and n % 4 == 0:
            strike(st, (n // 4) % 3, True, 3)
    if not raging and not slam and not dead and alive > .2:
        phrase = voice.note and st["held"] > 3 and st["rest"] + st["held"] > 7
        if phrase or st["held"] > 16:
            st["tries"] += 1
            strike(st, 0 if first else (st["now"] + 1) % 3, False)
    if f.pad["short"].pressed:
        for k in range(3):
            strike(st, k, True, 4)

    # --- the glass ------------------------------------------------------------------
    st["flow"] += beats * (.25 + .9 * bass.level)
    heat *= np.exp(-beats / 1.9)
    st["gas"] += beats * (4.0 if raging or slam else .8)
    st["burn"] += beats * (.42 if accident != 2 else .3)
    for k, (idx, u, off) in enumerate(st["tubes"]):
        col = c[NAMES[k]]
        mine = k == st["now"]
        ends = np.minimum(u, 1 - u)
        # The electrodes: always a little warm, so a dead sign still has its brackets
        rgb[idx] += (inside(ends - .025, .006) * (.10 + .25 * mine * st["push"]) * (.4 + .6 * alive))[:, None] * c["ember"]
        if raging or slam:
            if accident == 1 and not slam:
                continue  # torn off the wall, drawn below
            keep = 1.0
        else:
            keep = 1.0 if mine else np.exp(-beats / .8)
        st["power"][k] *= keep
        power = st["power"][k]
        if power < .02:
            continue
        reach = min(1.0, st["gas"][k]) * .52
        if not raging and not slam:
            if dead:  # one thin thread, wandering
                if not mine:
                    continue
                mid = .5 + .42 * np.sin(st["flow"] * 1.1)
                lit = inside(np.abs(u - mid) - .10 - .16 * voice.level, .02) * (.55 + .55 * voice.level)
                rgb[idx] += (lit * inside(off - .17, .02))[:, None] * (.8 * col + .2 * c["arc"]) * f.knob["neon"]
                continue
            if first:  # it tries, and can't
                reach *= .25 + .55 * st["push"] * voice.level + .2 * ear.thump
        lit = inside(ends - reach, .008)
        front = np.abs(u - st["fault"][k])
        burn = st["burn"][k]
        if burn < 1.2:
            lit *= front > burn
            edge = skin(front - burn, .035)
            heat[idx] = np.maximum(heat[idx], edge)
            # The bass chops what's left of the tube
            bits = 3 + int(5 * bass.pitch)
            lit *= (u * bits + st["flow"]) % 1 < .82 - .5 * st["zap"]
            rgb[idx] += (1.3 * edge)[:, None] * c["arc"] * f.knob["burn"]
            glow = .95
        elif burn < 9:
            continue
        elif slam:
            glow = (1.0 if mine else .22)
        else:
            glow = .42 + .28 * voice.level + .40 * st["push"]
        core = inside(off - .12, .02)[:, None] * (1.1 if slam and mine else 1.0)
        rgb[idx] += (lit * glow * power)[:, None] * (col + core * .35 * c["arc"]) * f.knob["neon"]

    # --- the other accidents ---------------------------------------------------------
    if raging and not slam:
        if accident == 1:
            # A sign hanging by one bracket: a hard sheet swinging from a top edge
            k = st["now"]
            st["swing"] += beats * np.pi / 4
            angle = 1.05 * np.sin(st["swing"])
            hang = ((-H, H, 0), (H, H, 0), (0, H, -H))[k]
            p = turned(st["xyz"], yaw=np.pi / 2 if k == 2 else 0.0, at=hang)
            along = np.sin(angle) * p[:, 1] + np.cos(angle) * p[:, 0]
            drop = np.hypot(p[:, 0], p[:, 1])
            sheet = inside(np.abs(along) - .13 - .16 * st["zap"], .015)
            chop = (drop * (1.2 + 2 * bass.pitch) - st["flow"]) % 1 < .75
            rim = skin(np.abs(along) - .13 - .16 * st["zap"], .04)
            rgb += (sheet * chop * (.75 + .3 * st["zap"]))[:, None] * c[NAMES[k]] * f.knob["neon"]
            rgb += (.8 * rim * st["zap"])[:, None] * c["arc"]
            heat[:] = np.maximum(heat, .55 * sheet * (drop > 2.2))
        elif accident == 2:
            # One arc dragged through all three, end to end, in the wrong colour
            st["arc"] = (st["arc"] + beats * .375) % 3
            for j, (idx, u, off) in enumerate(st["tubes"]):
                gap = (st["arc"] - j - u) % 3
                tail = (gap < .42 + .3 * st["zap"]) & ((u * 14 + off * 9) % 1 < .7)
                rgb[idx] += tail[:, None] * c[NAMES[(j + 1) % 3]] * (1 - gap / .8)[:, None] * f.knob["neon"]
                head = inside(gap - .07, .01)
                rgb[idx] += (1.2 * head)[:, None] * c["arc"]
                heat[idx] = np.maximum(heat[idx], head)

    # --- bare metal, cooling ------------------------------------------------------------
    metal = heat[:, None] ** np.array([.9, 2.0, 5.0], np.float32) * np.array([1.0, .42, .25], np.float32)
    rgb += metal * (.75 * f.knob["burn"])

    # --- sparks ---------------------------------------------------------------------------
    if not raging and not dead and not first and ear.snap and alive > .3:
        throw(st, st["now"], 1)
    p, v, life = st["p"], st["v"], st["life"]
    life -= beats / 4.5
    v[:, 1] -= np.where(p[:, 1] > -H, 1.5, 0) * beats
    p += v * beats
    for i in np.flatnonzero((p[:, 1] < -H) & (life > 0)):  # the floor: off along a rail
        p[i, 1], v[i] = -H, 0
        way_out = rng.choice([0, 2])
        v[i, way_out] = -np.sign(p[i, way_out]) * rng.uniform(.8, 1.7)
    live = np.flatnonzero(life > 0)
    if len(live):
        low = st["low"]
        near = st["xyz"][low]
        close = np.zeros(len(low), np.float32)
        for i in live:
            d = near - p[i]
            close = np.maximum(close, np.clip(1.6 - np.einsum("ij,ij->i", d, d) / .012, 0, 1) * min(1, 2 * life[i]))
        rgb[low] += close[:, None] * (.6 * c["ember"] + .5 * c["arc"]) * f.knob["sparks"]

    rgb *= s.hero_light if dead else s.light
    if f.pad["blackout"].active:
        rgb *= .04
