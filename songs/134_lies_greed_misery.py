"""Three broken neon signs, bent round the cube's frame as giant letters: a lipstick-pink L, an acid-green G
and a cold violet M, each on its own side with its own corners. LIES, GREED, MISERY.

The hero is the current. In the verses the voice feeds it: each phrase strikes the next sign, gas creeping in
from both ends of the glass, and every syllable sends one white slug of current running round the letter. At the
start only the L tries, and fails. Once a drop has broken them, the signs come back with a gap at the fault.
In a breakdown the glass is dead: a torch beam searches the frame, and each letter owns up to its colour only
where the beam cuts it. Just before a drop the gas drains back into the brackets.

Each drop is its own disaster. First the words are read out in three beats, every sign throwing its plate of
light clean through the cube. Then the outer two are thrown at each other and flash white where they meet. Then
all three come on at once with their halves in each other's colours. Then the plates tangle and turn. All end
the same way: a white burn eats the tube from the fault, leaving bare metal that cools from orange to black
while sparks drop down the posts and skid along the floor, and the growling bass chops the glass that's left.
Between them a torn sign swings from its bracket and one arc drags the wrong colours round all three; from the
third drop on, these accidents come in pairs.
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
SPARKS, SLUGS = 10, 6
FACING = ((2, 1), (0, 1), (2, -1))  # the axis each sign looks along, and which way
# Which accident each chorus goes through: 0 burning, 1 torn off, 2 the arc, 3 tangled plates
STORY = ((0, 1), (3, 2), (1, 0, 3, 2), (2, 3, 0, 1))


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
        "axes": np.ascontiguousarray(cube.xyz.T, np.float32),
        "heat": np.zeros(cube.n, np.float32),
        "gas": np.zeros(3), "power": np.zeros(3), "burn": np.full(3, 9.0), "fault": np.array([.5, .5, .5]),
        "now": 0, "rest": 0.0, "held": 0.0, "flow": 0.0, "push": 0.0, "swing": 0.0, "arc": 0.0, "beat": 0, "zap": 0.0,
        "p": np.full((SPARKS, 3), 9.0, np.float32), "v": np.zeros((SPARKS, 3), np.float32), "life": np.zeros(SPARKS), "next": 0, "tries": 0,
        "plate": np.full(3, 9.0), "slug": np.full(SLUGS, 9.0), "way": np.ones(SLUGS), "shot": 0, "torch": 0.0, "turn": 0.0, "short": 9.0,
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


def ignite(st, k, count):
    """Sign k burns through while the next in line stands whole, waiting its turn."""
    whole = st["power"][k] > .5 and st["burn"][k] >= 9
    strike(st, k, True, count)
    if whole:
        st["gas"][k] = 1.0
    k = (k + 1) % 3
    st["power"][k], st["burn"][k], st["gas"][k] = 1.0, 9.0, 0.0


def mix(rgb, masks, colours, arc):
    """Hard shapes in their own colours, and white where two of them cross."""
    total = sum(masks)
    crossed = np.clip(total - 1, 0, 1)[:, None]
    for m, col in zip(masks, colours):
        rgb += m[:, None] * (1 - crossed) * np.asarray(col, np.float32)
    rgb += crossed * (1.25 * np.asarray(arc, np.float32))


def tangle(st, zap, three):
    """Sheets through the middle that turn an eighth on every beat, each about its own axis."""
    a = np.pi / 4 * (st["beat"] - (1 - min(1.0, st["turn"] / .45)) ** 3)
    x, y, z = st["axes"]
    ca, sa, cb, sb = (float(v) for v in (np.cos(a), np.sin(a), np.cos(a + np.pi / 4), np.sin(a + np.pi / 4)))
    half = float(.20 + .09 * zap)
    sheets = [ca * x + sa * z, sa * y - ca * z]
    if three:
        sheets.append(cb * y + sb * x)
    return [inside(np.abs(d) - half, .012) for d in sheets]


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
        st["short"] = 9.0
        st["plate"][:] = st["slug"][:] = 9.0
    raging = s.storm > 0.6 and s.drive > .4
    first = not s.drops and st["tries"] < 4
    dead = s.calm > 6 and not raging and not first
    st["held"] += beats
    st["rest"] = 0.0 if voice.on else st["rest"] + beats
    st["push"] = 1.0 if voice.note else st["push"] * np.exp(-beats / .7)
    st["zap"] = 1.0 if bass.note else st["zap"] * np.exp(-beats / .45)
    act = max(s.drops, 1) - 1
    story = STORY[act % 4]
    accident = story[max(s.scene, 0) % len(story)] if raging else -1
    late = act >= 2
    slam = s.since < 4 and s.drops > 0
    kind = act % 4 if slam else -1
    st["turn"] = 0.0 if ear.beat or s.drop else st["turn"] + beats
    st["plate"] += beats
    st["short"] += beats

    # --- who's lit ------------------------------------------------------------------
    if s.drop:
        st["beat"], st["turn"] = 1, 1.0 if act % 4 == 3 else 0.0
        st["power"][:] = 0
        heat[:] = 0
        st["slug"][:] = 9.0
        for k in ((0,), (2, 0), (0, 1, 2), ())[act % 4]:
            strike(st, k, False)
            st["gas"][k] = 1.0
            if act % 4 < 2:
                st["plate"][k] = 0.0
    elif ear.beat:
        st["beat"] += 1
        n = st["beat"]
        if slam and n < 4:
            for k in ((n - 1,), (1,) if n == 2 else (), (), ())[kind]:
                strike(st, k, False)
                st["plate"][:] = 9.0
                st["gas"][k], st["plate"][k] = 1.0, 0.0
        elif slam and n == 4:  # all three blow
            for k in range(3):
                strike(st, k, True, 5)
        elif accident == 0 and n % 2 == 0:
            ignite(st, (n // 2) % 3, 4)
            if n % 4 == 0:
                st["plate"][st["now"]] = 0.0
        elif accident == 1 and n % 8 == 0:
            strike(st, (n // 8) % 3, False)
        elif accident == 2 and n % 4 == 0:
            ignite(st, (n // 4) % 3, 3)
    if not raging and not slam and not dead and alive > .2:
        phrase = voice.note and st["held"] > 3 and st["rest"] + st["held"] > 7
        if phrase or st["held"] > 16:
            st["tries"] += 1
            strike(st, 0 if first else (st["now"] + 1) % 3, False)
    if f.pad["short"].pressed:
        for k in range(3):
            strike(st, k, True, 4)
        st["short"] = 0.0
    shorted = st["short"] < 4  # the pad's burn shows whatever else is going on

    # Every syllable is a slug of current that runs the length of the letter
    if voice.note and not raging and not slam and alive > .2:
        i = st["shot"] = (st["shot"] + 1) % SLUGS
        st["slug"][i], st["way"][i] = 0.0, 1 if i % 2 else -1
    st["slug"] += beats * .30
    brown = float(np.clip((s.togo - 1) / 4, 0, 1))  # the gas drains away before a drop

    # --- the glass ------------------------------------------------------------------
    st["flow"] += beats * (.25 + .9 * bass.level)
    heat *= np.exp(-beats / 1.15)
    st["gas"] += beats * (4.0 if raging or slam else .8)
    st["burn"] += beats * (.42 if slam else .3)
    for k, (idx, u, off) in enumerate(st["tubes"]):
        col = c[NAMES[k]]
        mine = k == st["now"]
        ends = np.minimum(u, 1 - u)
        # The electrodes: always a little warm, so a dead sign still has its brackets
        rgb[idx] += (inside(ends - .025, .006) * (.10 + .25 * mine * st["push"]) * (.4 + .6 * alive))[:, None] * c["ember"]
        if raging or slam:
            if not shorted and (accident in (1, 3) and not slam or kind == 3 and st["beat"] < 4):
                continue  # torn off the wall, drawn below
            keep = 1.0
        else:
            keep = 1.0 if mine or shorted else np.exp(-beats / .8)
        st["power"][k] *= keep
        power = st["power"][k]
        if mine and not raging and not slam:
            for go, way in zip(st["slug"], st["way"]):
                if go < 1:
                    rgb[idx] += (1.1 * inside(np.abs((u if way > 0 else 1 - u) - go) - .028, .004))[:, None] * c["arc"]
        if power < .02:
            continue
        reach = min(1.0, st["gas"][k]) * .52
        if not raging and not slam:
            if dead and not shorted:  # one thin thread, wandering
                if not mine:
                    continue
                mid = .5 + .42 * np.sin(st["flow"] * 1.1)
                lit = inside(np.abs(u - mid) - .10 - .16 * voice.level, .02) * (.55 + .55 * voice.level)
                rgb[idx] += (lit * inside(off - .17, .02))[:, None] * (.8 * col + .2 * c["arc"]) * f.knob["neon"]
                continue
            if first:  # it tries, and can't
                reach *= .25 + .55 * st["push"] * voice.level + .2 * ear.thump
        if not slam:
            reach *= brown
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
            glow = 1.0 if mine or kind > 0 else .3
            if kind == 0 and st["beat"] == 1:  # the very first word is overloaded
                col = col + .55 * c["arc"]
            if kind == 2:  # the halves are wired to the wrong signs, and swap on every beat
                other = (u > st["fault"][k]) ^ (st["beat"] % 2 == 0)
                if st["beat"] == 1:  # first every sign whole, in its own colour and overloaded
                    other[:] = False
                glow = 1.15
                col = np.where(other[:, None], c[NAMES[(k + 1) % 3]], c[NAMES[k]])
                if st["beat"] > 1:
                    lit *= front > .03 + .12 * min(1.0, st["turn"])  # torn open, then slammed shut
        elif raging:  # next to burn: the whole letter, solid, swelling with the bass
            glow = .75 + .2 * st["zap"]
        else:
            glow = .34 + .26 * voice.level + .30 * st["push"]
            if s.drops:  # mended badly
                lit *= front > .07
                rgb[idx] += (.5 * skin(front - .07, .02) * power)[:, None] * c["ember"]
        core = inside(off - .12, .02)[:, None] * (1.1 if slam and mine else 1.0)
        rgb[idx] += (lit * glow * power)[:, None] * (col + core * .35 * c["arc"]) * f.knob["neon"]

    if dead:
        # A torch searching the frame. The letters own up to their colours only where it cuts them
        st["torch"] += beats * .16
        q = st["torch"]
        lean = .75 * np.sin(q * .43 + .6)
        tilt = np.array([np.cos(lean) * np.cos(q * .31), np.sin(lean), np.cos(lean) * np.sin(q * .31)], np.float32)
        beam = inside(np.abs(st["xyz"] @ tilt - float(1.35 * np.sin(q))) - float(.07 + .10 * voice.level), .012) * alive
        rgb += (.16 * beam)[:, None] * c["arc"]
        for k, (idx, _, _) in enumerate(st["tubes"]):
            rgb[idx] += ((.7 + .3 * st["push"]) * beam[idx])[:, None] * c[NAMES[k]]

    # The plates of light the signs throw: out of their own side, through the cube, onto the far one
    flying = np.flatnonzero(st["plate"] < 1.1)
    if len(flying) and (slam or raging):
        masks, thick = [], .24
        opening = kind == 0 and st["beat"] == 1  # the first word fills its whole side at once
        for k in flying:
            axis, way = FACING[k]
            go = st["plate"][k]
            there = H * (1 - 2 * min(1.0, go / .9))
            masks.append(inside(np.abs(way * st["axes"][axis] - float(there)) - float(.48 if opening else thick * min(1.0, .3 + 2.5 * go, 4 * (1.1 - go))), .012))
        mix(rgb, masks, [c[NAMES[k]] + .3 * opening * c["arc"] for k in flying], c["arc"])
    if kind == 3 and st["beat"] < 4 or accident == 3 and not slam:
        cut = tangle(st, st["zap"] if not slam else 1.0, late)
        mix(rgb, cut, [c[NAMES[k]] * (.75 + .3 * st["zap"]) for k in (1, 0, 2)], c["arc"])
        if ear.beat and st["beat"] % 2 == 0:
            throw(st, st["beat"] // 2 % 3, 2)

    # --- the other accidents ---------------------------------------------------------
    if raging and not slam:
        if accident == 1:
            # A sign hanging by one bracket: a hard sheet swinging from a top edge
            st["swing"] += beats * np.pi / 4
            masks, signs = [], [st["now"], (st["now"] + 1) % 3][:1 + late]
            half = float(.20 + .16 * st["zap"])
            for j, k in enumerate(signs):
                angle = 1.05 * np.sin(st["swing"] + j * np.pi / 2)
                hang = ((-H, H, 0), (H, H, 0), (0, H, -H))[k]
                p = turned(st["xyz"], yaw=np.pi / 2 if k == 2 else 0.0, at=hang)
                along = np.abs(float(np.sin(angle)) * p[:, 1] + float(np.cos(angle)) * p[:, 0])
                far = np.hypot(p[:, 0], p[:, 1])
                sheet = inside(along - half, .015)
                masks.append(sheet * ((far * float(1.2 + 2 * bass.pitch) - float(st["flow"])) % 1 < .75))
                rgb += (.8 * skin(along - half, .04) * st["zap"])[:, None] * c["arc"]
                heat[:] = np.maximum(heat, .55 * sheet * (far > 2.2))
            mix(rgb, masks, [c[NAMES[k]] * (.8 + .3 * st["zap"]) for k in signs], c["arc"])
        elif accident == 2:
            # One arc dragged through all three, end to end, in the wrong colour
            st["arc"] = (st["arc"] + beats * .375) % 3
            for j, (idx, u, off) in enumerate(st["tubes"]):
                gap = (st["arc"] - j - u) % (1.5 if late else 3)  # later there are two of them
                tail = (gap < .42 + .3 * st["zap"]) & ((u * 14 + off * 9) % 1 < .7)
                rgb[idx] += tail[:, None] * c[NAMES[(j + 1) % 3]] * (1 - gap / .8)[:, None] * f.knob["neon"]
                head = inside(gap - .07, .01)
                rgb[idx] += (1.2 * head)[:, None] * c["arc"]
                heat[idx] = np.maximum(heat[idx], head)

    # --- bare metal, cooling ------------------------------------------------------------
    hot = np.flatnonzero(heat > .22)  # below that it's black, not brown
    warm = (heat[hot] - .22) / .78
    metal = np.stack((warm ** .7, .42 * warm * warm, .25 * warm ** 5), 1)
    rgb[hot] += metal * float(.8 * f.knob["burn"])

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
