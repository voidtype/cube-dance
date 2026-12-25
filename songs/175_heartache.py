"""A broken neon heart that keeps restarting. Seen corner-on, six edges of a cube ARE a heart: its point is
a bottom corner, its notch the top corner above it, and the dark post between them is the crack.

Ideas, and how they look:
1. The tube. Intro: only one half works, buzzing, one more length of glass each act; the other half tries
   to strike on the kick and dies by its electrode. Now and then it nearly catches.
2. Lub-dub. In the choruses one half beats on the kick, the other on the snare. In the verses only one half
   is alive at a time, handing over each bar, while drops of blood crawl through the dead one.
3. The voice is plasma: each syllable is a white-hot arc in the glass that slides with the tune, high notes
   near the notch, with a black gap cut on both sides of it.
4. Heartache. In the breakdown the glass is dead, and one violet pulse limps round it like a monitor. Later a
   pink one comes the other way: they pass, flash, and lose each other. Then a thin sheet turns through it all.
Each drop slams the glass on at once, white-hot, after the dark. What happens to the heart is the story:
(1) it strikes whole and cracks, (2) it's torn in two, on opposite sides of the cube, and the lost half has
the wrong gas, violet, (3) two solid hearts burst through each other, ice where they meet, (4) it's in
splinters, streaming up the glass, (5) it heals: both halves red, and the crack is welded into one white line."""
import numpy as np
from cube_dance.songkit import Hero, Score, Walkers, slab, turned

API = 1
SONG = {"title": "BCee Feat. Ad-Apt - Heartache", "artist": "", "bpm": 172, "seconds": 347}
SWATCHES = {"heart": "#ff0c38", "pink": "#ff3c96", "violet": "#7432ff", "ice": "#d2ecff", "electrode": "#ff5a10"}
WHOLE, SOLID, TORN, SPLINTERS, HEALED, VERSE = range(6)
FIRST = (WHOLE, TORN, SOLID, SPLINTERS, HEALED)   # what each drop does to the heart
FRONTS = ((1, 1), (0, 1), (0, 0), (1, 0))  # which post is the crack, as x and z


def solid(p):
    """How big a heart has to be for its skin to reach each light."""
    d = p / np.linalg.norm(p, axis=1, keepdims=True)
    r = np.linspace(0.3, 1.8, 160)[:, None]
    a, v, b = (d[:, i][None] * r for i in range(3))
    body = a * a + v * v + 2.25 * b * b - 1
    body = body * body * body - (a * a + 0.1125 * b * b) * v * v * v
    last = len(r) - 1 - (body < 0)[::-1].argmax(axis=0)
    return (np.linalg.norm(p, axis=1) / r[last, 0]).astype(np.float32)


def setup(cube):
    hearts = []
    for x, z in FRONTS:
        low, high = 4 * x + z, 4 * x + z + 2
        u = np.full(cube.n, 9.0, np.float32)
        side = np.zeros(cube.n, int)
        for half, flip in enumerate((4, 1)):
            stops = (low, low ^ flip, high ^ flip, high)
            for step, (a, b) in enumerate(zip(stops, stops[1:])):
                idx, far = cube.route(a, b)
                pa, pb = cube.corner_xyz[a], cube.corner_xyz[b]
                along = (pb - pa) / np.linalg.norm(pb - pa)
                off = cube.xyz[idx] - pa
                near = np.linalg.norm(off - np.outer(off @ along, along), axis=1) < 0.17
                u[idx[near]], side[idx[near]] = (step + far[near]) / 3, half
        idx, far = cube.route(high, low)
        crack = np.full(cube.n, 9.0, np.float32)
        near = np.linalg.norm(cube.xyz[idx][:, [0, 2]] - cube.corner_xyz[low][[0, 2]], axis=1) < 0.2
        crack[idx[near]] = far[near]
        front = np.array([2 * x - 1, 0, 2 * z - 1]) / np.sqrt(2)
        right = np.array([front[2], 0, -front[0]])
        across = cube.xyz @ right
        # which half of the solid goes with which half of the tube
        if across[(side == 1) & (u < 2)].mean() < 0:
            across = -across
        size = solid(np.stack((across, cube.xyz[:, 1], cube.xyz @ front), 1) + 1e-4)
        jag = np.abs((crack * 7) % 1 - 0.5) * 2 - 0.5
        lean = (cube.xyz @ right) - cube.corner_xyz[low] @ right
        jag = np.abs(lean - 0.12 * jag) < 0.07
        hearts.append((u, side, crack, jag, size, across > 0))
    return {"hero": Hero("voice", 280, 1000), "score": Score(), "hearts": hearts, "beat": np.zeros(2),
            "shell": [], "notes": [], "clock": 0.0, "half": 0, "seen": 0, "strike": 9.0, "dead": False,
            "shards": Walkers(cube, 7),
            "verse": False, "low": 0.0, "xyz": cube.xyz.astype(np.float32)}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, go = s.ear, f.dt / s.span
    if f.discontinuity:
        st["notes"].clear(), st["shell"].clear()
        st["beat"][:] = 0
        st["verse"] = False
    alive = min(1.0, 4 * f.energy)
    st["clock"] += go
    clock = st["clock"]
    st["beat"] *= np.exp(-go / 0.6)
    if s.drop:
        st["shell"].clear(), st["notes"].clear()
    for half, hit in enumerate((ear.kick or s.drop, ear.snap or s.drop)):
        if hit:
            st["beat"][half] = 1.0
            st["shell"].append([half, 0.0])
    st["shell"] = [[k, age + go] for k, age in st["shell"] if age < 2.2][-6:]
    storm, scene = s.storm, s.scene
    live = storm > (0.3 if s.drops else 0.4)
    # Score keeps a verse at about half a storm. Wait for it to stay there: a chorus dips for a moment too.
    st["low"] = st["low"] + go if storm < 0.75 and s.drive > 0.7 else 0.0
    if s.since < 20 or storm > 0.8:
        st["verse"] = False
    elif st["low"] > 4:
        st["verse"] = True
    count = ear.beats - s._began
    act = (s.drops - 1) % 5 if s.drops else 0
    if not live:
        look = None
    elif st["verse"]:
        look = VERSE
    elif scene == 0:
        look = FIRST[act]
    else:                                                       # the first chorus has three looks, the others four
        look = (FIRST[act] % 4 + scene) % (3 if act == 0 else 4)
    fail = look in (WHOLE, TORN) and s.since > 24 and count % 32 >= 28   # half of it dies for a bar
    if st["dead"] and not fail or s.drop:
        st["strike"] = 0.0
    st["dead"] = fail
    st["strike"] += go
    st["half"] = (scene + s.drops) % 2
    turn = (0, 3, 0, 1, 0, 2)[scene % 6]                       # home, then a look round the cube
    torn = look == TORN or look is None and s.drops and s.drive < 0.5
    here, away = st["hearts"][turn], st["hearts"][(turn + 2) % 4]
    # each half as its lights and how far along they are. Torn, the second one is on the far side.
    glass = [(np.flatnonzero((x[1] == k) & (x[0] < 2)), x[0]) for x, k in ((here, 0), (away, 0) if torn else (here, 1))]
    glass = [(mine, u[mine]) for mine, u in glass]
    w = away[0]                                                 # the back's floor and roof edges: the posts are shared
    back = [np.flatnonzero((away[1] == k) & (w < 2) & (np.abs(w - 0.5) > 0.16)) for k in (0, 1)]
    healed = s.drops and act == 4
    paint = np.stack((c["heart"], c["heart"] if healed else c["violet"] if s.drops > 1 else c["pink"]))
    dim = 1 - 0.35 * h.shine
    bad = st["half"]
    fresh = max(0.0, st["strike"] - 2)
    rest = 0.36 + 0.34 * np.exp(-fresh / 2)                      # freshly struck gas burns hot
    buzz = 0.72 + 0.28 * np.sin(clock * 2.1) * np.sin(clock * 5.3)
    bar = count % 4 + f.audio.beat
    slam = s.since < 2                                          # the first two beats of a drop: all of it, at once
    hot = 0.8 * np.exp(-s.since / (1.5 if healed else 0.6)) if slam else 0.0

    for half, (mine, v) in enumerate(glass):
        ink = paint[half] + (c["ice"] - paint[half]) * hot
        beat = st["beat"][half]
        if look == VERSE:                                       # one half lives at a time
            if (count // 4) % 2 == half:
                level = (0.42 + 0.48 * beat) * (bar < 3.75) * dim
                rgb[mine] += ((v < 2.2 * bar) * level)[:, None] * paint[half]
                rgb[back[half]] += ((w[back[half]] < 2.2 * bar) * level)[:, None] * paint[half]   # and its twin behind
            else:
                cells = (v * 3 - clock / 4 - 0.12 * beat) % 1   # blood, shoved along by its own drum
                rgb[mine] += ((cells < 0.09) * (0.5 + 0.5 * beat))[:, None] * paint[half]
        elif live:
            front = st["strike"] * 0.8                          # gas races up from the point
            if slam:
                lit = np.ones(len(v))
            else:
                lit = ((v < front) | (s.since < 4)) * (rest + (1 - rest) * beat ** 1.3)
            if look == TORN and not slam:                       # the lost half never goes out, or nobody finds it
                lit = np.maximum(lit, 0.55 * (v < front))
            if look == SPLINTERS:                               # pieces of it stream up, and jump on the drum
                piece = (v * 4.5 - clock / 2 + 0.5 * half) % 1
                whole = s.since < 1                             # it lights whole for one beat, and bursts
                lit = ((piece < 0.6) | whole) * (1.0 if slam else 0.55 + 0.45 * beat)
                far = back[half]
                piece = (w[far] * 4.5 + clock / 2) % 1          # and rain down the back of the cube, colours crossed
                rgb[far] += (((piece < 0.45) | whole) * (1.0 if slam else 0.25 + 0.65 * st["beat"][1 - half]))[:, None] * paint[1 - half]
            elif look == SOLID and not slam:
                lit = (np.abs(v - 0.5) > 0.44) * 0.5            # only its two ends: the solid has the stage
            elif look == HEALED and not slam:
                lit = np.full(len(v), 0.3 + 0.7 * st["beat"].max() ** 1.3)   # at last they beat together
            if fail and half == bad:
                lit = (np.abs(v - 0.5) > 0.46) * 0.5 * buzz    # just the electrodes
            rgb[mine] += (lit * (1.0 if slam else dim))[:, None] * ink
            if front < 1.3 and s.since > 4:
                rgb[mine] += (np.abs(v - front) < 0.06)[:, None] * c["ice"]
        elif s.drive > 0.4:                                      # one half works, a length more each act
            if half != bad:
                reach = min(3, 1 + s.opened // 24) / 3
                sick = np.where(v > reach - 1 / 3, buzz, 0.85)
                level = (0.45 + 0.45 * st["beat"][0]) * dim
                rgb[mine] += ((v < reach) * sick * level)[:, None] * paint[half]
                rgb[back[half]] += ((w[back[half]] < reach) * level)[:, None] * paint[half]   # its twin, across the cube
            else:
                nearly = s.opened > 48 and s.opened % 16 == 15   # it tries, and falls back. Once in a while it nearly catches
                reach = (0.92 if nearly else 0.05 + 0.24 * st["beat"][0])
                lit = (v < reach) * st["beat"][0] * (1 if not nearly else (v * 12) % 1 < 0.6)
                rgb[mine] += lit[:, None] * c["electrode"]
            rgb[mine] += ((np.abs(v - 0.5) > 0.47) * 0.35)[:, None] * c["electrode"]
        else:                                                    # dead glass, one limping pulse
            rgb[mine] += ((v * 9 % 1 < 0.12) * 0.2)[:, None] * c["violet"]
            lap = (clock / 8) % 1
            lap = lap + 0.035 * np.sin(2 * np.pi * lap * 8)      # lub-dub, rest
            spot = v / 2 if half == 0 else 1 - v / 2
            behind = (lap - spot) % 1
            rgb[mine] += ((behind < 0.24) * np.clip(1.1 - 2.5 * behind, 0.5, 1))[:, None] * c["violet"]
            rgb[mine] += (behind < 0.035)[:, None] * c["pink"]
            if not torn:                                         # the same pulse on the far side of the cube
                far = back[half]
                behind = (lap - (w[far] / 2 if half == 0 else 1 - w[far] / 2)) % 1
                rgb[far] += ((behind < 0.24) * np.clip(1.1 - 2.5 * behind, 0.5, 1))[:, None] * c["violet"]
            if s.calm > 32:                                      # someone else, going the other way
                other = (-clock / 16) % 1
                ahead = (spot - other) % 1
                rgb[mine] += ((ahead < 0.13) * (0.9 - 5 * ahead).clip(0.25, 1))[:, None] * c["heart"]
                apart = abs((lap - other + 0.5) % 1 - 0.5)
                if apart < 0.05:                                 # they meet
                    rgb[mine] += (np.abs((spot - other + 0.5) % 1 - 0.5) < 0.09)[:, None] * c["ice"]

    if look is None and s.drive < 0.4 and s.calm > 56:           # a thin sheet turns through the dead heart
        sheet = turned(st["xyz"], yaw=clock * np.pi / 32, pitch=1.1, roll=clock * np.pi / 48)
        cut = slab(sheet, 0.07) < 0
        rgb[cut] += 0.75 * c["pink"] * min(1.0, (s.calm - 56) / 4)

    # Solid hearts swell through the frame. At first one, each half on its own drum. Later two that cross.
    if live and (look == SOLID or look in (WHOLE, TORN, HEALED) and s.since < 8):
        two = s.drops > 1 and look == SOLID
        skins = np.zeros((2, len(rgb)), np.float32)
        for k, age in st["shell"]:
            size, right = (here if not (two and k) else st["hearts"][(turn + 1) % 4])[4:]
            big = 1.1 + 1.9 * (1 - np.exp(-1.3 * age))
            if slam:
                big = 1.72 + 0.25 * int(s.since * 2)             # the burst goes in hard steps
            band = (np.abs(size - big) < 0.15) * max(0.0, 1 - age / 2.2) ** 0.7
            skins[k] = np.maximum(skins[k], band if two else band * (right == k))
        loud = 1.0 if slam else dim
        rgb += (skins.T * loud) @ paint
        both = np.flatnonzero(skins.min(axis=0) > 0.15)
        rgb[both] = skins[:, both].max(axis=0)[:, None] * c["ice"] * loud

    # The crack: jagged down the post, then it only glints on the snare. Healed, it's one straight weld.
    crack, jag = here[2:4]
    if live and look in (WHOLE, TORN, SPLINTERS, HEALED):
        post = np.flatnonzero(crack < 2)
        if healed:
            lit = np.abs(crack[post] - 0.5) < (0.5 if s.since < 4 or look == HEALED else 0.5 * ear.crack)
            lit = lit * (1.0 if slam else 0.35 + 0.65 * ear.crack)
        else:
            drawn = s.since / 1.2 if s.since < 16 else (st["strike"] - 1.2) / 0.8
            lit = (crack[post] < drawn) * jag[post] * (np.exp(-fresh / 2) + 0.45 * ear.crack)
        rgb[post] += np.clip(lit, 0, 1)[:, None] * c["ice"]
    if look == TORN and not slam:                                # splinters wander between the halves
        st["shards"].move(go * 0.22)
        rgb += (st["shards"].light(0.13).max(axis=1) > 0.35)[:, None] * (0.85 * c["ice"])
    rgb *= s.light * alive

    # The voice: a white-hot arc in the glass for every syllable
    if h.note:
        st["seen"] += 1
        st["notes"].append([st["seen"] % 2, 0.1 + 0.8 * float(np.clip(h.pitch, 0, 1)), 0.0])
    st["notes"] = [[k, at, age + go] for k, at, age in st["notes"] if age < 2.5][-5:]
    if st["notes"] and h.on:                                     # the one being sung slides with the tune
        last = st["notes"][-1]
        last[1] += (0.1 + 0.8 * float(np.clip(h.pitch, 0, 1)) - last[1]) * (1 - np.exp(-go / 0.25))
    for i, (half, at, age) in enumerate(st["notes"]):
        mine, v = glass[half]
        wide = 0.05 + 0.13 * (1 - np.exp(-2 * age))
        gap = np.abs(v - at)
        hold = h.level if i == len(st["notes"]) - 1 and h.on else 0.0
        level = max(hold, np.exp(-age / 0.7))
        lit = (gap < wide) * level * s.hero_light ** 2 * alive
        rgb[mine] *= (1 - min(1.0, 2 * level) * (gap < wide + 0.06))[:, None]
        cool = 0.2 + 0.8 * (1 - min(1.0, 1.5 * level))           # white-hot, then it cools to the colour of its glass
        rgb[mine] += lit[:, None] * (c["ice"] * (1 - cool) + (paint[half] if live else c["pink"]) * cool)
