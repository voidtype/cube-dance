"""A Newton's cradle bent round the cube. A ball climbs a post, falls back, cracks into the corner, and its
energy runs through five resting balls on the rail to throw the ball at the far end up its own post. Nothing
is ever lost, it only changes colour: stored energy at the top of a swing is ice violet, speed at the bottom
is molten orange. The column under a ball shows how much it holds.

Intro: one cradle on one face, slow, then twice as fast, then two facing cradles in mirror. The lead rings the
resting balls, low notes at one end and high at the other, each with the pin its string hangs from.
Breakdown: two weightless hollow balls the size of a doorway swing through each other, drawn only where the frame
cuts their skin, cream where they overlap. Before a drop four balls hang at the top.
Every drop is one blow, and each a different one. First: a huge ball strikes a single corner, its shock crosses
the cube and the far corner is thrown. Then diagonal posts take turns, and gravity tips every eight bars. Second:
two balls strike opposite corners at once, and a wrecking ball swings through the chorus. Third: the whole cube IS
the cradle. Five square hoops hang from the ceiling, the end one swings out and climbs the posts, falls, and the
click runs through the others to throw the far end. Every eight bars one more hoop swings.
The posts are its gauges: the end that is out fills with violet, the end just struck glows molten. On the way to
that drop the small cradle lies on its side, so the balls are thrown along the level edges, half molten, half violet."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, ball, inside, skin

API = 1
SONG = {"title": "Energy In Motion", "artist": "Circadian", "bpm": 174, "seconds": 260}
SWATCHES = {"stored": "#5a35ff", "moving": "#ff4a08", "steel": "#2a5f8c", "ring": "#fff0c0", "hit": "#ffb040"}

# Which way is up for the toy: axis and sign. The first is how it hangs at rest.
TIPS = ((1, 1), (0, 1), (1, -1), (2, 1))
REST = np.array([0.14, 0.32, 0.5, 0.68, 0.86])
CREST = 1.22      # how far a hoop swings out, in radians


def setup(cube):
    xyz = np.asarray(cube.xyz, np.float32)
    half = float(np.abs(np.asarray(cube.corner_xyz)).max())
    toys = []
    for axis, sign in TIPS:
        a, b = [i for i in range(3) if i != axis]
        floor = np.zeros((4, 3), np.float32)
        floor[:, axis] = -sign * half
        floor[:, a] = np.array([-1, 1, 1, -1]) * half
        floor[:, b] = np.array([1, 1, -1, -1]) * half
        up = np.zeros(3, np.float32)
        up[axis] = sign * 2 * half
        high = (xyz - floor[0]) @ up / (4 * half * half)      # 0 on the floor, 1 at the ceiling
        post = np.stack([np.linalg.norm(np.delete(xyz - c, axis, 1), axis=1) < 0.2 for c in floor], 1)
        wide = np.stack([np.square(np.delete(xyz - c, axis, 1)).sum(axis=1) for c in floor], 1)
        rail, roof, along, rest, pin = [], [], [], [], []
        for k in range(4):
            c, way = floor[k], floor[(k + 1) % 4] - floor[k]
            u = (xyz - c) @ way / (4 * half * half)
            off = np.linalg.norm(xyz - c - u[:, None] * way, axis=1)
            over = np.linalg.norm(xyz - c - up - u[:, None] * way, axis=1)
            along.append(u)
            rail.append(off < 0.2)
            roof.append(over < 0.2)
            rest.append(np.stack([inside(ball(xyz - c - r * way, 0.17)) for r in REST], 1))
            pin.append((over < 0.2)[:, None] * (np.abs(u[:, None] - REST) < 0.035))
        dim = np.stack(rail, 1) * 0.24 * np.stack(rest, 1).max(axis=2)
        toy = dict(dim=dim.astype(np.float32), wide=wide.astype(np.float32), floor=floor, up=up, high=high, post=post, rail=np.stack(rail, 1), roof=np.stack(roof, 1),
                   along=np.stack(along, 1), rest=np.stack(rest, 1).astype(np.float32),
                   pin=np.stack(pin, 1).astype(np.float32))
        # Columns side by side in memory: each frame reads whole columns
        toys.append({k: np.asfortranarray(v) for k, v in toy.items()})
    # The cube as one cradle: five hoops across x, or across z
    hang = (REST * 2 - 1) * half
    hoops = [(np.abs(xyz[:, i, None] - hang) < 0.10).astype(np.float32) for i in (0, 2)]
    far = np.stack([np.linalg.norm(xyz - c, axis=1) for c in np.asarray(cube.corner_xyz)], 1).astype(np.float32)
    return {"hoops": hoops, "hang": hang, "far": far, "calm": False, "blow": 9.0, "hero": Hero("lead", 300, 1200), "score": Score(), "at": Place(cube), "toys": toys, "xyz": xyz,
            "half": float(half), "clock": 0.0, "mode": "one", "swing": 4.0, "turn": 0, "tip": 0, "side": False, "last": -1, "raging": False,
            "ring": np.zeros(5, np.float32), "heard": 0.0}


def render(f, rgb):
    st = f.state
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, xyz = s.ear, f.dt / s.span, st["xyz"]
    if f.discontinuity:
        st["ring"][:] = 0
        st["last"], st["blow"], st["calm"], st["raging"], st["scene"] = -1, 9.0, False, False, s.scene
    st["heard"] += (min(1.0, f.energy * 4) - st["heard"]) * (1 - np.exp(-beats / 2))
    # The toy's own clock leans on the beat, so impacts land with the drums
    st["clock"] += beats
    if f.audio.bpm:
        slip = (f.audio.beat - st["clock"] + 0.5) % 1.0 - 0.5
        st["clock"] += slip * (1 - np.exp(-beats * 2))
    if s.drop:
        st["clock"], st["last"] = 0.0, -1
    elif s.since < 64 and st["calm"] and ear.drive > 0.6 and ear.beat:
        st["clock"], st["last"] = 0.0, -1         # the bass only took a breath, so the chorus lands again
    clock = max(0.0, st["clock"])

    # Change scene only as a ball lands, so no swing is ever cut short
    st["blow"] += beats
    scene, st["scene"] = st.get("scene", 0), s.scene
    count = int(clock / st["swing"] + 1e-6)
    if count != st["last"] or s.drop:
        act = s.opened // 32
        again = st["calm"] and s.since < 64
        st["raging"] = s.since < 64 and max(s.drive, ear.drive) > 0.4 or s.storm > (0.56 if st["raging"] else 0.62)
        if st["raging"]:
            mode, swing = ("train", "round", "meet")[s.drops % 3] if s.drops else "round", 2.0
        elif s.drive < 0.5 and s.opened > 8:
            # weightless at first, then the swing quickens and more balls join, every eight bars
            mode, swing = (("float", 8.0), ("two", 4.0), ("round", 8.0), ("round", 4.0))[min(3, int(s.calm // 32))]
        elif s.drops:
            mode, swing = ("round", 4.0) if s.scene % 2 else ("two", 2.0)
        else:
            mode, swing = ("one", 4.0) if act < 1 else ("one", 2.0) if act < 2 else ("two", 2.0)
        st["mode"], st["swing"] = mode, swing
        if s.drop or again and st["raging"]:
            st["blow"] = 0.0
        st["calm"] = not st["raging"] and s.drive < 0.5 and s.calm < 64 and (s.drops > 0 or s.opened > 64)
        st["turn"] = s.scene if s.drops else act
        # After the second drop the whole toy lies on its side, one way then the other
        st["side"] = not st["raging"] and not st["calm"] and s.drops > 1 and mode != "float"
        st["tip"] = st["turn"] % 4 if st["raging"] else 1 + 2 * (s.scene % 2) if st["side"] else 0
        count = int(clock / swing + 1e-6)
        st["last"] = count
    mode, swing, turn = st["mode"], st["swing"], st["turn"]
    p = clock / swing % 1.0
    toy = st["toys"][st["tip"]]
    stored, moving = f.colour["stored"], f.colour["moving"]
    # Everything thrown flies as a real ball does: fast at the bottom, slow at the top
    face, side = turn % 4, count % 2
    # posts that throw now, and rails the energy crosses: (rail, forwards)
    if mode == "train":
        posts, rails = [], []
    elif mode in ("one", "float"):
        posts, rails = [(face + side) % 4], [(face, side == 1)]
    elif mode == "two":
        posts, rails = [(face + side) % 4, (face + 3 - side) % 4], [(face, side == 1), ((face + 2) % 4, side == 0)]
    else:
        posts, rails = [0, 1, 2, 3], [(k, True) for k in range(4)]
    big = mode in ("round", "meet")
    reach = {"one": 0.62 if swing > 2 else 0.8, "two": 0.85, "float": 0.92, "round": 1.0, "meet": 0.44, "train": 1.0}[mode]
    power = (0.55 + 0.45 * st["heard"]) * (0.7 if mode == "float" else 1.0)

    shapes, tints = [], []

    def add(where, tint):
        shapes.append(where)
        tints.append(tint)

    # The energy crossing the rail, and the resting balls it wakes on the way
    for k, forward in rails:
        cross = (p + 0.5 * (k % 2) * (mode == "round" and s.since >= 2)) % 1.0 * swing / 0.45
        u = toy["along"][:, k] if forward else 1 - toy["along"][:, k]
        add(toy["dim"][:, k], f.colour["steel"])
        if mode != "float":
            streak = toy["rail"][:, k] & (u < cross) & (u > cross - 0.35)
            add(streak, f.colour["hit"] * power)
            order = REST if forward else 1 - REST
            glow = np.where(cross > order, np.exp(-np.maximum(0, cross - order) * 0.55), 0)
            add((toy["rest"][:, k] @ glow.astype(np.float32)), moving * 0.6 * power)

    # The flying balls and the energy they hold
    tall = 2 * st["half"]
    ups = [(k, toy["high"]) for k in posts]
    if mode == "meet":
        ups += [(k, 1 - toy["high"]) for k in posts]
    r = 0.42 if big else 0.32
    for k, high in ups:
        # In the drop, two diagonal posts land on each beat while the other two are at the top
        q = (p + 0.5 * (k % 2) * (mode == "round" and s.since >= 2)) % 1.0
        lift = 4 * q * (1 - q)
        warm = np.clip(1.5 - 2 * lift, 0, 1)
        tone = stored + (moving - stored) * warm
        body = toy["wide"][:, k] + np.square((high - reach * lift) * tall) < r * r
        column = toy["post"][:, k] & (high < reach * lift)
        if st["side"]:                            # molten at the root, ice violet past the middle
            add(column & (high < 0.5), moving * 0.75 * power)
            add(column & (high >= 0.5), stored * 0.85 * power)
        else:
            add(column, tone * (0.22 + 0.33 * ear.rumble) * power)
        add(body, tone * 1.1 * power)
        if mode == "round" and lift > 0.6:        # more than the post can hold: it spills along the ceiling
            spill = (lift - 0.6) / 0.4 * 0.48
            for rail, u in ((k, toy["along"][:, k]), ((k + 3) % 4, 1 - toy["along"][:, (k + 3) % 4])):
                add((toy["roof"][:, rail] & (u < spill)), stored * 0.8 * power)
        crack = max(0.0, 1 - q * swing / 0.8) * (mode != "float")
        if crack > 0:                             # the blow, a hard ring leaving the corner
            gap, edge = toy["wide"][:, k] + np.square(high * tall), 0.15 + 0.95 * (1 - crack)
            add((gap < (edge + 0.1) ** 2) & (gap > max(0.0, edge - 0.1) ** 2), f.colour["hit"] * crack * power)
    if mode == "meet":
        clash = max(0.0, 1 - abs(p - 0.5) * swing / 0.35)
        if clash > 0:
            band = toy["post"][:, posts].any(axis=1) & (np.abs(toy["high"] - 0.5) < 0.05 + 0.10 * clash)
            add(band, f.colour["ring"] * clash * power)
        # The wrecking ball: a true pendulum hung from the ceiling, over eight beats
        a = 0.95 * np.cos(clock / 8 * 2 * np.pi)
        across = toy["floor"][1] - toy["floor"][0]
        up = toy["up"] / np.linalg.norm(toy["up"])
        hub = (up * st["half"] + (across / np.linalg.norm(across) * np.sin(a) - up * np.cos(a)) * 1.9).astype(np.float32)
        fast = 1 - abs(a) / 0.95
        add(skin(ball(xyz - hub, 1.15), 0.22), (stored + (moving - stored) * fast) * 0.9 * power)
    if mode == "train":
        across = turn % 2
        hoops, x, y = st["hoops"][across], xyz[:, 0 if across == 0 else 2], xyz[:, 1]
        way = 1 if side else -1                   # the end that is out now
        many = 1 + min(2, int(s.since // 32))     # one hoop swings, then two, then three
        line = np.arange(5)[::-way]               # from the end that is out to the far one
        lean = CREST * 4 * p * (1 - p)
        tone = stored + (moving - stored) * np.clip(1.4 - 1.8 * 4 * p * (1 - p), 0, 1)
        # The posts are the gauges: the end that is out fills as its hoop climbs, the end that
        # took the last landing glows molten and cools, and neither ever runs quite empty
        gauge, out = st["toys"][0]["post"].any(axis=1), x * way > 0
        add(gauge & out & (y < (2 * max(0.35, 4 * p * (1 - p)) - 1) * st["half"]), tone * 0.95 * power)
        add(gauge & ~out & (y < -0.3 * st["half"]), stored * 0.8 * power)
        molten = moving + (f.colour["hit"] - moving) * np.exp(-p * swing * 1.6)
        add(gauge & ~out & (y >= -0.3 * st["half"]), molten * (1.25 - 0.45 * p) * power)
        for n, k in enumerate(line):
            if n < many:
                off = (x - st["hang"][k]) * way * np.cos(lean) + (y - st["half"]) * np.sin(lean)
                add(np.abs(off) < 0.12, tone * 1.15 * power)
                if n == many - 1:                 # what it holds: the wedge it has swung through
                    add((off < -0.12) & ((x - st["hang"][k]) * way > 0.12), stored * 0.42 * power)
            else:                                 # the click comes from the far side, hoop by hoop
                late = p * swing - 0.12 * (n - many)
                add(hoops[:, k], f.colour["steel"] * 0.9)
                if late > 0:
                    add(hoops[:, k], f.colour["hit"] * np.exp(-late * 2.2) * power)

    if st["calm"]:
        # Two weightless balls swing through each other: violet up high, orange as they pass
        sway = np.cos(clock / 16 * 2 * np.pi)
        lift = sway * sway
        tone = stored + (moving - stored) * np.clip(1 - 2.2 * lift, 0, 1)
        one = ball(xyz - np.array([-1.15 * sway, 1.5 * lift - 1.1, 1.0], np.float32), 1.0)
        two = ball(xyz - np.array([1.15 * sway, 1.5 * lift - 1.1, 0.4], np.float32), 0.85)
        add(skin(one, 0.16), tone * 0.8 * power)
        add(skin(two, 0.16), tone * 0.8 * power)
        add(inside(np.maximum(one, two)), f.colour["ring"] * 0.45 * power)

    if shapes:
        sheet = np.empty((len(shapes), len(xyz)), np.float32)
        for row, where in zip(sheet, shapes):
            row[:] = where
        rgb += sheet.T @ np.stack(tints).astype(np.float32)

    # The blow. Every drop has its own, and it comes back smaller each eight bars of the chorus
    if st["raging"] and s.scene > scene:
        st["blow"] = 0.0
    t = st["blow"]
    if t < 3:
        size = 1.0 if s.since < 4 else 0.75
        rgb *= 1 - 0.85 * size * min(1.0, 3 - t)
        ring, hit = f.colour["ring"], f.colour["hit"]
        near = ((5, 1, 5)[(s.drops - 1) % 3] + s.scene) % 8     # corner numbers are bits, so 7 - near is the far one
        close, away = st["far"][:, near], st["far"][:, 7 - near]
        solid = t < 0.6
        front = 1.9 + 1.35 * (t - 0.6)            # how far the shock has got
        fade = min(1.0, 3 - t) * size
        if mode == "meet":
            a, b = (close < 1.55, away < 1.55) if solid else (np.abs(close - front) < 0.3, np.abs(away - front) < 0.3)
            rgb += (a[:, None] * (ring if solid else hit) + (b & ~a)[:, None] * (moving if solid else stored)) * fade
            if not solid:
                rgb += (a & b)[:, None] * ring * fade
        elif mode == "train":
            x = xyz[:, 0 if turn % 2 == 0 else 2]
            if solid:                             # three hoops land as one block on the end
                rgb += (x < -0.62)[:, None] * ring * fade
            else:                                 # and it jumps from hoop to hoop, never between
                k = min(4, int((t - 0.6) / 0.25))
                rgb += (np.abs(x - st["hang"][k]) < 0.2 if k < 4 else x > 0.75)[:, None] * hit * fade
        elif solid:
            rgb += (close < 1.95)[:, None] * ring * fade
        else:
            rgb += (np.abs(close - front) < 0.32)[:, None] * hit * fade
            if t > 1.6:                           # the far corner is thrown
                rgb += (away < 0.5 + 0.9 * (t - 1.6))[:, None] * moving * fade
    rgb *= s.light

    # Before a drop every ball hangs at the top, holding all of it
    if s.light < 0.6 and s.since > 2:
        toy = st["toys"][0]
        for c in toy["floor"]:
            rgb += inside(ball(xyz - c - toy["up"] * 0.97, 0.30))[:, None] * stored * (0.6 - s.light) * 1.5 * s.hero_light

    # The hero rings the resting balls, one of five by pitch, and the pin each hangs from
    st["ring"] *= np.exp(-beats / 0.7)
    if h.on:
        k = int(np.clip(h.pitch * 5, 0, 4))
        st["ring"][k] = max(st["ring"][k], 1.0 if h.note else 0.75 * h.level)
    if st["ring"].max() > 0.02:
        if mode == "train":                       # here each note rings a whole hoop
            lit = np.minimum(1, st["hoops"][turn % 2] @ st["ring"])[:, None] * s.hero_light
            rgb *= 1 - 0.8 * lit
            rgb += lit * f.colour["ring"]
        for k, _ in rails:
            mark = toy["rest"][:, k] + toy["pin"][:, k]
            lit = np.minimum(1, mark @ st["ring"])[:, None]
            rgb *= 1 - 0.8 * lit * s.hero_light
            rgb += lit * f.colour["ring"] * s.hero_light
