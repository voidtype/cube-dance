"""A Newton's cradle bent round the cube. A ball climbs a post, falls back, cracks into the corner, and its
energy runs through five resting balls on the rail to throw the ball at the far end up its own post. Nothing
is ever lost, it only changes colour: stored energy at the top of a swing is ice violet, speed at the bottom
is molten orange. The column under a ball shows how much it holds.

Intro: one cradle on one face, slow, then twice as fast, then two facing cradles in mirror. The lead rings the
resting balls, low notes at one end and high at the other, each with the pin its string hangs from.
Breakdown: a single ball on an eight beat swing, almost weightless, then faster and
with more balls every eight bars. Before a drop four balls hang at the top.
Drop one: they land together, then diagonal pairs of posts take turns to throw, spilling along the ceiling, and
every eight bars gravity tips so the whole toy hangs from another side. After it the toy carries on at half speed. Later drops: floor and ceiling both have
a cradle. Balls from each meet halfway up the posts, collide and swap, while a huge hollow wrecking ball
swings through the cube, lit only where the frame cuts its skin."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, ball, inside, skin

API = 1
SONG = {"title": "Energy In Motion", "artist": "Circadian", "bpm": 174, "seconds": 260}
SWATCHES = {"stored": "#5a35ff", "moving": "#ff4a08", "steel": "#2a5f8c", "ring": "#fff0c0", "hit": "#ffb040"}

# Which way is up for the toy: axis and sign. The first is how it hangs at rest.
TIPS = ((1, 1), (0, 1), (1, -1), (2, 1))
REST = np.array([0.14, 0.32, 0.5, 0.68, 0.86])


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
        dim = np.stack(rail, 1) * 0.10 * (np.stack(rest, 1).max(axis=2) + 0.05)
        toys.append(dict(dim=dim.astype(np.float32), wide=wide.astype(np.float32), floor=floor, up=up, high=high, post=post, rail=np.stack(rail, 1), roof=np.stack(roof, 1),
                         along=np.stack(along, 1), rest=np.stack(rest, 1).astype(np.float32),
                         pin=np.stack(pin, 1).astype(np.float32)))
    return {"hero": Hero("lead", 300, 1200), "score": Score(), "at": Place(cube), "toys": toys, "xyz": xyz,
            "half": half, "clock": 0.0, "mode": "one", "swing": 4.0, "turn": 0, "last": -1, "raging": False,
            "ring": np.zeros(5, np.float32), "heard": 0.0}


def render(f, rgb):
    st = f.state
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, xyz = s.ear, f.dt / s.span, st["xyz"]
    if f.discontinuity:
        st["ring"][:] = 0
        st["last"] = -1
    st["heard"] += (min(1.0, f.energy * 4) - st["heard"]) * (1 - np.exp(-beats / 2))
    # The toy's own clock leans on the beat, so impacts land with the drums
    st["clock"] += beats
    if f.audio.bpm:
        slip = (f.audio.beat - st["clock"] + 0.5) % 1.0 - 0.5
        st["clock"] += slip * (1 - np.exp(-beats * 2))
    if s.drop:
        st["clock"], st["last"] = 0.0, -1
    clock = max(0.0, st["clock"])

    # Change scene only as a ball lands, so no swing is ever cut short
    count = int(clock / st["swing"] + 1e-6)
    if count != st["last"] or s.drop:
        act = s.opened // 32
        st["raging"] = s.since < 64 and s.drive > 0.4 or s.storm > (0.56 if st["raging"] else 0.62)
        if st["raging"]:
            mode, swing = ("meet" if s.drops >= 2 else "round"), 2.0
        elif s.drive < 0.5 and s.opened > 8:
            # weightless at first, then the swing quickens and more balls join, every eight bars
            mode, swing = (("float", 8.0), ("two", 4.0), ("round", 8.0), ("round", 4.0))[min(3, int(s.calm // 32))]
        elif s.drops:
            mode, swing = ("round", 4.0) if s.scene % 2 else ("two", 2.0)
        else:
            mode, swing = ("one", 4.0) if act < 1 else ("one", 2.0) if act < 2 else ("two", 2.0)
        st["mode"], st["swing"] = mode, swing
        st["turn"] = s.scene if s.drops else act
        count = int(clock / swing + 1e-6)
        st["last"] = count
    mode, swing, turn = st["mode"], st["swing"], st["turn"]
    p = clock / swing % 1.0
    toy = st["toys"][turn % 4 if st["raging"] else 0]
    stored, moving = f.colour["stored"], f.colour["moving"]
    # Everything thrown flies as a real ball does: fast at the bottom, slow at the top
    face, side = turn % 4, count % 2
    # posts that throw now, and rails the energy crosses: (rail, forwards)
    if mode in ("one", "float"):
        posts, rails = [(face + side) % 4], [(face, side == 1)]
    elif mode == "two":
        posts, rails = [(face + side) % 4, (face + 3 - side) % 4], [(face, side == 1), ((face + 2) % 4, side == 0)]
    else:
        posts, rails = [0, 1, 2, 3], [(k, True) for k in range(4)]
    big = mode in ("round", "meet")
    reach = {"one": 0.62 if swing > 2 else 0.8, "two": 0.85, "float": 0.92, "round": 1.0, "meet": 0.44}[mode]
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
        body = inside(np.sqrt(toy["wide"][:, k] + np.square((high - reach * lift) * tall)) - r)
        column = toy["post"][:, k] & (high < reach * lift)
        add(column, tone * (0.22 + 0.33 * ear.rumble) * power)
        add(body, tone * 1.1 * power)
        if mode == "round" and lift > 0.6:        # more than the post can hold: it spills along the ceiling
            spill = (lift - 0.6) / 0.4 * 0.48
            for rail, u in ((k, toy["along"][:, k]), ((k + 3) % 4, 1 - toy["along"][:, (k + 3) % 4])):
                add((toy["roof"][:, rail] & (u < spill)), stored * 0.8 * power)
        crack = max(0.0, 1 - q * swing / 0.8) * (mode != "float")
        if crack > 0:                             # the blow, a hard ring leaving the corner
            add(skin(np.sqrt(toy["wide"][:, k] + np.square(high * tall)) - 0.15 - 0.95 * (1 - crack), 0.16), f.colour["hit"] * crack * power)
    if mode == "meet":
        clash = max(0.0, 1 - abs(p - 0.5) * swing / 0.35)
        if clash > 0:
            band = toy["post"][:, posts].any(axis=1) & (np.abs(toy["high"] - 0.5) < 0.05 + 0.10 * clash)
            add(band, f.colour["ring"] * clash * power)
        # The wrecking ball: a true pendulum hung from the ceiling, over eight beats
        a = 0.95 * np.cos(clock / 8 * 2 * np.pi)
        across = toy["floor"][1] - toy["floor"][0]
        up = toy["up"] / np.linalg.norm(toy["up"])
        hub = up * st["half"] + (across / np.linalg.norm(across) * np.sin(a) - up * np.cos(a)) * 1.9
        fast = 1 - abs(a) / 0.95
        add(skin(ball(xyz - hub, 1.15), 0.22), (stored + (moving - stored) * fast) * 0.9 * power)
    rgb += np.stack(shapes).astype(np.float32).T @ np.stack(tints).astype(np.float32)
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
        for k, _ in rails:
            mark = toy["rest"][:, k] + toy["pin"][:, k]
            lit = np.minimum(1, mark @ st["ring"])[:, None]
            rgb *= 1 - 0.8 * lit * s.hero_light
            rgb += lit * f.colour["ring"] * s.hero_light
