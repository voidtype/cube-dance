"""A bed gets up and goes out for the night. A cream mattress with a plum quilt lies low on four brass legs; the
legs grow until it stalks across a sleeping city, one leg swinging up per kick, the mattress rocking with each
step and little yellow windows sliding by round its ankles. Snares clank the brass, stabs wake up a whole flat.

When the sound falls away the bed teeters in the dark. The drop trips it: the legs fly up through the roof, the
quilt balloons, and the mattress falls the whole height of the cube to land with a thud. Then it gallops, diagonal
legs together, past towers that reach its knees; every eight bars it is bounced on, then trips and falls again.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "majasbed", "artist": "", "bpm": 190, "seconds": 497}
SWATCHES = {"cream": "#ffe2b0", "plum": "#a01472", "lilac": "#e64fc4", "brass": "#ff9a1c", "window": "#ffd21f",
            "night": "#1c2c8c"}
FLAT = 0.30  # width of a building


def setup(cube):
    g, rng = Place(cube), cube.rng
    leg = np.where((np.abs(g.x) > 0.8) & (np.abs(g.z) > 0.8), g.quarter, 4)
    street = (g.x + 0.35 * g.z).astype(np.float32)
    storey = np.clip(((g.y + 1.05) / 0.17).astype(int), 0, 12)
    return {"hero": Hero("stab"), "score": Score(fade=False), "at": g, "leg": leg, "street": street, "storey": storey,
            "pane": ((g.y + 1.05) / 0.17) % 1.0 < 0.62, "lit": (rng.random((64, 13)) < 0.62).astype(np.float32),
            "tall": rng.random(64).astype(np.float32), "near": np.where(g.z > -0.5, 1.0, 0.14).astype(np.float32),
            "hem": (0.09 * np.sin(7 * g.x + 2) * np.cos(6 * g.z)).astype(np.float32),
            "billow": np.sqrt(g.x**2 + (g.y - 0.35) ** 2 + (g.z - 0.5) ** 2).astype(np.float32),
            "lift": np.full(4, 9.0), "step": 0, "went": 0.0, "grown": 0.0, "thump": 0.0, "clank": 0.0, "wobble": 9.0,
            "fast": 0.0, "slow": 0.0, "long": 0.0, "peak": 1e-3, "armed": 0.0, "heard": 0.0, "hush": 0.0, "wild": 0.0, "storm": False,
            "since": 99.0, "fall": 99.0, "falls": 0, "beat": 0, "wake": [], "tilt": np.zeros(2), "high": -0.85}


def paint(rgb, colour, mask):
    rgb += np.multiply.outer(np.asarray(mask, np.float32), colour)


def listen(f, st, ear, dt):
    """This song's drops follow a moment of near silence. True on the first hit after one."""
    wave = f.audio.wave
    if wave is not None and len(wave) > 40:  # only the weight counts, so average the hiss away
        total = np.cumsum(np.asarray(wave).mean(axis=1))
        now = float(np.sqrt(np.mean(np.square((total[16:] - total[:-16]) / 16))))
    else:
        now = 0.3 * float(f.audio.level)
    st["heard"] += dt
    if st["heard"] < 0.2:
        st["fast"] = st["slow"] = st["long"] = max(now, st["fast"])
    for name, slow in (("fast", 0.5), ("slow", min(25.0, max(1.0, st["heard"]))), ("long", 12.0)):
        st[name] = float(st[name] + (now - st[name]) * (1 - np.exp(-dt / slow)))
    st["since"] += dt
    st["hush"] = st["hush"] + dt if st["fast"] < 0.4 * st["slow"] else 0.0
    st["armed"] = 0.5 if st["hush"] > 0.8 and st["slow"] > 0.01 and st["heard"] > 8 else st["armed"] - dt
    drop = st["armed"] > 0 and st["since"] > 8 and now > 0.7 * st["slow"]
    if drop:
        st.update(storm=True, since=0.0, armed=0.0, peak=st["long"])
    if st["storm"]:
        st["peak"] = max(st["peak"], st["long"])
        if st["since"] > 12 and st["long"] < 0.87 * st["peak"]:
            st["storm"] = False
    return drop


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    g, h, leg, y = st["at"], st["hero"], st["leg"], st["at"].y
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["wake"].clear()
        st.update(heard=0.0, fast=0.0, hush=0.0, armed=0.0, storm=False, since=99.0, fall=99.0, falls=0, beat=0)
    drop = listen(f, st, ear, dt)
    alive = float(min(1.0, 3 * f.energy))
    st["wild"] = wild = float(st["wild"] + (st["storm"] - st["wild"]) * (1 - np.exp(-beats / 1.0)))
    st["thump"] = thump = float(st["thump"] * np.exp(-beats / 0.45))
    st["clank"] = clank = float(st["clank"] * np.exp(-beats / 0.4))
    if ear.snap:
        st["clank"] = clank = 1.0
    st["fall"] += beats
    st["wobble"] += beats
    st["lift"] += beats

    # --- the walk -------------------------------------------------------------------------
    if drop:
        st["beat"] = 0
    trip = drop
    if ear.beat and not drop:
        st["beat"] += 1
        st["step"] += 1
        st["thump"] = thump = 1.0
        n = st["step"]
        if st["storm"]:
            st["lift"][[0, 2] if n % 2 else [1, 3]] = 0.0  # a gallop, diagonal legs together
            trip = st["beat"] % 32 == 28 and st["beat"] > 30
        else:
            st["lift"][(0, 2, 1, 3)[n % 4]] = 0.0
        if st["beat"] % 32 == 0:
            st["wobble"] = 0.0  # clipped a steeple
    if trip:
        st["fall"], st["falls"], st["thump"] = 0.0, st["falls"] + 1, 1.0
    fall = st["fall"]
    down = fall < 4.2
    if thump > 0.02:
        st["grown"] = min(1.0, st["grown"] + beats / 90)
    st["went"] = float((st["went"] + beats * (0.10 + 0.22 * wild + 0.25 * thump)) % (64 * FLAT))
    bounce = st["storm"] and st["beat"] % 32 >= 20 and not down
    stride = np.where(st["lift"] < 1.6, np.sin(np.pi * np.clip(st["lift"] / 1.6, 0, 1)), 0.0)
    if down:
        high = 0.92 - 1.84 * max(0.0, fall - 2.6) ** 2 if fall < 3.6 else -0.92
    elif bounce:  # somebody jumps on it: a hop a beat, floor to roof
        hop = float(np.clip(st["lift"].min(), 0, 1))
        high = -0.55 + 1.5 * 4 * hop * (1 - hop)
    else:
        high = -0.62 + 1.54 * max(st["grown"], wild) + 0.05 * thump
        high = min(0.92, high)
        if wild > 0.5:  # a bound every two kicks
            leap = ((st["step"] % 2) + min(1.0, float(st["lift"].min()))) / 2
            high -= 0.62 * wild * (1 - np.sin(np.pi * min(1.0, leap)))
    quick = 0.10 if down or bounce else 0.15 if wild > 0.5 else 0.8
    st["high"] = high = float(st["high"] + (high - st["high"]) * (1 - np.exp(-beats / quick)))
    side = np.array([-1.0, 1.0, 1.0, -1.0]) @ stride, np.array([-1.0, -1.0, 1.0, 1.0]) @ stride
    want = np.array(side) * (0.10 + 0.05 * wild)
    want[0] += 0.30 * np.exp(-st["wobble"] / 2.0) * np.sin(3.1 * st["wobble"])
    if down:
        want = np.array([0.55 * np.sin(1.6 * fall) * (fall < 3.4) * (-1) ** st["falls"], 0.0])
    st["tilt"] += (want - st["tilt"]) * (1 - np.exp(-beats / 0.2))
    tx, tz = (float(v) for v in st["tilt"])
    d = y - high - tx * g.x - tz * g.z

    # --- the city, asleep ---------------------------------------------------------------------
    where = st["street"] + st["went"]
    house = (where / FLAT).astype(np.int32)
    across = where / FLAT - house
    house %= 64
    tops = -0.80 + st["tall"][house] * (0.35 + 0.75 * wild)
    panes = st["pane"] & (((across * 2) % 1.0) < 0.62) & (y < tops) & (d < -0.2)
    glow = panes * st["lit"][house, st["storey"]] * st["near"]
    paint(rgb, c["window"], glow * (alive * (0.50 + 0.25 * thump)))
    paint(rgb, c["night"], ((y > 0.8) & (d < -0.4) & (g.z > 0.5)) * (0.35 * alive * (1 - wild)))

    # --- the bed ---------------------------------------------------------------------------------
    body = np.zeros(g.n, np.float32)
    if down:  # legs thrown up through the roof, one after another
        for i in range(4):
            up = -0.9 + 1.7 * (fall - 0.25 * i)
            body += (leg == i) * (np.abs(y - up) < 0.34) * (0.95 if fall < 2.6 else 0.0)
        landed = fall - 3.6
        if landed > 0:  # the thud climbs the posts
            body += (leg < 4) * (np.abs(y + 0.9 - 3.2 * landed) < 0.16)
    else:
        foot = np.append(-1.1 + (0.75 + 0.25 * wild) * stride, 9.0).astype(np.float32)[leg]
        shank = (y > foot) & (d < -0.1)
        body += shank * (0.42 + 0.20 * thump)
        body += (shank & (y < foot + 0.26)) * 0.5  # a bright foot
        body += (shank & (np.abs(y - 0.5 * (foot + high)) < 0.13)) * clank
        body *= st["near"]
        settle = min(1.0, max(0.0, fall - 4.2) / 3) if fall < 90 else 1.0
        body *= settle
    paint(rgb, c["brass"], body * alive)

    over = np.abs(d) < 0.13
    hem = (d < -0.13) & (d > -0.34 - 0.10 * thump + st["hem"])
    puff = 0.0
    if fall < 5:
        puff = float(np.clip(0.6 + fall, 0, 1) * np.clip((4.6 - fall) / 1.2, 0, 1))
    keep = 1 - over
    rgb *= keep[:, None]
    paint(rgb, c["cream"], over * (alive * (0.62 + 0.25 * thump + (0.3 if 3.6 < fall < 4.6 else 0.0))) * st["near"])
    paint(rgb, c["plum"], hem * (alive * (0.75 + 0.25 * thump) * (1 - puff)) * st["near"])
    if wild > 0.1 and not down:  # the quilt flaps out behind in a gallop
        flap = np.sin(3.2 * g.x - 4.5 * g.y + 2.4 * st["went"] * 2 * np.pi / (4 * FLAT)) - 0.35
        cloth = np.clip(flap * 5, 0, 1) * (y > -0.35) * (d < -0.13)
        paint(rgb, c["lilac"], cloth * (0.55 * wild * alive * st["near"]))
    if puff > 0.01:
        size = 1.0 + 0.7 * min(1.0, fall / 1.4)
        folds = 0.5 + 0.5 * np.sin(9 * np.arctan2(g.x, y - 0.35 + 1e-6) + 1.5 * fall)
        sheet = np.clip((size - st["billow"]) * 8, 0, 1) * (1 - over) * st["near"]
        rgb *= (1 - 0.8 * puff * sheet)[:, None]
        paint(rgb, c["lilac"], sheet * folds * puff * alive)
        paint(rgb, c["plum"], sheet * (1 - folds) * (0.8 * puff * alive))

    # near silence: only the teetering bed is left
    ratio = st["fast"] / max(st["slow"], 1e-3)
    if fall > 1 and st["heard"] > 8:
        rgb *= float(np.clip((ratio - 0.25) / 0.45, 0.06, 1))

    # --- the stabs: somebody wakes up, a whole flat goes yellow on the front ------------------------
    if h.note:
        k = len(st["wake"]) + st["step"]
        spot = -0.8 + 1.6 * ((k * 0.382) % 1.0)
        st["wake"] = st["wake"][-2:] + [[spot, 0.0]]
    for w in st["wake"]:
        w[1] += beats
        if w[1] < 2 and not down:
            flat = (np.abs(g.x - w[0]) < 0.24) & (g.z > 0.7) & (y < -0.45)
            paint(rgb, c["window"], flat * (float(np.exp(-w[1] / 0.6)) * alive))
