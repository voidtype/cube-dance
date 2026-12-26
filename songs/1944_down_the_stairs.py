"""His things in a bag, shoved down the stairs. One fat lopsided magenta sack drops a step on every beat,
flopping from one side to the other, down a dark violet staircase cut into the posts, and spits a sock, a shoe
or a shirt along the front at each landing. The drop is the street: it bursts from the kerb and big blocks of
clothing are flung round the front, corner to corner, while a pair of headlights at the bottom gets a boot
through one, then the other. The next time, three sacks at once come tumbling, and after the second drop they
get thrown back up. The shouted synth chords turn whatever is flying white-hot."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, ball, inside, skin

API = 1
SONG = {"title": "I Love It (feat. Charli XCX)", "artist": "Icona Pop, Charli xcx", "bpm": 126, "seconds": 155}
SWATCHES = {"sack": "#ff0a8c", "sock": "#ffd400", "shirt": "#38e4ff", "shoe": "#ff5a00", "stair": "#3a10b8",
            "lamp": "#fff0c0", "hot": "#ffffff"}
WEAR = ("sock", "shirt", "sack", "shoe")
STEPS = 8


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    side = np.abs(x) >= np.abs(y)
    # Where each light is going round its square, 0-4: up the left, along the top, down the right, back along the floor
    lap = np.where(side, np.where(x < 0, (y + 1) / 2, 2 + (1 - y) / 2), np.where(y > 0, 1 + (x + 1) / 2, 3 + (1 - x) / 2))
    front, back = z > 0.82, z < -0.82
    stair = np.floor((y + 1) / 2 * STEPS - 1e-4)
    # A staircase: each tread is a hard notch, half a step out between left and right
    notch = ((y + 1) / 2 * STEPS + 0.5 * (x > 0)) % 1.0 < 0.34
    sx, sz = cube.xyz[:, 0], cube.xyz[:, 2]
    lumps = [(0.09 * np.sin(4.1 * sx + 2.3 * n) + 0.07 * np.sin(5.3 * sz - 1.7 * n)).astype(np.float32) for n in range(4)]
    f32 = lambda m: m.astype(np.float32)
    return {"lumps": lumps, "hero": Hero("stab", 350, 2000), "score": Score(), "at": at, "lap": lap.astype(np.float32),
            "front": f32(front), "back": f32(back), "deep": f32(~front & ~back), "stair": stair, "notch": f32(notch & (np.abs(y) < 0.9) & (z > 0)),
            "floor": f32(front & (y < -0.82)), "top": f32(front & (y > 0.82)),
            "ways": [[_way(cube.xyz, front, right, high) for high in (0, 1)] for right in (0, 1)],
            "near": (0.55 + 0.45 * (z + 1) / 2).astype(np.float32),
            "trail": np.zeros(cube.n, np.float32), "thrown": [], "step": 0, "phase": 0.0, "hot": 0.0,
            "st": 0.0, "hold": 1.0, "kick": 9.0, "boot": [9.0, 9.0], "turn": 0}


def _way(xyz, front, right, high):
    """Along the front from one corner, and back down the deep edge from the same corner."""
    x, y, z = xyz.T
    level = (y > 0.82 * 1.3) if high else (y < -0.82 * 1.3)
    side = (x > 0.82 * 1.3) if right else (x < -0.82 * 1.3)
    a, b = np.flatnonzero(front & level), np.flatnonzero(~front & level & side)
    return np.r_[a, b], np.r_[1.3 - x[a] if right else x[a] + 1.3, 1.3 - z[b]].astype(np.float32)


def sack(q, xyz, y, tilt, half, n):
    """A fat sheet across the frame with a lumpy skin, leaning left or right."""
    lean = float(np.cos(tilt)) * (xyz[:, 1] - float(y)) - float(np.sin(tilt)) * xyz[:, 0]
    return inside(np.abs(lean) - float(half) + q["lumps"][n % 4], 0.03)


def render(f, rgb):
    q, c, h = f.state, f.colour, f.state["hero"]
    s, g, xyz = q["score"].follow(f, h), q["at"], f.cube.xyz
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        q["trail"][:] = 0
        q["thrown"].clear()
    alive = min(1.0, 3 * f.energy)
    q["phase"] = min(1.0, q["phase"] + beats)
    q["kick"] += beats
    q["boot"] = [b + beats for b in q["boot"]]
    if ear.kick:
        q["kick"] = 0.0
    if ear.beat:
        q["phase"] = 0.0
        q["step"] += 1
        n = q["step"]
        if n % 2 == 0:
            q["boot"][n // 2 % 2] = 0.0
        if n % 2 == 0 or s.drive > 0.7:  # something falls out
            q["thrown"] = q["thrown"][-5:] + [[0.0, n % 2, WEAR[(n // 2) % 4 if n // 2 % 4 != 2 else 1], (0.30, 0.20, 0.42)[n % 3],
                                              n % STEPS < STEPS // 2]]
    if s.drop:
        q["turn"], q["step"], q["phase"] = 0, 0, 0.0
        q["thrown"].clear()
    q["hot"] = 1.0 if h.note else q["hot"] * np.exp(-beats / 0.45)
    goal = float(np.clip((s.storm - 0.6) / 0.25, 0, 1))
    q["st"] += (goal - q["st"]) * (1 - np.exp(-beats / 0.4))
    st = 1.0 if s.since < 4 else q["st"]
    n, ph = q["step"], q["phase"]
    move = min(1.0, ph / 0.35)
    fall = move * move  # gathers speed, then thuds
    white = 0.42 * q["hot"]

    # --- the stairs
    if st < 0.99:
        calm = (1 - st) * alive
        down = n % STEPS
        y1, y0 = 1.3 - 2.6 * down / (STEPS - 1), 1.3 - 2.6 * max(0, down - 1) / (STEPS - 1)
        y = y0 + (y1 - y0) * fall
        lean = 0.34 * (1 if n % 2 else -1)
        tilt = lean * (2 * fall - 1) if 0 < down < STEPS - 1 else 0.12 * np.sin(3 * ph)
        body = sack(q, xyz, y, tilt, 0.29 + 0.07 * (1 - ph), n)
        q["trail"] = np.maximum(q["trail"] * float(np.exp(-beats / 0.6)), body)
        tread = q["stair"] == STEPS - 1 - down
        rgb += c["stair"] * (q["notch"] * (0.34 + 0.5 * tread * (1 - ph)) * g_near(q) * calm)[:, None]
        rgb += c["sack"] * (q["trail"] * (1 - body) * 0.34 * calm)[:, None]
        for one in q["thrown"]:
            one[0] += beats
            age, right, wear, half, high = one
            if age > 2.6:
                continue
            gone = age / 1.8 * 2.6
            lights, along = q["ways"][right][int(high)]
            rgb[lights] += c[wear] * (inside(np.abs(along - gone) - half) * 0.95 * calm)[:, None]
        hero = c["sack"] * (1 - white) + c["hot"] * white
        rgb *= (1 - body * calm)[:, None]
        rgb += hero * (body * g_near(q) * calm)[:, None]

    # --- the street
    if st > 0.01:
        part = (s.scene + (s.drops >= 2)) % 2
        up = s.drops >= 2
        if part == 0:  # clothes flung round the front, and the other way round the back
            hop = (n // 2 + (min(1.0, ph / 0.8) ** 0.6 if n % 2 == 0 else 1.0)) - 1
            hop = -hop if up else hop
            wide = 0.20 + 0.045 * ear.thump
            for i, wear in enumerate(WEAR):
                spot = i + hop
                gap = np.abs((q["lap"] - spot + 2) % 4 - 2)
                far = np.abs((q["lap"] + spot + 2) % 4 - 2)
                a = q["front"] * inside(gap - wide, 0.012)
                b = q["back"] * inside(far - 0.15, 0.012)
                rgb += (c[wear] * (1 - white) + c["hot"] * white) * ((a + 0.5 * b) * st)[:, None]
        else:  # three sacks at once
            for i, wear in enumerate(("sack", "sock", "shirt")):
                k = (n - 1 + fall) / 9 + i / 3
                y = (1.6 - 3.2 * (k % 1.0)) * (-1 if up else 1)
                lean = 0.36 * (1 if (n + i) % 2 else -1) * (2 * fall - 1)
                body = sack(q, xyz, y, lean, 0.27, i)
                rgb *= (1 - body * st)[:, None]
                rgb += (c[wear] * (1 - white) + c["hot"] * white) * (body * g_near(q) * st)[:, None]
        # Every kick is a thud that runs away down the four deep edges
        run = 2.8 * q["kick"] / 0.8
        thud = q["deep"] * inside(np.abs(1.3 - xyz[:, 2] - run) - 0.38)
        rgb += c["sack"] * (thud * st)[:, None]
        # The car. A boot goes through each lamp in turn.
        for i, x in enumerate((-0.62, 0.62)):
            out = np.abs(xyz[:, 0] - x)
            t = q["boot"][i]
            lamp = q["floor"] * inside(out - 0.27)
            lit = 0.0 if t < 1.5 else min(1.0, (t - 1.5) * 2)
            rgb *= (1 - q["floor"] * inside(out - 0.36) * st)[:, None]
            glass = q["floor"] * skin(out - 1.1 * t, 0.10) * max(0.0, 1 - t)
            rgb += (c["lamp"] * (lamp * lit)[:, None] + c["hot"] * glass[:, None]) * st
        if s.since < 2.2:  # it bursts on the kerb
            r = 0.3 + 2.4 * s.since
            blast = inside(np.abs(ball(xyz - np.array([0, -1.3, 1.3], np.float32), r)) - 0.45)
            rgb *= (1 - blast)[:, None]
            rgb += (c["sack"]) * blast[:, None]
            rgb += c["sock"] * (inside(np.abs(ball(xyz - np.array([0, -1.3, 1.3], np.float32), r + 0.3)) - 0.12))[:, None]

    # Held at the top of the stairs: the last two bars go dim
    want = 0.4 + 0.6 * np.clip((s.togo - 1) / 8, 0, 1) if s.togo < 90 and s.since > 4 else 1.0
    q["hold"] = 1.0 if s.drop else q["hold"] + (want - q["hold"]) * (1 - np.exp(-beats / 0.3))
    rgb *= q["hold"] * s.hero_light


def g_near(q):
    return q["near"]
