"""A Paris corner accordion played far too hard. Cherry red pleats with ivory folds stand side by side across
the cube, drawn wide on every breath and squeezed shut against one side or the other on the stab. The front
right post is the keyboard, where each stab plays a chord, and the front left post holds the brass bass buttons.
Before a drop the bellows close to a sliver. The drop yanks them past their limit: they come off the
rails and open like a hand fan hinged at one corner, slamming shut and spreading again on the stabs. Every drop
hinges the fan somewhere else, and between fans the bellows run off sideways in long strides."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "La Musique", "artist": "Riot In Belgium", "bpm": 130.0, "seconds": 287}
SWATCHES = {"cherry": "#e00418", "ivory": "#ffe9c4", "brass": "#ff9a1a"}
HINGES = ((-1, -1), (1, -1), (0, -1.05), (-1, 1), (0, 1.05), (1, 1))


def setup(cube):
    at = Place(cube)
    x, y, z = (np.asarray(v, np.float32) for v in (at.x, at.y, at.z))
    fans = []
    for hx, hy in HINGES:  # how far round the hinge each light is, -1 to 1 across the front face
        vx, vy = x - 1.12 * hx, y - 1.12 * hy
        size = np.hypot(hx, hy)
        dx, dy = -hx / size, -hy / size
        turn = np.arctan2(dx * vy - dy * vx, dx * vx + dy * vy)
        fans.append((turn / (np.pi / 4 if hx else np.pi / 2) * .96 + .10 * (1 - z)).astype(np.float32))
    zig = np.abs((z * 2.5) % 2 - 1)
    key = np.floor(at.up * 9).clip(0, 8).astype(int)
    crack = (at.up * 9) % 1 > .2
    return {"hero": Hero("stab", 320, 1800), "score": Score(), "flat": (x + .16 * zig).astype(np.float32), "fans": fans,
            "key": key, "crack": crack, "right": (x > .74) & (z > .74), "left": (x < -.74) & (z > .74), "x": x,
            "ph": 0.0, "wide": .5, "speed": 0.0, "side": 1, "lean": 0.0, "since": 9.0, "scroll": 0.0,
            "keys": np.zeros(9), "kick": 0.0, "snap": 0.0, "hinge": 0, "chord": 0}


def put(rgb, colour, amount):
    rgb += np.asarray(amount, np.float32)[:, None] * colour


def render(f, rgb):
    q, c = f.state, f.colour
    h = q["hero"]
    s = q["score"].follow(f, h)
    ear = s.ear
    db = f.dt / s.span
    if f.discontinuity:
        q["keys"][:] = 0
    if s.drop:
        q.update(ph=0.0, wide=.45, speed=0.0, since=1.0)
        q["hinge"] = (s.drops - 1) % len(HINGES)
    q["ph"] += db
    if ear.beat:
        q["ph"] += .5 * (round(q["ph"]) - q["ph"])
    n = int(q["ph"] + .08)
    alive = min(1.0, 3 * f.energy)
    hush = float(np.clip((8 - s.togo) / 7, 0, 1)) if s.togo < 8 else 0.0
    drive = s.drive
    busy = drive > .4
    q["kick"] = 1.0 if ear.beat else q["kick"] * np.exp(-db / .4)
    q["snap"] = 1.0 if ear.snap else q["snap"] * np.exp(-db / .45)
    kick, snap = q["kick"] * drive, q["snap"] * drive

    if s.since < 32:
        scene = "fan"
    elif not busy:
        scene = "breath"
    elif s.storm > .7:
        scene = ("stack", "fan", "run", "fan")[(n // 16) % 4]
    else:
        scene = ("stack", "run")[(n // 32) % 2]

    # --- the hands on the bellows
    q["since"] += db
    if h.note and q["since"] > .4:
        q["since"] = 0.0
        q["side"] = -q["side"]
        k = q["chord"] = (q["chord"] + 2 + int(h.pitch * 2.9)) % 5
        q["keys"][[k, k + 2, k + 4]] = 1.0
    q["keys"] *= np.exp(-db / .9)
    if scene == "breath":
        want = .42 + .26 * np.sin(q["ph"] * np.pi / 4) + .2 * h.level
        stiff = 3.0
    else:
        shut = np.exp(-q["since"] / .28)
        full = 1.12 if s.storm > .7 else .92
        want = full - (full - .3) * shut
        stiff = 26.0
    want *= 1 - .88 * hush
    # A stiff spring, taken in small steps so it can't run away
    steps = max(1, min(6, int(np.ceil(db / .03))))
    for _ in range(steps):
        d = min(db, .18) / steps
        q["speed"] += ((want - q["wide"]) * stiff * 2 - q["speed"] * 1.3 * np.sqrt(stiff * 2)) * d
        q["wide"] += q["speed"] * d
    q["wide"] = wide = float(np.clip(q["wide"], .06, 1.3))
    lean = q["side"] * max(0.0, .95 - wide) * (0 if scene == "breath" else .8) * (1 - hush)
    q["lean"] += (lean - q["lean"]) * (1 - np.exp(-db / .15))
    q["scroll"] += db * {"run": 1.0, "fan": .25}.get(scene, 0.0)

    # --- the pleats
    fold = 4.4
    if scene == "fan":
        base = q["fans"][q["hinge"] if s.since < 32 else (q["hinge"] + n // 32 + 1) % len(HINGES)]
        middle = q["lean"] * .7
        fold = 5.6
    else:
        base, middle = q["flat"], q["lean"]
        if scene == "run":
            wide, middle, fold = max(wide, 1.0) * (1 - .88 * hush), 0.0, 3.6
    p = (base - middle) / wide
    inside = np.abs(p) < 1.12 if wide > .9 else np.abs(p) < 1
    a = (p * fold / 2 + q["scroll"] + 8.25) % 1
    ivory = a < .09 + .10 * snap
    red = ~ivory & (a < .52 + .14 * kick)
    glow = (.45 + .35 * h.level if scene == "breath" else .72 + .28 * kick) * (1 - .35 * hush)
    ends = (q["right"] | q["left"]) & (scene != "fan")
    body = inside * (1 - .92 * ends)
    put(rgb, c["cherry"], red * body * glow)
    rgb *= s.light
    put(rgb, c["ivory"], ivory * body * (.35 + .4 * h.level + .25 * snap) * (.6 + .4 * drive) * s.hero_light)

    # --- the two ends: keyboard on the right, brass buttons on the left
    if scene != "fan":
        soft = (1 - .8 * hush) * s.hero_light
        put(rgb, c["ivory"], q["right"] * q["crack"] * (q["keys"][q["key"]] * .95) * soft)
        row = q["key"] % 3 == (n % 3 if busy else 0)
        push = kick if busy else .5 * ear.rumble
        put(rgb, c["brass"], q["left"] * q["crack"] * row * (.2 * drive + .8 * push) * soft)
    else:
        # The far end of the fan throws the same chord out along its rim
        lit = q["keys"][np.clip(((p + 1) * 4.5).astype(int), 0, 8)]
        put(rgb, c["ivory"], lit * red * inside * .4 * s.hero_light)
    rgb *= alive
    np.minimum(rgb, 1, out=rgb)
