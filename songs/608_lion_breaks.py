"""A Chinese lion dance done to a break. A square red head with white teeth sits on a corner post and its
jaw flaps to Kurtis's voice; a cloth back of red humps with white fringe follows round the frame, each hump
bobbing a little later than the one before, on stepping white feet.

It starts as two blinking eyes watching a green lettuce. Bars add the head, then the cloth, hump by hump. A
breakdown leaves one huge mouth on one post. At the first drop the costume tears in half: a red lion and a gold
lion, one hopping on the kicks and one gliding, circle to bite each other's tail, then square up nose to nose,
then jump along the tops of the poles. At the second they join into one long lion that coils up the cube after
the lettuce, eats it and spits green leaves.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Gimme the Breaks (feat. Kurtis Blow)", "artist": "A.Skillz/Krafty Kuts/Kurtis Blow", "bpm": 114.0, "seconds": 288}
SWATCHES = {"red": "#ff1408", "white": "#fff2dc", "gold": "#ff9a00", "leaf": "#35ff20"}
LAGS = np.arange(64) / 12  # beats back in time that the bob is remembered for


def hard(d, w=0.05):
    """1 where d is negative, with a hard side."""
    return np.minimum(np.maximum(0.5 - d * (1 / w), 0), 1)


def wrap(a, n=1.0):
    """The same as a % n, only much quicker."""
    return a - n * np.floor(a * (1 / n))


def arch(a):
    """A row of round humps, one for each whole number."""
    a = a - np.floor(a)
    return 4 * a * (1 - a)


def far(a, b):
    return np.sqrt(a * a + b * b)


def setup(cube):
    x, y, z = (cube.xyz / 1.33).T.astype(np.float32)
    m = np.maximum(np.maximum(np.abs(x), np.abs(z)), 1e-3)
    p, q = x / m, z / m
    # The way round the frame in edges: whole numbers are the four posts
    u = np.select([q >= 0.9999, p >= 0.9999, q <= -0.9999], [(p + 1) / 2, 1 + (1 - q) / 2, 2 + (1 - p) / 2], 3 + (q + 1) / 2) % 4
    return {"hero": Hero("voice", 300, 1300), "score": Score(), "at": Place(cube), "u": u.astype(np.float32), "y": y,
            "post": np.abs(u - np.round(u)) < 0.13, "bob": 0.0, "speed": 0.0, "hist": np.zeros(64), "tick": 0.0, "age": 0.0,
            "pos": 1.0, "goal": 1.0, "jaw": 0.0, "jerk": 0.0, "side": 1.0, "beat": 0.0, "coil": 0.0, "stir": 0.0,
            "leaves": [], "bite": 0.0, "shut": True, "blink": 0.0, "food": 2.0, "hop": 1.0, "tear": 9.0}


def lion(k, d, cy, jaw, length, grown, coat, white, rgb, bright, wide=0.21):
    """Add one lion. d is how far each light is behind the nose, in edges."""
    cy, jaw, bright, end = float(cy), float(jaw), float(bright), float(min(length, grown))
    near = np.flatnonzero((d > -wide - 0.05) & (d < max(end if end > 0.35 else 0, wide) + 0.05))
    y, d, whole = k["y"].take(near), d.take(near), rgb
    rgb = whole.take(near, axis=0)
    lag = np.interp(np.clip(d, 0, 4) * 1.25, LAGS, k["hist"]).astype(np.float32)
    # the cloth: humps that run down its back, with white fringe along the hem
    if end > 0.35:
        cloth = hard(wide + 0.05 - d) * hard(d - end)
        hump = arch(2 * d - 0.5)
        back = 0.80 + 0.32 * hump + 0.42 * lag
        hem = back - 0.62 - 0.1 * hump
        body = cloth * hard(y - back) * hard(hem - y)
        fringe = body * hard(y - hem - 0.13)
        seam = body * hard(0.43 - np.abs(wrap(2 * d - 0.5) - 0.5))  # a white line between humps
        w = np.maximum(fringe, seam)
        rgb += coat * (body * (1 - w) * (0.45 + 0.4 * hump) * bright)[:, None] + white * (w * 0.75 * bright)[:, None]
        # feet, in pairs, lifted in turn
        step = (d - 0.15) / 0.62
        pair = np.floor(step)
        lift = 0.12 * wrap(pair + int(k["beat"]) % 2, 2)
        foot = cloth * hard(np.abs(step - pair - 0.5 + 0.25 * (lift > 0)) - 0.09) * hard(np.abs(y + 0.98 - lift) - 0.07)
        rgb += white * (foot * 0.8 * bright)[:, None]
    # the head: two square jaws with teeth, and eyes on its brow
    face = hard(np.abs(d) - wide)
    gap = 0.03 + 0.42 * jaw
    top, low = cy + gap, cy - gap
    upper = hard(top - y) * hard(y - cy - 0.80 - 0.3 * jaw)
    under = hard(y - low) * hard(cy - 0.62 - 0.35 * jaw - y)
    teeth = face * np.maximum(upper * hard(y - top - 0.10), under * hard(low - 0.10 - y))
    skull = face * np.maximum(upper, under)
    rgb *= (1 - 0.9 * face)[:, None]
    rgb += coat * (skull * (1 - teeth) * bright)[:, None] + white * (teeth * 1.2 * bright)[:, None]
    whole[near] = rgb


def eyes(k, d, y0, wide, white, rgb, bright, shut):
    near = far((np.abs(d) - wide) * 1.95, (k["y"] - y0) * (1 + 5 * shut))
    rgb += white * (hard(near - 0.13) * bright)[:, None]


def render(f, rgb):
    k, c, dt = f.state, f.colour, f.dt
    h = k["hero"]
    s = k["score"].follow(f, h)
    ear, u, y = s.ear, k["u"], k["y"]
    beats = 0.0 if f.freeze else dt / s.span
    way = -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        k["leaves"].clear()
        k["age"] = 0.0
    k["age"] += beats * (f.energy > 0.1)
    k["tear"] += beats
    if s.drop:
        k["tear"], k["bob"], k["speed"], k["coil"] = 0.0, 0.6, 3.0, 2.0 * way
    # --- how it moves: a spring that the kick pushes down and the snare throws up
    k["stir"] += beats * (0.35 + 0.65 * s.drive)
    if ear.beat:
        k["beat"] += 1
        if s.drive > 0.4 and int(k["beat"]) % 4 == 0 and s.storm < 0.5:
            k["goal"] += way * (1 if int(k["beat"]) % 32 else -1)
    if ear.kick:
        k["speed"] -= 4.2 * (0.35 + 0.65 * s.drive)
    if ear.snap:
        k["speed"] += 4.8 * (0.35 + 0.65 * s.drive)
    k["speed"] += (-26 * k["bob"] - 5.0 * k["speed"]) * min(beats, 0.1)
    k["bob"] = float(np.clip(k["bob"] + k["speed"] * min(beats, 0.1), -0.9, 0.9))
    k["tick"] += beats * 12
    n = int(k["tick"])
    if n:
        k["tick"] -= n
        k["hist"] = np.concatenate((np.full(min(n, 64), k["bob"]), k["hist"]))[:64]
    # the voice works the jaw, a scratch or a syllable also jerks the head sideways
    if h.note:
        k["side"] *= -1
        k["jerk"] = 0.13 * k["side"]
    k["jerk"] *= float(np.exp(-beats / 0.22))
    want = float(np.clip(1.25 * h.level * h.shine, 0, 1))
    k["jaw"] += (want - k["jaw"]) * float(1 - np.exp(-dt / (0.035 if want > k["jaw"] else 0.08)))
    k["blink"] = (k["blink"] + beats / 7.0) % 1.0
    shut = float(k["blink"] < 0.045 or 0.09 < k["blink"] < 0.12)
    k["pos"] += (k["goal"] - k["pos"]) * (1 - np.exp(-beats / 0.45))
    k["bite"] *= float(np.exp(-beats / 0.5))

    def behind(nose, facing=1):
        """Edges behind a nose at `nose`, a little in front of it counts as negative."""
        return wrap((float(nose) - u) * facing + 0.45, 4) - 0.45

    cy = 0.12 + 0.45 * k["bob"]
    bright = 0.30 + 0.70 * alive
    calm = float(np.clip((s.calm - 6) / 6, 0, 1)) if s.storm < 0.5 else 0.0
    food_light = 0.0
    food_at = (k["food"] % 4, 0.98)

    if s.storm > 0.5:
        # ------------------------------------------------- the costume comes apart
        k["coil"] += way * beats
        t = k["coil"]
        late = s.drops >= 2
        scene = s.scene % 4
        act = ("coil", "chase", "poles", "nose")[scene] if late else ("chase", "nose", "poles", "chase")[scene]
        hop = float(np.floor(t)) + (1 - (1 - t % 1) ** 4)  # one hops, landing on the beat. The other glides.
        if act == "coil":
            # One long lion climbing round and round. Its back is a stripe wound up the frame.
            head = t * 0.5
            turn = 0.50  # how far it climbs in a lap
            base = (y + 1.0) / 2.0
            nose_y = float(0.5 + 0.5 * np.sin(t / 16 * 2 * np.pi - 1.2))
            d0 = wrap(float(head) - u, 4)
            total = np.zeros_like(y)
            line = np.zeros_like(y)
            for lap in range(2):
                d = d0 + 4 * lap
                hump = arch(2 * d)
                mid = nose_y - turn * d / 4 * (1 if np.cos(t / 16 * 2 * np.pi - 1.2) >= 0 else -1)
                mid = 1 - np.abs(1 - wrap(np.abs(mid), 2))  # it folds back at the floor and at the roof
                off = np.abs(base - mid + 0.1 * arch(2 * d + t % 2) - 0.05)
                part = hard(off - 0.10 - 0.05 * hump, 0.03) * hard(d - 7.0)
                total = np.maximum(total, part * (1 - 0.055 * d))
                line = np.maximum(line, part * hard(0.075 + 0.04 * hump - off, 0.03))
            tint = c["red"] + (c["gold"] - c["red"]) * (wrap(np.floor(2 * d0), 2) * 0.8)[:, None]
            rgb += tint * (total * (1 - line) * 0.9)[:, None] + c["white"] * (line * 0.7)[:, None]
            jaw = max(k["jaw"], float(0.5 + 0.5 * np.sin(t * np.pi)))
            d = behind(head + k["jerk"])
            lion(k, d, (2 * nose_y - 1) * 0.55, jaw, 0, 0, c["red"], c["white"], rgb, 1.0)
            food_at, food_light = ((head + 0.8 + 0.25 * np.sin(t * np.pi / 2)) % 4, (2 * nose_y - 1) * 0.9), 1.0
            closed = np.sin(t * np.pi / 2) < -0.9
        else:
            closed = False
            if act == "chase":
                surge = np.sin(t * np.pi / 8)
                a, b = hop * 0.5 + 0.38 * surge, t * 0.5 + 2.0 - 0.38 * surge
                da, db = behind(a), behind(b)
                size, ca, cb = 1.15, cy, 0.12 + 0.35 * np.sin(t * np.pi)
                closed = abs(surge) > 0.97
            elif act == "nose":
                # face to face across one post, leaning in and out, then the fight moves on a post
                lean = 0.42 + 0.30 * np.cos(t * np.pi / 2)
                meet = np.floor(t / 8) + min(1.0, (t / 8 % 1) * 6)
                da, db = behind(meet - lean), behind(meet + lean, -1)
                size, ca, cb = 1.3, cy, 0.12 - 0.45 * k["bob"]
                closed = lean < 0.14
            else:
                # on the poles: each stands on top of a post and leaps to the next, up and over
                leap = float(np.floor(t / 2) + np.clip((t / 2 % 1 - 0.55) / 0.45, 0, 1) ** 2)
                da, db = behind(leap), behind(leap + 2)
                size, ca, cb = 0.0, 0.42 + 0.12 * k["bob"], 0.42 - 0.12 * k["bob"]
                for d, coat in ((da, c["red"]), (db, c["gold"])):
                    ring = wrap(y * 3.2 + t * 0.5 % 1) < 0.5
                    pole = k["post"] * hard(np.abs(d) - 0.2) * hard(y + 0.35)
                    rgb += np.where(ring[:, None], c["white"] * 0.65, coat * 0.55) * pole[:, None]
                    trail = hard(0.2 - d) * hard(d - 0.2 - 0.9 * (1 - abs(leap % 1 - 0.5) * 2) - 0.25) * hard(0.8 - y)
                    rgb += coat * (trail * 0.8)[:, None]
            snap_a = float(0.35 + 0.35 * np.cos(t * np.pi))
            snap_b = 0.7 - snap_a
            lion(k, db + k["jerk"], cb, snap_b, size, 9, c["gold"], c["white"], rgb, 0.95)
            lion(k, da - k["jerk"], ca, max(k["jaw"], snap_a), size, 9, c["red"], c["white"], rgb, 1.0)
            if act != "poles":
                food_at = (a + 2 if act == "chase" else meet, 0.0)
        if closed and not k["shut"]:
            k["bite"] = 1.0
            rng = f.cube.rng
            k["leaves"] = [[float(food_at[0] % 4), float(food_at[1]), v, w, act == "coil"] for v, w in
                           zip(rng.uniform(-0.9, 0.9, 5).tolist(), rng.uniform(0.3, 1.6, 5).tolist())]
        k["shut"] = bool(closed)
        # the tear: a white rip runs both ways round from the front post
        if k["tear"] < 2.2:
            rip = np.abs(wrap(u + 1, 4) - 2) + 0.12 * np.sign(wrap(y * 3.5) - 0.5)
            front = k["tear"] * 1.05
            rgb *= hard(rip - front)[:, None]
            rgb += c["white"] * (hard(np.abs(rip - front) - 0.07) * 1.2)[:, None]
    else:
        # ------------------------------------------------------------- one lion
        opened = k["age"] + 48 * (s.drops > 0)
        grown = float(np.clip((opened - 16) / 12, 0, 1.9))
        d = behind(k["pos"] + k["jerk"])
        asleep = float(np.clip((10 - opened) / 4, 0, 1)) if not s.drops else 0.0
        if asleep < 1 and calm < 1:
            lion(k, d, cy, k["jaw"], 1.9, grown * (1 - calm), c["red"], c["white"], rgb, bright * (1 - asleep) * (1 - calm))
        if calm > 0:
            # the mouth alone, a whole post tall, saying the words
            big = hard(np.abs(d) - 0.13) * calm
            gap = 0.04 + 0.85 * k["jaw"]
            lip = np.abs(y - 0.05) - gap
            rgb += c["white"] * (big * hard(np.abs(lip - 0.07) - 0.07) * (0.55 + 0.6 * k["jaw"]))[:, None]
            rgb += c["red"] * (big * hard(0.14 - lip) * hard(np.abs(y) - 0.86) * (0.35 + 0.5 * k["jaw"]) * k["post"])[:, None]
        brow = 0.98 if calm > 0.5 or asleep > 0.5 else float(np.clip(cy + 0.9, 0.7, 1.0))
        eyes(k, d, brow, 0.31, c["white"], rgb, 1.1, shut)
        food_at, food_light = ((k["goal"] + 2) % 4, -0.95), 0.75 * alive

    # the lettuce, and what's left of it
    if food_light > 0.02:
        food_at = (float(food_at[0]), float(food_at[1]))
        gap = far((wrap(u - food_at[0] + 2, 4) - 2) * 1.95, y - food_at[1])
        frill = 0.26 + 0.05 * float(np.sin(k["stir"] * np.pi))
        rgb *= (1 - 0.8 * hard(gap - frill))[:, None]
        rgb += c["leaf"] * (hard(gap - frill) * food_light * (0.6 + 0.4 * hard(0.12 - gap)))[:, None]
    for leaf in k["leaves"]:
        leaf[0] += leaf[2] * beats
        leaf[3] -= 0.9 * beats
        leaf[1] += leaf[3] * beats * 0.8
        near = far((wrap(u - leaf[0] + 2, 4) - 2) * 1.95, y - max(leaf[1], -0.98))
        rgb += (c["leaf"] if leaf[4] else c["white"]) * (hard(near - 0.12) * min(1.0, 1.2 * k["bite"] + 0.25))[:, None]
    k["leaves"] = [v for v in k["leaves"] if v[1] > -1.3]
    rgb *= s.light if s.storm > 0.5 or calm < 0.5 else s.hero_light
    np.clip(rgb, 0, 1, out=rgb)
