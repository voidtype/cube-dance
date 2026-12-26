"""A stock chart in a suit. One sharp green line climbs the frame in stiff right-angled steps, a notch on every bass note and
every beat, along a floor rail, up a post, along the roof. The four posts are the bars it's built on, thin steel pinstripes that close
a little higher every bar. The drop is the crash: a red line plunges from roof to floor and the bars fall after it, one a beat.
Then it's steps down, candles that open and close, and a ticker tape. The second crash is dominoes: every post topples along the floor.
In the breakdown the market's shut: steel shutters roll down the posts, and a flat green line lies on the floor with one
blip going along it."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "20. Particle - Business Techno (InsideInfo Remix)", "artist": "", "bpm": 174, "seconds": 251}
SWATCHES = {"up": "#00ff3c", "down": "#ff0a14", "steel": "#8fa6c8", "tick": "#eaffea"}
KNOBS = {"line": Knob(1.0, 0.3, 1.5), "bars": Knob(1.0, 0.0, 1.8)}
PADS = {"crash": Pad("fire", "down"), "rally": Pad("hold", "up")}
# Corners are numbered so that 4 is across, 2 is up and 1 is to the front. Each climb is floor, post, roof.
CLIMBS = ((0, 4, 6, 7), (5, 1, 3, 2), (4, 5, 7, 3), (1, 0, 2, 6))
SPOTS = ((-1, -1), (1, -1), (1, 1), (-1, 1))  # the four posts, going round


def _path(cube, stops):
    """The lights along several edges in a row, and how many edges along each one is."""
    idx, far = [], []
    for i, (a, b) in enumerate(zip(stops, stops[1:])):
        p, d = cube.route(a, b)
        idx.append(p), far.append(d + i)
    return np.concatenate(idx), np.concatenate(far).astype(np.float32)


def setup(cube):
    g = Place(cube)
    post = np.full(cube.n, 4)
    for i, (x, z) in enumerate(SPOTS):
        post[(g.x * x > 0.75) & (g.z * z > 0.75)] = i
    # One strip in three down each post is a pinstripe
    stripe = np.zeros(cube.n, bool)
    for i in range(4):
        seen = [r for r in cube.runs if g.post[r.start] and post[r.start] == i]
        for r in seen[::3]:
            stripe[r] = True
    lap = cube.rng.random(96) < 0.55
    lap[::12] = False
    # The domino each post falls along: from its foot to the next one
    ring = (0, 4, 5, 1)
    fall = [cube.route(ring[i], ring[(i + 1) % 4]) for i in range(4)]
    return {
        "hero": Hero("bass", 50, 260), "score": Score(), "at": g, "post": post, "stripe": stripe, "is_post": post < 4,
        "climbs": [_path(cube, stops) for stops in CLIMBS], "tape": lap, "falls": fall,
        "floor": (g.y < -0.86), "roof": (g.y > 0.80), "low": (g.y < -0.78) & ~g.post, "top": (g.y > 0.96) & ~g.post,
        "lowline": (g.y < -0.80) & (g.z > 0.8), "slats": (post < 4) & ((g.y * 4.5) % 1.0 < 0.55), "shutter": 0.0,
        "n": 0, "since": 0.0, "price": 0.3, "shown": 0.3, "which": 0, "old": [], "kick": 0.0, "weight": 0.0, "heavy": False,
        "bars": np.zeros(4), "bars_to": np.zeros(4), "crash": 99.0, "quiet": 0.0, "blip": 0.0, "roll": 0.0,
        "open": np.zeros(4), "close": np.full(4, 0.5), "seed": 1,
    }


def put(rgb, much, tint):
    """Add light only where there is some, which is far quicker than touching the whole cube."""
    i = np.flatnonzero(much > 0.004)
    rgb[i] += tint * much[i, None]


def render(f, rgb):
    s, c, k = f.state, f.colour, f.knob
    g, h = s["at"], s["hero"]
    m = s["score"].follow(f, h)
    ear, beats = m.ear, f.dt / m.span
    up, down, steel, tick = (c[v] for v in ("up", "down", "steel", "tick"))
    if f.discontinuity:
        s["old"].clear()
        s.update(n=0, price=0.3, shown=0.3, crash=99.0)
        s["bars_to"][:] = 0
    alive = min(1.0, 5 * f.energy)
    s["since"] += beats
    s["crash"] += beats
    if ear.beat:
        s["since"] = 0.0
        s["n"] += 1
    if m.drop or f.pad["crash"].pressed:
        s["n"], s["crash"], s["price"], s["shown"] = 0, 0.0, 0.0, 0.0
        s["old"].clear()
    n, phase = s["n"], min(1.0, s["since"])
    # The bass stops and starts, so judge the weight over a couple of bars
    s["weight"] += (ear.drive - s["weight"]) * (1 - np.exp(-beats / 6))
    s["heavy"] = s["weight"] > (0.15 if s["heavy"] else 0.45)
    shut = m.drops > 0 and not s["heavy"] and m.since > 24
    s["quiet"] += (shut - s["quiet"]) * (1 - np.exp(-beats / 1.5))
    s["kick"] = 1.0 if h.note else s["kick"] * np.exp(-beats / 0.35)
    storm = m.drops > 0 and not shut and m.since < 900
    scene = n // 32 % 4 if storm else -1
    second = m.drops > 1

    which = s["post"]

    def on_posts(values, rest=0.0):
        return np.append(values, rest)[which]

    if s["crash"] < 5.0:
        # The plunge: it falls like a stone in a beat, and lies there. The bars let go one at a time.
        t = s["crash"]
        at = 1.0 - 1.95 * min(1.0, (t / 0.9) ** 2)
        streak = (g.y > at) & (g.y < at + 0.9 * np.clip(1.2 - 0.5 * t, 0, 1))
        put(rgb, streak * np.clip(1.0 - (g.y - at) * 0.9, 0.12, 1) * alive * max(0.0, 1 - t / 2.2), down)
        put(rgb, (np.abs(g.y - at) < 0.09) * alive * max(0.0, 1.15 - t / 1.6), tick)
        if t > 0.85:
            put(rgb, s["floor"] * alive * max(0.25, 1.4 - 0.5 * (t - 0.85)), down)
        gone = np.clip((t - 0.9 - np.arange(4) * 0.9) / 0.8, 0, 1) ** 2
        tops = on_posts(1.0 - 2.4 * gone, -9.0)
        put(rgb, (g.y < tops) * (g.y > tops - 1.9) * (~s["floor"]) * 0.60 * k["bars"] * alive, steel)
        put(rgb, (np.abs(g.y - tops) < 0.10) * (tops < 0.98) * alive, down)
    elif storm and scene == 0 and not second:
        # Sell, sell: stairs down, two posts at a time out of step, with a small bounce
        step = (n + np.array([0, 2, 4, 6])) % 8
        height = 0.92 - 0.25 * step + 0.13 * np.exp(-phase * 5) * (step % 4 == 3)
        level = on_posts(height, -9.0)
        put(rgb, (np.abs(g.y - level) < 0.17 + 0.08 * s["kick"]) * alive, down)
        put(rgb, s["is_post"] * (g.y < level) * (0.34 + 0.30 * s["kick"]) * alive, down)
        put(rgb, (np.abs(g.y - level + 0.02) < 0.06) * s["is_post"] * alive, tick)
        put(rgb, s["low"] * (0.35 + 0.65 * s["kick"]) * alive, down)
        # The strike price they're all falling away from
        put(rgb, s["top"] * (0.75 if n // 8 % 2 == 0 else 0.25) * alive, steel)
    elif storm and (scene == 0 or scene == 3 and second):
        # The second crash: dominoes. A post goes out from the top and lies down along the floor.
        i = n % 4
        t = 1 - (1 - phase) ** 2
        for j in range(4):
            age = (i - j) % 4 + phase
            idx, along = s["falls"][j]
            if age < 1:
                standing = (which == j) & (g.y < 1.0 - 2.2 * t)
                put(rgb, standing * 0.85 * alive, tick)
            laid = min(1.0, t * 1.2) if age < 1 else 1.0
            glow = np.clip(1.25 - 0.42 * age, 0, 1) * alive
            rgb[idx] += down * ((along < laid) * glow)[:, None]
            rgb[idx] += tick * ((np.abs(along - laid) < 0.05) * (age < 1) * alive)[:, None]
        put(rgb, s["is_post"] * on_posts((np.arange(4) - i) % 4 == 1) * 0.5 * alive, steel)
        put(rgb, s["stripe"] * on_posts((np.arange(4) - i) % 4 == 2) * 0.35 * alive, steel)
        # What it was worth: the roof over the front loses a slice with every post that goes
        put(rgb, s["roof"] * (g.z > 0.7) * (np.abs(g.x) < 1.05 - 0.26 * i) * (0.45 + 0.55 * s["kick"]) * alive, down)
    elif storm and scene == 1:
        # Candles: four of them, each with a thin wick. New prices on the beat, green for up and red for down.
        if ear.beat:
            s["open"] = s["close"].copy()
            move = f.cube.rng.uniform(0.7, 1.4, 4) * f.cube.rng.choice([-1, 1], 4)
            turn = s["open"] + move
            turn = np.where(np.abs(turn) > 0.88, s["open"] - move, turn)
            s["close"] = np.where((np.arange(4) + n) % 2 == 0, np.clip(turn, -0.88, 0.88), s["open"])
        now = s["open"] + (s["close"] - s["open"]) * (1 - np.exp(-phase * 7))
        a, b = on_posts(np.minimum(s["open"], now) - 0.15, 9.0), on_posts(np.maximum(s["open"], now) + 0.15, 9.0)
        rises = on_posts(s["close"] >= s["open"], 0) > 0
        body = (g.y > a) & (g.y < b) & s["is_post"]
        rgb += np.where(rises[:, None], up, down) * (body * (0.85 + 0.3 * s["kick"]) * alive)[:, None]
        # The index: a good two beats light the roof, a bad two the floor
        fade = (0.45 + 0.55 * np.exp(-(n % 2 + phase) / 0.8)) * alive
        put(rgb, (s["roof"] if n // 2 % 2 else s["low"]) * ~s["is_post"] * fade, up if n // 2 % 2 else down)
        put(rgb, s["is_post"] * (g.y > a - 0.30) * (g.y < b + 0.30) * ~body * 0.40 * alive, steel)
        put(rgb, (np.abs(g.y - on_posts(now, 9.0)) < 0.045) * s["is_post"] * alive, tick)
    elif storm and scene == 2:
        # The ticker tape: dashes run round the roof one way and the floor the other
        s["roll"] += beats * (0.75 + 0.5 * s["kick"]) * (-1 if f.reverse else 1)
        for part, way, tint in ((s["roof"], 1, up if second else down), (s["floor"], -1, down if second else up)):
            cell = np.floor(g.around * 96 + way * s["roll"] * 3).astype(int) % 96
            put(rgb, part * s["tape"][cell] * (0.62 + 0.4 * s["kick"]) * alive, tint)
        deal = on_posts((np.arange(4) % 2 == n // 2 % 2) * (1 - 0.8 * phase * (n % 2)))  # a front post and the one across
        put(rgb, s["is_post"] * deal * 0.9 * alive, tick)

    # The climb: a notch on every beat, and half a one more on each bass note
    climbing = not storm or scene == 3 and not second and s["crash"] > 5
    if climbing:
        rate = 1.0 if m.opened > 32 or storm else 0.75
        if ear.beat and not shut:
            s["price"] += 0.125 * rate
        if h.note and not shut:
            s["price"] += 0.0625
        if f.pad["rally"].held:
            s["price"] += beats * 0.4
        if s["price"] > 3.25 and m.togo > 8:
            s["old"] = [[s["which"], 0.0]]
            s["which"], s["price"], s["shown"] = (s["which"] + 1) % 4, 0.0, 0.0
        if ear.beat and n % 4 == 0 and not shut:
            s["bars_to"] = np.where(np.arange(4) <= n // 4 % 4, np.minimum(s["bars_to"] + 0.10, 1.9), s["bars_to"])
        if m.togo < 8:  # the peak
            s["price"] = max(s["price"], 3.05 - m.togo * 0.30)
    s["shown"] += (s["price"] - s["shown"]) * (1 - np.exp(-beats / 0.10))
    s["bars"] += (s["bars_to"] - s["bars"]) * (1 - np.exp(-beats / 0.25))
    if s["crash"] < 5 or shut:
        s["bars_to"][:] = 0.15
    if climbing:
        tops = on_posts(s["bars"] - 0.95, -9.0)
        put(rgb, s["stripe"] * (g.y < tops) * 0.34 * k["bars"] * alive * (1 - s["quiet"]), steel)
        put(rgb, s["is_post"] * (np.abs(g.y - tops) < 0.035) * 0.9 * k["bars"] * alive * (1 - s["quiet"]), steel)
    rgb *= m.light

    if s["quiet"] < 0.03:
        s["shutter"] = 0.0
    else:
        # Shut: flat on the floor at the front, with a blip that goes along
        s["blip"] += beats / 8
        x = (s["blip"] % 1.0) * 2.4 - 1.2
        flat = s["lowline"] * (0.35 + 0.65 * (np.abs(g.x - x) < 0.10))
        q = s["quiet"] * alive * m.hero_light
        put(rgb, flat * q, up)
        # The shutters come down a notch a beat, the front pair first
        s["shutter"] = min(2.2, s["shutter"] + beats / 10) if shut else s["shutter"]
        fall = np.floor(s["shutter"] * 9) / 9
        put(rgb, s["slats"] * (g.y > 1.0 - np.where(g.z > 0, fall, fall - 0.5)) * 0.24 * q, steel)
        rgb += tick * (s["is_post"] * (g.z > 0) * (np.abs(g.x - np.sign(x)) < 0.4) * (np.abs(x) > 0.95)
                       * (np.abs(g.y + 0.55) < 0.35) * 0.7 * q)[:, None]
    if climbing:
        def line(path, far, bright, hot):
            idx, along = path
            behind = far - along
            drawn = behind > 0
            head = drawn & (behind < 0.16 + 0.10 * s["kick"])
            rgb[idx] *= np.where(drawn, 0.1, 1.0)[:, None]
            rgb[idx] += up * (drawn * (0.42 + 0.58 * np.clip(1 - behind * 1.1, 0, 1)) * bright)[:, None]
            rgb[idx] += tick * (head * hot * bright)[:, None]

        live = alive * k["line"] * m.hero_light * (1 - s["quiet"])
        for one in s["old"]:
            one[1] += beats
            line(s["climbs"][one[0]], 3.3, live * max(0.0, 1 - one[1] / 6) * 0.6, 0.0)
        s["old"] = [one for one in s["old"] if one[1] < 6]
        line(s["climbs"][s["which"]], s["shown"], live * (0.75 + 0.25 * h.level), 0.6 + 0.5 * s["kick"])
        # Its rival climbs the other side of the cube, so one of the two is always at the front
        if storm or m.togo > 8 and (m.opened > 8 or not m.drops):
            line(s["climbs"][s["which"] ^ 1], s["shown"], live * (0.75 + 0.25 * h.level) * (1.0 if storm else 0.7), 0.6 + 0.5 * s["kick"])
    f.light("crash", down, 0.3 + 0.7 * (m.togo < 16))
