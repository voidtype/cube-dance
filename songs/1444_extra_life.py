"""Game over, then not. A blocky little hero in red and blue hops on the spot at the foot of one post, with three
red hearts on the roof above. The hearts go out one by one; when the last is gone the hero falls flat along
the floor, and a pale see-through copy floats up out of it under a gold ring. At the drop the copy reaches the
bonus level: soft gold platforms slide out from the posts one by one and it springs from each to the next,
over the roof, hanging weightless at the top. In the second drop there are two of them, leaving pink prints in
the air."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Afterlife - BCee Remix", "artist": "Camo & Krooked", "bpm": 175.0, "seconds": 268}
SWATCHES = {"heart": "#ff0018", "shirt": "#e81808", "jeans": "#1030e0", "face": "#ffb070", "ghost": "#a8dcff",
            "gold": "#ffa818", "pink": "#ff3890"}
ROUND = (7, 3, 2, 6)          # the posts in the order the copy visits them, by their top corner
DECK = (0.34, 0.52, 0.26, 0.44)  # how high each post's platform is
HOP = 4.0                      # beats from one platform to the next


def setup(cube):
    x, y, z = (cube.xyz / np.abs(cube.xyz).max(axis=0)).T
    up = cube.xyz01[:, 1]
    top = np.asarray(cube.corner_xyz, np.float32)[list(ROUND)]
    sx, sz = np.sign(top[:, 0]), np.sign(top[:, 2])
    posts = np.array([(x * a > 0.74) & (z * b > 0.74) for a, b in zip(sx, sz)])
    front = z > 0.78
    hearts = []
    for k in range(3):  # square-cut hearts on the front roof rail: two lobes over a narrower foot
        dx, dy = np.abs(x - (k - 1) * 0.48), up
        hearts.append(front & (dy > 0.86) & (np.where(dy > 0.93, dx < 0.15, dx < 0.085)))
    turn = (np.arctan2(z, x) / (2 * np.pi) * 4 + 0.5) % 4  # stepping stones, two to each side of the roof
    side, part = turn.astype(int), turn % 1.0
    num = side * 2 + (part > 0.5)
    stone = (up > 0.88) & (np.abs(part % 0.5 - 0.25 - np.where(part > 0.5, -0.06, 0.06)) < 0.085)
    return {"hero": Hero("voice", 250, 1400), "score": Score(), "mx": cube.xyz[:, 0].astype(np.float32), "my": cube.xyz[:, 1].astype(np.float32),
            "mz": cube.xyz[:, 2].astype(np.float32), "stone": stone, "num": num, "drift": np.arctan2(z, x) / (2 * np.pi) % 1.0, "x": x, "z": z, "up": up,
            "posts": posts, "top": top, "hearts": hearts, "front": front, "roof": up > 0.955, "floor": up < 0.13,
            "dither": (np.floor(up * 46) % 2 == 0), "ditherx": (np.floor((x + z) * 23) % 2 == 0),
            "echo": [], "dent": np.zeros(4), "seen": np.zeros(4), "landed": -1, "quiet": 0.0, "fall": 0.0, "rise": 0.0,
            "hop": 0.0, "lost": np.zeros(3), "halo": 0.0, "left": 3, "hops": 0.0}


def travel(s, hops):
    """Where the copy is: off one platform, up its post, over the roof and down to the next."""
    n, t = int(np.floor(hops)), hops % 1.0
    a, b = n % 4, (n + 1) % 4
    u = t + 0.105 * np.sin(2 * np.pi * t)  # fast off the deck, slow in the air
    rise, sink = 1 - DECK[a], 1 - DECK[b]
    far = u * (rise + 1 + sink)
    spot = s["top"][a].copy()
    if far < rise:
        spot[1] += (far - rise) * 2.6
    elif far < rise + 1:
        spot = s["top"][a] + (s["top"][b] - s["top"][a]) * (far - rise)
    else:
        spot = s["top"][b].copy()
        spot[1] -= (far - rise - 1) * 2.6
    return spot, a, t


def block(s, spot, size):
    a, b, c = (float(v) for v in spot)
    return (np.abs(s["mx"] - a) < size) & (np.abs(s["mz"] - c) < size) & (np.abs(s["my"] - b) < size * 1.25)


def render(f, rgb):
    s, c, h = f.state, f.colour, f.state["hero"]
    score = s["score"].follow(f, h)
    ear, beats = score.ear, f.dt / score.span
    alive, storm = min(1.0, 3 * f.energy), score.storm
    bonus = storm > 0.35 and score.drops > 0
    if f.discontinuity:
        s["echo"].clear()
        s.update(quiet=0.0, fall=0.0, rise=0.0, landed=-1)
        s["seen"][:] = 0
    if score.drop:
        s["seen"][:] = (1, 0, 0, 0)
        s["landed"], s["hops"] = -1, 0.0
        s["echo"].clear()
    up, posts = s["up"], s["posts"]
    s["halo"] = 1.0 if h.note else s["halo"] * np.exp(-beats / 0.8)
    s["lost"] *= np.exp(-beats / 1.2)

    if not bonus:
        # --- the level: a hero with three hearts, who hops on the beat
        s["quiet"] += beats
        dead = score.drive < 0.4 or score.togo < 30
        left = 0 if dead else max(1, 3 - int(s["quiet"] // 32))
        if left < s["left"]:
            s["lost"][left:s["left"]] = 1.0
        s["left"] = left
        for k, heart in enumerate(s["hearts"]):
            blink = 0.55 + 0.45 * ear.thump if k == left - 1 else 0.6
            glow = blink if k < left else 0.9 * s["lost"][k] * (np.floor(s["lost"][k] * 7) % 2)
            rgb += c["heart"] * (heart * glow * alive)[:, None]
        s["fall"] += np.clip(dead - s["fall"], -beats, beats / 1.5)
        s["hop"] = 1.0 if ear.beat else s["hop"] * np.exp(-beats / 0.45)
        lift = 0.10 * np.sin(np.pi * np.clip(s["hop"], 0, 1)) * (1 - s["fall"])
        tone = np.zeros_like(rgb)
        if s["fall"] < 0.6:  # standing: legs, shirt, face, in hard blocks on the first post
            tall = up - lift - 0.03
            here = posts[0] & (tall > 0)
            tone[here & (tall < 0.13)] = c["jeans"]
            tone[here & (tall > 0.145) & (tall < 0.29)] = c["shirt"]
            tone[here & (tall > 0.305) & (tall < 0.42)] = c["face"]
            rgb += tone * (0.85 * alive * (1 - 0.4 * s["fall"]))
        else:        # flat out along the front of the floor
            along = 1 - s["x"]
            here = s["floor"] & s["front"]
            tone[here & (along > 0.10) & (along < 0.38)] = c["jeans"]
            tone[here & (along > 0.42) & (along < 0.72)] = c["shirt"]
            tone[here & (along > 0.76) & (along < 1.0)] = c["face"]
            rgb += tone * (0.38 * alive)
        s["rise"] = s["rise"] + beats / 40 if dead and s["fall"] >= 1 else max(0.0, s["rise"] - beats / 4)
        if dead and score.togo < 30:
            s["rise"] = max(s["rise"], 1 - (score.togo - 6) / 26)
        rise = min(1.0, s["rise"])
        if rise > 0:  # the copy goes up, one line lit and one not, with a ring over its head
            sway = 0.02 * np.sin(s["quiet"] * 0.8)
            feet = 0.02 + 0.50 * rise + sway
            tall = up - feet
            body = posts[0] & (tall > 0) & (tall < 0.38) & s["dither"]
            soft = 0.45 + 0.55 * h.level
            ring = np.abs(tall - 0.43) < 0.016
            rgb *= 1 - 0.5 * h.shine
            show = alive * score.hero_light * min(1.0, 6 * rise)
            rgb[body] = c["ghost"] * (soft * show)
            rgb += c["gold"] * (ring * (0.40 + 0.60 * max(s["halo"], h.level)) * show)[:, None]
        rgb *= max(score.light, 0.25 * score.hero_light)
        return

    # --- the bonus level
    pace = HOP if score.scene % 4 != 3 else HOP / 2
    s["hops"] += beats / pace
    hops = s["hops"]
    both = (score.drops + score.scene) % 2 == 0  # turn about, and the second drop starts with two
    who = (0, 2) if both else (0,)
    s["fall"] = s["rise"] = s["quiet"] = 0.0
    s["left"] = 3
    n = int(np.floor(hops))
    if n != s["landed"]:
        s["landed"] = n
        for w in who:
            s["dent"][(n + w) % 4] = 1.0
    s["dent"] *= np.exp(-beats / 0.8)
    for k in range(4):  # each platform slides in as the copy is on its way to it
        want = hops > k - 0.8 or both and hops > (k - 2) % 4 - 0.8
        s["seen"][k] += np.clip(want - s["seen"][k], 0, beats / 1.6)
        slide = (1 - s["seen"][k]) ** 2
        deck = DECK[k] - 0.13 - 0.07 * s["dent"][k] - slide * 0.6
        d = up - deck
        slab = posts[k] & (np.abs(d) < 0.055 + 0.02 * s["dent"][k])
        rest = posts[k] & (d < -0.055) & s["dither"]  # its pillar, all the way down
        glow = 0.80 + 0.25 * ear.thump + 0.4 * s["dent"][k]
        rgb += c["gold"] * ((slab * glow + rest * (0.30 + 0.5 * s["dent"][k])) * s["seen"][k] ** 0.5 * alive)[:, None]
    # stepping stones along the roof arrive one a beat, and light in turn like a scale being played
    stones = min(8, int(score.since))
    if stones:
        beat = 0.38 + 0.62 * ear.thump * ((s["num"] + ear.beats) % 4 == 0)
        rgb += (c["pink"] if both else c["gold"]) * (s["stone"] * (s["num"] < stones) * beat * alive)[:, None]
    # and far below, slow banks of cloud along the floor
    cloud = s["floor"] & ((s["drift"] * 5 + 0.05 * score.since) % 1.0 < 0.55) & ~posts.any(axis=0)
    rgb += c["ghost"] * np.array([0.35, 0.45, 1.0]) * (cloud * (0.40 + 0.25 * h.level) * alive)[:, None]
    s["echo"] = [[a + beats / 2.2, p] for a, p in s["echo"] if a + beats / 2.2 < 1]
    spots = []
    for w in who:
        spot, at, t = travel(s, hops + w)
        spots.append((spot, t))
    if h.note:  # a sung note leaves a print of itself hanging in the air
        s["echo"] = s["echo"][-7:] + [[0.0, spot.copy()] for spot, _ in spots]
    elif int(score.since * 2.5) != int((score.since - beats) * 2.5):  # and a fainter one as it goes
        s["echo"] = s["echo"][-7:] + [[0.35, spot.copy()] for spot, _ in spots]
    for age, spot in s["echo"]:
        left = block(s, spot, 0.34 * (1 - 0.4 * age))
        rgb[left] = np.maximum(rgb[left], (c["pink"] if both else c["ghost"] * np.array([0.35, 0.5, 1.0])) * (0.8 * (1 - age) ** 1.3 * alive))
    rgb *= score.light
    for spot, t in spots:
        float_ = np.sin(np.pi * t)
        body = block(s, spot, 0.33 + 0.06 * float_)
        see = np.where(s["dither"] | (np.abs(s["my"]) > 1.1) & s["ditherx"], 1.0, 0.45)
        rgb[body] = c["ghost"][None] * (see[body] * (1.05 + 0.35 * h.level) * alive * score.hero_light)[:, None]
        # its ring, wide and thin, tips as it goes over the top
        high = min(spot[1] + 0.42, 1.28)  # flat round the whole roof when it hangs there
        ring = np.abs(s["my"] - high + 0.25 * (s["mx"] - spot[0]) * np.cos(np.pi * t)) < 0.045
        rgb += c["gold"] * (ring * ~body * (0.25 + 0.55 * s["halo"]) * alive * score.hero_light)[:, None]
