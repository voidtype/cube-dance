"""A tin of peaches and a cheap opener. In the dark a toothed wheel bites round the top ring in greedy little jerks and
leaves one bright cut line behind it, with a thin glint of amber under the metal. At the drop the lid pings white and in
the same beat the syrup bursts out over the near rim, down both front posts and across the front floor. It stays there,
thick and slow, while fat sunset-yellow slices crawl through it: one per funky stab, over the rim, down a front post,
wobbling like jelly where they land on the floor.

After the pour come heavy strings of syrup down the front posts, then a spoon chasing the last slices round the bottom,
then the opener starts on the next tin and the lid pings again. The second drop is a bigger tin: slices come in pairs.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Peaches (feat. Droop Capone)", "artist": "A.Skillz/Krafty Kuts/Droop Capone", "bpm": 170.5, "seconds": 267}
SWATCHES = {"peach": "#ffa51c", "blush": "#ff3a1e", "syrup": "#ff7600", "tin": "#c4dcff", "juice": "#fff0b8"}
TURNS = ((1, -1), (0, 1), (1, 1), (0, -1))  # the front post the next slice comes down, and which way it faces


def setup(cube):
    x, y, z = (cube.xyz / 1.35).T
    up = cube.xyz01[:, 1]
    # The way round the square, 0 to 4, with the four posts on whole numbers
    round_ = np.select([(z >= np.abs(x)), (x >= np.abs(z)), (-z >= np.abs(x))],
                       [(x + 1) / 2, 1 + (1 - z) / 2, 2 + (1 - x) / 2], 3 + (z + 1) / 2) % 4
    top, floor = up > 0.85, up < 0.15
    slides = {}
    for post in (0, 1):
        for way in (-1, 1):
            off = ((round_ - post + 2) % 4 - 2) * way
            side = ~top & ~floor & (np.abs(off) < 0.2)
            over, land = top & (off <= 0.06) & (off > -1), floor & (off >= -0.06) & (off < 1)
            along = np.where(over, 1 + off, np.where(land, 2 + off, 2 - up))
            idx = np.flatnonzero(over | land | side)
            slides[post, way] = idx, along[idx].astype(np.float32)
    posts = []
    for post in range(4):
        off = np.abs((round_ - post + 2) % 4 - 2)
        a, b = np.flatnonzero((off < 0.2) & ~floor), np.flatnonzero(floor)
        posts.append((a, 1 - up[a], b, off[b]))
    # The near side, where the syrup comes: how far each light is from the rim, 0 at the lid to 2.4 mid-floor
    side = np.maximum(np.abs(x), np.abs(z))
    front = np.flatnonzero(z > 0.70)
    fx, fu = np.abs(x[front]), up[front]
    down = np.where(fu > 0.85, 0.0, np.where(fu < 0.15, 1.0 + 0.7 * np.clip(1 - fx, 0, 1), 1 - fu))
    lane = np.floor(6 * cube.rng.random(len(cube.runs)))
    run = np.zeros(cube.n)
    for k, part in enumerate(cube.runs):
        run[part] = lane[k] / 6
    return {"front": front, "down": down.astype(np.float32), "grade": (1.6 * down + run[front]).astype(np.float32),
            "outer": (side[top] > 0.88).astype(np.float32), "flood": 0.0, "hero": Hero("stab", 350, 1800), "score": Score(), "round": round_.astype(np.float32), "y": cube.xyz[:, 1].astype(np.float32),
            "top": np.flatnonzero(top), "floor": np.flatnonzero(floor), "slides": slides, "posts": posts,
            "back": np.flatnonzero((z < -0.68) & ~top), "up": up.astype(np.float32),
            "high": np.flatnonzero(up > 0.62), "mid": np.flatnonzero(~top & ~floor),
            "bite": 0.0, "goal": 0.0, "ping": 99.0, "act": 3, "verse": False, "slices": [], "strings": [], "turn": 0,
            "spoon": 0.0, "spoon_to": 0.0, "lit": np.zeros(4), "wait": 9.0, "jolt": 0.0, "wave": 0.0}


def render(f, rgb):
    s, c = f.state, f.colour
    h = s["hero"]
    q = s["score"].follow(f, h)
    ear, beats = q.ear, f.dt / q.span
    if f.discontinuity:
        s["slices"].clear(), s["strings"].clear()
        s.update(ping=99.0, bite=0.0, goal=0.0)
    alive = min(1.0, 3 * f.energy)
    # Out of the chorus it's back to cutting, so the next lid has something to come off
    song = f.track.phrase if f.track else None
    if q.drop or (song.kind == "chorus" if song else q.storm > 0.85):
        s["verse"] = False
    elif q.since > 4 and (song or q.storm < 0.6):
        s["verse"] = True
    act = q.scene % 4 if q.drops and not s["verse"] else 3
    if q.drop or (act == 0 and s["act"] == 3):
        s["ping"], s["flood"] = 0.0, 1.0
        s["slices"].clear(), s["strings"].clear()
    if act == 3 and s["act"] != 3:
        s["bite"] = s["goal"] = 0.0
    s["act"] = act
    s["ping"] += beats
    s["wait"] += beats
    s["wave"] += beats
    s["jolt"] = 1.0 if ear.snap else s["jolt"] * np.exp(-beats / 0.7)
    top, rnd, y = s["top"], s["round"], s["y"]
    rt, yt = rnd[top], y[top]
    pair = q.drops >= 2

    # The syrup. One beat from the rim to the floor, then it hangs there and slides
    cutting = act == 3
    hush = 1.0  # everything holds its breath in the last bar
    if cutting:
        hush = 0.30 + 0.70 * min(1.0, q.togo / 4)
    s["flood"] += ((0.0, 0.62, 0.45, 0.0)[act] - s["flood"]) * (1 - np.exp(-beats / 2)) if act else 0.0
    if s["flood"] > 0.02 and not cutting:
        i, down = s["front"], s["down"]
        reach = 9.0 if s["ping"] > 1 else 1.9 * min(1.0, s["ping"] + 0.12) ** 1.4
        slide = (s["grade"] - np.float32(0.16 * s["wave"] % 1.0)) % 1.0
        first = np.exp(-s["ping"] / 1.2)
        glow = np.where(slide < 0.68, np.float32(1.0), np.float32(0.42))
        glow *= np.float32(s["flood"] * alive * (0.60 + 0.24 * ear.thump + 0.25 * first))
        if reach < 3:
            glow *= down < reach
        rgb[i] += c["syrup"] * glow[:, None]
        if reach < 3:
            rgb[i[np.abs(down - reach) < 0.12]] = c["juice"] * alive

    # The opener: a jerk a beat, with a little slip back after each one
    if cutting:
        if ear.beat:
            s["goal"] = min(4.0, s["goal"] + (0.0625 if s["verse"] and q.drops else 0.125))
        s["bite"] += (s["goal"] - s["bite"]) * (1 - np.exp(-beats / 0.12))
        at = s["bite"] - 0.035 * np.sin(np.pi * min(1.0, 1 - ear.thump)) * (s["goal"] < 4)
        behind = at - rt
        cut = behind > 0
        lip = 0.42 * cut * (yt > 1.17) * s["outer"]
        curl = cut * (behind < 0.42) * (yt > 0.98 + 0.7 * behind) * 0.55  # fresh metal, peeling up
        level = alive * hush
        rgb[top] += c["tin"] * (np.maximum(lip, curl) * level * (0.75 + 0.35 * ear.thump))[:, None]
        glint = cut * (yt < 1.17) * s["outer"] * ((rt * 9 - 0.25 * s["wave"]) % 1 < 0.5)
        rgb[top] += c["syrup"] * (glint * level * (0.20 + 0.45 * ear.rumble))[:, None]
        # The wheel, teeth and all, with its handle hanging down
        i = s["high"]
        side, rise = (rnd[i] - at + 2) % 4 - 2, y[i] - 1.05
        far = np.hypot(side * 2.6, rise)
        near = np.flatnonzero(far < 0.62)
        i, far = i[near], far[near]
        teeth = np.sin(7 * np.arctan2(rise[near], side[near]) + 26 * at) > -0.1
        wheel = np.where(far < 0.2, 1.0, teeth)
        rgb[i] = c["juice"] * (wheel * alive * hush * (0.60 + 0.4 * ear.thump))[:, None]

    # Ping. The whole lid flashes, swings over the back and hangs there, still ringing.
    p = s["ping"]
    if p < 40 and not cutting:
        if p < 1.2:
            going = np.clip((rt % 4 - 2 + 2) % 4, 0, 4)
            front = np.abs((going - 2.5 + 2) % 4 - 2)  # 0 on the back edge, 2 at the front
            left = front < 2.1 * (1 - max(0.0, p - 0.4) / 0.8)
            white = (left * 1.2)[:, None]
            rgb[top] = rgb[top] * (1 - np.minimum(1, white)) + c["tin"] * white
        hang = np.clip((p - 0.5) / 0.9, 0, 1) ** 2
        ring = np.exp(-p / 5) * np.cos(2 * np.pi * p)
        b = s["back"]
        low = 1 - hang * (0.93 + 0.12 * ring * (p > 1.4))
        shine = 0.10 + 0.55 * np.exp(-p / 2.5) + 0.25 * np.exp(-p / 8) * abs(ring)
        rgb[b] += c["tin"] * ((s["up"][b] > low) * shine * np.clip((40 - p) / 4, 0, 1))[:, None]

    rgb *= q.light

    # --- the stabs --------------------------------------------------------------
    bright = q.hero_light * alive
    fresh = h.note and s["wait"] > 0.7
    if fresh:
        s["wait"] = 0.0
        n = s["turn"] = s["turn"] + 1
        post, way = TURNS[n % 4]
        if act == 0:
            s["slices"].append([0.0, post, way])
            if pair:
                s["slices"].append([0.0, 1 - post, way])
            s["slices"] = s["slices"][-(5 if pair else 4):]
        elif act == 1:
            s["strings"] = s["strings"][-3:] + [[0.0, (0, 1, 0, 1, 2, 1, 0, 3)[n % 8]]]
        elif act == 2:
            s["lit"][n % 4] = 1.0
        else:
            s["lit"][0] = 1.0
    s["lit"] *= np.exp(-beats / 1.1)

    for one in s["slices"]:
        one[0] += beats
    s["slices"] = [v for v in s["slices"] if v[0] < 10.5]
    for i, (age, post, way) in enumerate(s["slices"]):
        # Creep to the edge, tip over, fall, and wobble to a stop
        if age < 1.0:
            at = 0.66 + 0.40 * age**1.6
        elif age < 2.2:
            at = 1.06 + 1.10 * ((age - 1) / 1.2) ** 2
        else:
            at = 2.42 - 0.26 * np.exp(-(age - 2.2) / 0.5)
        settle = max(0.0, age - 2.2)
        wob = np.exp(-settle / 2.5) * np.sin(2 * np.pi * settle) + 0.6 * s["jolt"] * np.sin(9 * s["jolt"] + i) if age > 2.2 else 0.0
        at = at + 0.05 * wob
        half = (0.25 + 0.06 * wob) * np.clip((10.5 - age) / 2.5, 0, 1) * f.size
        idx, along = s["slides"][post, way]
        near = np.flatnonzero(np.abs(along - np.float32(at)) < np.float32(half + 0.07))  # only the lights it's on
        if half < 0.02 or not len(near):
            continue
        idx, gap = idx[near], np.abs(along[near] - at) / half
        rgb[idx] *= 0.12  # and a dark rim, so it stands out of the syrup
        body = np.clip((1 - gap) * 12, 0, 1)
        skin = np.clip(gap * 2.2 - 1.05, 0, 1)[:, None]  # red where the stone was
        level = 0.62 + 0.55 * np.exp(-age / 1.3) + 0.35 * np.exp(-settle / 0.5) * (age > 2.2)
        tone = c["peach"] * (1 - skin) + c["blush"] * skin + c["juice"] * (0.22 + 0.4 * np.exp(-age / 0.35))
        rgb[idx] += tone * (body * min(1.15, level) * bright)[:, None]

    # Syrup in strings: a heavy bead runs down, the string thins, a pool spreads
    for one in s["strings"]:
        one[0] += beats
    s["strings"] = [v for v in s["strings"] if v[0] < 12]
    for age, post in s["strings"]:
        a, down, b, off = s["posts"][post]
        end = 0.12 + 1.0 * np.clip(age / 3.2, 0, 1) ** 1.8
        start = np.clip((age - 4) / 5, 0, 1)
        string = (down < end) * (down > start) * (0.32 + 0.5 * np.exp(-age / 2))
        bead = np.abs(down - end + 0.09) < 0.10
        rgb[a] += (c["syrup"] * string[:, None] + c["peach"] * bead[:, None]) * bright
        pool = 0.62 * np.clip((age - 3) / 2.5, 0, 1) ** 0.6 * np.clip((12 - age) / 4, 0, 1)
        if pool > 0.02:
            wet = np.clip((pool - off) * 25, 0, 1)
            lip = wet * (off > pool - 0.10)
            rgb[b] += (c["syrup"] * (0.32 * wet)[:, None] + c["peach"] * (0.5 * lip)[:, None]) * bright

    # The spoon chases four slices round the bottom of the tin
    if act == 2:
        if ear.beat:
            s["spoon_to"] += 0.25
        s["spoon"] += (s["spoon_to"] - s["spoon"]) * (1 - np.exp(-beats / 0.35))
        fl = s["floor"]
        ahead = (rnd[fl] - s["spoon"]) % 4
        spoon = (ahead < 0.16) | (ahead > 3.94)
        rgb[fl] += c["tin"] * (0.7 * spoon * bright)[:, None]
        m = s["mid"]
        m = m[np.abs((rnd[m] - s["spoon"] + 2) % 4 - 2) < 0.14]
        rgb[m] += c["tin"] * (0.35 * bright)
        for i in range(4):
            mid = 0.52 + 0.68 * i + 0.09 * s["jolt"] * np.sin(8 * s["jolt"] + 2 * i)
            gap = (ahead - mid) / (0.25 + 0.05 * s["lit"][i])
            body = np.clip((1 - np.abs(gap)) * 12, 0, 1)
            skin = np.clip(np.abs(gap) * 2.2 - 1.05, 0, 1)[:, None]
            tone = c["peach"] * (1 - skin) + c["blush"] * skin
            rgb[fl] += (tone + c["juice"] * 0.4 * s["lit"][i]) * (body * (0.24 + 0.9 * s["lit"][i]) * bright)[:, None]
    elif cutting and s["lit"][0] > 0.02:
        # Juice spurts from under the wheel and runs back along the cut
        behind = s["bite"] - rt
        run = 0.25 + 1.3 * (1 - s["lit"][0])
        squirt = (behind > run - 0.28) * (behind < run)
        rgb[top] += (c["peach"] + c["juice"] * 0.3) * (squirt * s["outer"] * s["lit"][0] * 0.9 * hush * bright)[:, None]
