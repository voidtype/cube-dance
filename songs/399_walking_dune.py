"""A dune on the move. It is wound round the cube: highest at one post, sloping back down over the two before it,
with a sheer face in front. Tawny grains hop low along the floor in the wind and pile it up. Every clear note throws
one bright grain up the crest post, over the roof edge and down the sheer side.

When the drop lands the steep face lets go: a sheet of sand falls down the frame, runs along the floor and heaps up
the next post, so the crest has moved one edge further on. It happens again every eight bars. The bass is the dune
booming: bands of light standing in the sand, closer together the more open it growls.
In between, the wind tears the crest off along the roof, one dune becomes two chasing each other, and night leaves
only the ridge line shining.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
CROWD_TURN = 1  # its best side faces the crowd
SONG = {"title": "01. Abis - Grains Of Suna", "artist": "", "bpm": 172, "seconds": 216}
SWATCHES = {"sand": "#ff9630", "rust": "#e04410", "glint": "#ffe9b4", "plum": "#6a1c78"}
GRAINS = 14


def setup(cube):
    x, y, z = (cube.xyz / 1.35).T
    round_ = np.select([(z >= np.abs(x)), (x >= np.abs(z)), (-z >= np.abs(x))],
                       [(x + 1) / 2, 1 + (1 - z) / 2, 2 + (1 - x) / 2], 3 + (z + 1) / 2) % 4
    up = cube.xyz01[:, 1]
    floor, roof = np.flatnonzero(up < 0.14), np.flatnonzero(up > 0.86)
    posts, arcs = [], []
    for n in range(4):
        off = (round_ - n + 2) % 4 - 2
        i = np.flatnonzero(np.abs(off) < 0.2)
        posts.append((i, up[i].astype(np.float32)))
        # Over the top: up this post, along the roof, down the next one
        a = (np.abs(off) < 0.14) & (up <= 0.86)
        b = (up > 0.86) & (off > -0.13) & (off < 1.13)
        d = (np.abs(off - 1) < 0.14) & (up <= 0.86)
        way = np.where(b, 1 + np.clip(off, 0, 1), np.where(a, up, 3 - up))
        k = np.flatnonzero(a | b | d)
        arcs.append((k, way[k].astype(np.float32)))
    rng = cube.rng
    return {"hero": Hero("lead", 350, 1100), "boom": Hero("bass", 45, 240), "score": Score(),
            "floor": floor, "fu": round_[floor].astype(np.float32), "fh": (up[floor] / 0.13).astype(np.float32),
            "roof": roof, "ru": round_[roof].astype(np.float32), "posts": posts, "arcs": arcs,
            "speck": rng.random(cube.n).astype(np.float32),
            "place": rng.random(GRAINS) * 4, "pace": 0.6 + 0.8 * rng.random(GRAINS), "hop": rng.random(GRAINS),
            "crest": 1, "tall": 0.15, "slip": 99.0, "big": 0.0, "since": 99.0, "slips": 0, "drops": 0, "scene": 0,
            "fast": 0.0, "slow": 0.0, "heard": 0.0, "due": 9.0, "next": 0.0, "thrown": [], "crumbs": [],
            "wind": 0.0, "hit": 0.0, "loudest": 1e-3}


def landed(f, s, beats):
    """True when the weight comes in: a lot louder than it has been, sooner if a new part just began."""
    wave = f.audio.wave
    now = float(np.sqrt(np.square(np.asarray(wave)).mean())) if wave is not None and len(wave) else float(f.audio.level) * 0.3
    if s["heard"] < 1:
        s["slow"] = s["fast"] = now if s["heard"] == 0 else 0.5 * (s["slow"] + now)
    s["heard"] += beats
    s["fast"] += (now - s["fast"]) * (1 - np.exp(-beats / 0.4))
    s["slow"] += (now - s["slow"]) * (1 - np.exp(-beats / 14))
    song = f.track if f.track and f.track.phrase else None
    ahead = (song.next_phrase_in or 0.0) if song else 0.0
    s["due"] = 0.0 if ahead > s["next"] + 1.0 and s["heard"] > 1 else s["due"] + beats
    s["next"] = ahead
    more = s["fast"] / (s["slow"] + 1e-4)
    s["loudest"] = max(s["slow"], s["loudest"])
    return s["heard"] > 12 and s["since"] > 30 and f.energy > 0.12 and more > (1.6 if s["due"] < 1.5 else 2.0)


def render(f, rgb):
    s, c = f.state, f.colour
    h, boom = s["hero"], s["boom"]
    q = s["score"].follow(f, h)
    ear, beats = q.ear, f.dt / q.span
    boom.hear(f.audio, ear, f.dt, q.span)
    if f.discontinuity:
        s["thrown"].clear(), s["crumbs"].clear()
        s.update(heard=0.0, since=99.0, slip=99.0, drops=0, tall=0.15, loudest=1e-3)
    alive = min(1.0, 3 * f.energy)
    s["since"] += beats
    s["slip"] += beats
    drop = landed(f, s, beats) or q.drop and s["since"] > 30
    turn = q.scene != s["scene"] and s["since"] > 24 and s["drops"] > 0
    s["scene"] = q.scene
    song = f.track
    if not s["drops"] and not drop and s["heard"] > 8 and song and (song.elapsed or 0) > 0.45 * (song.duration or 1e9):
        s["drops"], s["since"], s["slip"], s["tall"] = 1, 25.0, 99.0, 0.7  # mixed in late: it's a grown dune already
    if drop:
        s["drops"] += 1
        s["since"], s["slips"] = 0.0, 0
    if drop or turn:
        s["crest"] = (s["crest"] + 1) % 4
        s["slip"], s["big"] = 0.0, 1.0 if drop else 0.45
        s["slips"] += not drop
        s["thrown"].clear()
    weight = float(np.clip((s["slow"] / s["loudest"] - 0.35) / 0.3, 0, 1)) if s["drops"] else 0.45
    act = (s["slips"] + s["drops"] - 1) % 4 if s["drops"] else 0
    blow, twin, night = act == 1, act == 2, act == 3
    s["hit"] = 1.0 if ear.kick else s["hit"] * np.exp(-beats / 0.6)

    # It grows a little with each beat, and all the way once the drop has moved it
    goal = 0.98 if s["drops"] and weight > 0.4 else 0.22 + 0.60 * min(1.0, ear.beats / 160)
    s["tall"] += (goal - s["tall"]) * (1 - np.exp(-beats / 6))
    fresh = np.clip((s["slip"] - 1.7) / 1.6, 0, 1) ** 0.7       # the new crest filling up
    crest = s["crest"]
    s["wind"] += beats * (0.10 + 0.10 * weight + 0.16 * blow)

    # --- the sand on each post --------------------------------------------------------
    for n, (i, up) in enumerate(s["posts"]):
        back = (crest - n) % 4
        if twin:
            back %= 2
        high = s["tall"] * (1.0, 0.60, 0.26, 0.0)[back]
        if back == 0:
            high *= fresh
        elif s["slip"] < 1.2:
            high += (s["tall"] - high) * (1 - s["slip"] / 1.2) * (back == 1)
        if high < 0.03:
            continue
        depth = high - up
        under = depth > 0
        ridge = under & (depth < 0.055)
        # Bands stand in the sand when the bass sounds
        bands = np.cos(2 * np.pi * depth * (3.0 + 5.0 * boom.pitch)) > 0.35
        body = under * bands * (0.62 * boom.level * weight) * (0.35 if blow else 0.0 if night else 1.0)
        body += under * (s["speck"][i] > 0.72) * (0.14 if night else 0.24)
        tone = c["sand"] if back == 0 else c["sand"] * 0.45 + c["rust"] * 0.55
        rgb[i] += tone * (body * alive)[:, None]
        rgb[i] += c["glint"] * (ridge * (0.45 + 0.35 * s["hit"]) * alive)[:, None]
    # The sheer side is in shadow
    i, up = s["posts"][(crest + 1) % 4]
    if not twin:
        shade = (up < s["tall"] * fresh) & (s["speck"][i] > 0.4)
        rgb[i] += c["plum"] * (shade * (0.55 if night else 0.28) * alive)[:, None]

    # --- the wind: grains hopping along the floor --------------------------------------
    s["place"] = (s["place"] + beats * s["pace"] * (0.16 + 0.10 * weight + 0.25 * blow)) % 4
    s["hop"] = (s["hop"] + beats * 0.5 * s["pace"]) % 1
    lift = 2.4 * np.abs(np.sin(np.pi * s["hop"])) * (0.6 + 0.4 * s["hit"]) - 0.1
    long = 0.035 + 0.12 * blow
    count = GRAINS if s["drops"] else 6 + min(8, ear.beats // 20)
    gap = np.abs(np.subtract.outer(s["fu"], s["place"][:count].astype(np.float32)))
    gap = np.minimum(gap, 4 - gap)
    rise = np.abs(np.subtract.outer(s["fh"], np.minimum(lift[:count], 1.0).astype(np.float32)))
    on = ((gap < long) & (rise < 0.42)).any(axis=1)
    rgb[s["floor"][on]] += c["sand"] * ((0.40 + 0.35 * ear.air) * alive)

    # The crest smoking off along the roof
    ahead = (s["ru"] - crest + (0.1 if not twin else 0)) % (2 if twin else 4)
    reach = (0.25 + 0.5 * ear.air) * (s["tall"] > 0.7) * fresh + 2.4 * blow * weight
    if reach > 0.02:
        streak = ((ahead * 3 - 5 * s["wind"]) % 1.0) < 0.42
        smoke = streak * np.clip(1 - ahead / reach, 0, 1)
        rgb[s["roof"]] += c["sand"] * (smoke * (0.75 if blow else 0.45) * alive)[:, None]

    # Snares shake a slip loose from the crest
    if ear.snap and s["slip"] > 4 and weight > 0.4:
        s["crumbs"] = s["crumbs"][-2:] + [0.0]
    s["crumbs"] = [v + beats for v in s["crumbs"] if v < 1.5]
    for age in s["crumbs"]:
        for n in ((crest, crest + 2) if twin else (crest,)):
            i, up = s["posts"][n % 4]
            at = s["tall"] * (1 - (age / 1.5) ** 1.5)
            rgb[i] += c["rust"] * ((np.abs(up - at) < 0.07) * (1 - age / 1.5) * alive)[:, None]

    # --- the face lets go ---------------------------------------------------------------
    t, big = s["slip"], s["big"]
    if t < 4:
        was = (crest - 1) % 4
        rgb *= 0.25 + 0.75 * min(1.0, t / 4)
        for n, (i, up) in enumerate(s["posts"]):     # down the old crest, and with a drop, all round
            far = min((n - was) % 4, (was - n) % 4)
            if far and big < 1:
                continue
            fall = 1.05 - 1.35 * np.clip((t - 0.18 * far) / 1.1, 0, 1) ** 1.7
            behind = up - fall
            sheet = (behind > 0) & (behind < 0.42 + 0.2 * (big == 1))
            hot = np.clip(1 - behind / 0.13, 0, 1)[:, None]
            rgb[i] += (c["sand"] * (1 - hot) + c["glint"] * hot) * (sheet * (1.15 if not far else 0.8) * alive)[:, None]
        if t > 0.7:                                  # along the floor to the next post
            run = 1.25 * np.clip((t - 0.7) / 1.1, 0, 1) ** 0.7
            on_ = (s["fu"] - was + 0.12) % 4
            wash = (on_ < run) * np.clip((4 - t) / 1.6, 0, 1)
            head = (on_ < run) & (on_ > run - 0.16) & (t < 2.2)
            rgb[s["floor"]] += c["sand"] * (0.75 * wash * alive)[:, None] + c["glint"] * (0.7 * head * alive)[:, None]
        if t > 1.6:                                  # and up it
            i, up = s["posts"][crest]
            top = s["tall"] * fresh
            rgb[i] += c["sand"] * ((up < top) * 0.75 * np.clip((4 - t) / 1.2, 0, 1) * alive)[:, None]

    rgb *= q.light * (1 - 0.30 * h.shine)

    # --- one bright grain for every note ----------------------------------------------------
    if h.note:
        s["thrown"] = s["thrown"][-3:] + [[0.0, (crest + 2 * twin * (len(s["thrown"]) % 2)) % 4]]
    for one in s["thrown"]:
        one[0] += beats
    s["thrown"] = [v for v in s["thrown"] if v[0] < 2.6]
    for age, n in s["thrown"]:
        k, way = s["arcs"][n]
        # It starts half way up, slows as it tips over, then falls
        at = 0.45 + 1.05 * (1 - (1 - min(age, 1.0)) ** 2) + 1.7 * max(0.0, age - 1.0) ** 1.6
        behind = at - way
        grain = np.abs(behind) < 0.13 * f.size
        tail = np.clip(1 - behind / 0.55, 0, 1) * (behind > 0)
        fade = min(1.0, (2.6 - age) * 1.5) * alive * q.hero_light
        rgb[k] += c["glint"] * (grain * 1.1 * fade)[:, None] + c["sand"] * (0.45 * tail * fade)[:, None]
