"""A town the desert moved into. Doorways stand one inside another down the length of the frame, peeling
mint and dusty pink, and every kick you walk past another. Tan sand comes in through them: a smooth slope
climbing the posts to knee, waist, shoulder, then running out again. Five small bright dots, children,
trot round the front doorway in single file, hop on every word and leave prints that fill in behind them.
At the drop the wind arrives: the sand is ripped out sideways through every door in long khaki streaks
and a black gun barrel is laid bare on the floor, going off on the snare, until it's covered again.
Then the wind turns round and comes back the other way.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "05 Dirty Harry", "artist": "", "bpm": 96.19, "seconds": 223}
SWATCHES = {"mint": "#38e0a0", "pink": "#f0607c", "sand": "#d08a34", "crest": "#ffd488", "khaki": "#d08c28",
            "child": "#fff4d0", "steel": "#5078d0", "fire": "#ff6a18"}
KIDS, PRINTS = 5, 56
DEPTHS = (-0.62, 0.05, -0.12, 0.42)      # where the sand comes to: knee, waist, a slip, shoulder


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    ring = np.abs(z) > 0.80                                    # the front and the back doorway
    post = np.abs(x) > np.abs(y)                               # once round a doorway is 4: up, over, down, along
    loop = np.where(post, np.where(x < 0, (y + 1) / 2, 2 + (1 - y) / 2),
                    np.where(y > 0, 1 + (x + 1) / 2, 3 + (1 - x) / 2)) % 4
    # Paint comes off in flakes: whole patches a hand wide, bare or not
    flake = cube.rng.random((16, 16, 16))
    cell = [np.clip((v + 1) * 8, 0, 15).astype(int) for v in (x, y, z)]
    bare = flake[cell[0], cell[1], cell[2]]
    band = np.clip((y + 1) * 9, 0, 17).astype(int)             # the wind blows in layers
    layer = cube.rng.random(18)[band] + 0.13 * at.lane
    return {"hero": Hero("voice"), "score": Score(), "x": x, "y": y, "z": z, "ring": ring,
            "loop": loop.astype(np.float32), "bare": bare, "layer": layer.astype(np.float32),
            "grain": at.grain, "cell": (loop / 4 * PRINTS).astype(int) % PRINTS, "inner": (loop / 4 * PRINTS) % 1 < 0.55,
            "barrel": (y < -0.80) & (z > 0.80), "prints": np.zeros(PRINTS), "t": 0.0, "trot": 0.0, "walk": 0.0, "walked": 0.0,
            "level": -0.9, "kick": 0.0, "snare": 0.0, "shot": 9.0, "gust": 9.0, "way": 1, "wind": 0.0, "blown": 0.0, "jump": 0.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    x, y, z = st["x"], st["y"], st["z"]
    if f.discontinuity:
        st["prints"][:] = 0
        st.update(shot=9.0, gust=9.0, jump=0.0)
    alive = min(1.0, 4 * f.energy)
    st["t"] += beats * alive
    st["kick"] *= np.exp(-beats / 0.35)
    st["snare"] *= np.exp(-beats / 0.30)
    st["jump"] *= np.exp(-beats / 0.30)
    st["shot"] += beats
    st["gust"] += beats
    if ear.kick:
        st["kick"] = 1.0
        st["walk"] += 0.25                                     # one doorway nearer
    if ear.snap and st["gust"] > 0.7:
        st.update(snare=1.0, gust=0.0, shot=0.0)
    if h.note:
        st["jump"] = 1.0
        st["trot"] += 0.03
    kick, snare, drive = st["kick"] * alive, st["snare"] * alive, s.drive
    st["walked"] += (st["walk"] - st["walked"]) * (1 - np.exp(-beats / 0.2))

    # Which act: the wind for eight bars, the town for eight, the wind from the other side
    stormy = s.drops > 0 and (s.since < 32 or s.storm > 0.5 and s.scene % 2 == 0)
    if s.drop:
        st["way"] = 1 if s.drops % 2 else -1
    elif stormy and s.since > 32:
        st["way"] = -1 if s.scene % 4 == 2 else 1
    blow = 1.0 if stormy else 0.0
    st["wind"] = 1.0 if s.drop else st["wind"] + (blow - st["wind"]) * (1 - np.exp(-beats / 1.5))
    wind, way = st["wind"], st["way"]

    # The sand
    if stormy:
        goal = -1.3 if s.since % 32 < 20 else -0.70
    elif s.calm > 6 or drive < 0.3:
        goal = -0.72
    else:
        goal = DEPTHS[s.opened // 16 % 4]
    if s.togo < 8:
        goal = min(goal, -0.95 + 0.03 * s.togo)                # it drains away before the wind
    st["level"] += (goal - st["level"]) * (1 - np.exp(-beats / (0.4 if wind > 0.5 else 4.0)))
    slope = 0.26 * np.sin(st["t"] * np.pi / 16)
    top = st["level"] + slope * x + 0.10 * np.sin(2.6 * z + st["t"] * np.pi / 8) + 0.16 * kick * drive
    deep = top - y
    sand = deep > 0
    ripple = (deep * 5 + 0.8 * x + st["t"] * 0.25) % 1 < 0.50  # lines the wind left, sliding down the slope
    body = sand * np.where(ripple, 0.52 + 0.30 * kick * drive + 0.15 * ear.rumble, 0.03) * (0.7 + 0.3 * st["grain"])
    crest = np.clip(1.5 - np.abs(deep - 0.04) / 0.05, 0, 1)

    # The doorways, each a hard frame, coming towards the crowd
    deepness = (1 - z) * 1.5 + st["walked"]                    # one door every 0.67 of the way back
    which = np.floor(deepness).astype(int) % 2
    frame = st["ring"] | (deepness % 1 < 0.30)
    paint = frame & ~sand & (st["bare"] > 0.48 + 0.14 * np.sin(st["t"] * np.pi / 32))
    near = np.where(z > 0.8, 1.0, 0.6)
    glow = near * (0.34 + 0.40 * drive * np.where(which == 0, kick, snare)) * (1 - 0.88 * wind)
    mint = paint & (which == 0)
    rgb += c["mint"] * (glow * mint)[:, None] + c["pink"] * (glow * (paint & (which == 1)))[:, None]
    rgb += c["sand"] * body[:, None] + c["crest"] * (0.8 * crest)[:, None]

    # A snare in the town sends one gust across the front
    if st["gust"] < 1.0 and wind < 0.5 and drive > 0.4:
        head = way * (-1.3 + 3.4 * st["gust"])
        behind = (head - x) * way
        puff = (behind > 0) & (behind < 0.9) & (st["layer"] % 0.5 < 0.28)
        rgb += c["khaki"] * (0.75 * (1 - st["gust"]) * puff)[:, None]

    # The wind itself: long streaks with sharp noses, in through one side and out of the other
    if wind > 0.02:
        st["blown"] += beats * (0.55 + 0.35 * ear.rumble)
        far = (way * (x + 0.5 * z) * 0.34 - st["blown"] + 3 * st["layer"]) % 1
        streak = far > 1 - 0.38 * wind
        nose = far > 0.94
        rgb += c["khaki"] * (wind * alive * streak * (0.35 + 0.45 * (far - 0.62) / 0.38 + 0.25 * kick))[:, None]
        rgb += c["crest"] * (wind * alive * 0.6 * nose)[:, None]
        # The barrel: black, one cold glint along it, and it goes off on the snare
        bare = st["barrel"] & ~sand
        rgb[bare] = 0.0
        glint = np.abs(x - 1.2 * np.sin(st["t"] * np.pi / 4)) < 0.20
        rgb += c["steel"] * ((0.10 + 0.9 * glint) * bare * wind)[:, None]
        shot = st["shot"]
        if shot < 1.0:
            muzzle = way * (-1.0 + 5.0 * shot)
            bullet = bare & (np.abs(x - muzzle) < 0.20)
            flash = (z > 0.6) & (np.hypot(x - way, y + 1) < 0.75 * (1 - shot)) & (shot > 0.2)
            rgb += c["child"] * (1.0 * bullet)[:, None] + c["fire"] * (1.2 * (1 - shot) * flash)[:, None]
    rgb *= s.light * alive

    # The children, on top of everything
    st["trot"] = (st["trot"] + beats * alive * (0.16 + 0.10 * drive)) % 4
    hop = np.floor(st["t"] * 2) + min(1.0, 2.2 * (st["t"] * 2 % 1))
    there = st["trot"] + 0.03 * (hop - st["t"] * 2)
    heads = (there - 0.27 * np.arange(KIDS)) % 4
    st["prints"] *= np.exp(-beats / 1.0)
    st["prints"][(heads / 4 * PRINTS).astype(int) % PRINTS] = 1.0
    prints = st["prints"][st["cell"]] * st["inner"] * st["ring"]
    size = 0.036 + 0.018 * st["jump"]
    late = (there - st["loop"] + 0.1) % 4 - 0.1               # how far behind the first child
    gap = np.abs(late - 0.27 * np.clip(np.round(late / 0.27), 0, KIDS - 1))
    child = st["ring"] & (gap < size)
    shown = s.hero_light * alive * (0.45 + 0.55 * max(h.shine, st["jump"]))
    rgb *= (1 - 0.8 * (st["ring"] & (gap < size + 0.03)))[:, None]
    rgb += c["sand"] * (0.45 * shown * prints)[:, None]
    rgb += c["child"] * (1.1 * shown * child)[:, None]
