"""A pavement artist draws a hole you could fall into. Dusty chalk strokes, terracotta and slate, go down on the
front floor edge first, then back along the sides, then up the posts at a slant, one stroke for each word or
beat, with a pale tip where the chalk is. When the last stroke is down the drawing snaps into depth: a warm
brick mouth at the front, courses sinking away into slate at the back. Every few bars the angle slips and it's
only smudges on flat stone. When the weight lands it rains: colour runs down every post in long streaks, lurching
with the kick and splashing on the snare, and the drawing washes away from the top. The hole is still there
behind it, black, with a pale stair winding down a step for each kick. Then the artist starts again, faster.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Mat Zo feat. GQ - Illusion of Depth - 03 The Next Chapter", "artist": "", "bpm": 128.0, "seconds": 314}
SWATCHES = {"brick": "#e0421a", "slate": "#2c56a8", "chalk": "#ffe8d0", "stair": "#d8e4e8"}


def setup(cube):
    at, rng = Place(cube), cube.rng
    x, y, z = cube.xyz.T.astype(np.float32)
    flat = np.abs(np.stack((at.x, at.y, at.z), 1)).argmin(axis=1)
    post = flat == 1
    low = at.y < 0
    # The order the artist works in, 0 to 1: front floor, side floors, posts at a slant, then the top
    order = np.where(post, 0.36 + 0.40 * at.up + 0.07 * at.x + 0.05 * (1 - at.z) / 2,
                     np.where(low, np.where(at.z > 0.85, 0.09 * (1 + at.x), 0.20 + 0.075 * (1 - at.z)),
                              np.where(at.z > 0.85, 0.80 + 0.07 * (1 + at.x), 0.86 + 0.06 * (1 - at.z))))
    order = np.clip(order, 0, 0.985).astype(np.float32)
    deep = ((1 - at.z) / 2).astype(np.float32)
    # Bricks: sunk along the depth on the side rails, laid along the edge everywhere else
    along = np.where(flat == 2, 1.3 - z, np.where(post, y, x)).astype(np.float32)
    # Rain runs in lanes: one for each strip on the posts, broad runs of colour on the rails
    lane = np.where(post, at.run, 1000 + at.edge * 64 + ((along + 1.4) / 0.34).astype(int))
    off = rng.random(4096)[lane % 4096].astype(np.float32)
    warm = (rng.random(4096)[(lane * 7 + 13) % 4096] < 0.62).astype(np.float32)
    order_of = {(-1, 1): 0, (1, 1): 1, (1, -1): 2, (-1, -1): 3}     # round the stair, from the front left
    side = np.array([order_of[(1 if a > 0 else -1, 1 if b > 0 else -1)] for a, b in zip(x, z)])
    tread = np.where(post | at.corner, y + 0.14 * side, np.where(flat == 0, x * np.sign(z), z * -np.sign(x)))
    tread = np.where(post | at.corner, tread, tread * 0.42)   # flat on the rails a step is seen at its full width
    # Smudge: broad soft noise that doesn't follow the bricks
    smudge = 0.5 + 0.5 * np.sin(3.1 * x + 1.7 * y + 5) * np.sin(2.3 * z - 2.9 * y + 1) * np.sin(4.1 * y + 2.0 * x)
    return {"hero": Hero("voice", 250, 1400), "score": Score(fade=False), "at": at, "x": x, "y": y, "post": post,
            "order": order, "deep": deep, "along": along, "off": off, "warm": warm, "tread": tread.astype(np.float32),
            "smudge": smudge.astype(np.float32), "grain": 0.62 + 0.38 * at.grain,
            "face": np.where(at.z > 0.8, 1.0, 0.68).astype(np.float32), "floor": low & ~post,
            "drawn": 0.0, "goal": 0.03, "whole": 0.0, "rain": -1.0, "firm": 0.0, "sink": 0.0, "sank": 0.0, "pour": 0.0,
            "poured": 0.0, "stair": 0.0, "steps": 0.0, "splash": 0.0, "seed": 0.0, "rush": 0.0, "wait": 0.0}


def render(f, rgb):
    st, h = f.state, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, min(0.2, f.dt / s.span)
    C = f.colour
    if f.discontinuity:
        st.update(drawn=0.0, goal=0.03, whole=0.0, rain=-1.0, firm=0.0, wait=0.0)
    heavy = s.drive > 0.6 and ear.rumble > 0.25 and f.energy > 0.4
    st["wait"] = st["wait"] + step if heavy else max(0.0, st["wait"] - 2 * step)
    ease = 1 - np.exp(-step * 8)

    # When it starts and stops raining
    if s.drop or st["rain"] < 0 and st["wait"] > 32 and ear.beat:
        st["rain"], st["rush"], st["splash"] = 0.0, 1.0, 1.0
    elif st["rain"] >= 0:
        st["rain"] += step
        if s.calm > 8:                               # dry again: a clean pavement
            st.update(rain=-1.0, drawn=0.0, goal=0.03, whole=0.0, wait=0.0)
        elif st["rain"] >= 32 and ear.beat or st["rain"] > 34:
            st["rain"], st["rush"], st["splash"] = 0.0, 1.0, 1.0
    raining = st["rain"] >= 0
    st["rush"] *= np.exp(-step / 5)

    # The chalk. A stroke for each word, or each beat
    redraw = raining and st["rain"] > 23
    if raining and not redraw:
        st["goal"] = st["drawn"] = 0.0 if st["rain"] > 14 else 1.0
    elif ear.beat or h.note:
        st["goal"] = min(1.0, st["goal"] + (0.07 if redraw else 0.02 + 0.01 * s.drive))
    if redraw:
        st["goal"] = min(1.0, st["goal"] + 0.09 * step)
    st["drawn"] += (st["goal"] - st["drawn"]) * ease
    drawn = st["drawn"]
    if drawn > 0.985 and not raining:
        st["whole"] += step
    slip = not raining and st["whole"] % 16 > 12.5
    firm = 1.0 if (st["whole"] > 0 or raining) and not slip else 0.25
    st["firm"] += (firm - st["firm"]) * (1 - np.exp(-step * 5))

    if ear.kick:
        st["sink"] += 0.14
        st["pour"] += 0.30
        st["steps"] += 0.14
    if ear.snap and s.drive > 0.4:
        st["splash"], st["seed"] = 1.0, (st["seed"] + 0.381) % 1.0
    st["sink"] += 0.03 * step
    st["sank"] += (st["sink"] - st["sank"]) * ease
    st["poured"] += (st["pour"] - st["poured"]) * ease
    st["pour"] += 0.16 * step
    st["stair"] += (st["steps"] - st["stair"]) * ease
    st["splash"] *= np.exp(-step / 0.45)

    # The drawing: bricks sinking into the hole when it holds together, smudges when it doesn't
    course = (st["along"] - st["sank"]) / 0.43 % 1.0
    brick = np.clip((0.70 - np.abs(course * 2 - 1)) * 9, 0, 1)
    # a lit face on every brick and a shaded one, so they stand out from the stone
    relief = 0.45 + 0.55 * (course > 0.5)
    k = np.float32(np.clip((st["firm"] - 0.25) / 0.75, 0, 1))
    smear = np.clip((st["smudge"] - 0.42) * 3.2, 0, 1) * 0.6
    tone = (brick * relief * k + smear * (1 - k)) * st["grain"] * st["face"]
    mix = np.clip(st["deep"] * 1.5 - 0.15, 0, 1) * k + (st["smudge"] > 0.62) * 0.8 * (1 - k)
    paint = C["brick"] * (1 - mix[:, None]) + C["slate"] * mix[:, None]
    there = st["order"] < drawn
    level = 0.45 + 0.25 * h.level + 0.25 * s.drive
    alive = min(1.0, 0.35 + f.energy * 3) if f.energy > 0.01 else 0.12

    if raining and not redraw:
        wash = 1.4 - 2.8 * st["rain"] / 14            # it goes from the top down
        above = np.clip((st["y"] + 0.18 * st["off"] - wash) * 6, 0, 1)
        rgb += paint * (tone * there * (1 - above) * np.float32(0.55 * level))[:, None]
    else:
        above = 1.0 if raining else 0.0
        rgb += paint * (tone * there * np.float32(level * alive))[:, None]
        # the tip of the chalk, and the stroke it's just made
        tip = (st["order"] - drawn)
        fresh = np.clip(1 + tip / 0.045, 0, 1) * (tip < 0) * (drawn < 0.98)
        rgb += (fresh * st["face"] * np.float32((0.35 + 0.65 * max(h.level, ear.thump)) * alive))[:, None] * C["chalk"]

    if raining:
        # Colour running down in long streaks, the head of each one brightest
        u = (st["y"] / 1.5 + st["poured"] * (0.75 + 0.5 * st["off"]) + st["off"] * 7) % 1.0
        long = 0.22 + 0.12 * ear.rumble + 0.34 * st["rush"] - (0.12 if redraw else 0.0)
        streak = np.clip(1 - u / long, 0, 1) ** 0.8 * st["face"]
        streak *= np.float32(0.55 + 0.25 * ear.rumble + 0.35 * st["rush"])
        run = C["brick"] * st["warm"][:, None] + C["slate"] * (1.25 * (1 - st["warm"]))[:, None]
        rgb += run * streak[:, None]
        # The stair that was behind the drawing all along, winding down
        t = (st["tread"] + st["stair"]) / 0.56 % 1.0
        step_ = ((t < 0.24) * above * st["face"]).astype(np.float32)
        lead = np.float32(0.62 + 0.38 * ear.thump)
        rgb *= (1 - step_)[:, None]
        rgb += (step_ * lead)[:, None] * C["stair"]
        # The snare splashes on the floor
        hit = st["floor"] & ((st["off"] + st["seed"]) % 1.0 < 0.38)
        rgb[hit] += C["chalk"] * np.float32(0.8 * st["splash"])
