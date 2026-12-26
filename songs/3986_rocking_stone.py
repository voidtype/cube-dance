"""The rocking stone a whole village comes to push. One huge boulder, orange with lichen, fills the front of
the cube and stands on a point in the middle of the front floor edge. Electric-blue people line up
along that edge and shove on the beat: a finger's tilt and back, two fingers and back, further every time.
Then it finds its rhythm and rocks right over, post to post, and each landing flips the people into the air
up the post it left. Its black shadow swings the other way across a violet dusk on the far side, twice as wide.
When the bass goes it stands dead still on its point, trembling. When it's back it rocks twice as fast.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Rock This Party", "artist": "Bob Sinclar", "bpm": 127.21, "seconds": 185}
SWATCHES = {"stone": "#ff5c08", "lichen": "#c8d420", "rim": "#ffd9a0", "people": "#0878ff", "dusk": "#5a24c8",
            "point": "#fff4e0"}
KNOBS = {"tilt": Knob(1.0, 0.3, 1.3), "dusk": Knob(1.0, 0.0, 1.5)}
PADS = {"shove": Pad("fire", "people")}
OVER = 0.50   # radians, as far as it goes
CREW = 7


def setup(cube):
    at = Place(cube)
    front = np.flatnonzero(at.z > 0.55)
    back = np.flatnonzero((at.z < -0.7) & (at.y > -0.6))
    x, y, z = at.x[front], at.y[front], at.z[front]
    # Round from front to back too, so it's a boulder and not a disc
    depth = np.sqrt(np.clip(1 - np.square((z - 0.85) / 1.5), 0, 1))
    rail = np.flatnonzero((at.z > 0.7) & (at.y < -0.7))
    posts = [np.flatnonzero((at.z > 0.7) & (at.x * side > 0.7)) for side in (-1, 1)]
    return {"hero": Hero("voice", 260, 1300), "bass": Hero("bass", 45, 200), "score": Score(fade=False), "at": at,
            "front": front, "x": x, "y": y, "size": depth.astype(np.float32), "back": back,
            "bx": at.x[back], "by": at.y[back], "rail": rail, "posts": posts,
            "point": np.flatnonzero((at.z > 0.7) & (at.y < -0.7) & (np.abs(at.x) < 0.10)),
            "spread": cube.rng.random(CREW), "side": 1, "lean": 0.0, "count": 0, "since": 9.0,
            "learnt": 0.0, "land": 9.0, "still": 0.0, "rested": False, "fast": False}


def outline(way):
    """The boulder's radius in every direction round its middle. Lumpy, flat on one shoulder."""
    return 1.05 + 0.09 * np.sin(2 * way + 0.6) + 0.06 * np.sin(3 * way + 1.9) + 0.04 * np.sin(5 * way)


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    bass = st["bass"].hear(f.audio, ear, dt, s.span)
    if f.discontinuity:
        st.update(lean=0.0, land=9.0, still=0.0, rested=False, fast=False)
    st["since"] += beats
    st["land"] += beats

    # A shove. It learns to rock over the first 48 beats, and after the breakdown it does it every beat
    st["rested"] |= st["still"] > 0.7 and st["learnt"] > 0.6
    shove = ear.beat and s.drive > 0.4 or f.pad["shove"].pressed
    if shove and st["rested"] and s.drive > 0.6:
        st["fast"], st["rested"] = True, False
    fast = st["fast"]
    if shove:
        st["count"] += 1
        st["learnt"] = min(1.0, st["learnt"] + 1 / 48)
        if fast or st["count"] % 2 == 0:
            st["side"], st["since"] = -st["side"], 0.0
    calm = s.drive < 0.4
    st["still"] += (calm - st["still"]) * (1 - np.exp(-beats / 1.0))
    learnt, still = st["learnt"], st["still"]
    reach = OVER * f.knob["tilt"] * (0.22 + 0.78 * learnt)
    if learnt < 0.6 and st["since"] > 1.0 or calm:
        goal = 0.03 * np.sin(6.0 * f.t) * still  # falls back upright
    else:
        goal = st["side"] * reach
    was = st["lean"]
    st["lean"] += (goal - was) * (1 - np.exp(-beats / (0.16 if fast else 0.24)))
    if st["land"] > 0.7 and abs(goal) > 0.1 and abs(st["lean"] - goal) < 0.12 * abs(goal) and st["since"] < 1.5 and st["land"] > st["since"]:
        st["land"] = 0.0
    lean = st["lean"]
    land, hit = st["land"], float(np.exp(-st["land"] / 0.35))

    # Dusk behind it, with the shadow cut out: the other way and twice as far
    shade = np.abs(st["bx"] + 2.6 * np.sin(lean) - 0.25 * (st["by"] + 1) * np.sin(lean)) < 1.1
    dusk = (0.42 - 0.12 * st["by"] + 0.18 * h.level) * (1 - 0.6 * still) * f.knob["dusk"]
    rgb[st["back"]] += (~shade * dusk)[:, None] * c["dusk"]

    # The stone, standing on its point at the middle of the front edge
    high = 1.06
    dx = st["x"] - high * 1.35 * np.sin(lean)
    dy = st["y"] - (-1 + high * np.cos(lean))
    way = np.arctan2(dy, dx) + lean
    skin = outline(way) * st["size"] * (1 + 0.04 * ear.thump - 0.10 * still) - np.hypot(dx, dy)
    body = skin > 0
    edge = body & (skin < 0.10 + 0.10 * hit)
    moss = body & (np.sin(way * 7 + 1.3) + np.sin(way * 3 + 9 * skin) > 0.85)
    weight = (0.50 + 0.22 * ear.thump + 0.28 * hit + 0.15 * bass.level) * (1 - 0.55 * still)
    part = body[:, None] * c["stone"] * weight
    part[moss] = c["lichen"] * weight * 0.8
    part[edge] = c["rim"] * (0.45 + 0.55 * max(hit, ear.thump * 0.7)) * (1 - 0.3 * still)
    rgb[st["front"]] += part

    # The people, on the side it's leaning away from, up against it. The shove runs through the line
    blue = c["people"]
    x = st["at"].x[st["rail"]]
    behind = -st["side"]
    push = float(np.exp(-st["since"] / 0.4))
    for i in range(CREW):
        spot = (0.24 + 0.115 * i - 0.12 * push * (1 - i / CREW)) * behind
        rgb[st["rail"][np.abs(x - spot) < 0.034 + 0.012 * push]] = blue
        if learnt < 0.6 or still > 0.5:  # not enough of them yet, so they push from both sides
            rgb[st["rail"][np.abs(x + spot) < 0.034]] = blue

    # Every landing flips some up the post it left, over the top and down again
    if land < 2.2 and learnt > 0.35:
        k = 1 if st["side"] < 0 else 0
        post = st["posts"][k]
        y = st["at"].y[post]
        air = land / (1.0 if fast else 1.8)
        for v in st["spread"]:
            top = (0.7 + 1.3 * v) * learnt
            height = -0.95 + 4 * top * air * (1 - air)
            if height > -0.95:
                rgb[post[np.abs(y - height) < 0.055]] = blue

    # The point, no wider than a fist
    rgb[st["point"]] = c["point"] * (0.45 + 0.55 * max(ear.thump, still))
