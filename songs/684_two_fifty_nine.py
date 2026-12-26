"""A bedside clock stuck at 2:59. The front of the cube is its display: eight blunt red bars, four to a
digit, with the two dots of the colon in the middle of the top and bottom edges.

Before the drop the room is black and one bar at a time clacks over, white-hot and then red, while a car's
headlights slide blue across the frame. The bars go out one by one until only the colon is blinking.
At the drop it doesn't turn three. Every bar burns, then the digits run backwards, twice a beat, leaving
embers. Kicks blow the colon out along the edges, snares slam the posts and the bass drives the four edges
that run away from the crowd back into the dark. Every eight bars the clock breaks another way: counting
back, a black bar running backwards through a full 88, the colon tearing open, the digits swapping sides.
The second time round the room behind it has gone moonlight blue, and the far face runs the right way.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Middle Of The Night", "artist": "Evol Intent", "bpm": 173.0, "seconds": 316}
SWATCHES = {"red": "#ff1206", "ember": "#8c0500", "hot": "#ffd2b0", "moon": "#1238ff", "lamp": "#a8c8ff"}

# Each digit's bars: top, upper post, lower post, bottom. Left digits have the left posts, right the right.
LEFT = np.array([[1, 1, 1, 1], [0, 0, 1, 0], [1, 0, 1, 1], [1, 0, 0, 1], [0, 1, 0, 0],
                 [1, 1, 0, 1], [1, 1, 1, 1], [1, 0, 0, 0], [1, 1, 1, 1], [1, 1, 0, 1]], np.float32)
RIGHT = np.array([[1, 1, 1, 1], [0, 1, 1, 0], [1, 1, 0, 1], [1, 1, 1, 1], [0, 1, 1, 0],
                  [1, 0, 1, 1], [1, 0, 1, 1], [1, 1, 1, 0], [1, 1, 1, 1], [1, 1, 1, 1]], np.float32)
BACKWARDS = (7, 6, 5, 4, 3, 2, 1, 0)          # up the right digit, down the left
ORDER = (1, 6, 3, 4, 2, 7, 0, 5)              # which bar clacks next in the dark


def setup(cube):
    g = Place(cube)
    u, v = g.x, g.y
    post = np.abs(u) > 0.74                     # the posts and their corner pieces
    bar = np.where(post, np.where(v > 0, 1, 2), np.where(v > 0, 0, 3)) + 4 * (u > 0)
    solid = np.where(post, np.abs(v) > 0.07, np.abs(u) > 0.17)
    front, back = g.z > 0.7, g.z < -0.7
    return {
        "hero": Hero("lead", 420, 900), "score": Score(), "at": g, "bar": bar,
        "front": (front & solid).astype(np.float32), "back": (back & solid).astype(np.float32),
        "colon": (front & ~post & (np.abs(u) < 0.10)).astype(np.float32),
        "flat": (front & ~post).astype(np.float32), "post": (front & post).astype(np.float32),
        "rail": (~front & ~back).astype(np.float32), "deep": (1 - g.z) / 2, "wide": np.abs(u),
        "on": np.zeros(8, np.float32), "heat": np.zeros(8, np.float32), "coal": np.zeros(8, np.float32),
        "far": np.zeros(8, np.float32), "step": 0, "turn": 0, "half": 0.0, "blow": 9.0, "slam": 0.0,
        "lean": g.x + 0.35 * g.y - 0.25 * g.z, "slats": 0.35 + 0.65 * ((g.y * 5.5) % 1.0 < 0.55), "slot": 0, "blink": 0.0, "car": -2.0, "push": 0.0,
    }


def render(f, rgb):
    S, c = f.state, f.colour
    h, g = S["hero"], S["at"]
    s = S["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        S["on"][:], S["heat"][:], S["coal"][:], S["blow"] = 0, 0, 0, 9.0
    full = float(np.clip(1.5 * s.drive * (0.3 + 0.7 * s.storm), 0, 1)) * (0.6 if s.drops == 0 and f.track else 1.0)
    build = s.togo if s.togo < 8 else 8.0

    S["blink"] = (S["blink"] + beats / 2) % 1.0
    S["blow"] += beats
    S["slam"] *= np.exp(-beats / 0.35)
    S["heat"] *= np.exp(-beats / 0.30)
    S["coal"] *= np.exp(-beats / 0.3)
    if ear.beat or ear.kick:
        S["blow"] = 0.0 if S["blow"] > 0.4 else S["blow"]
    if ear.snap and S["slam"] < 0.3:
        S["slam"] = 1.0

    # --- which bars are on -----------------------------------------------------------------------
    S["half"] += beats * 2
    if ear.beat:
        S["half"] = 1.0
    tick = S["half"] >= 1.0
    if tick:
        S["half"] -= 1.0
        S["turn"] += 1
    was, scene = S["on"].copy(), s.scene % 4
    raging = s.storm > 0.5
    if s.drop:
        S["on"][:], S["heat"][:], S["step"] = 1, 1.6, 0
        was = S["on"].copy()
    elif raging and s.since > 2:
        if tick:
            S["step"] += 1
            n = S["step"]
            if scene == 0:      # counting back
                S["on"][:4], S["on"][4:] = LEFT[-(n // 2) % 10], RIGHT[-n % 10]
            elif scene == 1:    # 88, and a black bar running backwards
                S["on"][:] = 1
                S["on"][BACKWARDS[n % 8]] = 0
                S["on"][BACKWARDS[(n + 4) % 8]] = 0
            elif scene == 2:    # the colon tears it open: flats, then posts
                S["on"][:] = np.tile((1, 0, 0, 1) if n // 2 % 2 == 0 else (0, 1, 1, 0), 2)
                S["on"][BACKWARDS[n % 8]] = 1
            else:               # one side at a time, a number and its hole
                one = RIGHT[-n % 10]
                S["on"][:4], S["on"][4:] = (one, 1 - one) if n // 4 % 2 else (1 - one, one)
    elif not raging:
        # In the dark one bar goes over per note, or per beat while the drums play
        if h.note or ear.beat and (full > 0.25 or S["turn"] % 8 < 2):
            i = ORDER[S["slot"] % 8]
            S["slot"] += 1
            keep = 1 + int(round(4 * full))         # the newest few stay lit, more as it gets louder
            S["on"][:] = 0
            S["on"][[ORDER[(S["slot"] - 1 - k) % 8] for k in range(keep)]] = 1
            S["heat"][i] = 1.0
        if build < 8:           # they go out one by one
            S["on"][list(ORDER[:int(8 - build) + 1])] = 0
    fresh = S["on"] > was
    S["heat"][fresh] = np.maximum(S["heat"][fresh], 1.0)
    S["coal"] = np.maximum(S["coal"], S["on"])
    if tick:
        S["far"] = (1 - S["on"]) * (S["turn"] % 4 < 2)        # the bars this one is missing

    # --- the display -----------------------------------------------------------------------------
    b = S["bar"]
    swell = float(0.72 + 0.1 * full + 0.18 * ear.rumble)
    red = S["front"] * (S["on"] * swell)[b]
    coal = S["front"] * (S["coal"] * (1 - S["on"]) * (0.12 + 0.3 * full))[b]
    white = S["front"] * (S["heat"] * S["on"] * (0.35 + 0.45 * full))[b]
    # The colon: blinks in the dark, and each kick blows it out along the top and bottom edges
    dots = 1.0 if raging else float(S["blink"] < 0.5)
    red = red + S["colon"] * dots
    white = white + S["colon"] * (0.35 * dots * (1 - full) + 0.8 * max(0.0, 1 - 2 * S["blow"]) * full)
    if full > 0.05 and S["blow"] < 1:
        shock = np.clip(1 - np.abs(S["wide"] - 0.95 * min(1.0, 2.2 * S["blow"])) / 0.17, 0, 1)
        white = white + S["flat"] * shock * ((1.1 if scene == 2 else 0.8) * full * (1 - S["blow"]))
    white = white + S["post"] * (S["slam"] * full * 0.75)

    # --- the room behind --------------------------------------------------------------------------
    blue = np.zeros_like(red)
    S["push"] += (ear.rumble - S["push"]) * (1 - np.exp(-f.dt / 0.04))
    if full > 0.03:
        reach = 0.05 + 0.95 * S["push"]
        gone = S["rail"] * (S["deep"] < reach)
        notch = ((S["deep"] * 5 - S["half"] - S["turn"]) % 1.0) < 0.42      # blunt pieces, moving away
        gone = gone * notch * full
        far = S["back"] * (S["far"] * (0.55 * full))[b]
        if s.drops >= 2:
            blue += 0.9 * gone + far
        else:
            red = red + 0.8 * gone
            coal = coal + far
    # Headlights: a leaning sheet of light that slides over the walls, once every four bars
    S["car"] += beats * 2.9 / 16
    if S["car"] > 1.5:
        S["car"] = -1.5
    quiet = (1 - full) * alive * min(1.0, build / 6)
    if quiet > 0.03:
        gap = np.abs(S["lean"] - S["car"])
        slats = S["slats"]
        blue += np.clip(2.2 - gap / 0.11, 0, 1) * slats * quiet * 0.65

    light, last = alive * s.light, alive * s.hero_light
    layers = np.stack((red, coal, blue, white), 1).astype(np.float32)
    rgb += layers @ np.stack((c["red"] * light, c["ember"] * light, c["moon"] * light, c["hot"] * last)).astype(np.float32)
    if s.light < 0.5:       # the last thing left is the colon
        rgb += np.outer(S["colon"] * float(dots * alive * (1 - s.light)), c["red"])
