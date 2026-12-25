"""The cube is an oven and you're looking in through the window.

1. Real heat. Every edge is a heating element with a temperature. Each bass note switches on the next
   one: it draws itself white-hot, passes its heat round the corners, then cools through amber and cherry
   and breaks up into the turns of its coil. The bass is the hero, so this is the brightest thing.
2. The timer. The front right post is a mint green clock that loses a block a beat, and pings: a thin
   shell of sound leaves its top corner. It's nearly alone in the intro, and it's the last light left
   when everything goes black before a drop.
3. The door. On the drop the front window lights as a bare square, then the heat swings back over the
   roof and down the far side on a hinge. The second drop is fan-forced: a three-bladed fan of heat
   spins in the back wall and its blades cut the glow into pieces. The third door hangs from the top.
4. Hot air. In the breakdown the elements only tick, and wobbling sheets of shimmer float up through
   the frame. Kicks are gas: blue flames that jump at the feet of the posts.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, skin

API = 1
SONG = {"title": "20. Mind Vortex - Hotbox", "artist": "", "bpm": 172, "seconds": 272}
SWATCHES = {"cherry": "#8a0410", "ember": "#ff2600", "amber": "#ff8412", "white hot": "#ffdf96",
            "gas": "#1238ff", "timer": "#35ffb0"}
BINS = 41
# Elements by number. 0-3 run left to right (floor back, floor front, roof back, roof front), 4-7 are the
# posts (left back, left front, right back, right front), 8-11 run front to back (left floor, left roof,
# right floor, right roof). The timer's post, 7, is never one of them.
COOKS = (
    ((0, 1), (4, 6), (2, 3), (5,)),                # floor, sides, roof, side
    ((8, 10), (9, 11)),                            # floor pair, roof pair
    ((3, 9), (0, 10), (2, 11), (1, 8)),            # corners of the tin
    ((4, 6), (9, 11), (5, 3), (1, 10), (0, 8)),    # up the back, over and round
    ((9, 5), (10, 0), (11, 2), (8, 4)),            # side to side
)

SHELVES = ((0,), (2,), (1,), (3,))  # the intro, one bar at a time


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1)
    axis = np.abs(p).argmin(axis=1)
    others = np.array([[1, 2], [0, 2], [0, 1]])[axis]
    row = np.arange(cube.n)
    edge = axis * 4 + 2 * (p[row, others[:, 0]] > 0) + (p[row, others[:, 1]] > 0)
    along = (p[row, axis] + 1) / 2
    # Which corner each end of each element is in
    ends = np.zeros((12, 2), int)
    for e in range(12):
        a, s = e // 4, (e >> 1 & 1, e & 1)
        for end in (0, 1):
            bits = [0, 0, 0]
            bits[a] = end
            for j, v in zip([j for j in range(3) if j != a], s):
                bits[j] = v
            ends[e, end] = bits[0] * 4 + bits[1] * 2 + bits[2]
    spot = along * (BINS - 1)
    lo = np.clip(spot.astype(int), 0, BINS - 2)
    ping = np.linalg.norm(p - np.array([1, 1, 1]), axis=1)
    foot = np.hypot(np.abs(at.x) - 1, np.abs(at.z) - 1)
    return {
        "hero": Hero("bass", 55, 260), "score": Score(), "at": at, "edge": edge, "ends": ends,
        "cell": edge * BINS + lo, "part": (spot - lo).astype(np.float32),
        "coil": (0.5 + 0.5 * np.cos(2 * np.pi * 15 * along)).astype(np.float32),
        "clock": np.where((edge == 7) & (foot < 0.35), np.floor(along * 8), 99).astype(int),
        "gap": (along * 8 % 1 > 0.22), "ping": ping,
        "foot": foot, "tongue": 0.55 + 0.45 * at.grain,
        "low_door": np.arctan2(1 - at.z, at.y + 1.0001) / (np.pi / 2),   # 0 the window, 1 the floor
        "high_door": np.arctan2(1 - at.z, 1.0001 - at.y) / (np.pi / 2),  # 0 the window, 1 the roof
        "spoke": np.arctan2(at.y, at.x) / (2 * np.pi),
        "ripple": (np.sin(4 * at.x), np.cos(4 * at.x), np.sin(5 * at.z), np.cos(5 * at.z)),
        "heat": np.zeros((12, BINS)), "u": np.linspace(0, 1, BINS), "step": 0, "on": 9.0, "flip": False,
        "rise": 0.0, "fan": 0.0, "shell": 9.0, "beats": 0, "flame": 0.0, "swing": 9.0,
    }


def glow(c, temp):
    """Temperature to colour: black, cherry, orange, amber, white-hot."""
    steps = [0.0, 0.16, 0.34, 0.58, 0.8, 1.0]
    tints = np.stack((0 * c["ember"], 0 * c["ember"], c["cherry"] * 0.6, c["ember"], c["amber"], c["white hot"]))
    return np.stack([np.interp(temp, steps, tints[:, k]) for k in range(3)], 1).astype(np.float32)


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["heat"][:] = 0
        st.update(step=0, on=9.0, shell=9.0, beats=0, swing=9.0, flame=0.0)
    alive = min(1.0, 4 * f.energy)
    fierce = s.storm
    drop_no = max(0, s.drops - 1) % 4
    fan_on = drop_no % 2 == 1 and fierce > 0.4
    heat, u = st["heat"], st["u"]

    # --- switch on the next element -------------------------------------------
    st["on"] += beats
    if (h.note and st["on"] > 0.45) or (h.on and st["on"] > 2 and ear.beat):
        st["step"] += 1
        st["on"], st["flip"] = 0.0, not st["flip"]
    if s.drop:
        st["swing"], st["step"] = 0.0, 0
    elif fierce > 0.7 and s.since > 24 and ear.beat and int(ear.beats - s._began) % 32 == 0:
        st["swing"] = 0.0  # the door again at the top of each eight bars
    st["swing"] += beats
    intro = s.drops == 0 and fierce < 0.5
    if intro and s.calm < 4:
        cook = ((0,),) if s.opened < 32 else SHELVES
    else:
        cook = COOKS[(s.scene + 2 * s.drops) % len(COOKS)]
    live = cook[st["step"] % len(cook)]
    drawn = np.clip(st["on"] / 0.4, 0, 1)
    ringing = h.on or st["on"] < 0.7
    power = (h.level + (0.8 + 0.25 * h.level - h.level) * min(1, 2 * fierce)) * ringing * alive
    way = u if st["flip"] else 1 - u
    if s.drive < 0.4 and s.since > 8:  # cooling: only the middle of an element ticks
        reach, power = (np.abs(u - 0.5) < 0.16), power * 0.75
    else:
        reach = way <= drawn * 1.02
    quiet_drop = 0.0 if st["swing"] < 2.4 else 1.0  # let the door have its moment
    goal = np.zeros_like(heat)
    for e in live:
        goal[e] = reach * power * quiet_drop
    heat += np.maximum(0, goal - heat) * (1 - np.exp(-beats / 0.07))

    # --- it spreads, turns the corners and cools --------------------------------
    if "ramp" not in st:
        st["ramp"] = glow(c, np.linspace(0, 1, 256))
    k = min(0.24, 9 * f.dt)
    flow = np.zeros_like(heat)
    flow[:, 1:] += heat[:, :-1] - heat[:, 1:]
    flow[:, :-1] += heat[:, 1:] - heat[:, :-1]
    heat += k * flow
    corner = np.bincount(st["ends"].ravel(), heat[:, [0, -1]].ravel(), 8) / 3
    heat[:, [0, -1]] += (corner[st["ends"]] - heat[:, [0, -1]]) * min(1.0, 3 * k)
    heat *= np.exp(-beats / (1.1 if fierce > 0.4 else 1.6))
    flat = heat.ravel()
    temp = flat[st["cell"]] * (1 - st["part"]) + flat[st["cell"] + 1] * st["part"]
    # Cooling metal breaks into its coils, hot metal is one solid bar
    temp = temp * (1 - (1 - st["coil"]) * np.clip(1.7 - 1.9 * temp, 0, 0.9))

    # --- the fan: blades of shadow through the heat, blades of heat on the back wall ---
    if fan_on:
        st["fan"] += beats * (0.125 if drop_no == 1 else -0.1875) * (1 + 1.5 * max(0, 1 - s.since / 6))
        blade = (st["spoke"] - st["fan"] + 0.12 * (g.z + 1)) * 3 % 1
        temp = temp * (blade < 0.62)
        wall = (g.z < -0.72) & (blade > 0.66) & (blade < 0.96)
        temp = np.maximum(temp, wall * (0.5 + 0.4 * h.level) * fierce * alive)

    # --- the door ----------------------------------------------------------------
    if st["swing"] < 5:
        big = 1.0 if s.since < 6 else 0.8
        angle = st["high_door"] if drop_no == 2 else st["low_door"]
        t = max(0.0, st["swing"] - 0.75) / 2.25
        lead = 0.05 + 1.15 * t * t * (3 - 2 * t) if t < 1 else 1.2 + (t - 1)
        back = max(-0.1, lead - 0.30)
        blast = (angle <= lead) & (angle > back)
        trail = np.clip(1 - (back - angle) / 0.45, 0, 1) * (angle <= back) * 0.62 * (0.35 + 0.65 * st["coil"])
        fade = np.clip(5 - st["swing"], 0, 1)
        temp = np.maximum(temp, np.maximum(blast * big, trail * big) * fade * alive)
    rgb += st["ramp"][(np.clip(temp, 0, 1) * 255).astype(int)] * s.light

    # --- hot air ---------------------------------------------------------------------
    air = np.clip(s.calm / 6, 0, 1) * (s.since > 8) * alive
    st["rise"] += beats / 16
    if air > 0.01:
        one, two, (sx, cx, sz, cz) = st["rise"] * 19, st["rise"] * 25, st["ripple"]
        wave = g.y + 0.16 * (sx * np.cos(one) + cx * np.sin(one)) + 0.13 * (sz * np.cos(two) - cz * np.sin(two))
        for i in range(3):
            level = (st["rise"] + i / 3) % 1
            sheet = skin(wave - (2.6 * level - 1.3), 0.10 + 0.05 * h.level)
            tint = c["amber"] * (1 - level) + c["cherry"] * level
            rgb += (sheet * air * s.light * (0.45 + 0.5 * h.level))[:, None] * tint

    # --- gas: blue flames at the feet, on every kick -----------------------------------
    st["flame"] = 1.0 if ear.kick else st["flame"] * np.exp(-beats / 0.45)
    tall = st["flame"] * (0.42 if fierce < 0.5 else 0.7) * st["tongue"]
    lit_feet = (g.x < 0) & (g.z < 0) if intro and s.opened < 16 else True  # first only the pilot light
    flame = (st["foot"] < 0.4) & (g.up < tall) & lit_feet
    rgb += (flame * alive * s.light * (0.3 + 0.6 * st["flame"]))[:, None] * c["gas"]

    # --- the timer, last to go -----------------------------------------------------------
    st["beats"] += ear.beat
    left = int(np.ceil(s.togo)) if s.togo < 8 else 8 - st["beats"] % 8
    if ear.beat and s.togo > 8 and st["beats"] % 8 == 0 or s.drop:
        st["shell"] = 0.0
    st["shell"] += beats
    if s.since > 5:
        lit = (st["clock"] < left) & st["gap"]
        top = (st["clock"] == left - 1) & st["gap"]
        soft = 0.8
        if fierce > 0.4:  # while it's cooking only the falling block shows
            lit = top
        rgb[lit] = 0
        rgb += ((lit * soft * 0.55 + top * soft * 0.45) * alive * s.hero_light)[:, None] * c["timer"]
    if st["shell"] < 3.2:
        shell = skin(st["ping"] - st["shell"] * 0.95, 0.09)
        rgb += (shell * np.clip(1.1 - st["shell"] / 3.2, 0, 1) * 0.8 * alive * s.hero_light)[:, None] * c["timer"]
    np.clip(rgb, 0, 1, out=rgb)
