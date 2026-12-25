"""The cube is an oven and you're looking in through the window.

1. Real heat. Every edge is a heating element with a temperature. Each bass note switches on the next
   one: it draws itself white-hot, as far as the bass is loud, passes its heat round the corners, then
   cools through amber and cherry and breaks up into the turns of its coil. In the verses one bar of heat
   crawls round the frame alone, in the choruses they go in pairs.
2. The timer. The front right post is a mint green clock that loses a block a beat, and pings: a thin
   shell of sound leaves its top corner. It's nearly alone in the intro. Four beats before a drop the
   elements switch off and it counts down in the dark.
3. Four drops, four ovens. First the door: the window lights as a bare square and the heat swings down
   to the floor. Then fan-forced: three white-hot blades cut the whole cube and spin. Then the gas
   catches: a ball of fire with a blue skin bursts out of one bottom corner. Last, floor and roof light
   and slam shut like two doors, and where they meet the window rings mint. Each eight bars it comes
   back mirrored.
4. The tin. In the choruses a tilted box turns inside the oven, a thin blue line where it cuts the
   frame. Any heat inside it burns blue.
5. Hot air. In the breakdown it's dark: one wobbling sheet of shimmer floats up, later two and three,
   while a few sparks wander the frame. Kicks are gas: blue flames that jump at the feet of the posts.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, Walkers, box, inside, skin, turned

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

# The verses: one element at a time, each starting at the corner where the last one ended
LAPS = ((1, 8, 0, 10), (5, 9, 4, 8), (0, 4, 2, 6), (3, 9, 2, 11), (1, 5, 9, 2, 6, 10))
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
        "rise": 0.0, "fan": 0.0, "tin": 0.4, "shell": 9.0, "beats": 0, "flame": 0.0, "swing": 9.0,
        "again": 0, "live": (0,), "sparks": Walkers(cube, 4), "xyz": cube.xyz.astype(np.float32),
        "burst": [np.sqrt((at.x + 1) ** 2 + (at.y + 1) ** 2 + (at.z - 1) ** 2),
                  np.sqrt((at.x - 1) ** 2 + (at.y - 1) ** 2 + (at.z + 1) ** 2)],
    }


def glow(c, temp):
    """Temperature to colour: black, cherry, orange, amber, white-hot."""
    steps = [0.0, 0.16, 0.34, 0.58, 0.8, 1.0]
    tints = np.stack((0 * c["ember"], 0 * c["ember"], c["cherry"] * 0.6, c["ember"], c["amber"], c["white hot"]))
    return np.stack([np.interp(temp, steps, tints[:, k]) for k in range(3)], 1).astype(np.float32)


def smooth(t):
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


def blast(st, g, kind, now):
    """The first beats of a drop: how hot each light is, and where something else shows through."""
    back = st["again"] % 2  # mirrored when it returns
    if kind == 0:  # the door
        angle = st["high_door"] if back else st["low_door"]
        lead = 0.05 + 1.15 * smooth((now - 0.75) / 2.25)
        tail = np.clip(1 - (lead - 0.3 - angle) / 0.45, 0, 1) * 0.62 * (0.35 + 0.65 * st["coil"])
        return np.where(angle > lead, 0, np.where(angle > lead - 0.3, 1.0, tail)), None, ""
    if kind == 1:  # the fan
        turn = 0.5 * (1 - np.exp(-max(0.0, now - 0.6) / 1.5)) * (1 - 2 * back)
        blade = (st["spoke"] - turn + 0.1 * (g.z + 1)) * 3 % 1
        return (blade < 0.5 - 0.34 * smooth((now - 0.75) / 3)) * 1.0, None, ""
    if kind == 2:  # the gas catches
        far, out = st["burst"][back], 2.1 + 1.3 * smooth((now - 0.6) / 3.4)
        hollow = 2.9 * smooth((now - 0.8) / 2.6)
        return ((far < out) & (far > hollow)) * 1.0, (far >= out) & (far < out + 0.16), "gas"
    # floor and roof slam shut on the window, then open again
    at = 1 - smooth((now - 0.75) / 1.5) if now < 3 else 0.9 * smooth((now - 3) / 2)
    if now < 0.75:  # two bright brackets, front and sides, open at the back
        return ((np.abs(g.y) > 0.72) & (g.z > -0.8)) * 1.0, None, ""
    low, high = np.abs(st["low_door"] - at) < 0.13, np.abs(st["high_door"] - at) < 0.13
    return (low | high) * 1.0, low & high, "timer"


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["heat"][:] = 0
        st.update(step=0, on=9.0, shell=9.0, beats=0, swing=9.0, flame=0.0, again=0)
    alive = min(1.0, 4 * f.energy)
    fierce = s.storm
    drop_no = max(0, s.drops - 1) % 4
    fan_on = drop_no % 2 == 1 and fierce > 0.4
    wild = fierce > 0.72 and (f.track is not None or s.scene % 4 < 2)
    intro = s.drops == 0 and fierce < 0.5
    dark = s.togo < 4  # switched off, and only the timer counts
    heat, u = st["heat"], st["u"]

    # --- switch on the next element -------------------------------------------
    crawl = not intro and not wild and s.drive > 0.4  # the verses: about an edge a beat
    st["on"] += beats
    if (h.note and st["on"] > 0.45) or (h.on and st["on"] > (0.9 if crawl else 2) and ear.beat):
        st["step"] += 1
        st["on"], st["flip"] = 0.0, not st["flip"]
    if s.drop:
        st["swing"], st["step"], st["again"] = 0.0, 0, 0
    elif fierce > 0.7 and s.since > 24 and ear.beat and int(ear.beats - s._began) % 32 == 0:
        st["swing"] = 0.0  # again at the top of each eight bars, the other way round
        st["again"] += 1
    st["swing"] += beats
    if intro:
        cook = SHELVES[:1 + min(3, st["beats"] // 32)]
    elif not wild:
        lap = LAPS[(s.scene + s.drops) % len(LAPS)]
        cook = [(e,) if s.drops < 3 or e in (4, 7) else (e, e ^ 3) for e in lap]  # later, its opposite too
    else:
        cook = COOKS[(s.scene + 2 * s.drops) % len(COOKS)]
    live = cook[st["step"] % len(cook)]
    if st["on"] == 0:
        if len(live) == 1 or not wild:
            st["flip"] = st["ends"][live[0], 0] in st["ends"][st["live"][0]]
        st["live"] = live
    drawn = np.clip(st["on"] / 0.4, 0, 1)
    ringing = h.on or st["on"] < 0.7
    power = (h.level + (0.8 + 0.25 * h.level - h.level) * (0.7 if intro else min(1, 2 * fierce))) * ringing * alive * (not dark)
    way = u if st["flip"] else 1 - u
    if s.drive < 0.4 and s.since > 8 and not intro:  # cooling: only the middle of an element ticks
        reach, power = (np.abs(u - 0.5) < 0.16), power * 0.75
    else:
        # the louder the bass, the further it gets
        reach = way <= drawn * (1.02 if wild else min(1.02, 0.55 + 0.6 * h.level))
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
    heat *= np.exp(-beats / (0.6 if dark else 1.1 if wild else 1.5 if fierce > 0.4 else 1.6))
    flat = heat.ravel()
    temp = flat[st["cell"]] * (1 - st["part"]) + flat[st["cell"] + 1] * st["part"]
    # Cooling metal breaks into its coils, hot metal is one solid bar
    temp = temp * (1 - (1 - st["coil"]) * np.clip(1.7 - 1.9 * temp, 0, 0.9))

    # --- the fan: blades of shadow through the heat, blades of heat on the back wall ---
    if fan_on:
        st["fan"] += beats * (0.125 if drop_no == 1 else -0.1875) * (1 + 1.5 * max(0, 1 - s.since / 6))
        blade = (st["spoke"] - st["fan"] + 0.12 * (g.z + 1)) * 3 % 1
        temp = temp * (blade < 0.62)
        wall = wild * (g.z < -0.72) & (blade > 0.66) & (blade < 0.96)
        temp = np.maximum(temp, wall * (0.5 + 0.4 * h.level) * fierce * alive)

    # --- the drop: door, fan, fireball, slam ----------------------------------------
    other = None
    if st["swing"] < 5:
        hot, other, name = blast(st, g, drop_no, st["swing"])
        fade = np.clip(5 - st["swing"], 0, 1) * alive * (1.0 if s.since < 6 else 0.8)
        temp = np.maximum(temp * (st["swing"] > 2), hot * fade)
    rgb += st["ramp"][(np.clip(temp, 0, 1) * 255).astype(int)] * s.light
    if other is not None:
        rgb[other] = c[name] * fade * s.light

    # --- the tin: a box turning in the oven, blue where it's cut and where heat is inside it ---
    if wild and st["swing"] > 4 and drop_no != 1:
        tin = box(turned(st["xyz"], st["tin"], 0.5, 0.35, at=(0.45, -0.35, 0.2)), 1.35, 0.75, 1.35)
        come = min(1.0, st["swing"] - 4) * alive * s.light * (not dark)
        burn = (inside(tin) * np.clip(2 * temp, 0, 1) * come)[:, None]
        rgb *= 1 - burn
        rgb += burn * (c["gas"] * 0.75 + 0.25) * temp[:, None]
        rgb += (skin(tin, 0.13) * come * (0.35 + 0.65 * h.level))[:, None] * c["gas"]
    st["tin"] += beats * 2 * np.pi / (32 if drop_no == 0 else -24)

    # --- hot air ---------------------------------------------------------------------
    air = np.clip(s.calm / 6, 0, 1) * (s.since > 8) * alive * (not intro)
    st["rise"] += beats / 16
    if air > 0.01:
        one, two, (sx, cx, sz, cz) = st["rise"] * 19, st["rise"] * 25, st["ripple"]
        wave = g.y + 0.16 * (sx * np.cos(one) + cx * np.sin(one)) + 0.13 * (sz * np.cos(two) - cz * np.sin(two))
        for i in range(1 + min(2, int(s.calm // 32))):
            level = (st["rise"] + i / 3) % 1
            sheet = skin(wave - (2.6 * level - 1.3), 0.09 + 0.05 * h.level)
            tint = c["amber"] * (1 - level) + c["cherry"] * level
            rgb += (sheet * air * s.light * (0.45 + 0.5 * h.level))[:, None] * tint
        st["sparks"].move(beats * (0.22 + 0.3 * h.level))  # sparks, each on its own way round
        dots = st["sparks"].light(0.17) * air * s.light
        rgb += dots[:, :3].sum(axis=1)[:, None] * c["white hot"] + dots[:, 3:] * c["timer"]

    # --- gas: blue flames at the feet, on every kick -----------------------------------
    st["flame"] = 1.0 if ear.kick else st["flame"] * np.exp(-beats / 0.45)
    tall = st["flame"] * (0.8 if wild else 0.42) * (not dark) * st["tongue"]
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
