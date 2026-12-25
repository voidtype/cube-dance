"""The cube is a crooked one-armed bandit. Three posts are reels, the fourth is the lever.

Cherries, bars, limes and sevens roll down the reels and lock one, two, three on the beat. In the
intro it's always a near miss. The corners are dice: a snare throws a number and that many light up.
The voice is a horseshoe, a bright U on one side with seven nails, and each syllable drives the next
nail. "Good luck" is a curse in this song, so in the breakdown the shoe hangs upside down and the
luck runs like an hourglass, a gold heap in a top corner draining into the corner across from it, while one big die turns slowly in the dark, then the reels creep past one by one,
a picture at a time. Before the drop the lever comes down and its red knob is all that's left.
First drop: three posts are solid gold. The gold falls out of them and across the floor in one block,
and three sevens stand behind it. Between wins
a giant 7 is written on one side in two gold strokes, then on the side across from it. Second drop: double or nothing. The jackpot lies on the floor in
emerald and is sucked back up the posts into the sign, and every other 7 lands upside down. Two loaded dice tumble through the frame, pink
where they cross, taking turns with the reels. Late in that chorus the machine breaks: two wins at a time, and two horseshoes.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, box, inside, turned

API = 1
SONG = {"title": "Good Luck - Circadian Remix", "artist": "Basement Jaxx/Circadian", "bpm": 174, "seconds": 212}
SWATCHES = {"gold": "#ffb000", "cherry": "#ff0a22", "lime": "#35ff18", "seven": "#ff0c9a",
            "emerald": "#00e87a", "violet": "#7420ff", "shoe": "#ffe8b4"}
KNOBS = {"voice": Knob(1.0, 0, 1.4), "reels": Knob(1.0, 0.2, 1.4), "coins": Knob(1.0, 0, 1.5)}
PADS = {"jackpot": Pad("fire", "gold"), "lever": Pad("hold", "cherry")}
COINS = 20
SPIN = 8  # beats from one pull of the lever to the next


def setup(cube):
    at = Place(cube)
    column = (np.abs(at.x) > 0.74) & (np.abs(at.z) > 0.74)
    floor = ~column & (at.y < -0.74)
    # A coin's way out: down a post (0 to 1), then along the floor to the next one (1 to 2)
    side = at.around * 4
    path = np.where(column, 1 - at.up, np.where(floor, 1 + (side - 0.5) % 1.0, -9))
    lane = np.where(column, at.quarter, ((side - 0.5) // 1).astype(int) % 4)
    # A horseshoe on each side: how far each light is from the toe, along the U, 0 to 1
    shoes = []
    for flat, wide in ((at.z, at.x), (at.x, at.z), (-at.z, at.x), (-at.x, at.z)):
        for up in (at.y, -at.y):
            face = flat > 0.86
            arm = np.abs(wide) > 0.86
            toe = up < -0.86
            far = np.where(arm, 1 + (up + 1), np.abs(wide)) / 3
            on = np.flatnonzero(face & (arm | toe))
            nails = np.abs((np.sign(wide) * far)[on, None] - np.linspace(-0.84, 0.84, 7)) < 0.045
            shoes.append((on, far[on], nails.astype(np.float32), nails.any(axis=1)))
    # A giant 7 on each side, upright and upside down: the order the pen writes it in, 0 to 1 along the
    # bar and 1 to 2 down the stem. A stem on a reel leaves the window free for its picture.
    sevens = []
    for flat, wide in ((at.z, at.x), (at.x, -at.z), (-at.z, -at.x), (-at.x, at.z)):
        for turn in (1, -1):
            up, right = turn * at.y, turn * wide
            face, bar = flat > 0.74, up > 0.74
            stem = (right > 0.74) & ~bar & ((np.abs(at.y) > 0.42) | (at.quarter == 3))
            hook = (right < -0.74) & (up > 0.35)
            on = np.flatnonzero(face & (bar | stem | hook))
            pen = np.where(bar, (right + 1.3) / 2.6, np.where(stem, 1 + (0.74 - up) / 2.04, 0.02))
            sevens.append((on, np.clip(pen[on], 0.02, 1.98)))
    # How far each light is from each top corner and from the floor corner across the cube from it
    turns = ((1, 1), (-1, -1), (1, -1), (-1, 1))
    heaps = [(3.9 - x * at.x - at.y - z * at.z, 3.9 + x * at.x + at.y + z * at.z) for x, z in turns]
    return {"sevens": sevens, "heaps": heaps, "hero": Hero("voice", 300, 1200), "score": Score(), "at": at, "column": column,
            "path": path, "shoes": shoes, "top": np.flatnonzero(~column & (at.y > 0.86)),
            "bulb": (side * 6).astype(int),
            "on_reel": np.flatnonzero(column & (at.quarter < 3)), "tray": floor,
            "out": [np.flatnonzero((lane == i) & (path >= 0)) for i in range(4)],
            "xyz": cube.xyz.astype(np.float32),
            "luck": 0.0, "paid": 99.0,
            "lever_post": np.flatnonzero(column & (at.quarter == 3)),
            "coin_lane": np.arange(COINS) % 4, "coin_late": np.sort(cube.rng.random(COINS)),
            "roll": np.array([0.2, 1.3, 2.6]), "goal": np.zeros(3), "locked": np.ones(3, bool),
            "clack": np.zeros(3), "beat": -1, "pull": 0.0, "dice": np.zeros(8), "tumble": np.zeros(3),
            "nail": 0, "nails": np.zeros(7), "side": 0, "quiet": 9.0, "pour": 99.0, "house": 0, "age": 999.0,
            "grand": False, "wins": 0, "wait": 0.0, "step": 0}


def symbols(k, u):
    """How each picture sits in its window. u runs -0.5 to 0.5 through it."""
    a = np.abs(u)
    return np.select([k == 0, k == 1, k == 2],
                     [np.abs(a - 0.17) < 0.10,             # a pair of cherries
                      (a < 0.05) | (np.abs(a - 0.21) < 0.05),  # three bars
                      (a < 0.30) & (a > 0.11)],            # a lime, cut in half
                     a < 0.33)                             # a seven, solid


def shell(p, size, half=0.075):
    """The skin of a die as chunks with hard ends."""
    return inside(np.abs(box(p, size, size, size)) - half, 0.012)


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    st["age"] += beats
    if s.drop and st["age"] > 150:  # a lull inside a chorus doesn't change the house colours
        st["house"], st["age"] = st["house"] + 1, 0.0
    second = st["house"] >= 2
    rng = f.cube.rng
    if f.discontinuity:
        st["pour"], st["house"], st["age"] = 99.0, 0, 999.0
        st["paid"], st["luck"] = 99.0, 0.0
        st["grand"], st["wait"], st["step"] = False, 0.0, 0
        st["locked"][:] = True
        st["dice"][:] = st["nails"][:] = 0
    jackpot = s.drop or f.pad["jackpot"].pressed
    # The jackpot pad pays out in the quiet parts as well
    st["paid"] = 0.0 if f.pad["jackpot"].pressed else st["paid"] + beats
    paying = s.storm > 0.4 or st["paid"] < 4
    scene = s.scene % 4 if s.storm > 0.4 else -1
    broken = second and s.storm > 0.4 and s.scene >= 4  # the last part of a long second chorus
    st["wait"] = 0.0 if s.storm > 0.4 else st["wait"] + beats
    act = int(st["wait"] // 32)  # the quiet parts add something every eight bars
    coin, trim = (c["emerald"], c["violet"]) if second else (c["gold"], c["cherry"])
    paint = np.stack([c["cherry"], c["gold"], c["lime"], c["seven"]])
    if second:
        paint = np.stack([c["violet"], c["emerald"], c["lime"], c["seven"]])

    # --- the reels ----------------------------------------------------------------
    st["clack"] *= np.exp(-beats / 0.7)
    st["dice"] *= np.exp(-beats / 0.8)
    if ear.beat and s.drive > 0.4:
        st["beat"] = (st["beat"] + 1) % SPIN
        if st["beat"] == 0:
            st["locked"][:] = False
        n = st["beat"] - 3
        if 0 <= n < 3 and not st["locked"][n]:
            prize = 3 if s.storm > 0.4 and (s.scene % 2 == 0 or broken) else s.opened // SPIN % 3
            lucky = s.storm > 0.4 or n < 2  # outside the drop the third reel always misses by one
            land = np.ceil(st["roll"][n])
            st["goal"][n] = land + (prize + (0 if lucky else 1) - land) % 4
            st["roll"][n] = st["goal"][n] - 0.35
            st["locked"][n], st["clack"][n] = True, 1.0
            if n == 2 and s.storm > 0.4:
                st["pour"], st["grand"] = 0.0, False  # a win pays out
                st["wins"] += 1
    if jackpot:
        st["beat"], st["pour"], st["grand"] = 5, 0.0, True
        st["locked"][:], st["clack"][:] = True, 1.0
        st["goal"][:], st["roll"][:] = 3, 2.65
    winding = (1 - s.drive) * min(1.0, ear.lift * 1.2) if s.calm > 4 else 0.0
    if s.togo < 16 and s.drive < 0.5:
        winding = max(winding, 1 - s.togo / 16)
    creeping = act if s.drive < 0.5 and winding < 0.05 else 0
    if creeping and not st["locked"].all():
        st["goal"] = np.where(st["locked"], st["goal"], np.ceil(st["roll"]))
        st["locked"][:] = True
    if creeping and ear.beat:  # reels wake one at a time and clack past a picture every other beat
        st["step"] += 1
        n = st["step"] % 4 // 2 + 2 * (st["step"] // 4 % 2)
        if st["step"] % 2 == 0 and n < min(3, creeping):
            st["goal"][n] += way
            st["clack"][n] = 0.6
    rolling = ~st["locked"] | (winding > 0.05)
    speed = np.where(rolling, 1.6 + 2.6 * winding, 0.0) * (1 + 0.15 * np.arange(3))
    st["roll"] = np.where(rolling, (st["roll"] + way * speed * beats) % 400,
                          st["goal"] + (st["roll"] - st["goal"]) * np.exp(-beats / 0.16))
    show = alive * (max(s.drive, winding) ** 1.5) * k["reels"]
    if creeping:
        show = np.maximum(show, 0.55 * alive * k["reels"] * (np.arange(3) < creeping))
    if np.max(show) > 0.01:
        idx = st["on_reel"]
        reel, y = g.quarter[idx], g.y[idx]
        show = show[reel] if creeping else np.full(len(idx), float(np.max(show)))
        if second and scene in (1, 3):  # the dice's turn: what rolls is dim, a locked window stays bright
            show = show * np.where(rolling[reel], 0.4, 1.0)
        near = st["roll"][reel] + y / 0.68
        which = np.floor(near + 0.5)
        look = symbols(which.astype(int) % 4, near - which)
        spinning = rolling[reel]
        won = s.storm > 0.4 and st["pour"] < 3  # a win throws the whole reel open
        middle = np.abs(y) < (0.36 if not won else 0.36 + 0.9 * min(1.0, st["pour"]))
        clack = st["clack"][reel]
        # Rolling reels show every picture dimly. A locked one keeps only the window lit.
        bright = np.where(spinning, 0.55, np.where(middle, 0.85 + 0.55 * clack, 0.06))
        picture = np.full(len(idx), 3) if won else which.astype(int) % 4
        if st["house"] == 0 and not creeping:  # the machine wakes up one reel at a time
            bright = bright * (reel <= s.opened // 32)
            clack = clack * (reel <= s.opened // 32)
        rgb[idx] += paint[picture] * (look * bright * show)[:, None]
        # the lock bangs outward from the window
        ring = np.abs(np.abs(y) - 0.4 - 0.75 * (1 - clack)) < 0.05
        rgb[idx] += c["shoe"] * (ring * (clack > 0.12) * clack * show)[:, None]

    # --- the dice in the corners ----------------------------------------------------
    if ear.snap and s.drive > 0.4:
        st["dice"][:] = 0
        st["dice"][rng.permutation(8)[:int(rng.integers(1, 5 if s.storm > 0.4 else 3))]] = 1.0
    pips = st["dice"][g.near] * g.corner * (g.arm < 0.36)
    rgb += (trim if s.storm > 0.4 else c["shoe"]) * (pips * 0.75 * s.drive * alive)[:, None]

    # --- the bulbs on the sign, only when it's paying --------------------------------
    if scene in (0, 2, 3):
        lit = (st["bulb"][st["top"]] + way * ear.beats) % (2 if st["pour"] < 4 else 3 if scene == 2 else 4) == 0
        rgb[st["top"]] += coin * (lit * s.storm * alive * (1.1 if st["pour"] < 4 else 0.75))[:, None]

    # --- a big die, turning in the frame ---------------------------------------------
    floating = (1 - s.drive) * alive * min(1.0, s.calm / 4) * (st["house"] > 0 or act > 0) * (1 - 0.7 * winding)
    st["tumble"] += way * beats * np.array([0.11, 0.07, 0.05]) * (1 + 2.2 * s.storm + 1.5 * ear.thump * s.storm)
    # Double or nothing plays in turns: the reels alone, two dice, one die, two dice
    rolls = s.storm * (scene in ((1, 2, 3) if second else (1, 3)))
    pair = second and scene in (1, 3)
    alone = second and scene == 0  # after the jackpot one emerald die tumbles out of it
    if alone:
        rolls = s.storm * float(np.clip((st["age"] - 4) / 2, 0, 1))
    if max(floating, rolls) > 0.02:
        yaw, pitch, roll = st["tumble"]
        one = shell(turned(st["xyz"], yaw, pitch, roll), 1.08)
        much = max(0.8 * floating, 0.85 * rolls * alive)
        rgb += (c["violet"] if rolls < 0.02 else coin if alone else trim) * (one * much)[:, None]
        if pair and rolls > 0.02 or act > 1:  # double or nothing: a second one against it
            two = shell(turned(st["xyz"], -1.3 * yaw + 0.6, pitch + 0.8, -roll), 1.12)
            rgb += (coin if rolls > 0.02 else c["cherry"]) * (two * much * (1 - one))[:, None]
            both = one * two  # where they knock together
            rgb *= (1 - 0.8 * both)[:, None]
            rgb += c["seven"] * (both * 1.3 * much)[:, None]

    # --- coins --------------------------------------------------------------------------
    st["pour"] += beats
    since = st["pour"] - st["coin_late"] * 3.0
    fell = np.where(since < 1.2, np.square(np.maximum(since, 0) / 1.2), 1 + (since - 1.2) / 1.6)
    if second:
        fell = np.where((since > 0) & (since < 3.0), 2 - fell, 99.0)
    fell = np.where((since > 0) & (fell < 2.0) & (fell > 0), fell, 99.0)
    if (fell < 9).any() and s.storm > 0.05:
        for lane in range(4):
            here = st["out"][lane]
            gap = np.abs(st["path"][here, None] - fell[st["coin_lane"] == lane]).min(axis=1)
            rgb[here] += coin * (np.clip(2.5 - gap / 0.028, 0, 1) * 1.3 * k["coins"] * s.storm * alive)[:, None]

    # What has landed heaps up in the tray from the middle of each side, then it's gone
    if s.storm > 0.4 and st["pour"] < 7:
        heap = np.clip(st["pour"] / 4, 0, 1) * np.clip((7 - st["pour"]) / 2, 0, 1) * 0.42
        full = st["tray"] & (np.abs(st["path"] - 1.5) < heap) & (g.grain > 0.25)
        rgb[full] += coin * (0.6 * k["coins"] * s.storm * alive)

    # For the first beats of a jackpot the voice doesn't dim the room
    big = st["grand"] and st["pour"] < 4 and paying
    rgb *= (1 - (0.1 if big else 0.55) * h.shine * min(1.0, k["voice"])) * s.light

    # --- between wins: a giant 7, written in two strokes, then again on the side across from it ----
    if s.storm > 0.4 and st["pour"] >= 4:
        turn, stroke = divmod((st["pour"] - 4) / 2, 1.0)
        pen = 2 * min(1.0, stroke / 0.4)  # the new one wipes the old one away as it's written
        money = coin * (0.8 * s.storm * alive * s.hero_light)
        for n, new in ((int(turn) - 1, False), (int(turn), True)):
            if n >= 0:
                fallen = second and n % 2 == 1  # double or nothing: every other one lands upside down
                here, order = st["sevens"][2 * ((st["wins"] + 2 * n) % 4) + int(fallen)]
                rgb[here[order <= pen if new else order > pen]] = money

    # --- luck running out: a heap in a top corner drains into the floor corner across from it --------
    leak = floating * max(0.0, 1 - 2 * winding) * s.hero_light if st["house"] > 0 else 0.0
    if leak > 0.02:
        st["luck"] = (st["luck"] + way * beats / 8) % 4
        part = st["luck"] % 1.0
        above, below = st["heaps"][int(st["luck"]) % 4]
        heap = (above < 2.1 * (1 - part) ** 0.5) | (below < 2.1 * part ** 0.5)
        rgb[heap] = rgb[heap] * 0.2 + c["gold"] * (0.8 * leak)

    # --- the win itself: one solid block of money ------------------------------------------
    if paying and st["pour"] < 4:
        p = st["pour"]
        lead, tail = min(2.0, 1 + p / 2), max(0.0, (p - 1) / 3) * 2
        if second:  # from the floor back up the posts
            lead, tail = 2 - tail, 2 - lead
            if st["grand"]:  # the posts wait for it in the dark
                rgb[st["column"] & (st["path"] < tail)] *= 0.12
        if st["grand"]:
            pays = (0, 1, 2, 3) if second else (0, 1, 2)
        else:
            pays = (st["wins"] % 4, (st["wins"] + 2) % 4) if broken else (st["wins"] % 3,)
        hot = max(0.0, 1 - p / 2) if st["grand"] else 0.0
        hot *= 0.25 if second else 0.6
        money = (coin * (1 - hot) + c["shoe"] * hot) * (1.0 if st["grand"] else 0.8)
        for lane in pays:
            here = st["out"][lane]
            here = here[(st["path"][here] >= tail) & (st["path"][here] <= lead)]
            rgb[here] = money * (alive * s.hero_light * min(1.0, k["coins"]))
        if second and st["grand"] and 1.5 < p:  # it lands in the sign
            sign = st["top"][st["bulb"][st["top"]] % 24 < 8 * (p - 1.5)]
            rgb[sign] = trim * (alive * s.hero_light)

    # --- the lever: the last thing you see before the drop --------------------------------
    pulled = max(winding, float(f.pad["lever"].held), 0.8 * (st["beat"] == SPIN - 1) * (s.drive > 0.5))
    st["pull"] += (pulled - st["pull"]) * (1 - np.exp(-beats / 0.22))
    knob_y = 0.72 - 1.45 * st["pull"]
    idx = st["lever_post"]
    y = g.y[idx]
    ball = np.abs(y - knob_y) < 0.13
    stem = (y < knob_y) & (np.abs((y * 9) % 1 - 0.5) < 0.16)
    held = float(f.pad["lever"].held)  # by hand the whole arm lights, in any part of the song
    lever = (ball * 1.0 + np.maximum(stem * 0.22, (y > knob_y) * 0.8 * held)) * alive
    lever = lever * max(s.drive, winding, held) * s.hero_light
    rgb[idx] += trim * lever[:, None]

    # --- the voice: a horseshoe with seven nails --------------------------------------------
    st["nails"] *= np.exp(-beats / 1.1)
    st["quiet"] = 0.0 if h.on else st["quiet"] + beats
    if h.note:
        if st["nail"] >= 7:  # all seven in: hang it on the next side
            st["nail"], st["side"] = 0, (st["side"] + 1) % 4
        st["nails"][(3, 2, 4, 1, 5, 0, 6)[st["nail"]]] = 1.0
        st["nail"] += 1
    glow = h.shine * h.level * alive * k["voice"] * s.hero_light
    if max(glow, st["nails"].max() * s.hero_light) > 0.02:
        cursed = s.drive < 0.5
        idx, far, hole, holes = st["shoes"][2 * st["side"] + int(cursed)]
        on = far < 0.30 + 0.72 * h.level
        metal = c["shoe"] * 0.65 + (c["violet"] if cursed else c["gold"]) * 0.35
        rgb[idx] *= 1 - (0.0 if big else 0.7) * min(1.0, h.shine)
        rgb[idx] += metal * (on * ~holes * glow * 1.15)[:, None]
        rgb[idx] += c["seven"] * ((hole @ st["nails"]) * 1.3 * alive * s.hero_light * k["voice"])[:, None]
        if broken:  # and a second shoe, upside down, across from it
            idx, far, hole, holes = st["shoes"][2 * ((st["side"] + 2) % 4) + 1]
            rgb[idx] *= 1 - 0.7 * min(1.0, h.shine)
            rgb[idx] += c["violet"] * ((far < 0.30 + 0.72 * h.level) * ~holes * glow * 1.2)[:, None]
    # and the luck running out of it
    if floating > 0.02:
        drip = (g.up + 0.16 * way * s.calm + 0.37 * g.quarter) % 1.0
        rgb += c["gold"] * (st["column"] * (drip < 0.035) * floating * 0.8 * s.hero_light)[:, None]

    # The last beat before a drop: black, but for the knob of the lever at the bottom of its pull
    if s.togo < 1 and s.hero_light < 0.98:
        rgb *= max(0.0, (s.hero_light - 0.45) / 0.55)
        rgb[st["lever_post"][ball]] = c["cherry"] * (0.7 * alive)
