"""A night road where someone walks unseen. Sodium-orange lamps slide along the top of the front and
spill down it, and each goes out as she passes under, then stutters back on behind her. All you ever see
of her is a gap: a tall black shape crossing the floor light, one step a beat. At the drop every lamp
dies but one, ice white and enormous, hanging where nobody stands. It throws a hard cone across the front,
its pool jumps wider on each kick, and snow-blue road marks rush along the floor through it. Her shadow
still crosses the pool. Later the cone has a twin, then hangs upside down and lights the sky instead.

The singer is the filament: when she's heard, the lamps burn hotter and their light reaches the ground.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "What Else Is There? - Trentemoller Remix", "artist": "Röyksopp", "bpm": 122.79, "seconds": 465}
SWATCHES = {"sodium": "#ff6a00", "rust": "#a82200", "ice": "#dff4ff", "frost": "#4fa8e8", "dusk": "#1a1468"}
GAP = 0.8  # between lamps, where the front is 2 wide


def setup(cube):
    at = Place(cube)
    return {"hero": Hero("voice", 300, 1100), "score": Score(), "at": at, "clock": 0.0, "road": 0.0, "roll": 0.0,
            "front": (at.z > 0.6).astype(np.float32), "deep": np.clip(0.5 + 0.5 * at.z, 0.0, 1).astype(np.float32),
            "out": np.full(64, 9.0), "say": 0.0, "cold": 0.0, "hang": 0.0, "sleet": at.lane}


def over(rgb, mask, colour, bright=1.0):
    at = np.flatnonzero(mask > 0.004)
    if len(at):
        m = np.minimum(mask[at], 1).astype(np.float32)[:, None]
        rgb[at] = rgb[at] * (1 - m) + m * (colour * np.float32(bright))


def hard(d, k=16.0):
    return np.clip(0.5 + d * k, 0, 1)


def render(f, rgb):
    st, c = f.state, f.colour
    h, g, front, deep = st["hero"], st["at"], st["front"], st["deep"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["out"][:] = 9.0
        st["cold"] = 0.0
    clock = st["clock"] + beats * (1.0 if s.drive > 0.4 else 0.5)
    if ear.beat and s.drive > 0.4:
        clock += 0.6 * (round(clock) - clock)
    if s.drop:
        clock = 8.0 * round(clock / 8)
        st["cold"] = 1.0
    st["clock"] = clock
    alive, drive, thump = min(1.0, 3 * f.energy), s.drive, ear.thump
    st["say"] += (h.level - st["say"]) * (1 - np.exp(-f.dt / 0.10))
    say = st["say"]
    # The cold holds as long as the beat does. A breakdown brings the orange lamps back.
    goal = 1.0 if s.drops and drive > 0.6 and s.togo > 9 else 0.0
    st["cold"] += (goal - st["cold"]) * (1 - np.exp(-beats / (0.3 if goal else 1.5)))
    cold = st["cold"] if st["cold"] > 0.02 else 0.0
    warm = 1 - cold
    hush = float(np.clip((9 - s.togo) / 8, 0, 1)) if s.togo < 9 else 0.0

    # --- her: a step a beat, across and back in sixteen -----------------------------------------------
    n, part = np.floor(clock), clock % 1.0
    step = n + min(1.0, 1.8 * part) ** 1.5
    trip = step % 32 / 16
    her = -1.25 + 2.5 * (trip if trip < 1 else 2 - trip)
    stoop = 0.05 * np.sin(np.pi * min(1.0, 1.8 * part))
    body = np.maximum(np.abs(g.x - her) / 0.27, (g.y - (0.30 - stoop)) / 0.02) < 1

    # --- far away: a dusk line, and the road going by -----------------------------------------------------
    st["road"] += beats * (0.25 + 0.25 * drive + 0.5 * cold)
    haze = hard(-0.45 + 0.16 * np.sin(1.3 * g.z + 0.12 * clock) - g.y, 10) * (1 - front) * (0.3 + 0.7 * warm)
    rgb += c["dusk"] * (haze * alive * (0.35 + 0.40 * ear.rumble) * (1 - 0.8 * hush))[:, None]

    if warm > 0.02:
        # --- the lamps ---------------------------------------------------------------------------------------
        st["roll"] += beats * (0.05 + 0.07 * drive)
        roll = st["roll"]
        k0 = int(np.floor((-1.4 + roll) / GAP))
        gust = 0.55 + 0.25 * thump * drive + 0.35 * say
        st["out"] += beats
        for k in range(k0, k0 + 5):
            x = k * GAP - roll + 0.2
            if x < -1.5 or x > 1.5:
                continue
            near = abs(x - her)
            if near < 0.42:
                st["out"][k % 64] = 0.0
            t = st["out"][k % 64]
            # out while she's there, then two false starts, and on
            on = 0.0 if t < 0.5 else 0.8 if t < 0.65 else 0.05 if t < 1.0 else 1.0 if t < 1.2 else 0.15 if t < 1.5 else 1.0
            on *= 1 - hush * (1 if k % 2 else 0.6)
            if on < 0.03:
                continue
            drop = 1 - g.y  # from the lamp down
            reach = 0.75 + 0.85 * say + 0.45 * thump * drive
            off = np.abs(g.x - x)
            spill = hard(0.15 + 0.20 * drop - off) * hard(reach - drop) * deep
            over(rgb, spill * (g.z > -0.5) * on * alive * warm, c["rust"], 0.55 + 0.35 * gust)
            bulb = hard(0.25 + 0.05 * say - np.hypot(off, 0.9 * drop)) * (g.z > 0.2)
            over(rgb, bulb * on * alive * warm, c["sodium"], min(1.0, gust + 0.30))
        # what lies on the tarmac, broken by her legs
        wet = hard(-0.74 + 0.16 * thump * drive + 0.05 * np.sin(5 * g.x + 2 * st["road"]) - g.y)
        dash = ((g.x * 1.5 + st["road"]) % 1.0 < 0.62)
        over(rgb, wet * dash * front * alive * warm * (1 - hush), c["sodium"], 0.30 + 0.50 * thump * drive + 0.2 * say)

    if cold:
        # --- one lamp, where nobody stands --------------------------------------------------------------------
        scene = s.scene if s.since < 900 else int(clock // 32)
        act = (scene + s.drops - 1) % 4
        flip = act == 3
        st["hang"] += ((1.0 if flip else 0.0) - st["hang"]) * (1 - np.exp(-beats / 0.35))
        y = g.y * (1 - 2 * st["hang"])
        away = -np.sign(her) if abs(her) > 0.1 else -1.0
        sway = 0.55 * np.sin(2 * np.pi * clock / 16) if act != 2 else 0.62
        lamps = [sway] if act != 2 else [-sway, sway]
        burst = 1.0 if s.since < 2 else 0.0
        hit = max(thump, 0.8 * ear.crack)
        # the ground answers the kick and the bass: frost creeps up it
        ice = hard(-0.72 + 0.42 * thump + 0.12 * ear.rumble + 0.08 * np.sin(4 * g.x + 9 * st["sleet"]) - y)
        over(rgb, ice * (0.3 + 0.7 * front) * (g.z > -0.7) * alive * cold, c["frost"], 0.45 + 0.55 * thump)
        for i, x in enumerate(lamps):
            fall = 1.08 - y
            open_ = 0.34 + 0.20 * hit + 0.25 * burst + 0.10 * say
            if act == 2:  # twins take turns
                mine = int(n) % 2 == i
                open_ = 0.16 + 0.24 * hit * mine
            off = np.abs(g.x - x - 0.16 * np.sin(2 * np.pi * clock / 8) * fall)
            cone = hard(0.16 + open_ * fall - off) * front
            rim = cone * hard(off - (0.16 + open_ * fall) + 0.17)
            over(rgb, cone * alive * cold, c["frost"], 0.42 + 0.30 * hit)
            over(rgb, rim * alive * cold, c["ice"], 0.70 + 0.30 * hit)
            glow = hard(0.40 + 0.08 * hit - np.hypot(0.75 * np.abs(g.x - x), fall)) * front
            over(rgb, glow * alive * cold * s.hero_light, c["ice"], 0.80 + 0.20 * max(say, hit))
        # sleet through the beam: hard flecks sliding down the posts and along the road
        fleck = ((g.y * 1.2 + 0.35 * g.x + 1.3 * st["road"] + st["sleet"]) % 1.0 < 0.13 + 0.15 * ear.air)
        over(rgb, fleck * front * (g.y < 0.75) * alive * cold * (0.35 + 0.6 * ear.air), c["ice"], 0.8)
        marks = ((g.x * 2 - 2.0 * st["road"]) % 1.0 < 0.45) & (np.abs(y + 0.95) < 0.12)
        over(rgb, marks * front * alive * cold, c["ice"], 0.95)

    # --- and she walks through all of it ----------------------------------------------------------------------
    rgb *= (1 - 0.97 * body * front)[:, None]
    lip = (np.abs(np.abs(g.x - her) - 0.31) < 0.035) & (g.y < 0.25) & (g.z > 0.6)
    over(rgb, lip * alive * (0.35 + 0.65 * (part < 0.35)) * (1 - hush), c["ice"] * cold + c["sodium"] * warm, 0.8)
    rgb *= s.light
