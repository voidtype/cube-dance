"""The opera chandelier. A square ring of candle gold hangs from four ropes and is winched up the posts, a notch to
every beat, trembling harder the higher it gets, while rope runs in along the top rails and crystal hangs below it.
Every string stab makes the candles leap. Then the ropes are cut: it falls the full height, smashes on the floor
and crystal skitters up the posts. The next one swings like a bell, then two hang on one rope and pass each other,
then the ring spins with its candles chasing round. When the strings are left alone the wreck lies on the floor,
velvet red, with its last candles guttering.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Phantom Pt II", "artist": "Jus\u2020ice", "bpm": 116.99, "seconds": 200}
SWATCHES = {"candle": "#ffa21c", "flame": "#ffe3a0", "crystal": "#bfe8ff", "velvet": "#b3001e", "rope": "#8a4a12"}
KNOBS = {"candles": Knob(1.0, 0.3, 1.4)}
PADS = {"cut": Pad("fire", "crystal"), "velvet": Pad("hold", "velvet")}
FLOOR, ROOF = -0.86, 0.80     # where the ring lies, and the top of its climb


def setup(cube):
    g = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (g.x, g.y, g.z))
    column = (np.abs(x) > 0.7) & (np.abs(z) > 0.7)
    near = np.minimum(1 - np.abs(x), 1 - np.abs(z))              # 0 on the outside
    return {
        "hero": Hero("stab", 350, 2000), "score": Score(fade=False), "x": x, "y": y, "z": z,
        "column": column.astype(np.float32), "cord": (g.lane > 0.55).astype(np.float32), "rail": (~column).astype(np.float32), "near": near,
        "roof": ((y > 0.7) & ~column).astype(np.float32), "floor": ((y < -0.7) & ~column).astype(np.float32),
        "deep": np.where(z > 0, 1.0, 0.55).astype(np.float32),
        "mid": np.minimum(np.abs(x), np.abs(z)),                 # 0 in the middle of a rail, 1 at its ends
        "around": g.around.astype(np.float32), "quarter": g.quarter,
        "bead": ((y + 1) * 7.0 % 1.0 < 0.62).astype(np.float32), # crystals are cut, not smooth
        "shard": cube.rng.random(cube.n).astype(np.float32),
        "speed": (0.55 + 0.9 * cube.rng.random(8))[(g.quarter * 2 + (g.grain > 0.5))].astype(np.float32),
        "began": 0, "clock": 0.0, "high": FLOOR, "leap": 0.0, "smash": 0.0, "smashed": 99.0, "falling": False, "fell": 0.0,
        "tilt": 0.0, "crack": 0.0, "jolt": 0.0, "act": 0, "calm": 0.0, "spin": 0.0, "soft": 0.0, "full": 0.2, "down": 0.0,
    }


def add(rgb, mask, colour):
    rgb += mask[:, None].astype(np.float32) * colour


def chandelier(rgb, st, c, height, lean, leap, flick, power, hung=1.0):
    """One ring at this height, leaning: candle flames above, a gold hoop, crystal below, ropes to the roof."""
    y = st["y"] - height - lean
    deep, up = st["deep"] * power, np.clip((st["y"] - 0.7) / 0.05, 0, 1)
    hoop = np.clip((0.15 - np.abs(y)) / 0.03, 0, 1)
    flame = np.clip(1 - y / (0.16 + 0.42 * leap * flick), 0, 1) * (y > 0.1)
    drops = np.clip(1 + y / 0.52, 0, 1) * (y < -0.15) * st["bead"]
    add(rgb, hoop * deep, c["candle"])
    add(rgb, flame * deep * st["column"], c["flame"] * 0.95)
    add(rgb, drops * deep * st["column"], c["crystal"] * (0.4 + 0.5 * leap))
    if hung > 0:
        add(rgb, (y > 0.3) * st["column"] * st["cord"] * (1 - up) * deep * hung, c["rope"] * 0.5)


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        st.update(began=ear.beats, high=FLOOR, smashed=99.0, smash=0.0, falling=False, act=0, clock=0.0, soft=0.0, calm=0.0)

    # --- loud or left alone with the strings
    wave = f.audio.wave
    loud = float(np.sqrt(np.mean(np.square(np.asarray(wave).mean(axis=1))))) if wave is not None and len(wave) >= 32 else 0.3 * s.drive
    st["soft"] += (loud - st["soft"]) * (1 - np.exp(-dt / 0.6))
    st["full"] = max(st["soft"], st["full"] * np.exp(-dt / 400), 0.1)
    st["calm"] = st["calm"] + beats if st["soft"] < 0.72 * st["full"] else max(0.0, min(st["calm"], 12) - 3 * beats)
    st["down"] += ((st["calm"] > 8) - st["down"]) * (1 - np.exp(-dt / (1.5 * s.span)))
    down, alive = st["down"], 0.2 + 0.8 * min(1.0, 3 * f.energy)
    glow = alive * f.knob["candles"]

    # --- the hits
    if h.note:
        st["leap"] = 1.0
    if ear.kick or ear.beat:
        st["jolt"] = 1.0
    if ear.snap:
        st["crack"] = 1.0
    st["leap"] *= np.exp(-dt / (0.55 * s.span))
    st["jolt"] *= np.exp(-dt / (0.35 * s.span))
    st["crack"] *= np.exp(-dt / (0.45 * s.span))
    leap = max(st["leap"], 0.5 * h.level)

    # --- thirty-two beats to a chandelier: up for 28, then the ropes go and it's on the floor on the first beat
    bar = (ear.beats - st["began"]) % 32
    st["clock"] = 0.0 if ear.beat else min(1.0, st["clock"] + beats)
    now = bar + st["clock"]
    cycle = (ear.beats - st["began"]) // 32
    st["act"] = cycle % 4
    if (now >= 30.5 or f.pad["cut"].pressed) and not st["falling"] and st["smashed"] > 4:
        st["falling"], st["fell"] = True, 0.0
    landed = False
    if st["falling"]:
        st["fell"] += beats
        st["high"] = ROOF - (ROOF - FLOOR) * min(1.0, st["fell"] / 1.45) ** 2
        landed = st["fell"] > 1 and (bar < 4 or st["fell"] > 2)
    elif s.drop:
        landed = True
    if landed:
        st["falling"], st["smashed"], st["smash"], st["high"] = False, 0.0, 1.0, FLOOR
    st["smashed"] = min(99.0, st["smashed"] + beats)
    st["smash"] *= np.exp(-dt / (2.2 * s.span))
    if not st["falling"]:
        notch = np.clip((bar - 3) / 25, 0, 1) if bar >= 4 else 0.0
        goal = FLOOR + (ROOF - FLOOR) * (notch if down < 0.5 else 0.0)
        st["high"] += (goal - st["high"]) * (1 - np.exp(-dt / (0.10 * s.span if down < 0.5 else 2 * s.span)))
    climb = (st["high"] - FLOOR) / (ROOF - FLOOR)
    hold = 1 - 0.55 * float(np.clip((now - 26) / 3, 0, 1)) * (st["smashed"] > 4)       # the house lights sink before the fall
    flick = 0.8 + 0.2 * np.sin(f.t * 23 + st["quarter"] * 1.9)
    tremble = 0.05 * climb * np.sin(f.t * 41 + st["quarter"] * 2.4) * (0.4 + 0.6 * st["jolt"])

    # --- velvet: curtains gathered at the ends of the rails, drawn back by the snare
    pull = 0.62 - 0.38 * st["crack"]
    add(rgb, np.clip((st["mid"] - pull) / 0.08, 0, 1) * st["rail"] * st["deep"], c["velvet"] * (0.65 * hold * alive * (1 - down)))
    if f.pad["velvet"].held:
        add(rgb, st["rail"], c["velvet"] * 0.8)

    # --- rope paid in along the roof, a hand's length to a beat
    coil = ((st["mid"] * 4 + now * 0.5) % 1.0 < 0.42) * st["roof"] * st["deep"]
    add(rgb, coil, c["candle"] * ((0.30 + 0.55 * st["jolt"]) * hold * glow * (1 - down) * float(np.clip(st["smashed"] - 4, 0, 1))))
    # its light on the floor boards underneath, tighter as it rises
    pool = np.clip((1.0 - 0.75 * climb - st["mid"]) / 0.1, 0, 1) * st["floor"] * st["deep"]
    add(rgb, pool, c["candle"] * ((0.30 + 0.5 * leap) * hold * glow * (1 - down)))

    # --- the chandelier, and what's become of it this time round
    act, power = st["act"], glow * (0.55 + 0.45 * hold)
    if down < 0.95:
        lean = tremble
        if act == 1 and not st["falling"]:                       # a bell on a long rope
            st["tilt"] += ((1 if bar % 4 < 2 else -1) - st["tilt"]) * (1 - np.exp(-dt / (0.5 * s.span)))
            lean = lean + 0.34 * st["tilt"] * st["x"] * min(1.0, 4 * climb)
        candle = flick
        if act == 3:                                             # it spins: a tall flame runs round the four posts
            st["spin"] = (st["spin"] + beats) % 4
            ahead = np.abs((st["quarter"] - st["spin"] + 2) % 4 - 2)
            candle = flick * (0.5 + 2.2 * np.clip(1 - ahead, 0, 1))
            lean = lean + 0.16 * np.sin(2 * np.pi * (st["around"] - st["spin"] / 4))
        chandelier(rgb, st, c, st["high"], lean, leap, candle, power * (1 - down), float(np.clip(st["smashed"] - 4, 0, 1)) * (not st["falling"]))
        if act == 2 and not st["falling"] and st["smashed"] > 4: # the counterweight comes down as it goes up
            chandelier(rgb, st, c, FLOOR + ROOF - st["high"], -tremble, 1 - leap, flick, 0.75 * power * (1 - down), 0.0)

    # --- the smash: a white floor, then crystal leaping up the posts and falling back. The cut ropes are gone
    k = st["smashed"]
    if k < 14:
        add(rgb, st["floor"] * np.clip(1.25 - st["mid"] * (1.6 - st["smash"]), 0, 1), c["flame"] * (st["smash"] ** 0.7))
        ways = st["speed"]
        t = k / 2.0
        top = np.maximum(FLOOR + 1.75 * ways * t - 0.42 * t * t, FLOOR - 0.2)   # each strip throws its own
        tail = np.clip(1 - (top - st["y"]) / 1.3, 0, 1) * (st["y"] < top)
        spark = (st["shard"] + 0.4 * np.floor(k * 2)) % 1.0 < 0.55
        add(rgb, tail * spark * st["column"], c["crystal"] * float(np.clip(1.3 - k / 11, 0, 1)))
        slide = np.abs((1 - st["mid"]) - (k * 0.55) % 1.0) < 0.16
        add(rgb, slide * st["roof"] * (k > 2), c["crystal"] * float(np.clip(1.2 - k / 12, 0, 1) * 0.85))

    # --- left alone: the wreck, its candles going down one by one, velvet dark above
    if down > 0.05:
        breath = 0.35 + 0.65 * h.level
        heap = st["y"] - FLOOR - 0.12 * np.sin(st["quarter"] * 2.1)
        add(rgb, np.clip((0.16 - np.abs(heap)) / 0.04, 0, 1) * st["deep"], c["candle"] * (0.6 * down * alive))
        tall = 0.25 + 1.15 * breath * (0.6 + 0.4 * np.sin(now * np.pi / 4 + st["quarter"] * np.pi / 2))
        add(rgb, np.clip(1 - heap / tall, 0, 1) * (heap > 0) * st["column"] * st["deep"], c["flame"] * (0.9 * down * alive))
        add(rgb, np.clip((st["mid"] - 0.75 + 0.55 * breath) / 0.2, 0, 1) * st["roof"] * st["deep"], c["velvet"] * (0.8 * down * alive))
    np.clip(rgb, 0, 1, out=rgb)
