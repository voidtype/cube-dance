"""The opera chandelier. One tight ring of icy violet crystal hangs on the four posts, winched up a notch to every beat
under two short crimson drapes at the top corners. The rest of the stage is black. Every string stab makes its glass
leap and drip. Whenever the music holds its breath, the ropes are cut: the ring drops through the silence, and as the
sound crashes back the posts and roof are black and only the floor flashes. Then single shards are thrown up the posts,
each at its own speed, and fall back. A sudden jump in the bass cuts the ropes as well. The next ring swings like a bell,
then two pass each other on one rope, then one spins with its light racing round the posts. When the strings are left
alone, the wreck glimmers on the floor and the drapes slowly close.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Phantom Pt II", "artist": "Jus\u2020ice", "bpm": 116.99, "seconds": 200}
SWATCHES = {"crystal": "#cfc4ff", "violet": "#6a3cff", "velvet": "#c4001c", "flash": "#efeaff", "candle": "#ffa21c"}
KNOBS = {"crystal": Knob(1.0, 0.3, 1.4)}
PADS = {"cut": Pad("fire", "crystal"), "velvet": Pad("hold", "velvet")}
FLOOR, ROOF, HALF = -0.86, 0.46, 0.20     # where the ring lies, the top of its climb, half its height


def setup(cube):
    g = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (g.x, g.y, g.z))
    ax, az = np.abs(x), np.abs(z)
    column = (ax > 0.7) & (az > 0.7)
    lanes = len(cube.runs)
    return {
        "hero": Hero("stab", 350, 2000), "score": Score(fade=False), "x": x, "y": y, "z": z, "ax": ax,
        "column": column.astype(np.float32), "floor": (y < -0.7).astype(np.float32), "mid": np.minimum(ax, az),
        "deep": np.where(z > 0, 1.0, 0.5).astype(np.float32), "ends": (az > 0.7).astype(np.float32),
        "around": g.around.astype(np.float32), "quarter": g.quarter,
        "bead": ((y + 1) * 9.0 % 1.0 < 0.5).astype(np.float32),        # crystals are cut, not smooth
        "speed": (0.55 + 0.75 * cube.rng.random(lanes))[g.run].astype(np.float32),   # each strip throws its own shards
        "late": (cube.rng.random(lanes) * 1.6)[g.run].astype(np.float32),
        "high": FLOOR, "leap": 0.0, "smash": 0.0, "k": 99.0, "fell": -1.0, "from": FLOOR, "tilt": 0.0, "crack": 0.0,
        "jolt": 0.0, "act": 0, "falls": 0, "still": 0.0, "beat": 0, "clock": 0.0, "calm": 0.0, "down": 0.0, "spin": 0.0,
        "fast": np.zeros(3), "slow": np.zeros(3), "full": 0.2, "heard": 0.0, "shut": 0.0,
    }


def add(rgb, mask, colour):
    rgb += mask[:, None].astype(np.float32) * colour


def listen(f, st, s):
    """The level of everything, the bottom and the top. Says 'gap' while the music holds its breath,
    'back' as it returns, 'jump' when the bottom or the top end suddenly gets much bigger."""
    dt, wave = f.dt, f.audio.wave
    if wave is None or len(wave) < 32:
        return "back" if s.drop else ""
    w = np.asarray(wave).mean(axis=1, dtype=np.float64)
    total, n = np.cumsum(w), max(1, len(w) // 16)
    now = np.array([np.sqrt(np.mean(np.square(v))) for v in (w, (total[n:] - total[:-n]) / n, np.diff(w))])
    st["fast"] += (now - st["fast"]) * (1 - np.exp(-dt / 0.45))
    st["slow"] += (now - st["slow"]) * (1 - np.exp(-dt / 5))
    st["full"] = max(st["slow"][0], st["full"] * np.exp(-dt / 400), 0.1)
    st["heard"] += dt
    if now[0] < 0.22 * st["slow"][0] and st["slow"][0] > 0.05:
        st["still"] += dt
        return "gap" if 0.09 < st["still"] < 2 else ""
    was, st["still"] = st["still"], 0.0
    if was > 0.12:
        return "back" if was < 2 else ""
    rise = st["fast"] / (st["slow"] + 1e-3)
    return "jump" if st["heard"] > 4 and st["fast"][1] > 0.08 and (rise[1] > 1.32 or rise[2] > 1.7) else ""


def ring(rgb, st, c, height, tilt, leap, shine, power):
    """One tight hoop of crystal: a bright band with violet edges, and drops shaken off below it."""
    off = st["y"] - height - tilt
    near = np.abs(off)
    part = power * st["deep"] * shine
    add(rgb, (near < HALF) * part, c["violet"] * 0.9)
    add(rgb, (near < HALF * 0.62) * part, c["crystal"] * (0.55 + 0.45 * leap))
    drip = (off < -HALF) * (off > -HALF - 0.12 - 0.45 * leap) * st["bead"] * st["column"]
    add(rgb, drip * part, c["crystal"] * 0.8)


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        st["fast"][:] = st["slow"][:] = 0
        st.update(high=FLOOR, k=99.0, smash=0.0, fell=-1.0, falls=0, calm=0.0, still=0.0, heard=0.0, beat=0)
    news = listen(f, st, s)

    # --- loud, or left alone with the strings
    st["calm"] = st["calm"] + beats if st["fast"][0] < 0.74 * st["full"] else max(0.0, min(st["calm"], 10) - 3 * beats)
    st["down"] += ((st["calm"] > 6) - st["down"]) * (1 - np.exp(-beats / 1.5))
    down, alive = st["down"], 0.15 + 0.85 * min(1.0, 3 * f.energy)
    glow = alive * f.knob["crystal"]

    # --- the hits
    if h.note:
        st["leap"] = 1.0
    if ear.beat or ear.kick:
        st["jolt"] = 1.0
    if ear.snap:
        st["crack"] = 1.0
    st["leap"] *= np.exp(-beats / 0.55)
    st["jolt"] *= np.exp(-beats / 0.35)
    st["crack"] *= np.exp(-beats / 0.6)
    leap = max(st["leap"], 0.4 * h.level)
    st["clock"] = 0.0 if ear.beat else min(1.0, st["clock"] + beats)
    st["beat"] += ear.beat

    # --- cut the ropes: in a held breath, or on a jump if it has hung there long enough
    st["k"] = min(99.0, st["k"] + beats)
    up = st["fell"] < 0 and st["k"] > 7
    landed = False
    if up and (news == "gap" or news == "jump" and st["k"] > 24 and down < 0.5 or s.drop or f.pad["cut"].pressed):
        st["fell"], st["from"] = 0.0, st["high"]
    if st["fell"] >= 0:
        st["fell"] += beats
        st["high"] = st["from"] + (FLOOR - st["from"]) * min(1.0, st["fell"] / 0.4) ** 2
        landed = news != "gap" and st["fell"] > 0.4
    if landed:
        st["falls"] += 1
        st.update(fell=-1.0, k=0.0, smash=1.0, high=FLOOR, act=st["falls"] % 4, beat=0)
    k = st["k"]
    st["smash"] *= np.exp(-beats / 1.6)

    # --- the winch: up a notch to a beat, and if nobody cuts it, slowly down and up again
    if st["fell"] < 0:
        step = max(0, st["beat"] - 2) / 11 if k < 90 else max(0, st["beat"]) / 11
        way = step if step < 1 else 0.6 + 0.4 * abs((step - 1) % 2 - 1)
        goal = FLOOR + (ROOF - FLOOR) * way * (1 - down)
        st["high"] += (goal - st["high"]) * (1 - np.exp(-beats / (0.12 if down < 0.5 else 2)))
    climb = float(np.clip((st["high"] - FLOOR) / (ROOF - FLOOR), 0, 1))
    falling = st["fell"] >= 0
    hush = 0.0 if falling or k < 3 else 1.0                  # in the fall and the flash, everything else is black

    # --- two short crimson drapes at the top corners: the snare draws them back, and they close when it's quiet
    long = 0.30 + 0.12 * np.sin(2 * np.pi * (st["beat"] + st["clock"]) / 8) - 0.16 * st["crack"] + 0.12 * down
    st["shut"] += (hush - st["shut"]) * (1 - np.exp(-beats / (0.02 if hush < 0.5 else 1.0)))
    fall = (0.72 - st["y"]) < long * 1.25 * (0.55 + 0.45 * np.clip((st["ax"] - 0.7) / 0.28, 0, 1))
    drape = (st["y"] > -0.3) * st["ends"] * np.where(st["y"] > 0.7, st["ax"] > 0.98 - 1.3 * long, fall)
    add(rgb, drape * st["deep"], c["velvet"] * ((0.60 + 0.25 * st["jolt"]) * st["shut"] * alive))
    if f.pad["velvet"].held:
        add(rgb, st["ends"] * (st["y"] > 0.7), c["velvet"] * 0.8)

    # --- the ring, and what this one does
    act = st["act"]
    tilt = 0.04 * climb * np.sin(f.t * 41 + st["quarter"] * 2.4) * st["jolt"]
    shine = 1.0
    if not falling and climb > 0.1:
        if act == 1:                                         # a bell on a long rope
            st["tilt"] += ((1 if st["beat"] % 4 < 2 else -1) - st["tilt"]) * (1 - np.exp(-beats / 0.5))
            tilt = tilt + 0.30 * st["tilt"] * st["x"] * min(1.0, 3 * climb)
        elif act == 3:                                       # it spins, and its light races round the posts
            st["spin"] = (st["spin"] + beats) % 4
            ahead = np.abs((st["quarter"] - st["spin"] + 2) % 4 - 2)
            shine = 0.35 + 0.9 * np.clip(1.4 - ahead, 0, 1)
            tilt = tilt + 0.18 * np.sin(2 * np.pi * (st["around"] - st["spin"] / 4))
    power = glow * (1 - 0.5 * down) * (1.0 if falling or down > 0.5 or k > 90 else max(down, float(np.clip(climb / 0.15 - 0.2, 0, 1))))
    before = rgb.copy() if climb > 0.7 else None             # the ring passes in front of the velvet
    ring(rgb, st, c, st["high"], tilt, leap, shine, power)
    if before is not None:
        rgb -= before * ((np.abs(st["y"] - st["high"] - tilt) < HALF)[:, None])
    if act == 2 and not falling and k > 3 and down < 0.5:    # its twin comes down on the same rope as it goes up
        ring(rgb, st, c, FLOOR + ROOF - st["high"], -tilt, 1 - leap, 0.8 * float(np.clip((1 - climb) / 0.15 - 0.2, 0, 1)), power)

    # --- the smash: only the floor, then shards thrown up black posts, each on its own
    if k < 12:
        add(rgb, st["floor"] * (st["mid"] < 0.35 + 0.65 * min(1.0, k * 5)), c["flash"] * float(st["smash"]))
        for wave in (0.0, 2.0, 4.0):
            t = k - wave - st["late"]
            top = FLOOR + 0.62 * st["speed"] * t * (4.6 - t)
            size = 0.13 + 0.05 * wave / 4
            shard = (t > 0) * (np.abs(st["y"] - top) < size) * st["column"]
            add(rgb, shard, c["crystal"] * (1.0 - 0.15 * wave / 2))
            add(rgb, (t > 0) * (t < 2.3) * (st["y"] < top - size) * (st["y"] > top - size - 0.25) * st["column"], c["violet"] * 0.6)

    # --- left alone: the wreck glimmers, and a last few candles gutter on the front posts
    if down > 0.05:
        breath = 0.25 + 0.75 * h.level
        tall = 0.20 + 0.75 * breath * (0.6 + 0.4 * np.sin((st["beat"] + st["clock"]) * np.pi / 4 + st["quarter"] * np.pi / 2))
        rise = st["y"] - FLOOR
        add(rgb, (rise < tall) * (rise > 0.1) * st["column"] * st["deep"] * st["bead"], c["crystal"] * (0.7 * down * alive))
        add(rgb, (np.abs(rise - tall) < 0.06) * st["column"] * st["deep"], c["candle"] * (0.9 * down * alive))
    np.clip(rgb, 0, 1, out=rgb)
