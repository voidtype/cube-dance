"""A capital E that's had a very good night. One front post is its back and three arms stick out of it,
in glossy tangerine on black. The top arm waves hello, then the middle one jumps the gap and slaps the next
post, which nobody was expecting. It hugs that post and leaves a mint copy with its arms on backwards.

Loud parts go round four games: the two letters comb their fingers together on the clap and pull apart on the
kick, the letter falls over a quarter turn at a time, the arms are played one by one, and all four posts join
in. A breakdown leaves one sleepy E with its arms drawn in. The drop throws every arm out at once.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "04 - Hello E", "artist": "", "bpm": 128, "seconds": 370}
SWATCHES = {"tangerine": "#ff5a00", "mint": "#1dffa0", "gloss": "#fff1dc", "peel": "#b81c00"}
HEIGHTS = (1.0, 0.0, -1.0)


def setup(cube):
    at = Place(cube)
    # How far along its face each light is, from a tangerine post (0) to a mint one (1)
    front_back = np.abs(at.z) >= np.abs(at.x)
    d = np.where(front_back, np.where(at.z > 0, at.x + 1, 1 - at.x), np.where(at.x < 0, 1 - at.z, at.z + 1)) / 2
    front = at.z > 0.72
    return {"hero": Hero("stab", 250, 1800), "score": Score(fade=False), "at": at,
            "u": (2 * d - 1).astype(np.float32), "v": at.y.astype(np.float32), "front": front,
            "side": ~front & (at.z > -0.72), "tang": np.full(3, 0.3), "mint": np.full(3, 0.3),
            "wave": np.zeros(3), "turn": 0.0, "goal": 0.0, "next": 0, "gloss": 0.0, "friend": 0.0,
            "round": 0.0, "burst": 0.0, "pull": 0.0, "clap": 0.0,
            "quiet": 0.0, "loud": 0.0, "began": 0, "lands": 0, "busy": False}


def letter(u, v, arms):
    """Its back, and its three arms, as masks."""
    arm = np.zeros(len(u), bool)
    for high, long in zip(HEIGHTS, arms):
        arm |= (np.abs(v - high) < (0.24 if high else 0.19)) & ((u + 1) / 2 < long)
    return u < -0.78, arm


def render(f, rgb):
    st, c = f.state, f.colour
    h, at = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(turn=0.0, goal=0.0, friend=0.0, round=0.0, burst=0.0, quiet=0.0, loud=0.0, lands=0, busy=False)
    alive = min(1.0, 3 * f.energy)
    st["busy"] = busy = ear.drive > (0.42 if st["busy"] else 0.55)
    # The weight coming back after a rest is the drop, and it has to show at once
    st["quiet"] += beats * (not busy)
    st["loud"] = st["loud"] + beats if busy else 0.0
    drop = st["quiet"] > 8 and busy and (ear.kick or ear.beat)
    if drop or st["loud"] > 6:
        st["quiet"] = 0.0

    def ease(to, now, slow):
        return now + (to - now) * (1 - np.exp(-beats / slow))

    if drop:
        st["burst"], st["began"] = 1.0, ear.beats
        st["lands"] += 1
    # Which game is being played
    if not busy:
        game = -1
    elif not st["lands"] and s.opened < 16:
        game = 0
    else:
        game = (4, 1, 2, 3)[(ear.beats - st["began"]) // 32 % 4]
    st["burst"] *= np.exp(-beats / 3.0)
    st["pull"] = 1.0 if ear.kick else st["pull"] * np.exp(-beats / 0.35)
    st["clap"] = 1.0 if ear.snap else st["clap"] * np.exp(-beats / 0.35)
    st["friend"] = ease(float(game >= 1), st["friend"], 0.25)
    st["round"] = ease(float(game in (2, 4)), st["round"], 0.25)

    # The arms. Each chord throws out the next one, and the middle one always goes too far.
    st["wave"] *= np.exp(-beats / 0.7)
    if h.note or ear.beat and busy:
        st["wave"][st["next"] % 3] = 1.0
        st["next"] += 1
    wave = st["wave"]
    hugging = ear.beats % 2 == 1
    if game == -1:  # asleep: one arm at a time stretches and is tucked away again
        doze = 0.5 + 0.5 * np.sin(f.t / s.span * np.pi / 4 + np.array([0.0, 2.1, 4.2]))
        tucked = 1 - 0.75 * min(1.0, st["quiet"] / 14)
        tang = mint = (0.10 + 0.40 * doze + 0.3 * wave) * tucked
    elif game in (1, 4):  # combs
        reach = np.array([0.72, 1.1, 0.72]) if hugging else np.array([0.20, 0.0, 0.20])
        tang, mint = reach, reach[::-1] * (0.95 if hugging else 1.0)
    elif game == 2:  # tumbling, arms flung out as it lands
        tang = mint = 0.32 + 0.45 * wave + 0.25 * st["pull"]
    else:  # played one by one, the two letters answering each other
        tang = 0.16 + np.array([0.75, 1.0, 0.75]) * wave
        mint = 0.16 + np.array([0.75, 1.0, 0.75]) * np.roll(wave, 1)
    out = 0.6 * st["burst"]
    st["tang"] = ease(np.maximum(tang, out), st["tang"], 0.12 if busy else 0.6)
    st["mint"] = ease(np.maximum(mint, out), st["mint"], 0.12 if busy else 0.6)

    # Falling over: a quarter turn every other beat, with a thud
    if game == 2:
        if ear.beat and ear.beats % 2 == 0:
            st["goal"] += np.pi / 2
    else:
        st["goal"] = np.round(st["goal"] / (2 * np.pi)) * 2 * np.pi
    st["turn"] = ease(st["goal"], st["turn"], 0.22)
    if st["goal"] > 50 * np.pi:
        st["goal"] -= 50 * np.pi
        st["turn"] -= 50 * np.pi
    u, v = st["u"], st["v"]
    if abs(st["turn"] - 2 * np.pi * round(st["turn"] / (2 * np.pi))) > 0.01:
        cs, sn = np.float32(np.cos(st["turn"])), np.float32(np.sin(st["turn"]))
        u, v = cs * u - sn * v, sn * u + cs * v

    spine_t, arm_t = letter(u, v, st["tang"])
    spine_m, arm_m = letter(-u, v, st["mint"])
    if game == 2:  # the copy is on the sides, so the falling letter reads alone at the front
        spine_m, arm_m = spine_m & ~st["front"], arm_m & ~st["front"]
        spine_t, arm_t = spine_t & st["front"], arm_t & st["front"]
    # Where both have fingers they lie side by side, like two combs
    tooth = np.floor((u + 1) * 9 + (v > 0)).astype(int) % 2 == 0
    both = arm_t & arm_m
    arm_t, arm_m = arm_t & (~both | tooth), arm_m & (~both | ~tooth)
    arm_m &= ~(spine_t & arm_t)

    where = st["front"] + (st["side"] * 0.75 + (~st["front"] & ~st["side"]) * 0.45) * st["round"]
    if game == 1:
        where = where + st["side"] * 0.7 * (np.abs(st["v"]) > 0.7)
    beat = 0.70 + 0.35 * max(st["pull"], h.level * 0.7) if busy else (0.42 + 0.25 * h.level) * (1 - 0.35 * min(1.0, st["quiet"] / 14))
    back = 0.55 + 0.45 * st["pull"] if busy else 0.6
    t = np.maximum(spine_t * back, arm_t * (0.75 + 0.35 * st["clap"])) * beat
    # A neighbour's hand shows on top of the back it slaps
    m = np.maximum(spine_m * back * ~(arm_t & (st["u"] > 0.75)), arm_m * (0.75 + 0.35 * st["clap"])) * beat * st["friend"]
    t = t * ~(arm_m & spine_t & (st["friend"] > 0.5))
    level = alive * where
    rgb += c["tangerine"] * (t * level * 1.15)[:, None]
    rgb += c["mint"] * (m * level * 0.95)[:, None]

    # Fresh gloss: a hard white shine that slides along the letter, faster when it's loud
    st["gloss"] = (st["gloss"] + beats * (0.5 if busy else 0.12)) % 2.0
    shine = np.abs((0.5 * u + 0.8 * v + 1.3) % 2.0 - st["gloss"]) < 0.10
    rgb += c["gloss"] * (shine * (t + m) * level * 0.9)[:, None]
    # The arm just thrown has a white hand on the end
    for letters, arms, sign in ((spine_t | arm_t, st["tang"], 1), (spine_m | arm_m, st["mint"], -1)):
        if sign < 0 and st["friend"] < 0.3:
            continue
        i = int(np.argmax(wave))
        tip = (np.abs(v - HEIGHTS[i]) < 0.24) & (np.abs((sign * u + 1) / 2 - min(arms[i], 0.98)) < 0.07)
        rgb += c["gloss"] * (tip * letters * level * wave[i] * (0.5 + 0.5 * h.shine))[:, None]
    # The drop: hot peel flies up the rest of the frame and is gone
    if st["burst"] > 0.05:
        fly = np.abs(at.up - (1 - st["burst"]) * 1.3) < 0.13
        rgb += c["peel"] * (fly * st["burst"] * alive)[:, None]
    rgb *= s.light
