"""A puppy and a tennis ball. The lime ball leaps from corner to corner of the front and splats on every beat.

A caramel streak tears after it, can't stop, skids past and scrambles back. Its red tail wags along the top with the
growl of the bass, and every snare is a bark, a warm white ring bursting out of wherever the dog is. When the music
holds its breath the puppy crouches: everything goes dark, the ball waits in one corner and the tail stops dead. Then it
shakes itself, and a wheel of fat blue drops flies round the whole front, fast one way and back. After that come a tug
of war across the front and the zoomies with two balls, and then it gets wet again.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "3895038_Puppy_Original_Mix", "artist": "", "bpm": 128.0, "seconds": 260}
SWATCHES = {"ball": "#c4ff08", "fur": "#ff7a1c", "water": "#1c8cff", "spray": "#d8f2ff", "bark": "#ffe6c4", "collar": "#ff1430",
            "lawn": "#0c7a30"}


def setup(cube):
    x, y, z = np.asarray(cube.xyz, np.float32).T / 1.3
    # Round the front as you face it: top middle 0, right post 2, floor 4, left post 6. A corner is an odd number
    ring = np.where(np.abs(x) > np.abs(y), np.where(x > 0, 2 - y, 6 + y), np.where(y > 0, x, 4 - x)) % 8
    front = z > 0.75
    xyz = np.asarray(cube.xyz, np.float32)
    corners = np.array([(1.3, 1.3, 1.3), (1.3, -1.3, 1.3), (-1.3, -1.3, 1.3), (-1.3, 1.3, 1.3)], np.float32)
    middle = np.abs(z) < 0.75
    return {"hero": Hero("bass", 50, 280), "score": Score(fade=False), "at": Place(cube), "away": np.linalg.norm(xyz[None] - corners[:, None], axis=2),
            "x": x, "y": y, "z": z, "ring": ring.astype(np.float32), "front": front,
            "weight": np.where(front, 1.0, 0.45).astype(np.float32),
            "near": np.where(front, 1.0, np.where(middle, 0.4, 0.0)).astype(np.float32),
            
            "top": (y > 0.75) & (z > 0.75), "floor": y < -0.75,
            "from": 7.0, "to": 7.0, "hop": 1.0, "hops": 0, "dog": 5.0, "speed": 0.0, "splats": [], "barks": [], "clock": 0.0, "wait": 0.0, "rope": 0.0, "pull": 0.0, "wag": 0.0,
            "fast": 0.0, "slow": 0.0, "heard": 0.0, "wet": 999.0, "soaks": 0, "peak": 0.0, "deep": 0.0, "deeps": 0.0, "most": 0.0,
            "hiss": 0.0, "hisses": 0.0, "crouch": 0.0, "from_dog": 0.0}


def corner(p):
    """The front corner nearest a place on the ring: 0 top right, then clockwise."""
    return int(np.floor(p / 2)) % 4


def part(v):
    """What's left after the whole number. Quicker than % on this many lights."""
    return v - np.floor(v)


def apart(ring, p):
    """How far round the ring from p, -4 to 4."""
    g = ring - p % 8
    return g - 8 * np.rint(g / 8)


def over(rgb, light, tone, cover=0.85):
    """Lay a colour on top of what's there, only where there is any."""
    i = np.flatnonzero(light > 0.01)
    if len(i):
        m = light[i].astype(np.float32)[:, None]
        rgb[i] = rgb[i] * (1 - cover * np.minimum(m, 1)) + m * tone


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, min(0.5, f.dt / s.span)
    if f.discontinuity:
        st["splats"].clear(), st["barks"].clear()
    alive = min(1.0, 3 * f.energy)
    live = max(s.drive, 0.5 * min(1.0, 1.4 * ear.rumble))
    # Soaked: the moment the music jumps well above the last bars. Crouched: the bass is cut, or a long hiss swells up
    wave = f.audio.wave
    if wave is not None and len(wave) >= 128:
        w = np.asarray(wave).mean(axis=1)
        spec = np.abs(np.fft.rfft(w * np.hanning(len(w)))) / len(w) * 2
        loud, deep = float(np.sqrt(np.square(w).mean())), float(np.sqrt(np.square(spec[1:6]).sum()))
        hiss = float(np.sqrt(np.square(spec[40:92]).sum()))
    else:
        loud, deep, hiss = 0.3 * f.energy, 0.2 * ear.rumble, 0.05
    if f.discontinuity:
        st.update(fast=loud, slow=loud, deep=deep, deeps=deep, hiss=hiss, hisses=hiss, heard=0.0, wet=999.0, crouch=0.0)
    st["heard"] += beats
    st["wet"] += beats
    for name, now, lag in (("fast", loud, 0.25), ("slow", loud, 1.5 if st["heard"] < 8 else 4.0), ("deep", deep, 0.4), ("deeps", st["deep"], 16.0),
                           ("hiss", hiss, 0.8), ("hisses", hiss, 20.0)):
        st[name] += (now - st[name]) * (1 - np.exp(-beats / lag))
    fade = np.exp(-beats / 900)
    st["peak"] = max(st["peak"] * fade, st["peak"] + (st["fast"] - st["peak"]) * (1 - np.exp(-beats / 6)))
    st["most"] = max(st["most"] * fade, st["deeps"])
    low = st["heard"] > 40 and st["wet"] > 16 and (
        st["wet"] > 40 and st["hiss"] > 1.75 * st["hisses"] or st["deep"] < 0.12 * st["deeps"] and st["deeps"] > 0.3 * st["most"])
    st["crouch"] += (float(low) - st["crouch"]) * (1 - np.exp(-beats / (0.35 if low else 0.12)))
    if st["heard"] > 62 and st["wet"] > 40 and st["fast"] > 1.55 * st["slow"] and st["fast"] > st["peak"]:
        st["wet"] = st["crouch"] = 0.0
        st["soaks"] += 1
        st["clock"] = 0.0
        st["from_dog"] = float(st["dog"] % 8)
    crouch = st["crouch"]
    wet_for = st["wet"]
    # It shakes for eight bars, then come tug of war, zoomies, another shake, and a short game of fetch
    scene = -1 if not st["soaks"] or live < 0.5 and wet_for > 16 else (3, 1, 2, 3, 1, 2, 0)[int(wet_for // 32) % 7]
    st["clock"] += beats
    st["wait"] += beats
    ring, weight = st["ring"], st["weight"]

    # --- the ball leaps on each beat, usually on to the next corner, sometimes right back
    st["hop"] += beats
    if (ear.beat or st["wait"] > 2.2) and st["wait"] > 0.6 and crouch < 0.4:  # crouched, it stares at a ball that won't move
        st["wait"] = 0.0
        st["splats"] = st["splats"][-2:] + [[0.0, corner(st["to"])]]
        st["hops"] += 1
        n = st["hops"] % 8
        st["from"], st["hop"] = st["to"], 0.0
        st["to"] += (2, 2, -2, 2, 4, -2, 2, -4)[n]
    k = min(1.0, st["hop"] / 0.92)
    ball = st["from"] + (st["to"] - st["from"]) * k * k * (3 - 2 * k)
    rush = abs(st["to"] - st["from"]) * k * (1 - k)

    # --- the dog is on a spring: too quick, too late, too far
    turns = max(1, int(np.ceil(beats / 0.05)))
    for _ in range(turns):
        b = beats / turns
        st["speed"] += (10.0 * (ball - st["dog"]) - 1.6 * st["speed"]) * b
        st["dog"] += st["speed"] * b
    dog, speed = st["dog"], st["speed"]

    # --- the lawn, only while things are quiet
    over(rgb, (st["floor"] & st["front"]) * (0.30 * (1 - 0.8 * s.storm) * alive * (scene < 0)), c["lawn"])

    # --- splats and barks: rings that burst out from where they happened
    if ear.snap and live > 0.35 and (not st["barks"] or st["barks"][-1][0] > 0.45):
        st["barks"] = st["barks"][-1:] + [[0.0, corner(dog)]]
    for burst, tone, fast, size, power in ((st["splats"], c["ball"], 2.4, 0.20, 0.8), (st["barks"], c["bark"], 3.4, 0.16, 0.8)):
        for one in burst:
            one[0] += beats
            if one[0] < 0.95:
                away = st["away"][one[1]]
                shell = np.clip((size - np.abs(away - 0.2 - fast * one[0])) / 0.04, 0, 1) * st["front"]
                over(rgb, shell * weight * (1 - one[0] / 0.95) * power * alive * (0.4 + 0.6 * live), tone, 0.5)

    # --- soaking wet: drops fly off in a wheel that turns one way and back
    if scene == 3:
        # Thrown out of its coat both ways round the front at once, then the whole wheel swings to and fro
        reach = 0.6 + 7.0 * wet_for
        swing = 0.55 * np.sin(TAU * st["clock"] / 2) * (1 + 0.4 * ear.thump)
        cell = part(ring + float(swing) + 0.25 * (st["soaks"] % 2) + (0.5 - 0.5 * st["z"]))
        burst = float(np.exp(-max(0.0, wet_for - 6) / 3))
        long = 0.19 + 0.17 * burst + 0.10 * ear.thump
        drop = np.clip((long - np.abs(cell - 0.5)) / 0.04, 0, 1) * (np.abs(apart(ring, st["from_dog"])) < reach)
        wet = drop * np.where(st["front"], 1.0, np.where(st["z"] < -0.75, 0.5, 0.35 * burst)) * alive * (0.75 + 0.25 * max(live, burst))
        over(rgb, wet, c["water"], 0.8)
        over(rgb, wet * st["front"] * np.clip(1 - np.abs(cell - 0.5) / 0.10, 0, 1), c["spray"], 0.7)

    # --- tug of war: the front is the rope, and each hit wins it some ground
    if scene == 1:
        st["pull"] += (0.9 if ear.kick else 0) - (1.0 if ear.snap else 0) - 2.5 * st["pull"] * beats
        st["rope"] += (np.clip(st["pull"], -0.8, 0.8) - st["rope"]) * (1 - np.exp(-beats / 0.12))
        edge = st["rope"]
        hold = st["front"] * (np.abs(st["x"] * 2.5 + st["y"] * 0.8 - 3 * edge) % 1.0 < 0.55) * (0.6 + 0.4 * ear.thump) * alive * live
        left = st["x"] < edge
        over(rgb, hold * left * 0.8, c["ball"])
        over(rgb, hold * ~left * 0.8, c["fur"])
        knot = np.clip((0.16 - np.abs(st["x"] - edge)) / 0.03, 0, 1) * weight * alive
        over(rgb, knot, c["collar"])

    # --- the tail wags along the top as the bass growls
    st["wag"] += beats * (0.5 + 0.5 * h.pitch) * (1 - crouch)
    tail = 0.62 * np.sin(TAU * st["wag"])
    wag = np.clip((0.12 + 0.34 * h.level - np.abs(st["x"] - tail)) / 0.04, 0, 1) * st["top"]
    wag *= max(h.level, 0.25) * alive * (0.45 + 0.55 * live)
    over(rgb, wag, c["collar"])

    # --- the dog, then the ball on top. In the zoomies there are two of each, and they go right through the cube
    zoom = scene == 2
    seen = weight if zoom else st["near"]
    if crouch > 0.02:  # only the ball is worth looking at
        rgb *= 1 - 0.92 * crouch
    power = alive * (0.65 + 0.35 * live) * (0.75 if scene == 3 else 1.0)
    for extra in (0.0, 4.0) if zoom else (0.0,):
        g = apart(ring, dog + extra)
        behind = -g * (1 if speed >= 0 else -1)
        body = np.clip((0.36 - np.abs(g)) / 0.04, 0, 1)
        streak = ((behind > 0) & (behind < 0.36 + min(0.9, 0.12 * abs(speed)))) * 0.6
        over(rgb, np.maximum(body, streak) * seen * power * (1 - 0.8 * crouch), c["fur"])
        g = np.abs(apart(ring, ball + extra))
        over(rgb, np.clip((0.28 + 0.25 * rush - g) / 0.04, 0, 1) * seen * power, c["ball"], 0.95)
