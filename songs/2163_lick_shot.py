"""Threading the needle. The front right post is a tall steel needle with a white eye at its top, and a
cherry-red thread, end licked to a point, comes up the left post and along the top to try for it. Every
try wobbles, lunges, misses and slips down the shank. When the song holds its breath the thread goes too, and only
the dim needle and its white eye are left. The drop is the lick shot, on the first kick: the eye flashes, bright
thread whips round the whole front within a beat, and yards more follow it round the frame. Later the thread
sews (dashes that swap over and under on each beat while both front needles stab down) or two threads
race each other. In a breakdown there's one steel glint, one shaky thread end, and the eye breathing."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "01 - Lick Shot", "artist": "", "bpm": 125, "seconds": 233}
SWATCHES = {"thread": "#f0061e", "lick": "#ff6a5c", "steel": "#2f6fb8", "eye": "#eaf6ff"}

# Up the left post, across the top, through the eye at corner 7 and on round the frame. It closes.
PATH = (3, 7, 6, 4, 5, 1, 0, 2, 3, 7, 5, 1, 3)
LAPS = len(PATH) - 1


def setup(cube):
    steps = [cube.route(a, b) for a, b in zip(PATH, PATH[1:])]
    at = Place(cube)
    return {"hero": Hero("stab"), "score": Score(), "at": at,
            "steps": [(i, (k + p).astype(np.float32)) for k, (i, p) in enumerate(steps)],
            "shank": cube.route(7, 5), "left": cube.route(3, 1),
            "pins": [cube.route(2, 0), cube.route(6, 4), cube.route(3, 1)],
            "eye": at.gaps[:, 7] * 2.6,
            # Once round the front, down from the eye and back to it
            "whip": [(i, (k + p).astype(np.float32)) for k, (i, p) in
                     enumerate(cube.route(a, b) for a, b in ((7, 5), (5, 1), (1, 3), (3, 7)))],
            "lo": 0.0, "mass": 0.0, "most": 0.38, "all": 0.0, "top": 0.45, "hush": 0.0,
            "clock": 0.0, "head": 0.0, "stab": 9.0, "side": 0, "glint": 9.0, "swap": 0, "tug": 0.0, "busy": 0.0, "low": 0.0, "since": 999.0, "shots": 0}


def weigh(f, st, beats):
    """How heavy the low end is, against the heaviest heard, and how far the song is holding its breath."""
    wave, dt = f.audio.wave, f.dt
    if wave is None or len(wave) < 32:
        return f.state["score"].drive
    mono = np.asarray(wave).mean(axis=1, dtype=np.float64)
    total = np.cumsum(mono)
    n = len(total) // 16  # average away all but the bass
    now = float(np.sqrt(np.square((total[n:] - total[:-n]) / n).mean()))
    st["lo"] += (now - st["lo"]) * (1 - np.exp(-dt / (0.05 if now > st["lo"] else 0.25)))
    st["mass"] += (st["lo"] - st["mass"]) * (1 - np.exp(-dt))
    st["most"] = max(0.38, st["mass"], st["most"] * np.exp(-dt / 300))
    loud = float(np.sqrt(np.square(mono).mean()))
    st["all"] += (loud - st["all"]) * (1 - np.exp(-dt / 0.5))
    st["top"] = max(0.45, st["all"], st["top"] * np.exp(-dt / 300))
    quiet = 1 - np.clip((st["all"] / st["top"] - 0.225) / 0.04, 0, 1) if f.energy > 0.02 else 0.0
    st["hush"] += (quiet - st["hush"]) * (1 - np.exp(-beats / 0.8))
    return st["lo"] / st["most"]


def strand(st, n, head, length, twist, dash=None):
    """A lit thread with its end at ``head``, its ply showing as slanted light and dark turns."""
    out = np.zeros(n, np.float32)
    for i, s in st["steps"]:
        d = (head - s) % LAPS
        v = np.clip((length - d) * 6, 0, 1) * np.clip(0.55 + 1.1 * np.sin(25.13 * s - twist), 0.03, 1)
        v += 1.2 * np.clip(1 - d / 0.22, 0, 1) * (d < length)
        if dash is not None:
            v = v * ((s * 4 + dash) % 2 < 1)
        out[i] = np.maximum(out[i], v)
    return out


def over(rgb, amount, tint):
    a = np.clip(amount, 0, 1)[:, None]
    rgb *= 1 - a
    rgb += a * tint


def render(f, rgb):
    st = f.state
    h, n = st["hero"], f.cube.n
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(clock=0.0, head=0.0, stab=9.0, glint=9.0, busy=0.0, tug=0.0, low=0.0, lo=0.0, hush=0.0, since=999.0, shots=0)
    weight = weigh(f, st, beats)
    st["since"] = min(999.0, st["since"] + beats)
    # The shot: the weight lands after at least a bar without it
    shot = st["since"] > 8 and (s.drop or weight > 0.70 and st["low"] > 3)
    if weight < 0.35:
        st["low"] += beats
    elif weight > 0.70:
        st["low"] = 0.0
    if shot:
        st["since"], st["shots"], st["hush"], st["busy"] = 0.0, st["shots"] + 1, 0.0, 1.0
    since, hush = st["since"], st["hush"] if st["since"] > 8 else 0.0
    beat_on = s.drive > 0.45 or weight > 0.6 or since < 8
    st["busy"] += (float(beat_on) - st["busy"]) * (1 - np.exp(-beats / (0.3 if beat_on else 1.5)))
    busy = st["busy"]
    red, lick, steel, white = (f.colour[k] for k in ("thread", "lick", "steel", "eye"))
    st["clock"] += beats * (0.35 + 0.65 * busy)
    st["stab"] += beats
    st["glint"] += beats
    if ear.beat:
        st["stab"], st["swap"], st["side"], st["tug"] = 0.0, st["swap"] + 1, 1 - st["side"], 1.0
    if ear.snap and st["glint"] > 0.9:
        st["glint"] = 0.0
    st["tug"] *= np.exp(-beats / 0.35)
    through = st["shots"] > 0 and (busy > 0.5 or since < 8)
    act = (int(since // 32) + st["shots"] - 1) % 3 if through else -1
    if since < 14:
        act = 0

    # Needles: the big one always there, the rest stood in the cloth while the beat plays
    fade = np.exp(-s.calm / 40)
    i, p = st["shank"]
    rgb[i] += ((0.18 + 0.62 * busy + 0.22 * fade * (1 - busy)) * (1 - 0.35 * hush) * np.clip((1.02 - p) * 5, 0.25, 1))[:, None] * steel
    glint = np.clip(1 - np.abs(p - st["glint"] * 1.3) / 0.12, 0, 1)
    rgb[i] += (glint * (0.35 + 0.65 * busy) * (1 - hush))[:, None] * white
    for i, p in st["pins"]:
        rgb[i] += (busy * (0.08 + 0.55 * st["tug"] * (p > 0.4)) * np.ones(len(p)))[:, None] * steel

    if act == 1:                       # sewing: dashes swap on the beat, the front needles stab in turn
        thread = strand(st, n, st["swap"] * 0.25, LAPS, 0.0, dash=st["swap"])
        over(rgb, thread, red)
        i, p = st["shank"] if st["side"] else st["left"]
        down = np.clip(st["stab"] / 0.3, 0, 1)
        lit = (p < down) * np.exp(-st["stab"] / 0.9)
        rgb[i] = rgb[i] * (1 - lit[:, None]) + lit[:, None] * white
    elif act >= 0:                     # through the eye, and yards of it after
        if shot:
            st["head"] = 0.95
        st["head"] += beats * (0.75 + 1.6 * st["tug"] * (since > 2) + 1.2 * np.exp(-since))
        long = 1.6 + min(4.4, 0.6 * since)
        if act == 2:
            long = 2.8
            over(rgb, strand(st, n, st["head"] + LAPS / 2, long, st["clock"] * 8), lick * 0.9)
        over(rgb, strand(st, n, st["head"], long, st["clock"] * 8), red)
    else:                              # another try: creep, wobble, lunge, just miss, slip
        turn = (st["clock"] / 8) % 1.0
        creep = -0.55 + 1.15 * np.clip(turn / 0.6, 0, 1) ** 0.8
        lunge = 0.33 * np.clip((turn - 0.62) / 0.05, 0, 1)
        back = 1.4 * np.clip((turn - 0.84) / 0.16, 0, 1) ** 2
        shake = (0.05 + 0.05 * h.level) * np.sin(st["clock"] * 5.1) + 0.05 * st["tug"] * busy
        st["head"] = head = creep + lunge - back + shake
        thread = strand(st, n, head, 0.9 + 1.7 * busy + 0.9 * fade * (1 - busy), st["clock"] * 5)
        over(rgb, thread * (0.45 + 0.55 * max(busy, h.level)) * (1 - hush), red)
        slip = np.clip((turn - 0.66) / 0.1, 0, 1) * np.clip((0.95 - turn) / 0.1, 0, 1)
        i, p = st["shank"]
        miss = (np.abs(p - 0.18 - 0.35 * slip) < 0.13) * slip * (1 - hush)
        rgb[i] = rgb[i] * (1 - miss[:, None]) + miss[:, None] * lick

    if since < 10:  # the whip: once round the front in under a beat, solid at first and then twisting
        head, stay = 4.3 * since / 0.9, np.clip((10 - since) / 5, 0, 1)
        solid = max(0.0, 1 - since / 5)
        for i, p in st["whip"]:
            ply = np.clip(0.55 + 1.1 * np.sin(25.13 * p - st["clock"] * 8), 0.05, 1)
            v = np.clip((head - p) * 8, 0, 1) * np.maximum(solid, ply) * stay * (0.75 + 0.25 * st["tug"])
            tip = np.clip(1.2 - np.abs(p - head) / 0.3, 0, 1)
            rgb[i] = rgb[i] * (1 - np.maximum(v, tip))[:, None] + v[:, None] * red + tip[:, None] * lick

    # The eye: a hard white ring round a dark slot. It flares with the stabs, and bursts on the shot.
    r = st["eye"]
    ring = np.clip(1.6 - np.abs(r - 0.40) / 0.06, 0, 1)
    if act != 1:
        rgb[(r < 0.31) & (np.abs(f.state["at"].x - 0.86) < 0.09)] *= 0.1
    over(rgb, ring * max(0.4 + 0.6 * max(h.level, 1.0 if since < 4 else 0.0), 0.8 * hush), white)
    if since < 1.5:  # the flash
        over(rgb, np.clip((0.62 - r) * 12, 0, 1) * (1 - since / 1.5), white)
    if since < 5:
        for lag in (0.0, 0.9):
            go = since - lag
            if go > 0:
                over(rgb, np.clip(1.4 - np.abs(r - 0.4 - 1.0 * go) / 0.16, 0, 1) * np.exp(-go / 2.5), white)
    rgb *= s.light
