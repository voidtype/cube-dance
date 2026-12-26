"""The only way to stare at the sun is to cover it. A hard black disc sits dead centre in the front of the cube and
blots out the middle of every edge; from behind it pale platinum streamers lean out over the corners and sway,
reaching further with the voice. Now and then an ice-green comet slides in, tail pointing the wrong way, goes
behind the disc and doesn't come out.

When the bass comes in the disc starts to slip and a thin hot limb shows. The drop is the hoop: scorched apricot
blows off all round the disc and swells away down the side rails, one for every kick, with snow-white grit from
the snares. From then on the disc is knocked about and the sun glares round whichever side it leaves open: a
crescent that jumps, two discs parting like doors, a crown of spinning streamers.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "01. Saint Lane - staring at the sun", "artist": "", "bpm": 173.98, "seconds": 151}
SWATCHES = {"platinum": "#e9e2d0", "apricot": "#ff7d2a", "ember": "#c41c08", "ice": "#4dffb8", "snow": "#ffffff",
            "gold": "#ffd9a0"}
TAU = 2 * np.pi


def setup(cube):
    g = Place(cube)
    angle = np.arctan2(g.y, g.x).astype(np.float32)
    out = np.hypot(g.x, g.y).astype(np.float32)
    deep = ((1 - g.z) / 2).astype(np.float32)  # 0 at the crowd, 1 at the back
    return {"hero": Hero("voice"), "score": Score(), "at": g, "angle": angle, "far": out + 0.9 * deep, "deep": deep,
            "face": (deep < 0.14).astype(np.float32), "grain": g.grain,
            "from": np.sqrt(g.x**2 + g.y**2 + (g.z - 1) ** 2).astype(np.float32),
            "boil": (0.5 + 0.5 * np.sin(11 * g.x + 2) * np.sin(13 * g.y + 1)).astype(np.float32),
            "sway": 0.0, "voice": 0.0, "low": 0.0, "all": 1e-3, "low2": 0.0, "all2": 1e-3, "hot": False, "cool": 9.0,
            "glare": 0.0, "warm": 0.0, "count": 0, "burst": 99.0, "hoops": [], "grit": 0.0, "salt": 0.0, "aim": 0.8,
            "disc": np.zeros(2), "push": 0.0, "comet": 99.0, "path": 0, "struck": 9.0}


def paint(rgb, colour, mask):
    rgb += np.multiply.outer(np.asarray(mask, np.float32), colour)


def weigh(f, st, dt):
    """How much of the sound is deep bass, quickly and slowly. It doesn't depend on the volume."""
    wave = f.audio.wave
    if wave is not None and len(wave) > 60:
        mono = np.asarray(wave).mean(axis=1)
        total = np.cumsum(mono)
        low = float(np.sqrt(np.mean(np.square((total[30:] - total[:-30]) / 30))))
        loud = float(np.sqrt(np.mean(np.square(mono))))
    else:
        low, loud = 0.5 * float(f.audio.bass), float(f.audio.level)
    for a, b, slow in (("low", "all", 0.08), ("low2", "all2", 0.9)):
        k = 1 - np.exp(-dt / slow)
        st[a] = float(st[a] + (low - st[a]) * k)
        st[b] = float(st[b] + (loud - st[b]) * k)
    return st["low"] / max(st["all"], 1e-3), st["low2"] / max(st["all2"], 1e-3)


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    g, h, angle, far, face = st["at"], st["hero"], st["angle"], st["far"], st["face"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["hoops"].clear()
        st.update(hot=False, cool=9.0, burst=99.0, count=0, comet=99.0)
    alive = float(min(1.0, 3 * f.energy))
    quick, steady = weigh(f, st, dt)

    # --- how much sun ----------------------------------------------------------------------
    blow = s.drop
    st["struck"] = 0.0 if ear.kick else st["struck"] + dt
    st["cool"] = 0.0 if st["hot"] else st["cool"] + beats
    if not st["hot"] and quick > 0.58 and st["low"] > 0.05 and (st["struck"] < 0.3 or steady > 0.5):
        blow = blow or st["cool"] > 3
        st["hot"] = True
    elif st["hot"] and steady < 0.36:
        st["hot"] = False
    if blow:
        st["burst"], st["count"] = 0.0, 0
    st["burst"] += beats
    st["glare"] = glare = float(st["glare"] + (st["hot"] - st["glare"]) * (1 - np.exp(-beats / (0.15 if st["hot"] else 0.8))))
    warm = float(np.clip((steady - 0.16) / 0.16, 0, 1))
    st["warm"] = warm = float(st["warm"] + (warm - st["warm"]) * (1 - np.exp(-beats / 0.7)))
    st["voice"] = voice = float(st["voice"] + (h.level - st["voice"]) * (1 - np.exp(-beats / 0.35)))
    st["push"] = push = float(st["push"] * np.exp(-beats / 0.9))
    st["grit"] = float(st["grit"] * np.exp(-beats / 0.55))
    st["sway"] = sway = float(st["sway"] + beats * (0.06 + 0.10 * warm + 0.16 * glare))
    if ear.beat:
        st["count"] += 1
        if st["count"] % 8 == 4 and glare < 0.5:
            st["comet"], st["path"] = 0.0, st["path"] + 1
    scene = st["count"] // 32 % 4
    if (ear.kick or blow) and (glare > 0.5 or warm > 0.6):
        st["hoops"] = st["hoops"][-3:] + [[0.75, 1.0 if st["hot"] or blow else 0.55]]
        st["push"] = push = 1.0
        if st["hot"]:
            st["aim"] += TAU * 0.382 if scene == 3 else TAU / 4
    if ear.snap or blow:
        st["grit"], st["salt"] = 1.0, (st["salt"] + 0.618) % 1.0

    # --- the disc, and what it leaves uncovered ----------------------------------------------
    slip = 0.0 if s.togo < 3 else 0.12 * warm * (1 - glare) + glare * (0.46 + 0.14 * push)
    if scene == 2:
        slip *= 0.25
    want = slip * np.array([np.cos(st["aim"]), np.sin(st["aim"])])
    st["disc"] += (want - st["disc"]) * (1 - np.exp(-beats / (0.16 if glare > 0.5 else 1.5)))
    dx, dy = (float(v) for v in st["disc"])
    if scene == 1 and glare > 0.5:  # two discs, parting like doors
        apart = 0.62 + 0.30 * push
        turn = st["count"] // 8 % 2
        a, b = (g.x, g.y) if turn else (g.y, g.x)
        gap = np.hypot(np.abs(a) - apart, b * 0.75) - 0.62
    else:
        gap = np.hypot(g.x - dx, g.y - dy) - (0.99 + 0.08 * max(warm, glare))
    clear = np.clip(gap * 22, 0, 1) * face  # a hard edge
    behind = 1 - face

    # platinum streamers: long thin rays that lean and sway
    lean = angle + 0.35 * np.sin(sway * 1.7) * (far - 1)
    ray = np.sin(5 * lean + 2.0 * sway) + 0.8 * np.sin(8 * lean - 3.1 * sway + 1) + 0.6 * np.sin(13 * lean + 1.3 * sway)
    if scene == 2 and glare > 0.5:  # the crown spins
        ray = 2.2 * np.sin(6 * angle + 9 * sway)
    long = 0.42 + 0.75 * voice + 0.5 * warm
    reach = np.clip((1.05 + long * (0.6 + 0.3 * ray) - far) * 5, 0, 1)
    ray = np.clip((ray - 0.15) * 1.6, 0, 1) * reach * (clear + behind)
    paint(rgb, c["platinum"], ray * (alive * (0.42 + 0.45 * voice + 0.15 * warm) * (1 - 0.8 * glare * (scene != 2))))

    # the limb: a thin hot line at the edge of the disc, and the glare past it
    rim = np.clip(1 - np.abs(gap - 0.045) / 0.05, 0, 1) * face
    paint(rgb, c["gold"], rim * (alive * (0.25 + 0.65 * warm * (1 - 0.6 * glare))))
    if glare > 0.02:
        near = np.clip(1.15 - 0.9 * gap, 0.25, 1) * clear
        sun = near * (0.62 + 0.38 * st["boil"]) * (0.60 + 0.25 * push)
        if scene == 2:
            sun = sun * np.clip(np.sin(6 * angle + 9 * sway), 0, 1)
        paint(rgb, c["apricot"], sun * (glare * alive))
        paint(rgb, c["gold"], np.clip(1 - np.abs(gap - 0.10) / 0.14, 0, 1) * face * (0.30 * glare * push * alive))

    # --- hoops blown off by the kick, swelling away from the crowd -------------------------------
    for hoop in st["hoops"]:
        hoop[0] += beats * 1.55
    st["hoops"] = [q for q in st["hoops"] if q[0] < 3.2]
    for size, power in st["hoops"]:
        off = st["from"] - size
        shell = np.clip(1.4 - np.abs(off) / 0.13, 0, 1)
        wake = np.exp(np.minimum(off, 0) * 4.5) * (off < 0)
        fade = power * alive * max(0.0, 1 - (size - 0.75) / 2.6)
        paint(rgb, c["apricot"], shell * fade)
        paint(rgb, c["ember"], wake * behind * (0.7 * fade))
    if st["burst"] < 4:  # the big one
        size = 0.8 + 1.1 * st["burst"]
        off = st["from"] - size
        fade = alive * (1 - st["burst"] / 4)
        paint(rgb, c["apricot"], np.clip(1.6 - np.abs(off + 0.15) / 0.24, 0, 1) * fade)
        paint(rgb, c["ember"], (off < -0.2) * np.exp(np.minimum(off, 0) * 2.2) * (0.9 * fade))

    # grit after it, snow white
    if st["grit"] > 0.05 and max(warm, glare) > 0.2:
        speck = (st["grain"] + st["salt"]) % 1.0 < 0.03 + 0.06 * glare
        paint(rgb, c["snow"], speck * (st["deep"] < 0.8) * (st["grit"] * alive * max(glare, 0.5 * warm)))
    if s.togo < 6:  # total: only the streamers are left
        rgb *= 0.35 + 0.65 * min(1.0, max(0.0, s.togo - 1) / 5)
    rgb *= s.light if s.togo < 90 else 1.0

    # --- the comet, into the sun -------------------------------------------------------------------
    st["comet"] += beats
    if st["comet"] < 5:
        n = st["path"] % 4
        a, b = (g.x, g.y) if n < 2 else (g.y, g.x)
        side, end = (1 if n % 2 else -1), (1 if n in (0, 3) else -1)
        at = 1.05 - 0.26 * st["comet"]  # from the corner towards the middle
        way = a * side
        on = face * (b * end > 0.8) * (gap > 0)
        head = np.abs(way - at) < 0.07
        tail = np.clip(1 - (at - way) / 0.5, 0, 1) * (way < at)
        paint(rgb, c["ice"], on * np.maximum(head, 0.75 * tail) * alive)
        paint(rgb, c["snow"], on * head * (0.4 * alive))
