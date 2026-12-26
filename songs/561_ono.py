"""Three letters and nothing else: O, N, O, in ink black, bone and signal orange. In the quiet parts a
brush writes them one at a time on the front of the cube: a square O drawn clockwise, two posts with an
orange slash from the top left to the bottom right, then the O again, drawn backwards. When the song holds
its breath the page goes black. When the weight lands the slash cuts across the whole cube alone, and the
bone O stamps in on the next kick. Then the slash comes loose and spins, one orange blade with a thin bone
edge, or the whole word turns round its middle letter, bone planes either side of an orange one, reading
the same from the front as from the back."""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "3164117_Ono_Original_Mix", "artist": "", "bpm": 202, "seconds": 259}
SWATCHES = {"bone": "#ffe8c4", "orange": "#ff4800"}
KNOBS = {"speed": Knob(1.0, 0.3, 1.8), "slash": Knob(1.0, 0.6, 1.5)}
PADS = {"spin": Pad("hold", "orange")}


def weight(f, st):
    """0-1: how much of this song's sub is there. It's either all there or hardly at all."""
    w, low = f.audio.wave, 0.3 * f.audio.bass
    if w is not None and len(w) >= 32:
        total = np.cumsum(np.mean(w, axis=1, dtype=np.float64))
        n = len(total) // 16
        low = float(np.sqrt(np.mean(np.square((total[n:] - total[:-n]) / n))))
    st["low"] += (low - st["low"]) * (1 - np.exp(-f.dt / 0.25))
    loud = 0.2 * f.audio.level if w is None or len(w) < 32 else float(np.sqrt(np.mean(np.square(np.mean(w, axis=1)))))
    st["all"] += (loud - st["all"]) * (1 - np.exp(-f.dt / 0.18))
    st["full"] = max(0.30, st["low"], st["full"] * np.exp(-f.dt / 300))
    return st["low"] / st["full"]


def setup(cube):
    p = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (p.x, p.y, p.z))
    front = z > 0.74
    return {"hero": Hero("bass", 45, 220), "score": Score(fade=False), "x": x, "y": y, "z": z,
            # the pen is one strip wide: the outer lane of each front edge, and the faces of the corners
            "o": ((z > 0.97) & ((np.maximum(np.abs(x), np.abs(y)) > 0.90) | p.corner)).astype(np.float32),
            "posts": ((np.abs(x) > 0.74) & front).astype(np.float32),
            "deep": (0.5 + 0.5 * cube.xyz01[:, 2]).astype(np.float32),
            "clock": ((np.arctan2(x, y) / TAU) % 1.0).astype(np.float32),  # 0 at the top, clockwise
            "beat": 0.0, "turn": 0.0, "word": 0.0, "hot": 0.0, "for": 0.0, "acts": 0, "low": 0.0, "full": 0.30, "busy": 0.0,
            "all": 0.2, "hush": 0.0, "black": 0.0, "breath": False, "alone": False, "stamp": 0.0, "last": 9.0}


def ease(v):
    v = np.clip(v, 0, 1)
    return float(v * v * (3 - 2 * v))


def render(f, rgb):
    st, h = f.state, f.state["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    pace = 2.0 if s.span < 0.4 else 1.0  # the deck counts this one in double time
    beats = f.dt / s.span / pace
    if f.discontinuity:
        st.update(hot=0.0, acts=0, low=0.0, full=0.30, all=0.2, hush=0.0, black=0.0, breath=False, alone=False, stamp=0.0)
        st["for"] = 0.0
    st["beat"] += beats
    if ear.beat:  # lean the pen onto the beat
        st["beat"] += 0.3 * (round(st["beat"] * pace) / pace - st["beat"])
    alive = float(min(1.0, 4 * f.energy))
    heavy = weight(f, st)
    go = 1.0 if heavy > 0.55 or f.pad["spin"].held else 0.0 if heavy < 0.36 else float(st["hot"] > 0.5)
    short = st["hot"] > 0.5 and st["for"] < 1.4 and st["all"] < 0.16 and st["for"] > 0.4  # one hit, then a hole
    if short:
        st["black"], go = 5.0, 0.0
    elif st["hot"] > 0.5 and st["for"] < 3 and not st["black"]:
        go = 1.0  # a single hit still gets its slash and its stamp
    # A held breath: nearly silent, with no weight for a few beats. Black, once, until it lands.
    st["hush"] = 0.0 if go else st["hush"] + beats
    st["breath"] = st["breath"] and not go and st["all"] < 0.10
    if st["hush"] > 3 and st["all"] < 0.055 and not st["breath"]:
        st["black"], st["breath"] = 4.5, True
    st["black"] = 0.0 if go else max(0.0, st["black"] - beats)
    was = st["hot"]
    st["hot"] += (go - was) * (1 - np.exp(-beats / (0.06 if go else 0.12 if st["black"] else 0.7)))
    if was < 0.5 <= st["hot"]:
        st["for"], st["turn"] = 0.0, 0.125
        st["acts"] += 1
        st["alone"], st["stamp"], st["last"] = True, 0.0, 0.0
    # The bone stamps on every other beat at most
    st["last"] += beats
    st["stamp"] *= np.exp(-beats / 0.5)
    if st["alone"] and (ear.kick and st["for"] > 0.7 or st["for"] > 2) or not st["alone"] and ear.kick and st["last"] > 1.7:
        st["alone"], st["stamp"], st["last"] = False, 1.0, 0.0
    hot = float(st["hot"])
    st["for"] += beats
    x, y, z = st["x"], st["y"], st["z"]
    bone = np.zeros(f.cube.n, np.float32)
    orange = np.zeros(f.cube.n, np.float32)
    fat = f.knob["slash"]

    # --- writing: O, N, O, and a held breath ---------------------------------------
    if hot < 0.98:
        loud = min(1.0, max(0.0, 4 * h.loudest - 0.3))
        st["busy"] += beats * (0.5 + 0.5 * loud)  # with the beat up, a letter every beat
        step, at = int(st["busy"]) % 4, 2 * float(st["busy"] % 1)
        pen = ease(at / 0.9)
        fade = float(np.exp(-max(0.0, at - 1.1) / 0.6))
        ink = alive * (1 - hot) * (0.52 + 0.25 * ear.thump + 0.1 * loud) * (st["black"] == 0)
        o, face = st["clock"], st["o"]
        if step in (0, 2):
            way = o if step == 0 else 1 - o
            bone += face * np.clip((pen * 1.02 - way) * 40, 0, 1) * float(ink * fade)
            tip = np.clip(1 - np.abs(way - pen) * 14, 0, 1) * (pen < 0.99)
            orange += face * tip * float(1.2 * ink)
        else:
            show = 1.0 if step == 1 else 0.45
            down = np.clip((pen * 2.1 - 1 + y) * 12, 0, 1)
            up = np.clip((pen * 2.1 - 1 - y) * 12, 0, 1)
            bone += st["posts"] * np.where(x < 0, up, down) * float(ink * fade * show)
            line = np.clip((0.40 * fat - np.abs(x + y) * 0.707) * 14, 0, 1)
            orange += line * st["deep"] * down * float(ink * (1.4 if step == 1 else 0.9) * (0.6 + 0.4 * h.level))
            bone *= 1 - 0.9 * line

    # --- the slash comes loose -------------------------------------------------------
    if hot > 0.02:
        way = 0 if f.freeze else -1 if f.reverse else 1
        scene = int(st["for"] // 16)
        within = float(st["for"] % 16) / 16
        fast = f.knob["speed"] * (0.16 + 0.34 * within) * (1 + 0.12 * min(st["acts"] - 1, 3))
        st["turn"] += way * beats * fast
        stamp = float(st["stamp"])
        if st["alone"]:  # the slash by itself, right through the cube
            orange += np.clip((0.46 * fat - np.abs(x + y) * 0.707) * 14, 0, 1) * float(1.15 * hot)
        elif (scene + st["acts"]) % 2:
            # the propeller: one long blade through the middle, twisted from front to back
            a = np.float32(TAU) * (float(st["turn"] % 1.0) + (0.04 + 0.10 * float(h.pitch)) * (1 - z))
            off = np.abs(x * np.cos(a) + y * np.sin(a))
            blade = float(fat * (0.32 + 0.14 * h.level))
            lit = np.clip((blade - off) * 16, 0, 1)
            edge = np.clip(1.4 - np.abs(off - blade - 0.13) * 16, 0, 1)  # a thin bone edge, with ink between
            orange += lit * st["deep"] * float(hot * (0.85 + 0.35 * h.level))
            bone += edge * st["deep"] * float(hot * (0.45 + 0.55 * stamp))
        else:
            # the word turns round its N, half a turn at a time
            n = float(st["for"] % 16) / (2 if within > 0.5 else 4)
            a = way * np.pi * (np.floor(n) + ease((n % 1.0) * 1.25)) + 0.35
            along = x * float(np.cos(a)) + z * float(np.sin(a))
            thick = float(0.13 + 0.09 * stamp)
            outer = np.clip((thick - np.abs(np.abs(along) - 0.92)) * 16, 0, 1)
            lean = along + 0.42 * y  # the middle one is a slash
            n_ = np.clip((float(fat * (0.17 + 0.11 * h.level)) - np.abs(lean)) * 16, 0, 1)
            bone += outer * (1 - n_) * st["deep"] * float(hot * (0.50 + 0.55 * stamp))
            orange += n_ * float(hot * (0.85 + 0.3 * h.level))
    if hot > 0.02 and not st["alone"] and st["for"] % 8 < 4:  # the O stamps round it
        bone += st["o"] * (orange < 0.1) * float(hot * stamp)
    rgb += np.stack((bone, orange), 1) @ np.stack((f.colour["bone"], f.colour["orange"])).astype(np.float32)
    f.light("spin", f.colour["orange"], 0.3 + 0.7 * hot)
