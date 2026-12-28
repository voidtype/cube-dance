"""Two lighthouses on opposite corners of the cube, with a dark blue sea between them, looking for each other.

The front left post is a gold lighthouse and the back right one is rose. Each throws a flat beam across the cube
from its own corner, and every kick knocks the beam one notch round, so the two sweep back and forth out of step and
keep missing. The bass is the swell going round the floor. When she sings, both beams widen and lean in towards
the middle.

In the breakdown the tide comes up the two empty posts, and the beams sweep faster and wider as it rises. Then
they close in, flicking back and forth quicker and quicker, until each one is on the other's tower. The drop is the
moment they meet: the two become one long beam, gold at one end and rose at the other, that every kick swings
round the middle of the cube to the next pair of posts, with a glowing wake behind it. In the second drop it changes direction every two
bars. In the last one there are two beams crossed.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Forever Baby", "artist": "Carlita feat. Janet Planet", "bpm": 128.0, "seconds": 198}
SWATCHES = {"gold": "#ffb020", "rose": "#ff2460", "sea": "#0a30ff", "foam": "#dfeaff"}
KNOBS = {"beam": Knob(1.0, 0.5, 2.0), "swell": Knob(1.0, 0.0, 1.6)}
PADS = {"flare": Pad("fire", "foam"), "meet": Pad("hold", "rose")}
FIRST = 0.10  # seconds to the first beat
PLAN = ((0, "night"), (32, "search"), (96, "drift"), (144, "close"), (160, "met"), (224, "apart"), (240, "met"),
        (272, "drift"), (320, "close"), (336, "both"), (400, "night"))  # in beats
TAU = 2 * np.pi
WAKE = np.array([1.0, 0.45, 0.3], np.float32)  # what the glow behind a beam keeps of its colour


def setup(cube):
    p = np.asarray(cube.xyz, np.float32) / 1.3
    x, y, z = p.T
    low = np.flatnonzero(y < -0.8)
    towers = []
    for sx, sz in ((-1, 1), (1, -1)):  # gold at the front left, rose at the back right
        i = np.flatnonzero((x * sx > 0.72) & (z * sz > 0.72))
        bearing = np.arctan2(-(z - sz) * sz, -(x - sx) * sx).astype(np.float32)  # 0 to a quarter turn across the cube
        clear = (np.hypot(x - sx, z - sz) > 0.4).astype(np.float32)
        towers.append((i, y[i], bearing, clear))
    walls = np.flatnonzero((x * z > 0) & (np.abs(x) > 0.72) & (np.abs(z) > 0.72))  # the two posts with no tower
    return {"hero": Hero("voice", 260, 1400), "score": Score(), "towers": towers, "y": y, "walls": (walls, y[walls]),
            "cos": (x / np.hypot(x, z)).astype(np.float32), "sin": (z / np.hypot(x, z)).astype(np.float32), "face": np.where(z > 0, 1.0, 0.6).astype(np.float32),
            "low": (low, np.arctan2(z[low], x[low])), "glow": [np.zeros(cube.n, np.float32) for _ in range(2)],
            "act": 0, "into": 0.0, "wait": 0.0, "new": False, "deck": False, "n": 0, "kick": 9.0, "bass": 0.0,
            "voice": 0.0, "aim": [0.3, 1.2], "swing": 0.0, "goal": 0.0, "way": 1.0, "tide": 0.0, "flare": 9.0, "scan": 0.0, "level": -1.3}


def where(f, st, s, beats):
    """The part of the song, from the deck. It only turns over on a beat that's heard."""
    song, st["into"], st["new"], at = f.track, st["into"] + beats, False, None
    size, togo = 32.0, 99.0
    if song is not None and song.elapsed is not None and abs((song.duration or 0) - SONG["seconds"]) < 6:
        at = max(0.0, (song.elapsed - FIRST) * SONG["bpm"] / 60)
        now = max(i for i, (b, _) in enumerate(PLAN) if b <= at + 0.2)
        size = PLAN[now + 1][0] - PLAN[now][0] if now + 1 < len(PLAN) else 99.0
        togo = PLAN[now + 1][0] - at if now + 1 < len(PLAN) else 99.0
    elif s.calm > (2 if st["act"] in (2, 3) else 6):  # once it's quiet, stay quiet until the beat is really back
        now = 2 if s.calm < 50 else 3
    else:
        now = 1 if not s.drops else 4 if s.drops % 2 else 9
    st["deck"] = at is not None
    if now != st["act"]:
        st["wait"] += beats
        if s.ear.beat or s.ear.kick or s.drop or st["wait"] > 1:
            st["act"], st["into"], st["wait"], st["new"] = now, 0.0, 0.0, True
    if at is not None and now == st["act"]:
        st["into"] = max(0.0, at - PLAN[now][0])  # so a loop or a jump lands in the right place
    return PLAN[st["act"]][1], st["into"], size, togo


def sweep(v, period):
    """There and back: 0 to 1 to 0, once every ``period``."""
    return 1 - abs((v % period) / period * 2 - 1)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    act, into, size, togo = where(f, st, s, beats)
    alive = float(0.12 + 0.88 * min(1.0, 3 * f.energy))
    if f.discontinuity:
        for glow in st["glow"]:
            glow[:] = 0
    st["kick"] += beats
    st["flare"] += beats
    if ear.beat and s.drive > 0.3:
        st["kick"], st["n"] = 0.0, st["n"] + 1
    thump = float(np.exp(-st["kick"] / 0.35)) if s.drive > 0.3 else 0.0
    st["bass"] += float(ear.rumble * s.drive - st["bass"]) * (1 - np.exp(-beats / 0.12))
    st["voice"] += float(h.level - st["voice"]) * (1 - np.exp(-beats / 0.3))
    voice, n = min(1.0, st["voice"] * 1.3), st["n"]
    met = act in ("met", "both") or f.pad["meet"].held or act == "drift" and st["deck"] and st["act"] >= 7
    if f.pad["flare"].pressed or met and st["new"] and act != "drift":
        st["flare"] = 0.0
    part = min(1.0, into / max(size, 1.0))
    dark = act == "close" and togo < 1.1  # a held breath before they meet
    y, face, knob = st["y"], st["face"], f.knob["beam"]
    fade = np.float32(np.exp(-beats / 0.3))

    # --- the sea: a blue swell going round the floor with the bass
    st["tide"] += beats * (0.25 + 1.2 * st["bass"])
    i, around = st["low"]
    swell = 0.5 + 0.5 * np.sin(2 * around - st["tide"])
    level = np.clip((swell - 0.5) * 3, 0, 1) * (0.25 + 0.55 * st["bass"] + 0.2 * thump) * f.knob["swell"]
    rgb[i] = (level * face[i] * alive * (0.3 if dark else 1.0))[:, None] * c["sea"] * 1.2
    rgb *= np.float32(s.light)

    # --- the two towers: striped, with the stripes knocked down a notch by each kick, and a lamp on top
    for k, (i, high, bearing, clear) in enumerate(st["towers"]):
        tone = c["rose"] if k else c["gold"]
        stripe = ((high * 2.5 + (n + k) * 0.5) % 1.0 < 0.45) * (0.14 if met else 0.3)
        lamp = (high > 0.82) * (0.6 + 0.4 * thump if not met else 0.4)
        rgb[i] = ((stripe + lamp) * face[i] * alive)[:, None] * tone

    # --- the build: the tide comes up the two empty posts, and falls away when they meet
    grow = part if act == "drift" else 1.0
    st["scan"] += beats * (1 + 3 * grow * grow if act == "drift" else 1.0)
    high = -1.0 + 0.9 * part if act == "drift" else -0.1 + 0.3 * part if act == "close" else -1.3
    st["level"] += (high - st["level"]) * (1 - np.exp(-beats / (1.0 if high > st["level"] else 0.25)))
    if st["level"] > -1.05:
        i, tall = st["walls"]
        top = np.float32(st["level"] + 0.05 * np.sin(st["tide"] * 2) + 0.06 * voice)
        under = np.clip((top - tall) * 8, 0, 1) * face[i] * np.float32(alive * (0.2 if dark else 0.5))
        rgb[i] = under[:, None] * c["sea"] * 1.2
        crest = np.clip(1 - np.abs(tall - top) * 12, 0, 1) * face[i] * np.float32(alive * (0.2 if dark else 0.9))
        rgb[i] += (c["foam"] - rgb[i]) * crest[:, None]

    if not met:
        # --- each looks for the other, a notch a kick, and they are out of step
        for k, (i, high, bearing, clear) in enumerate(st["towers"]):
            tone = c["rose"] if k else c["gold"]
            if act == "search":
                goal = 0.14 + 1.29 * sweep(n + 3 * k, 6 if k else 8)
            elif act == "close":  # nearly: closing on the middle, where the other tower is
                flick = np.floor(into * (1 if part < 0.5 else 2 if part < 0.75 else 4))  # quicker and quicker
                goal = np.pi / 4 + (1 - part) * (0.6 if k else -0.6) * np.cos(np.pi * flick)
            elif act == "apart":
                goal = np.pi / 4 + (0.3 if k else -0.3) * min(1.0, into / 4)
            else:  # no beat to move them: they drift
                goal = 0.24 + 1.09 * sweep(st["scan"] + 5 * k, 24 if k else 16)
            goal += (np.pi / 4 - goal) * 0.6 * voice  # they lean in when she sings
            st["aim"][k] += (goal - st["aim"][k]) * (1 - np.exp(-beats / 0.14))
            wide = (0.075 + 0.07 * voice + 0.03 * thump) * knob * (0.6 + 0.4 * grow)
            band = np.clip((wide - np.abs(bearing - st["aim"][k])) * 22, 0, 1) * clear
            glow = st["glow"][k]
            glow *= fade
            np.maximum(glow, band, out=glow)
            j = np.flatnonzero(glow > 0.03)
            show = (0.0 if dark else 0.55 if act == "night" else 0.5 + 0.5 * grow) * alive * s.hero_light
            light = glow[j] * (0.3 + 0.7 * band[j]) * face[j] * show
            rgb[j] += light[:, None] * (tone * (WAKE + (1 - WAKE) * band[j][:, None]))
    else:
        # --- met: one long beam through the middle, gold one way and rose the other.
        # Every kick swings it on to the next pair of posts.
        if st["new"] and act in ("met", "both"):
            st["goal"] = st["swing"] = 3 * np.pi / 4
            st["way"] = 1.0
        if s.drive <= 0.3:
            st["goal"] += np.pi / 8 * (1 + 3 * part * part if act == "drift" else 1) * beats  # faster as the tide comes up
        elif ear.beat:
            if act == "met" and st["act"] >= 6 and n % 8 == 0:
                st["way"] = -st["way"]
            st["goal"] += st["way"] * np.pi / 2
        st["swing"] += (st["goal"] - st["swing"]) * (1 - np.exp(-beats / 0.2))
        cs, sn = np.float32(np.cos(st["swing"])), np.float32(np.sin(st["swing"]))
        along = st["cos"] * cs + st["sin"] * sn  # 1 at the gold end of it, -1 at the rose end
        wide = (0.2 + 0.06 * st["bass"] + 0.04 * voice) * knob * (0.6 if act == "both" else 1.0)
        edge = np.float32(np.cos(min(1.2, wide)))
        sharp = np.float32(2.5 / (1 - edge))
        bands = [np.clip((along - edge) * sharp, 0, 1), np.clip((-along - edge) * sharp, 0, 1)]
        if act == "both":  # and a second one across it, the other way round
            across = st["sin"] * cs - st["cos"] * sn
            np.maximum(bands[1], np.clip((across - edge) * sharp, 0, 1), out=bands[1])
            np.maximum(bands[0], np.clip((-across - edge) * sharp, 0, 1), out=bands[0])
        show = (0.4 + 0.6 * part if act == "drift" else 1.0) * alive * s.hero_light
        for k, tone in enumerate((c["gold"], c["rose"])):
            band, glow = bands[k], st["glow"][k]
            glow *= fade
            np.maximum(glow, band, out=glow)
            j = np.flatnonzero(glow > 0.03)
            light = glow[j] * (0.28 + 0.72 * band[j]) * face[j] * show
            rgb[j] = rgb[j] * (1 - band[j])[:, None] + light[:, None] * (tone * (WAKE + (1 - WAKE) * band[j][:, None]))
        if voice > 0.05:  # where she sings, the top of the beam turns white
            j = np.flatnonzero((y > 0.8) & (np.maximum(bands[0], bands[1]) > 0.6))
            rgb[j] += (c["foam"] - rgb[j]) * float(voice * 0.8 * alive)
    # --- the moment they meet
    t = st["flare"]
    if t < 1.0:
        rgb += (c["foam"] - rgb) * np.float32((1 - t) ** 2 * 0.7 * alive)
    f.light("flare", c["foam"], 0.25 + 0.75 * thump)
    f.light("meet", c["rose"], 1.0 if met else 0.3)
