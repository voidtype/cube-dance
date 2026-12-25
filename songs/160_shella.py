"""A dancehall queen and her fan. A fan is flat, so it lives on one side of the cube at a time: from a hinge
at the foot of that side seven magenta ribs snap open and clap shut on the vocal and the snare, leaning
with a slow hip-sway, while the other sides stay dark. Gold bangles, loose tilted hoops on her bare arms
(the posts the fan isn't on), get tossed up by the drums, fall, rattle and settle.

Intro: the fan is shut, one hard sliver swinging over two heels stepping left and right, and a voice
flicks it open for a moment. Breakdown: the heels stop and the fan peels open slowly on two sides while
each word runs a glint along the ribs. Drop: she spins, and every beat slaps a pair of fans open on the
next two sides. Then scenes: one fan, two dancers back to back answering each other, a fan passed round on every
clap, and one from the floor against one from the ceiling. Later drops spin the other way and start from another scene.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Shella (Halogenix Remix)", "artist": "Chimpo, Kings Of The Rollers", "bpm": 175, "seconds": 239}
SWATCHES = {"magenta": "#ff0a8c", "gold": "#ffae18", "plum": "#5a0cc8", "coral": "#ff3a28", "blush": "#ffd0e4"}
KNOBS = {"fan": Knob(1.0, 0.4, 1.4), "sway": Knob(1.0, 0.0, 1.8), "bangles": Knob(1.0, 0.0, 1.5)}
PADS = {"snap": Pad("fire", "magenta"), "toss": Pad("fire", "gold"), "open": Pad("hold", "blush")}
RIBS = 3      # each side of the middle one
WIDE = 0.46   # radians between ribs when it's fully open


def _hinge(across, up):
    """The frame as seen from a fan's hinge: angle off straight up, and distance."""
    return np.arctan2(across, up).astype(np.float32), np.hypot(across, up).astype(np.float32)


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    low = y < -0.9
    return {
        "hero": Hero("voice", 300, 1000), "bass": Hero("bass"), "score": Score(), "at": at,
        "floor": _hinge(x, y + 1.0), "ceiling": _hinge(-x, 1.0 - y), "side": _hinge(z, y + 1.0), "side_ceiling": _hinge(-z, 1.0 - y),
        "faces": [z > 0.86, x > 0.86, z < -0.86, x < -0.86], "face": 0, "slaps": 9,
        "heels": [low & (x < -0.9), low & (x > 0.9)],
        "open": np.zeros(2), "speed": np.zeros(2), "snap": 0.0, "glint": 9.0, "way": 1, "phase": 0.0,
        "heel": np.zeros(2), "step": 0, "turn": 0,
        "h": np.array([-0.90, -0.62, -0.34, -0.06]), "v": np.zeros(4), "rattle": np.zeros(4),
        "spin": np.arange(4) * 1.7, "clash": 0.0,
    }


def fan(view, middle, opened, glint, way):
    """Ribs, cloth and the glint that runs over them, all with hard sides."""
    angle, r = view
    step = 0.022 + WIDE * max(0.0, opened)
    q = (angle - middle) / step
    rib = np.clip(np.rint(q), -RIBS, RIBS)
    off = np.abs(q - rib) * step * r
    away = r > 0.3
    ribs = np.clip((0.10 - off) / 0.02, 0, 1) * away
    cloth = (np.abs(q) < RIBS) & away
    run = np.clip(1.2 - np.abs(rib * way + RIBS - glint), 0, 1)
    return ribs, cloth, run


def render(f, rgb):
    st, c, k, dt = f.state, f.colour, f.knob, f.dt
    h, g, s = st["hero"], st["at"], st["score"]
    s.follow(f, h)
    ear, span = s.ear, s.span
    bass = st["bass"].hear(f.audio, ear, dt, span)
    beats = dt / span
    if f.discontinuity:
        st["open"][:] = st["speed"][:] = st["v"][:] = st["rattle"][:] = 0
        st["glint"] = 9.0
    alive = min(1.0, 3 * f.energy)
    moving = 0 if f.freeze else -1 if f.reverse else 1
    storm, drive = s.storm, s.drive
    calm = float(np.clip(1 - 2 * drive, 0, 1))

    # Hips: hang on one side, then swing over quickly. Four beats there and back, slower at rest.
    st["phase"] += moving * beats * (0.25 if calm < 0.5 else 0.0625)
    hip = float(np.tanh(2.2 * np.sin(2 * np.pi * st["phase"])))
    sway = 0.42 * hip * k["sway"]

    act = 0
    if storm > 0.3:
        act = (s.scene + (0 if s.drops < 2 else 1 + s.drops % 2)) % 4

    # --- what the fan does
    clap = h.note or f.pad["snap"].pressed or (ear.snap and storm > 0.3)
    if clap and st["glint"] > 2:
        st["glint"], st["way"] = 0.0, -st["way"]
        st["snap"] = 1.0
        st["turn"] += 1
        if act == 2 or act != 1 and st["turn"] % 8 == 0:
            st["face"] = (st["face"] + 1) % 4
    if s.drop:
        st["open"][:], st["speed"][:] = 0.0, 26.0
        st["glint"], st["snap"], st["slaps"] = 0.0, 1.0, 0
    spinning = s.since < 8
    if spinning and int(s.since) > st["slaps"]:         # the drop: a fan slapped open on the next side, every beat
        st["slaps"] = int(s.since)
        st["face"] = (st["face"] + (1 if s.drops % 2 else -1)) % 4
        st["open"][:], st["speed"][:] = 0.0, 22.0
        st["glint"], st["snap"] = 0.0, 1.0
    st["glint"] += 14 * beats
    st["snap"] *= np.exp(-beats / 0.9)
    voice = max(h.shine * h.level, 0.0)
    if spinning:
        goal = 1.0
    elif calm > 0.5:
        goal = min(0.95, 0.10 + s.calm / 40)            # peels open, slowly
    else:
        goal = 0.05 + max(0.9 * voice * (0.45 + 0.55 * storm), st["snap"] * (0.35 + 0.6 * storm))
    goal = max(goal, float(f.pad["open"].held))
    # In a pair the second fan answers: it's open while the first is shut
    goals = np.array([goal, 0.0 if spinning else goal if calm > 0.5 else storm * (0.95 - 0.85 * goal)])
    stiff, damp = (3.0, 3.4) if calm > 0.5 else (170.0, 17.0)
    small = min(beats, 0.2) / 4
    for _ in range(4):                                  # a spring, so it overshoots like a wrist
        st["speed"] += (stiff * (goals - st["open"]) - damp * st["speed"]) * small
        st["open"] = np.clip(st["open"] + st["speed"] * small, 0, 1.15)
    one, two = st["open"]

    pearl = c["blush"]
    lead = np.zeros(len(rgb), np.float32)               # the fan's ribs, drawn last
    hot = np.zeros(len(rgb), np.float32)
    cloth_light = (0.10 + 0.08 * storm + 0.30 * storm * st["snap"]) * k["fan"] * alive

    bare = np.ones(len(rgb), bool)                      # her arms: the sides with no fan

    def show(face, middle, opened, tint="magenta", hung=False):
        face %= 4
        view = st[("side" if face % 2 else "floor") if not hung else ("side_ceiling" if face % 2 else "ceiling")]
        mask = st["faces"][face]
        ribs, cloth, run = fan(view, middle, opened, st["glint"], st["way"])
        ribs, cloth = ribs * mask, cloth & mask
        np.maximum(lead, ribs, out=lead)
        np.maximum(hot, ribs * run, out=hot)
        rgb[cloth] += c[tint] * (cloth_light * min(1.0, 2 * opened))
        bare[mask] = False

    face = st["face"]
    show(face, sway, one)
    if spinning:                                        # her partner behind her, so every side of the crowd gets one
        show(face + 2, -sway, one, "coral")
    elif act == 1 or calm > 0.5:                        # two dancers back to back
        show(face + 2, -sway, two, "coral")
    elif act == 3:                                      # one from the ceiling answers the one on the floor
        show(face + 1, sway, two, "coral", True)
    elif storm > 0.3:                                   # a half-shut fan held behind her back
        show(face + 2, -sway, 0.35 * one, "coral")

    # --- heels: left, right, left, right
    st["heel"] *= np.exp(-beats / 0.45)
    if ear.beat and drive > 0.4:
        st["step"] += 1
        st["heel"][st["step"] % 2] = 1.0
    for heel, lit in zip(st["heels"], st["heel"]):
        rgb[heel] += (c["plum"] * 1.3 + c["coral"] * 0.25) * (lit * alive * (1 - 0.35 * storm))

    # --- bangles: hoops with weight, tossed by the drums, wobbling as they land
    n = 3 if storm > 0.3 or calm > 0.5 else min(3, s.opened // 24)
    toss = s.drop or f.pad["toss"].pressed or (ear.snap and drive > 0.4)
    if toss:
        up = 2.7 if s.drop else 1.5 + 0.6 * storm
        st["v"] = up * np.array([0.62, 0.80, 0.94, 1.08])
        st["rattle"][:] = 1.0
    rest = np.array([-0.90, -0.62, -0.34, -0.06]) + 0.05 * bass.level
    st["v"] -= 1.9 * beats
    st["h"] = st["h"] + st["v"] * beats
    landed = st["h"] < rest
    st["v"] = np.where(landed, np.where(st["v"] < -0.5, -0.35 * st["v"], 0), st["v"])
    st["h"] = np.where(landed, rest, st["h"])
    st["rattle"] *= np.exp(-beats / 2.2)
    st["spin"] = st["spin"] + moving * beats * (0.8 + 2.2 * st["rattle"]) * np.array([1, -1.2, 1.4, -0.9])
    gold = np.zeros(len(rgb), np.float32)
    for i in range(n):
        lean = 0.05 + 0.24 * st["rattle"][i]
        hoop = st["h"][i] + lean * (g.x * np.cos(st["spin"][i]) + g.z * np.sin(st["spin"][i])) + 0.10 * hip * g.x
        np.maximum(gold, np.clip((0.065 - np.abs(g.y - hoop)) / 0.012, 0, 1), out=gold)
    shine = (0.35 + 0.65 * st["rattle"].max()) * alive * k["bangles"] * (1 - 0.4 * calm)
    gold *= bare
    rgb += gold[:, None] * c["gold"] * shine

    rgb *= (1 - 0.35 * h.shine) * s.light

    # --- the ribs last, over everything
    power = alive * k["fan"] * s.hero_light * (0.62 + 0.38 * max(st["snap"], voice, storm * 0.5))
    rgb *= (1 - 0.8 * lead * s.hero_light)[:, None]
    rgb += (lead * power)[:, None] * c["magenta"]
    rgb += (hot * power * 0.9)[:, None] * pearl
    f.light("snap", c["magenta"], 0.2 + 0.8 * st["snap"])
    f.light("toss", c["gold"], 0.2 + 0.8 * float(st["rattle"][0]))
