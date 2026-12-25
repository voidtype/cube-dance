"""Inside a red tower, a windmill is driven by the bass; outside, its island floats free.

The bass is the hero: every note knocks four hard-edged sails round by one cog, each with a white
spar and a red canvas behind it. The laugh and the voices throw louvred shutters open on the posts.
Millstones drop down the posts on the beat. Every eight bars the works change: sacks and shutters,
a laughing jaw, meshing cogs, then searchlights hunting the island.
When the song goes to the windmill, the tower vanishes: a tilted slab of green grass with ragged
rock under it drifts in the dark, and pale sails turn slowly over it to the singing.
Drops: the sails lie folded as one blade and fan out into four. The next time a second mill turns
against the first on the far side. The last time the whole axle tips over, and the sails become a
rotor that lifts the island away.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, cone, inside, turned

API = 1
SONG = {"title": "Feel Good Inc.", "artist": "Gorillaz/De La Soul", "bpm": 138.52, "seconds": 221}
SWATCHES = {"sail": "#fff0c8", "canvas": "#ff2408", "lamp": "#ff8a10", "grass": "#35ff48",
            "rock": "#5a22d8", "sky": "#38a8ff"}
KNOBS = {"sails": Knob(1.0, 0.0, 1.5), "works": Knob(1.0, 0.0, 1.5)}
PADS = {"laugh": Pad("fire", "canvas"), "island": Pad("hold", "grass")}
TAU = 2 * np.pi


def setup(cube):
    at = Place(cube)
    slats = 7
    return {"bass": Hero("bass", 45, 240), "voice": Hero("voice", 300, 1400), "score": Score(), "at": at,
            "slat": np.abs((at.up * slats) % 1 - 0.5) * 2,
            "ragged": 0.25 + 0.55 * cube.rng.random(len(cube.runs))[at.run],
            "goal": 0.0, "turn": 0.0, "speed": 0.0, "pale": 0.0, "out": 0.0, "tip": 0.0, "drift": 0.0,
            "open": np.zeros(4), "window": 0, "stones": [], "stone": 0, "push": 0.0, "act": 0, "away": False}


def paint(rgb, tone, amount):
    """Add light only where there is some: most of the cube is dark."""
    lit = np.flatnonzero(amount > 0.004)
    rgb[lit] += tone * amount[lit, None].astype(np.float32)


def sails(wheel, turn, width, fan=1.0):
    """Four wedges round the z axle. Gives the spar (leading side) and the canvas behind it."""
    angle = wheel - float(turn)
    if fan < 1:  # folded up like a hand fan: the four spread out from one place
        spar = canvas = 0.0
        for i in range(4):
            off = (angle - i * fan * TAU / 4 + np.pi) % TAU - np.pi
            spar = np.maximum(spar, np.abs(off) < 0.085)
            canvas = np.maximum(canvas, (off < 0) & (off > -width))
        return spar, canvas
    off = (angle + 0.1) % (TAU / 4) - 0.1
    return (np.abs(off) < 0.085) * 1.0, (off > TAU / 4 - width) * 1.0


def render(f, rgb):
    st, c, at, k = f.state, f.colour, f.state["at"], f.knob
    bass, voice = st["bass"], st["voice"]
    s = st["score"].follow(f, bass)
    ear, span = s.ear, s.span
    voice.hear(f.audio, ear, f.dt, span)
    beats = f.dt / span * (0 if f.freeze else 1)
    way = -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["stones"].clear()
        st["open"][:] = 0

    def ease(name, to, slow):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / slow))

    # Inside the tower, or out over the fields
    song = f.track if f.track and f.track.phrase else None
    calm = song.phrase.kind != "chorus" if song else s.calm > 4
    if not s.drops and (song.phrase.kind == "intro" if song else s.calm < 32):
        calm = False  # the opening laugh is in the dark tower
    ease("out", float((calm and s.since > 4) or f.pad["island"].held), 1.2 if s.since > 3 else 0.1)
    out, tower = st["out"], 1 - st["out"]
    if f.discontinuity:
        st["act"], st["away"] = 0, False
    st["away"] = st["away"] or out > 0.6
    landed = s.drop and (st["away"] or s.drops == 1)
    if landed and st["away"]:  # only a trip outside brings the next machine
        st["act"], st["away"] = (st["act"] + 1) % 3, False
    act = st["act"]
    scene = s.scene % 4
    fan = float(np.clip(s.since / 2.5, 0.02, 1)) if s.drops else 1.0

    # --- the voice throws the shutters open ----------------------------------------
    st["open"] *= np.exp(-beats / 0.9)
    if voice.note or f.pad["laugh"].pressed:
        st["window"] = (st["window"] + (1 if act != 1 else 3)) % 4
        st["open"][st["window"]] = 1.0
    gape = st["open"][at.quarter]
    first = 1.0 if s.opened < 4 else 0.0
    louvre = at.post * (st["slat"] < 0.15 + 0.7 * gape) * np.clip(4 * gape - 0.5, 0, 1)
    glow = (0.95 * first + 0.55 * (scene in (0, 3)) * (1 - first)) * tower * alive * k["works"]
    paint(rgb, c["lamp"], louvre * glow)

    # --- millstones: let go on one beat, land on the next ------------------------------
    if ear.beat and s.drive > 0.5 and tower > 0.5:
        st["stones"] = st["stones"][-2:] + [[0.0, st["stone"] % 4]]
        st["stone"] += 3
    for one in st["stones"]:
        one[0] += beats
        fall, post = one[0], at.quarter == one[1]
        if fall < 1:
            stone = post * at.post * (np.abs(at.up - 1 + 0.95 * fall**2) < 0.06)
        else:  # it lands: the foot of that post cracks sideways
            foot = np.abs(at.up) < 0.07
            stone = post * foot * (at.arm < 1.2 * min(1, 3 * (fall - 1) + 0.3)) * np.exp(-(fall - 1) / 0.35)
        if scene != 2:
            paint(rgb, c["lamp"], stone * 0.8 * tower * alive * k["works"])

    # --- the works, a different machine every eight bars ----------------------------------
    st["push"] = 1.0 if bass.note else st["push"] * np.exp(-beats / 0.5)
    works = tower * alive * k["works"] * min(1.0, s.since / 2) * s.drive
    if scene == 1 and works > 0.02:  # a laughing jaw: two rows of teeth part with the bass
        gap = 0.10 + 0.62 * bass.level
        teeth = (np.abs(np.abs(at.y) - gap) < 0.08) * at.post
        paint(rgb, c["canvas"], teeth * works * 1.1)
    elif scene == 2 and works > 0.02:  # two cogs, top and bottom, geared to the sails
        level = np.abs(at.y) > 0.86
        tooth = (at.around * 12 + np.sign(at.y) * st["turn"] * 12 / TAU) % 1 < 0.42
        paint(rgb, c["lamp"], level * tooth * works * (0.35 + 0.6 * st["push"]))
    elif scene == 3 and works > 0.02:  # two searchlights cross, and where they meet it burns
        st["drift"] += beats * 0.05 * way
        beams = []
        for side in (-1, 1):
            p = turned(f.cube.xyz, yaw=side * TAU * st["drift"], pitch=1.9, at=(0, 1.5, 0))
            beams.append(inside(cone(p, 0.32), 0.03))
        paint(rgb, c["sky"], (beams[0] + beams[1]) * 0.55 * works)
        paint(rgb, c["sail"], beams[0] * beams[1] * works)

    # --- outside: the island ------------------------------------------------------------------
    rotor = act == 2
    hang = max(out, 0.7 * rotor * tower * float(np.clip((s.since - 4) / 4, 0, 1)) * (scene in (0, 2)))
    if hang > 0.02:
        st["drift"] += beats / 32 * way
        d = TAU * st["drift"]
        top = 1.3 * (-0.30 + 0.16 * np.sin(d * 0.7)) - 0.35 * rotor * tower
        p = turned(f.cube.xyz, yaw=d * 0.5, pitch=0.30 * np.sin(d), roll=0.22 * np.cos(0.8 * d), at=(0, top, 0))
        grass = np.abs(p[:, 1]) < 0.09
        rock = (p[:, 1] < -0.09) & (p[:, 1] > -0.09 - st["ragged"])
        paint(rgb, c["grass"], grass * hang * alive * 0.9)
        paint(rgb, c["rock"], rock * hang * alive * 0.42)

    if s.hero_light:
        rgb *= (1 - 0.45 * tower * bass.shine) * s.light

    # --- the sails --------------------------------------------------------------------------------
    if bass.note:
        st["goal"] += way * TAU / 32 * (1 if s.since > 2.5 or not s.drops else 2)
    pull = min(f.dt, 0.05)  # a heavy wheel on a spring: it jumps a cog and rocks
    st["speed"] += pull * (420 * (st["goal"] - st["turn"]) - 26 * st["speed"])
    st["turn"] += pull * st["speed"]
    st["pale"] += way * beats * TAU / 32 * (1 + 0.8 * voice.level)
    ease("tip", float(rotor and s.since > 2 and tower > 0.5), 2.0)
    # Face another side every other scene, so everyone in the room gets the mill
    yaw = TAU / 4 * (s.scene // 2 % 4) * (1 - st["tip"])
    p = turned(f.cube.xyz, yaw=yaw, pitch=-TAU / 4 * st["tip"])
    wheel = np.arctan2(p[:, 1], p[:, 0]) - 0.25 * p[:, 2]  # the sails are pitched, so they twist
    near = p[:, 2] > 0.15
    hit = 0.30 + 0.35 * bass.level + 0.45 * st["push"]
    if tower > 0.02:
        show = tower * alive * s.hero_light * k["sails"] * (1.0 if s.drops else float(np.clip((s.opened - 4) / 4, 0, 1)))
        burst = float(np.exp(-max(0.0, s.since - 8) / 5))  # full canvas for the drop, then reefed in
        width = (0.32 + 0.20 * st["push"] + 0.42 * burst) * f.size
        spar, canvas = sails(wheel, st["turn"], width, fan)
        paint(rgb, c["sail"], spar * near * show * (0.45 + hit))
        paint(rgb, c["canvas"], canvas * near * (1 - spar) * show * (hit + 0.25 * burst))
        if act == 1:  # the second mill, against the first
            spar, canvas = sails(wheel, -st["turn"] + 0.4, width, fan)
            paint(rgb, c["sky"], (spar + 0.55 * canvas * (1 - spar)) * (p[:, 2] < -0.15) * show * (hit + 0.25 * burst))
    if out > 0.02:
        spar, canvas = sails(wheel, st["pale"], 0.16)
        above = near * (at.y > -0.15)
        paint(rgb, c["sail"], np.maximum(spar, canvas) * above * out * alive * s.hero_light
                            * (0.40 + 0.6 * voice.level) * k["sails"])
    f.light("laugh", c["canvas"], 0.2 + 0.8 * voice.level)
