"""Inside a red tower, a windmill is driven by the bass; outside, its island floats free.

The bass is the hero: every note knocks the hard-edged sails round by one cog, each with a white
spar and a red canvas behind it. The first verse opens with two huge sails facing each other across
the cube, and the mill gains more as it goes. The laugh and the voices throw louvred shutters open on the posts and
millstones drop down them on the beat, while the works change: shutters, a laughing jaw, meshing
cogs, then searchlights hunting the island.
When the song goes to the windmill, the tower vanishes: a tilted slab of green grass with ragged
rock under it drifts in the dark, pale sails turn over it to the singing and gusts of wind walk
the frame. The second time the island has cracked in two and the halves hang at different heights.
Drops: one enormous white sail slams down and is bitten back a notch a beat, to red. The next time
a white and a blue sail scissor through each other and burn green where they cut. The last time the
axle tips over: a rotor strikes opposite posts, white and red, then the other pair, and lifts the island up the
tower while its sails fall away one by one.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, Walkers, cone, inside, turned

API = 1
SONG = {"title": "Feel Good Inc.", "artist": "Gorillaz/De La Soul", "bpm": 138.52, "seconds": 221}
SWATCHES = {"sail": "#fff0c8", "canvas": "#ff2408", "lamp": "#ff8a10", "grass": "#35ff48",
            "rock": "#5a22d8", "sky": "#38a8ff"}
KNOBS = {"sails": Knob(1.0, 0.0, 1.5), "works": Knob(1.0, 0.0, 1.5)}
PADS = {"laugh": Pad("fire", "canvas"), "island": Pad("hold", "grass")}
TAU = 2 * np.pi
SAILS = ((2, 3, 4, 4), (3, 1, 3, 4), (4, 3, 2, 1))  # on the near mill, for each act and scene
FAR = (3, 3, 2, 4)  # on the second mill


def setup(cube):
    at = Place(cube)
    slats = 7
    return {"bass": Hero("bass", 45, 240), "voice": Hero("voice", 300, 1400), "score": Score(), "at": at,
            "slat": np.abs((at.up * slats) % 1 - 0.5) * 2,
            "ragged": 0.25 + 0.55 * cube.rng.random(len(cube.runs))[at.run],
            "goal": 0.0, "turn": 0.0, "speed": 0.0, "pale": 0.0, "out": 0.0, "tip": 0.0, "drift": 0.0,
            "open": np.zeros(4), "window": 0, "grin": 0, "stones": [], "stone": 0, "push": 0.0, "laugh": 0.0, "wind": Walkers(cube, 5), "climb": 0.0, "act": 0, "away": False}


def paint(rgb, tone, amount):
    """Add light only where there is some: most of the cube is dark."""
    lit = np.flatnonzero(amount > 0.004)
    rgb[lit] += tone * amount[lit, None].astype(np.float32)


def sails(wheel, turn, width, count=4):
    """Up to four wedges round the z axle. Gives the spar (leading side) and the canvas behind it."""
    spin = (wheel - float(turn) + 0.1) % TAU
    off = spin % (TAU / 4) - 0.1
    here = spin // (TAU / 4)
    if count == 2:  # a pair faces each other across the axle
        here = here % 2 * 2
    # the canvas trails its spar, so it lies at the end of the quarter before
    behind = (here + 1) % 4 if count != 2 else 2 - here
    return (np.abs(off) < 0.085) * (here < count), (off > TAU / 4 - 0.1 - width) * (behind < count)


def wedge(wheel, lead, width):
    """One solid blade, from its leading side back."""
    return (float(lead) - wheel) % TAU < width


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
    # (the last verse isn't marked as a chorus, so the beat has to be gone too)
    calm = s.calm > (8 if st["act"] == 2 else 2.5) and (not song or song.phrase.kind != "chorus")
    if not s.drops and (song.phrase.kind == "intro" if song else s.calm < 32):
        calm = False  # the opening laugh is in the dark tower
    ease("out", float((calm and s.since > 4) or f.pad["island"].held), 1.2 if s.since > 3 else 0.1)
    if s.drop:
        st["out"] = 0.0  # the tower is back at once
    out, tower = st["out"], 1 - st["out"]
    if f.discontinuity:
        st["act"], st["away"] = 0, False
    st["away"] = st["away"] or out > 0.6
    landed = s.drop and (st["away"] or s.drops == 1)
    if landed and st["away"]:  # only a trip outside brings the next machine
        st["act"], st["away"] = (st["act"] + 1) % 3, False
    act = st["act"]
    scene = s.scene % 4
    if landed:
        st["tip"], st["climb"] = float(act == 2), 0.0
    slam = s.since < 4  # four beats that belong to the drop alone
    after = float(np.clip((s.since - 4) * 2, 0, 1))

    # --- the voice throws the shutters open ----------------------------------------
    st["open"] *= np.exp(-beats / 0.9)
    if voice.note or f.pad["laugh"].pressed:
        st["window"] = (st["window"] + (1 if act != 1 else 3)) % 4
        st["open"][st["window"]] = 1.0
    if f.pad["laugh"].pressed:
        st["grin"] = 1 - st["grin"]
    st["laugh"] = 1.0 if f.pad["laugh"].pressed else st["laugh"] * np.exp(-beats / 0.9)
    gape = st["open"][at.quarter]
    first = 1.0 if s.opened < 4 else 0.0
    louvre = at.post * (st["slat"] < 0.15 + 0.7 * gape) * np.clip(4 * gape - 0.5, 0, 1)
    glow = (0.95 * first + 0.55 * (scene in (0, 3)) * (1 - first)) * tower * alive * k["works"] * after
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
        if scene != 2 and not slam:
            paint(rgb, c["lamp"], stone * 0.8 * tower * alive * k["works"])

    # --- the works, a different machine every eight bars ----------------------------------
    st["push"] = 1.0 if bass.note else st["push"] * np.exp(-beats / 0.5)
    works = tower * alive * k["works"] * after * s.drive
    if scene == 1 and works > 0.02:  # a laughing jaw: two rows of teeth part with the bass
        gap = 0.10 + 0.62 * bass.level
        teeth = (np.abs(np.abs(at.y) - gap) < 0.08) * at.post
        paint(rgb, c["canvas"], teeth * works * 1.1)
    elif scene == 2 and works > 0.02:  # two cogs, top and bottom, geared to the sails
        level = np.abs(at.y) > 0.86 if act else at.y > 0.86  # only the top one the first time
        tooth = (at.around * 8 + np.sign(at.y) * st["turn"] * 8 / TAU) % 1 < 0.42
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
    lift = rotor * tower * after
    hang = max(out, lift)
    above = None
    if hang > 0.02:
        st["drift"] += beats / 32 * way
        d = TAU * st["drift"]
        st["climb"] = min(1.0, st["climb"] + beats / 96 * lift)
        rise = -1.05 + 1.45 * st["climb"] + 0.10 * st["push"]  # each bass note heaves it up
        top = 1.3 * (-0.12 + 0.24 * np.sin(d * 0.7)) * (1 - lift) + rise * lift
        p = turned(f.cube.xyz, yaw=d * 0.5, pitch=0.30 * np.sin(d), roll=0.26 * np.cos(0.8 * d), at=(0, top, 0))
        high = p[:, 1]
        if act == 1 and not lift:  # cracked down the middle, and the halves drift apart
            apart = 0.42 * min(1.0, s.calm / 16)
            high = high - np.where(p[:, 0] > 0, apart, -apart)
        grass = np.abs(high) < 0.09
        rock = (high < -0.09) & (high > -0.09 - st["ragged"] * (1 - 0.5 * lift))
        above = high > 0.09
        paint(rgb, c["grass"], grass * hang * alive * 0.95)
        paint(rgb, c["rock"], rock * hang * alive * (0.36 - 0.12 * lift))
    if out > 0.02:  # gusts of wind walk the frame, faster as the singing swells
        if not f.freeze:
            st["wind"].move(beats * (0.10 + 0.45 * voice.level))
        gust = st["wind"].light(0.17)[:, :5 if act else 3].max(axis=1)
        paint(rgb, c["sky"], gust * out * alive)

    if s.hero_light:
        rgb *= (1 - 0.45 * tower * bass.shine) * s.light

    # --- the sails --------------------------------------------------------------------------------
    if bass.note:
        st["goal"] += way * TAU / 20
    pull = min(f.dt, 0.05)  # a heavy wheel on a spring: it jumps a cog and rocks
    st["speed"] += pull * (420 * (st["goal"] - st["turn"]) - 26 * st["speed"])
    st["turn"] += pull * st["speed"]
    st["pale"] += way * beats * TAU / 32 * (1 + 0.8 * voice.level)
    ease("tip", float(rotor and tower > 0.5), 2.0)
    # Face another side every other scene, so everyone in the room gets the mill
    yaw = TAU / 4 * (s.scene // 2 % 4) * (1 - st["tip"])
    p = turned(f.cube.xyz, yaw=yaw, pitch=-TAU / 4 * st["tip"])
    wheel = np.arctan2(p[:, 1], p[:, 0]) - 0.25 * p[:, 2]  # the sails are pitched, so they twist
    near = p[:, 2] > 0.15
    hit = 0.30 + 0.35 * bass.level + 0.45 * st["push"]
    show = tower * alive * s.hero_light * k["sails"]
    if slam and tower > 0.02:
        beat = int(s.since)
        if act == 0:  # one enormous sail, bitten back a notch a beat; what's lost glows red
            whole = wedge(wheel, st["turn"] + 0.085, 2.7 * f.size)
            left = wedge(wheel, st["turn"] + 0.085, (2.7, 1.9, 1.2, 0.6)[beat] * f.size)
            paint(rgb, c["sail"], left * show)
            paint(rgb, c["canvas"], (whole & ~left) * show * 0.8 * np.exp(-max(0.0, s.since - 1) / 1.5))
        elif act == 1:  # two sails scissor through each other, green where they cut
            wide = (2.5, 2.1, 1.6, 1.0)[beat] * f.size
            snap = way * TAU / 8 * beat
            mine = wedge(wheel, 0.4 + snap, wide) & (p[:, 2] > -0.75)
            other = wedge(wheel, 2.0 - snap, wide) & (p[:, 2] < 0.75)
            paint(rgb, c["sail"], (mine & ~other) * show)
            paint(rgb, c["sky"], (other & ~mine) * show)
            paint(rgb, c["grass"], (mine & other) * show)
        else:  # the rotor strikes two opposite posts, one white and one red, then the other two
            wide = (1.45, 1.25, 1.05, 0.8)[beat] * f.size
            lead = TAU / 8 + wide / 2 + way * TAU / 4 * beat
            one, two = wedge(wheel, lead, wide), wedge(wheel, lead + TAU / 2, wide)
            paint(rgb, c["sail"], one * show)
            paint(rgb, c["canvas"], two * show)
    elif tower > 0.02:
        if not s.drops:
            show *= float(np.clip((s.opened - 4) / 4, 0, 1))
        count = SAILS[act][scene]
        burst = float(np.exp(-max(0.0, s.since - 8) / 5))  # full canvas for the drop, then reefed in
        width = (0.40 + 0.20 * st["push"] + 0.42 * burst + 0.25 * (count < 3 or scene == 2)) * f.size
        deep = p[:, 2] > (-9 if count < 3 else -0.5)  # a lone sail runs right through
        if rotor and above is not None:
            deep = above  # it flies over the island, and has less and less room
        spar, canvas = sails(wheel, st["turn"], width, count)
        spar, canvas = spar * deep, canvas * deep * (1 - spar)
        if act == 1:  # the second mill, against the first; where they cut each other it burns green
            spar2, canvas2 = sails(wheel, -st["turn"] + 0.4, width, FAR[scene])
            back = p[:, 2] < (0.5 if scene != 1 else 9)
            other = np.maximum(spar2, 0.85 * canvas2) * back
            cut = (other > 0) & (spar + canvas > 0)
            spar, canvas, other = spar * ~cut, canvas * ~cut, other * ~cut
            paint(rgb, c["sky"], other * show * (hit + 0.25 * burst))
            paint(rgb, c["grass"], cut * show * (0.5 + hit))
        paint(rgb, c["sail"], spar * show * (0.45 + hit))
        paint(rgb, c["canvas"], canvas * show * (hit + 0.25 * burst))
    if out > 0.02:
        spar, canvas = sails(wheel, st["pale"], 0.16)
        paint(rgb, c["sail"], np.maximum(spar, canvas) * near * above * out * alive * s.hero_light
                            * (0.40 + 0.6 * voice.level) * k["sails"])
    if st["laugh"] > 0.02:  # the pad: two opposite posts grin in red and white teeth, over anything else
        grin = np.flatnonzero(at.post * (at.quarter % 2 == st["grin"]) > 0)
        teeth = (st["slat"][grin] < 0.25 + 0.3 * st["laugh"])[:, None]
        mix = min(1.0, 1.6 * st["laugh"])
        rgb[grin] = rgb[grin] * (1 - mix) + mix * np.where(teeth, c["sail"], c["canvas"])
    f.light("laugh", c["canvas"], 0.2 + 0.8 * voice.level)
