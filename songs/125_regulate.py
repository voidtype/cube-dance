"""A black lowrider out on a warm night. The cube is the car, and it rides on hydraulics.

The body: a bar of candy paint that slopes from corner to corner on four springs. Each beat throws a
different pair of wheels up, so one side leaps to the roof while the other sits on the road.
The chrome (hero): the singing lead is one white glint that slides along the trim, a new edge for each
note, and flares into a star in the corner lacing when it gets there. High notes pull it to the roof.
The street: sodium lamps rake over the frame front to back like a windscreen, palms stand up in the
corners with the lacing as their fronds, and sixteen rounds load along the roof, one a beat.
The story: it starts parked in the dark, with one lamp passing and the chrome catching it. The beat turns
the underglow on. On the first chorus the whole car stands on its tail: one solid wedge of hot paint, cut
hard on the slant, that peels off the road and slams back down in sparks. On the second it goes up on
three wheels and the wedge spins in quarter turns, with headlights stabbing out of the dark half. After
that every eight bars throws another wheelstand, and the paint goes cherry, two-tone, then midnight cobalt.
Wherever two solids cross, a lamp or a headlight cutting the paint, the frame turns to chrome.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside

API = 1
SONG = {"title": "Regulate", "artist": "Warren G", "bpm": 95.41, "seconds": 248}
SWATCHES = {"plum": "#a800d8", "cherry": "#ff0824", "cobalt": "#0a48ff", "teal": "#00c8b0", "sodium": "#ff8a1c",
            "chrome": "#e8f4ff", "palm": "#12c860", "night": "#101a60"}
KNOBS = {"bounce": Knob(1.0, 0, 1.4), "chrome": Knob(1.0, 0, 1.4), "street": Knob(1.0, 0, 1.4)}
PADS = {"hop": Pad("fire", "cherry"), "three wheel": Pad("hold", "plum")}

# Wheels are front left, front right, back left, back right. Which pair goes up on each beat of the bar.
SWITCHES = np.array([[1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 1, 0], [0, 1, 0, 1]], float)
CORNERS = np.array([[1, 1, 0, 0], [1, 0, 0, 1], [0, 0, 1, 1], [0, 1, 1, 0]], float)


def setup(cube):
    at = Place(cube)
    right, front = np.clip((at.x + 1) / 2, 0, 1), np.clip((at.z + 1) / 2, 0, 1)
    wheels = np.stack((front * (1 - right), front * right, (1 - front) * (1 - right), (1 - front) * right), 1)
    crown = at.corner & (at.y > 0)
    return {"hero": Hero("lead", 300, 1000), "score": Score(), "at": at,
            "xyz": cube.xyz.astype(np.float32), "far": np.square(cube.xyz).sum(1).astype(np.float32),
            "scene": 0, "stand": 0, "chorus": False, "wild": 0.0, "grille": at.z > 0.8,
            "wheels": wheels.astype(np.float32), "crown": crown,
            "lace": np.exp(-np.square(at.gaps / 0.17)).T.astype(np.float32).copy(),
            "rake": at.z - 0.45 * at.y,
            "floor": np.clip((-0.86 - at.y) * 12, 0, 1), "roof": np.clip((at.y - 0.86) * 12, 0, 1),
            "slot": np.floor(at.around * 16).astype(int) % 16,
            "gap": np.abs(at.around * 16 % 1 - 0.5) < 0.30,
            "high": np.zeros(4), "speed": np.zeros(4), "up": np.zeros(4), "hold": 0.0,
            "road": 0.15, "turn": 0.0, "thump": 0.0, "crack": 0.0, "slam": 9.0, "slammed": True, "glow": 0.0,
            "from": 0, "to": 4, "go": 1.0, "usual": 0.4, "last": 9.0, "count": 0, "legs": [], "rounds": 0, "show": np.array([1.0, 0, 0, 0])}


def headlight(st, heading, lift, spread):
    """A hard cone from the middle of the car, lit where the frame cuts it."""
    aim = np.array([np.cos(heading) * np.cos(lift), np.sin(lift), np.sin(heading) * np.cos(lift)], np.float32)
    ahead = st["xyz"] @ aim
    wide = np.sqrt(np.maximum(st["far"] - ahead * ahead, 0))
    return inside(np.where(ahead > 0, wide - spread * ahead, 9.0), 0.03)


def render(f, rgb):
    st, k, c = f.state, f.knob, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["legs"].clear()
        st["high"][:] = st["speed"][:] = st["up"][:] = 0
        st["slam"], st["slammed"], st["rounds"] = 9.0, True, 0
    alive = min(1.0, 3 * f.energy)
    second = s.drops >= 2
    started = np.clip((s.opened - 2) / 4, 0, 1)
    st["glow"] += (started * alive * (0.6 + 0.4 * ear.drive) - st["glow"]) * (1 - np.exp(-beats / 1.5))
    # How wild it is. The deck knows a chorus; with no deck, it's the 32 bars after a drop while the beat holds.
    phrase = f.track.phrase if f.track else None
    chorus = phrase.kind == "chorus" if phrase else s.drops > 0 and s.since < 128
    wild = min(1.0, 1.15 * ear.drive) * (1.0 if chorus else 0.5 if second else 0.35)
    st["wild"] = 1.0 if s.drop else st["wild"] + (wild - st["wild"]) * (1 - np.exp(-beats / 2.5))
    glow, storm = st["glow"], st["wild"]

    # One scene at a time: lamps, palms, rounds, and doughnuts once the second chorus has come
    pick = s.scene % 4 if second else s.scene % 3
    pick = ((3, 1, 2, 0) if second else (0, 1, 2, 0))[pick]
    if f.pad["three wheel"].held:
        pick = 3
    if s.opened < 4:
        pick = 0
    st["show"] += ((np.arange(4) == pick) - st["show"]) * (1 - np.exp(-beats / 0.8))
    lamps, palms, clip, spin = st["show"]

    # --- the hydraulics ---------------------------------------------------------------
    st["thump"] = 1.0 if ear.beat else st["thump"] * np.exp(-beats / 0.35)
    st["crack"] = 1.0 if ear.snap else st["crack"] * np.exp(-beats / 0.3)
    st["slam"] += beats
    st["hold"] -= beats
    if s.drop or f.pad["hop"].pressed:
        st["slam"], st["slammed"] = 0.0, False
        st["speed"][:] = 9.0
        st["stand"], st["scene"] = 1 + (s.drops >= 2), s.scene
        st["glow"] = max(st["glow"], 0.9 * alive)
    elif s.scene != st["scene"]:
        st["scene"] = s.scene
        if storm > 0.62 and s.since > 20 and ear.drive > 0.5:  # the chorus goes on: another wheelstand
            st["slam"], st["slammed"], st["stand"] = 0.0, False, 1 + (second and s.scene % 2 == 0)
            st["speed"][:] = 9.0
    st["last"] += beats
    if (ear.beat or ear.kick or ear.snap) and st["last"] > 0.8 and s.opened >= 4:  # loose in the verses
        st["last"], st["thump"] = 0.0, 1.0
        st["count"] += 1
        st["rounds"] = (st["rounds"] + 1) % 17
        pairs = CORNERS if pick == 2 else SWITCHES
        st["up"][:] = pairs[st["count"] % 4] * (0.7 + 0.5 * storm)
        st["hold"] = 0.55
    if st["hold"] < 0:
        st["up"][:] = 0
    goal = st["up"].copy()
    st["turn"] += beats * (1 / 8) * spin
    if spin > 0.05:  # one wheel in the air, and the high side goes round
        round_ = np.array([0.125, 0.375, 0.875, 0.625])
        lean = 0.5 + 0.5 * np.cos(2 * np.pi * (st["turn"] - round_))
        goal = goal * (1 - spin) + spin * (1.15 * lean**1.5 + 0.18 * st["thump"])
    if st["slam"] < 1.5:
        goal[:] = 1.15
    elif not st["slammed"]:
        st["slammed"] = True
        st["speed"][:] = -9.0
    goal *= k["bounce"] * min(1.0, alive * 1.5)
    step = min(beats, 0.25) / 3
    for _ in range(3):  # springs, a little underdamped so the body wobbles as it settles
        st["speed"] += step * (90 * (goal - st["high"]) - 8.5 * st["speed"])
        st["high"] += step * st["speed"]
    np.clip(st["high"], -0.12, 1.25, out=st["high"])
    level = -0.84 + 1.72 * (st["wheels"] @ st["high"])

    off = g.y - level
    air = np.clip((level + 0.84) / 1.7, 0, 1)
    body = np.clip((0.21 - np.abs(off)) * 30, 0, 1)
    trim = np.clip((0.045 - np.abs(off - 0.255)) * 40, 0, 1) * (air > 0.12)
    # In the verses the paint only catches the light on the grille and where the car is off the road
    seen = body * np.clip((air - 0.10) * 12, np.maximum(np.clip((storm - 0.5) * 2.5, 0, 1), 0.4 * st["grille"]), 1)
    st["chorus"] = storm > (0.6 if st["chorus"] else 0.7)
    if second:  # cherry, then two-tone with the split going round, and cobalt for the verses between
        paint = c["cobalt"] * 1.15 if not st["chorus"] else c["cherry"]
        if st["chorus"] and s.scene % 2:
            way = 2 * np.pi * st["road"] / 4 + 0.8
            paint = np.where((g.x * np.cos(way) + g.z * np.sin(way) > 0)[:, None], c["cherry"], c["cobalt"] * 1.15)
    else:
        paint = c["plum"] + (c["cherry"] - c["plum"]) * 0.35 * storm
    flake = 0.6 + 0.4 * np.square(np.sin(3.1 * f.t * (0.3 + g.grain) + 90 * g.grain))
    rgb += paint * (seen * flake * glow * (0.5 + 0.45 * storm + 0.4 * st["thump"]))[:, None]
    rgb += c["chrome"] * (trim * glow * (0.10 + 0.4 * st["thump"]))[:, None]

    # Underglow: only under the side that has left the ground
    rgb += c["teal"] * (st["floor"] * np.clip((air - 0.35) * 8, 0, 1) * glow * (0.35 + 0.5 * ear.rumble))[:, None]

    # --- the street ---------------------------------------------------------------------
    st["road"] += beats / (6 - 2 * storm) * (-1 if f.reverse else 1) * (not f.freeze)
    near = 1.6 - 3.2 * (st["road"] % 1.0)
    if lamps > 0.02:  # a sheet of lamplight with two hard sides and a thin one chasing it
        behind = st["rake"] - near
        lamp = np.maximum(np.clip((0.13 - np.abs(behind)) * 30, 0, 1),
                          0.6 * np.clip((0.03 - np.abs(behind - 0.34)) * 60, 0, 1)) * (g.y > -0.8)
        bright = lamp * alive * k["street"] * lamps * (0.6 + 0.35 * started)
        rgb += c["sodium"] * bright[:, None]
        rgb += c["chrome"] * (bright * body)[:, None]
    if palms > 0.02:  # two trees at a time slip past, trunk then fronds
        by = (st["road"] * 2 + (g.z < 0) * 0.5) % 1.0
        grow = np.clip(np.minimum(by * 3.5, (1 - by) * 5), 0, 1.2)  # drawn up from the road, then gone
        there = 0.9 * np.clip((grow * 2.1 - 1.05 - g.y) * 12, 0, 1)
        sway = 0.7 + 0.3 * np.sin(5 * (g.x + g.z) + 2.2 * f.t)
        trunk = (g.post & ~g.corner & (np.sin(19 * g.y) > -0.2)) * 0.5
        rgb += c["palm"] * ((st["crown"] * sway * (0.65 + 0.35 * st["crack"]) + trunk)
                            * there * palms * glow * k["street"])[:, None]
    if clip > 0.02:  # sixteen in the clip and one in the hole
        n = st["rounds"]
        lit = st["roof"] * st["gap"] * (st["slot"] < n)
        new = st["roof"] * st["gap"] * (st["slot"] == n - 1) * st["thump"]
        rgb += c["sodium"] * ((0.8 * lit + new) * clip * glow)[:, None]
        if n == 0:
            rgb += c["sodium"] * (st["roof"] * st["thump"] * clip * glow)[:, None]
    if spin > 0.02:  # headlights swinging round: two hard cones from the middle of the car, one long, one low
        way = 2 * np.pi * st["turn"]
        for tilt, wide, tone in ((0.22, 0.27, c["sodium"]), (-0.18, 0.17, c["chrome"] * 0.8)):
            beam = headlight(st, way + np.pi * (tilt < 0), tilt, wide) * spin * glow
            rgb += tone * (beam * (0.65 + 0.3 * st["thump"]))[:, None]
            rgb += c["chrome"] * (beam * body * 0.6)[:, None]

    # The drop: the car stands up as one solid on the beat, and comes down a beat and a half later in sparks
    gone = st["slam"]
    if gone < 6:
        if gone < 1.5:
            rgb *= 0.04  # nothing else on the street
            peel = -0.1 + 2.1 * np.clip((gone - 0.35) / 1.0, 0, 1) ** 1.5  # the road drops away from under it
            if st["stand"] == 1:  # up on its tail, nose to the front corners
                rise = 0.95 * g.z + 0.25 * g.x - 0.1
                coat = c["plum"] * 0.7 + c["cherry"] * 0.6
            else:  # up on three wheels, a quarter turn every half beat
                way = np.pi / 4 + (np.pi / 2) * int(gone * 2)
                rise = 0.8 * (g.x * np.cos(way) + g.z * np.sin(way)) * 1.4 + 0.05
                coat = c["cherry"] * 1.2
            deep = rise - g.y
            solid = np.clip(deep * 30, 0, 1) * np.clip((g.y - (peel - 1.0) - 0.45 * rise) * 20 + (gone < 0.35) * 99, 0, 1)
            rgb += coat * (solid * 1.25)[:, None]
            rgb += c["chrome"] * (np.clip((0.05 - np.abs(deep)) * 40, 0, 1) * 1.2)[:, None]
            if st["stand"] == 2:  # headlights out of the dark side, chrome where they cut the paint
                beam = headlight(st, way + np.pi, 0.42, 0.24)
                rgb += (c["sodium"] + c["chrome"] * solid[:, None]) * (beam * 1.1)[:, None]
        else:
            hit = gone - 1.5
            rgb += c["chrome"] * (st["floor"] * np.exp(-hit / 0.5))[:, None]
            reach = 1.9 * np.sin(min(hit / 2.6, 1) * np.pi)  # thrown up, then falling back
            spray = (g.grain > 0.8) * np.clip((reach * (0.4 + 0.6 * g.lane) - (g.y + 1)) * 12, 0, 1)
            rgb += c["sodium"] * (spray * np.exp(-hit / 1.6) * 1.2)[:, None]

    # Everything makes way for the chrome
    rgb *= (1 - 0.5 * h.shine * min(1.0, k["chrome"]) * (gone > 1.5)) * s.light

    # --- the chrome ---------------------------------------------------------------------
    if h.note:
        here = st["to"]
        turns = [here ^ d for d in (4, 2, 1) if here ^ d != st["from"]]
        tops = f.cube.corner_xyz[turns, 1] > 0
        want = h.pitch > st["usual"]  # above or below where the tune has been lately
        st["usual"] += (h.pitch - st["usual"]) * 0.2
        fits = [q for q, top in zip(turns, tops) if top == want] or turns
        st["from"], st["to"], st["go"] = here, int(fits[s.ear.beats % len(fits)]), 0.0
        st["legs"] = st["legs"][-3:] + [[here, st["to"], 0.0, 0.0]]
    shine = k["chrome"] * alive * s.hero_light
    for leg in st["legs"]:
        last = leg is st["legs"][-1]
        leg[2] += beats
        leg[3] += 0.0 if last and h.on else beats
        slide = 1 - np.exp(-leg[2] / 0.16)  # portamento: quick away, easing into the note
        fade = np.exp(-leg[3] / 0.3)
        if fade < 0.02:
            continue
        for a, b in ((leg[0], leg[1]), (leg[0] ^ 7, leg[1] ^ 7))[:1 + (storm > 0.6 and second)]:
            idx, along = f.cube.route(a, b)
            back = slide * 1.05 - along
            streak = np.clip((back + 0.02) * 40, 0, 1) * np.where(back < 0.16, 1, 0.45 * np.clip((0.2 + 0.8 * np.exp(-leg[2] / 0.5) - back) * 25, 0, 1))
            tone = c["chrome"] * (1.25 * shine) * (0.65 + 0.35 * h.level if last else 0.45)
            rgb[idx] += tone * (streak * fade)[:, None]
            near = st["lace"][b] > 0.01
            flare = st["lace"][b][near] * np.clip((slide - 0.6) * 3, 0, 1)
            rgb[near] += tone * (flare * fade * (0.6 + 0.4 * np.exp(-leg[2] / 0.5)))[:, None]
    f.light("hop", c["cherry"], 0.3 + 0.7 * st["thump"])
