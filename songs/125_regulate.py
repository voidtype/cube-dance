"""A black lowrider out on a warm night. The cube is the car, and it rides on hydraulics.

The body: a bar of candy paint that slopes from corner to corner on four springs. Each beat throws a
different pair of wheels up, so one side leaps to the roof while the other sits on the road.
The chrome (hero): the singing lead is one white glint that slides along the trim, a new edge for each
note, and flares into a star in the corner lacing when it gets there. High notes pull it to the roof.
The street: sodium lamps rake over the frame front to back like a windscreen, palms stand up in the
corners with the lacing as their fronds, and sixteen rounds load along the roof, one a beat.
The story: it starts parked in the dark, with one lamp passing and the chrome catching it. The beat turns
the underglow on. The first chorus jumps all four wheels to the roof and slams them down in sparks. The
second goes up on three wheels and turns doughnuts, headlights sweeping, and each later chorus gets
a new coat of paint: cherry, then cobalt.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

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
    return {"hero": Hero("lead", 300, 1000), "score": Score(fade=False), "at": at,
            "wheels": wheels.astype(np.float32), "crown": crown,
            "lace": np.exp(-np.square(at.gaps / 0.17)).T.astype(np.float32).copy(),
            "rake": at.z - 0.45 * at.y,
            "floor": np.clip((-0.86 - at.y) * 12, 0, 1), "roof": np.clip((at.y - 0.86) * 12, 0, 1),
            "slot": np.floor(at.around * 16).astype(int) % 16,
            "gap": np.abs(at.around * 16 % 1 - 0.5) < 0.30,
            "high": np.zeros(4), "speed": np.zeros(4), "up": np.zeros(4), "hold": 0.0,
            "road": 0.15, "turn": 0.0, "thump": 0.0, "crack": 0.0, "slam": 9.0, "slammed": True, "glow": 0.0,
            "from": 0, "to": 4, "go": 1.0, "usual": 0.4, "last": 9.0, "count": 0, "legs": [], "rounds": 0, "show": np.array([1.0, 0, 0, 0])}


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
    st["glow"] += (started * alive * (0.6 + 0.4 * s.drive) - st["glow"]) * (1 - np.exp(-beats / 1.5))
    glow, storm = st["glow"], s.storm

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
    body = np.clip((0.24 - np.abs(off)) * 9, 0, 1)
    trim = np.exp(-np.square((off - 0.21) / 0.05))
    paint = c[("cobalt", "plum", "cherry")[s.drops % 3]] if second else c["plum"] + (c["cherry"] - c["plum"]) * 0.35 * storm
    flake = 0.6 + 0.4 * np.square(np.sin(3.1 * f.t * (0.3 + g.grain) + 90 * g.grain))
    rgb += paint * (body * flake * glow * (0.42 + 0.25 * storm + 0.35 * st["thump"]))[:, None]
    rgb += c["chrome"] * (trim * glow * (0.12 + 0.25 * st["thump"]))[:, None]

    # Underglow on the road: it spreads and softens as that side of the car leaves the ground
    air = np.clip((level + 0.84) / 1.7, 0, 1)
    rgb += c["teal"] * (st["floor"] * air * glow * (0.25 + 0.5 * ear.rumble))[:, None]

    # --- the street ---------------------------------------------------------------------
    st["road"] += beats / (6 - 2 * storm) * (-1 if f.reverse else 1) * (not f.freeze)
    near = 1.9 - 3.8 * (st["road"] % 1.0)
    behind = st["rake"] - near
    lamp = np.where(behind < 0, np.exp(-np.square(behind / 0.07)), np.exp(-behind / 0.16)) * np.clip((g.y + 0.9), 0, 1)
    rgb += c["sodium"] * (lamp * alive * k["street"] * (0.55 - 0.2 * storm + 0.3 * lamps * storm)
                          * (0.25 + 0.75 * lamps) * (0.6 + 0.4 * started))[:, None]
    if palms > 0.02:  # two trees at a time slip past, trunk then fronds
        by = (st["road"] * 2 + (g.z < 0) * 0.5) % 1.0
        there = np.sin(np.pi * by) ** 1.5
        sway = 0.7 + 0.3 * np.sin(5 * (g.x + g.z) + 2.2 * f.t)
        trunk = (g.post & (g.y > -0.3)) * (0.22 + 0.2 * (np.sin(38 * g.y) > 0))
        rgb += c["palm"] * ((st["crown"] * sway * (0.65 + 0.35 * st["crack"]) + trunk)
                            * there * palms * glow * k["street"])[:, None]
    if clip > 0.02:  # sixteen in the clip and one in the hole
        n = st["rounds"]
        lit = st["roof"] * st["gap"] * (st["slot"] < n)
        new = st["roof"] * st["gap"] * (st["slot"] == n - 1) * st["thump"]
        rgb += c["sodium"] * ((0.55 * lit + new) * clip * glow)[:, None]
        if n == 0:
            rgb += c["sodium"] * (st["roof"] * st["thump"] * clip * glow)[:, None]
    if spin > 0.02:  # headlights swinging round
        away = np.abs((g.around - st["turn"] + 0.5) % 1.0 - 0.5)
        beam = np.exp(-np.square(away / 0.045)) * np.clip(1.1 - 0.5 * np.abs(g.y + 0.2), 0, 1)
        rgb += (c["sodium"] * 0.4 + c["chrome"] * 0.45) * (beam * spin * glow * 0.8)[:, None]

    # The drop: up on the beat, down a beat and a half later in a shower of sparks
    gone = st["slam"]
    if gone < 6:
        jump = np.exp(-gone / 0.25)
        rgb += (paint * 1.05 + c["chrome"] * 0.06) * ((np.abs(off) < 0.24 + 1.6 * jump) * jump)[:, None]
        if gone > 1.5:
            hit = gone - 1.5
            rgb += c["chrome"] * (st["floor"] * np.exp(-hit / 0.5))[:, None]
            reach = 1.9 * np.sin(min(hit / 2.6, 1) * np.pi)  # thrown up, then falling back
            spray = (g.grain > 0.8) * np.clip((reach * (0.4 + 0.6 * g.lane) - (g.y + 1)) * 5, 0, 1)
            rgb += c["sodium"] * (spray * np.exp(-hit / 1.6) * 1.2)[:, None]

    # Everything makes way for the chrome
    rgb *= (1 - 0.5 * h.shine * min(1.0, k["chrome"])) * s.light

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
        for a, b in ((leg[0], leg[1]), (leg[0] ^ 7, leg[1] ^ 7))[:1 + (storm > 0.6)]:
            idx, along = f.cube.route(a, b)
            back = slide * 1.05 - along
            streak = np.where(back < 0, np.exp(-np.square(back / 0.05)), np.exp(-back / (0.10 + 0.5 * np.exp(-leg[2] / 0.5))))
            tone = c["chrome"] * (1.25 * shine) * (0.65 + 0.35 * h.level if last else 0.45)
            rgb[idx] += tone * (streak * fade)[:, None]
            near = st["lace"][b] > 0.01
            flare = st["lace"][b][near] * np.clip((slide - 0.6) * 3, 0, 1)
            rgb[near] += tone * (flare * fade * (0.6 + 0.4 * np.exp(-leg[2] / 0.5)))[:, None]
    f.light("hop", c["cherry"], 0.3 + 0.7 * st["thump"])
