"""Crash: you are lying on the sea bed, looking up at a wave as it breaks over you.

The ceiling of the cube is the skin of the sea, thin and silver. Swells roll across it, one to a
kick, and drag cold shafts of light down through the dark. The hero is the lead: each note is a
bar of silver glass, wrapped over the frame like the lip of a wave. It steps on round the roll with
each note, leans with the pitch, and as it dies the glass breaks up into foam.

In the breakdown you hold your breath: a slow net of light on blue, and bubbles leaving. The build
sucks the sea off the floor and rears it up one side until it hangs over the top. Then nothing.
The drop is the crash: the ceiling falls as one thin blade, and where it hits the floor a splash opens,
a hollow ball of glass growing through the frame, throwing drops up the posts that hang and fall back.
Then the water itself, always a solid with hard sides and black sea around it: a breaker rolling over
you with a bubble of air knocked through it; two panes of glass that flash silver only where they cross;
the undertow, one block dragged to and fro with foam running ahead of it; two barrels turning against
each other. The second crash is two seas meeting: two splashes, brightest where they cut each other.
"""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score, Walkers, ball, inside, skin, slab, turned

API = 1
SONG = {"title": "Crash", "artist": "Above & Beyond", "bpm": 131.58, "seconds": 278}
SWATCHES = {"silver": "#dcefff", "glass": "#12b9b0", "deep": "#0632a8", "abyss": "#0a1470", "foam": "#ffffff"}
KNOBS = {"lead": Knob(1.0, 0, 1.4), "foam": Knob(1.0, 0, 1.6), "roll": Knob(1.0, 0.3, 2.0)}
PADS = {"crash": Pad("fire", "foam"), "swell": Pad("fire", "glass")}
STEPS = 8  # notes to go once over the roll


def setup(cube):
    at = Place(cube)
    for name in ("x", "y", "z", "up", "lane", "grain"):
        setattr(at, name, getattr(at, name).astype(np.float32))
    return {
        "paint": np.zeros((5, cube.n), np.float32),
        "xyz": cube.xyz.astype(np.float32), "flecks": Walkers(cube, 5), "wave": 0.12 * np.sin(3 * at.z),
        "hero": Hero("lead", 330, 1300), "score": Score(), "at": at,
        # The roll of a wave, seen from its side. Two of them, for when the seas cross.
        "roll": (np.arctan2(at.y, at.x) / np.float32(TAU)) % 1.0, "cross": (np.arctan2(at.y, at.z) / np.float32(TAU)) % 1.0,
        "spin": 0.0, "drift": 0.0, "swells": [], "notes": [], "step": 0, "thump": 0.0, "fizz": 0.0,
        "fall": 99.0, "rear": 0.0, "calm": 0.0, "pull": 0.0, "bubble": 0.0,
    }


def ring(a, b):
    """How far apart two angles are, in turns."""
    return np.abs((a - b + 0.5) % 1.0 - 0.5)


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear = s.ear
    if f.discontinuity:
        st["swells"].clear(), st["notes"].clear()
        st.update(fall=99.0, fizz=0.0, rear=0.0)
    way = 0 if f.freeze else -1 if f.reverse else 1
    beats = f.dt / s.span
    alive = float(min(1.0, 3 * f.energy))
    # Light is added up per colour, and mixed into rgb twice: the sea, then what's on top of it
    paint = st["paint"]
    paint[:] = 0
    silver, glass, deep, abyss, foam = paint
    palette = np.stack([c[n] for n in ("silver", "glass", "deep", "abyss", "foam")])
    storm, drive = float(s.storm), float(s.drive)
    second = s.drops >= 2 and s.drops % 2 == 0

    def ease(name, to, up, down=None):
        st[name] = float(st[name] + (to - st[name]) * (1 - np.exp(-beats / (up if to > st[name] else down or up))))

    if s.drop or f.pad["crash"].pressed:
        st["fall"], st["fizz"] = 0.0, 1.0
        st["swells"].clear()
        st["notes"].clear()
    st["fall"] += beats
    fall = st["fall"]
    st["thump"] = 1.0 if ear.beat else st["thump"] * float(np.exp(-beats / 0.4))
    st["fizz"] = float(max(st["fizz"] * np.exp(-beats / 10), 0.12 * storm))
    if ear.snap and storm > 0.5:
        st["fizz"] = min(1.0, st["fizz"] + 0.07)
    ease("calm", alive * (drive < 0.5), 4.0, 1.0)
    calm = st["calm"]
    build = np.clip(1.08 - s.togo / 24, 0, 1) if s.togo < 24 else 0.0
    ease("rear", build * (storm < 0.6), 1.0, 0.3)
    rear = st["rear"]
    st["drift"] += way * beats * 0.05
    st["spin"] += way * beats * k["roll"] * (0.055 + 0.06 * st["thump"]) * (0.3 + 0.7 * storm)
    st["bubble"] += way * beats * 0.11
    drift = st["drift"]

    # --- the skin of the sea -----------------------------------------------------------
    quiet = (1 - storm) * (1 - 0.9 * rear)
    # Each kick sends a swell across the ceiling, and a shaft of light sinks under it
    if ear.beat and drive > 0.4 or f.pad["swell"].pressed:
        st["swells"] = st["swells"][-2:] + [0.0]
    st["swells"] = [v + beats for v in st["swells"] if v < 4.5]
    lid = np.clip((g.y - 0.90) * 14, 0, 1)
    if quiet > 0.02:
        ripple = 0.5 + 0.5 * np.sin(5 * g.x + 3 * g.z + TAU * 2 * drift) * np.sin(4 * g.z - 2 * g.x - TAU * drift)
        deep += lid * np.clip((ripple - 0.70) * 10, 0, 1) * 0.55 * alive * quiet  # glints, not a lid of light
        sink = np.clip(np.exp(-(1 - g.up) / 0.30) * 1.15 - 0.15, 0, 1) * (1 - lid)  # light doesn't reach far down here
        across = g.x + st["wave"]
        for v in st["swells"]:
            front = -1.25 + 0.75 * v
            roll = np.clip((0.15 - np.abs(across - front)) * 14, 0, 1) * min(1.0, 4.5 - v)
            silver += roll * lid * quiet * 0.75
            glass += roll * sink * quiet * 0.45

    # --- holding your breath --------------------------------------------------------------
    if calm > 0.01:
        a = np.sin(4.2 * g.x + 2.1 * g.y + TAU * drift * 1.3) + np.sin(3.7 * g.z - 2.9 * g.y - TAU * drift)
        b = np.sin(2.6 * (g.x + g.z) + 3.1 * g.y + TAU * drift * 0.7)
        net = np.exp(-np.abs(a + b) / 0.22)
        low = calm * (1 - 0.85 * rear)
        mesh = np.clip((net - 0.52) * 6, 0, 1)  # threads of light with black between them
        abyss += mesh * low * 0.5
        glass += mesh * low * 0.62 * np.clip((g.up - 0.35) * 3, 0, 1)
        # Bubbles go up the posts, a few at a time
        gap = (st["bubble"] * (0.7 + 0.6 * g.lane) + g.lane * 7 - g.up) % 1.0
        silver += np.exp(-np.square((gap - 0.5) / 0.022)) * g.post * (g.lane < 0.5) * low * 0.8

    # --- the sea draws back, and rears up ------------------------------------------------------
    if rear > 0.02:
        # Along the wave: up the near side, then over the top
        path = np.where(g.x < -0.72, g.up * 0.62, np.where(g.y > 0.72, 0.62 + 0.19 * (g.x + 1), 9.0))
        head = rear * 1.02
        wet = np.clip((head - path) * 12, 0, 1)
        lip = np.exp(-np.square((head - path) / 0.045))
        rush = np.clip(np.sin(TAU * (3 * path - 9 * drift + 0.5 * g.lane)) * 6 - 1, 0, 1)  # racing slugs of water
        sea = wet * rush * alive
        deep += 0.9 * sea
        glass += 0.35 * sea
        silver += lip * alive * (0.7 + 0.5 * ear.air)

    # --- inside the barrel --------------------------------------------------------------------
    scene = (s.scene + 2 * second) % 4
    slow = np.square(np.sin(TAU * (g.grain + drift * (0.6 + 2.2 * g.grain))))  # each grain in its own time
    if storm > 0.01:
        xyz = st["xyz"]
        way_round = st["cross"] if second else st["roll"]
        side = g.x if second else g.z
        turn = (way_round - st["spin"] + 0.10 * side) % 1.0
        push = storm * (0.6 + 0.4 * st["thump"])
        if scene == 0:  # a breaker: one wedge of water going over you, a bubble of air knocked through it
            wall = np.clip((turn - 0.815) * 50, 0, 1)
            lip = turn > 0.965
            a = TAU * (st["spin"] - 0.11)
            air = [np.cos(a), np.sin(a), 0.9 * np.sin(TAU * drift * 2.5)]
            hole = ball(xyz - np.array([air[2], air[1], air[0]] if second else air, np.float32), 0.5)
            wall = wall * (1 - inside(hole))
            deep += wall * push * 1.1
            glass += (wall * 0.25 + skin(hole, 0.07) * (turn > 0.75)) * push
            silver += lip * wall * push * 0.8
        elif scene == 1:  # two panes of glass turning through the dark, silver only where they cross
            one = inside(slab(turned(xyz, roll=TAU * st["spin"], yaw=0.5), 0.075))
            two = inside(slab(turned(xyz, pitch=TAU * st["spin"] * 0.7 + 1.0), 0.075))
            glass += one * push * 0.75
            deep += two * push * 1.2
            silver += inside(np.maximum(1 - one, 1 - two) - 0.5) * push
        elif scene == 2:  # the undertow: one block dragged across, held, and dragged back
            st["pull"] = float(np.sin(TAU * (s.since if s.since < 900 else 2.2 * f.t) / 8))
            place = side - 1.15 * st["pull"] + 0.35 * g.y
            block = inside(np.abs(place) - 0.20)
            deep += block * push
            silver += skin(np.abs(place) - 0.20, 0.05) * push * 0.6
            st["flecks"].move(beats * (0.10 + 0.45 * st["thump"]))
            foam += st["flecks"].light(0.17).max(axis=1) * storm * 0.8 * k["foam"]
        else:  # two barrels turning against each other, bright where they meet
            other = ((st["roll"] if second else st["cross"]) + st["spin"]) % 1.0
            one, two = np.clip((turn - 0.90) * 50, 0, 1), np.clip((0.10 - other) * 50, 0, 1)
            glass += one * push * 0.7
            deep += two * push * 1.1
            silver += one * two * push

    # What's left of the crash: foam hanging in the water, fizzing out grain by grain
    fizz = st["fizz"] * k["foam"]
    if fizz > 0.01:
        foam += (g.grain < 0.12 * fizz) * slow**2 * alive * 0.8

    # Everything makes way for the lead
    hush = np.clip((s.togo - 0.9) * 2.5, 0, 1) if s.togo < 4 and fall > 4 else 1.0  # the last beat is dark
    rgb += paint.T @ palette * ((1 - 0.62 * h.shine * min(1.0, k["lead"])) * s.light * (0.55 + 0.45 * min(1.0, max(storm, calm) if s.since > 128 else 1.0)) * hush)
    paint[:] = 0

    # --- the crash itself -----------------------------------------------------------------------
    if fall < 7:
        # The ceiling comes down in a beat, faster and faster, then the splash opens where it hit
        way_in = 1 - min(1.0, fall / 0.8) ** 1.8
        blade = (np.abs(g.x) - 1.25 * way_in) if second else (g.y + 0.22 * g.x * way_in - 1.25 * (2 * way_in - 1))
        rgb *= min(1.0, 0.05 + 0.14 * fall)
        if fall < 1.1:
            hit = inside(np.abs(blade) - 0.09)
            silver += hit * 0.75
            glass += inside(np.abs(blade - 0.17) - 0.08) * 0.8
        if fall > 0.7:
            age = fall - 0.7
            size, fade = 0.35 + 2.7 * (1 - float(np.exp(-age / 1.8))), float(np.clip((6.3 - age) / 3, 0, 1))
            xyz = st["xyz"]
            if second:  # two seas: brightest where the two splashes cut each other
                left, right = ball(xyz - np.float32([-1.2, -1.2, 0]), size), ball(xyz - np.float32([1.2, -1.2, 0]), size)
                glass += skin(left, 0.24) * fade
                deep += skin(right, 0.24) * fade * 1.3
                silver += inside(np.maximum(np.abs(left), np.abs(right)) - 0.20) * fade
            else:
                splash = ball(xyz - np.float32([0.5, -1.25, 0.4]), size)
                glass += inside(np.abs(splash + 0.17) - 0.24) * fade
                silver += inside(np.abs(splash) - 0.07) * fade
            # Drops thrown up the posts: they climb, hang, and fall back
            throw = 0.45 + 0.5 * g.lane
            high = throw * (1 - np.square((age - 2.4 * throw) / (2.4 * throw)))
            foam += inside(np.abs(g.up - high) - 0.035, 0.01) * g.post * (high > 0) * k["foam"]

    # --- the lead: bars of glass that break ----------------------------------------------------------
    if h.note:
        st["step"] += -1 if f.reverse else 1
        st["notes"] = st["notes"][-5:] + [[0.0, (0.625 - st["step"] / STEPS) % 1.0, h.pitch - 0.45]]
    for one in st["notes"]:
        newest = one is st["notes"][-1]
        one[0] += 0.0 if newest and h.on else beats
        if one[0] > 1.4:
            continue
        lean = one[1] + 0.16 * float(one[2]) * g.z
        bar = np.clip((0.062 * f.size - ring(st["roll"], lean)) * 28, 0, 1)
        core = np.clip((0.034 * f.size - ring(st["roll"], lean)) * 40, 0, 1)  # silver heart, glass rim
        whole = float(np.exp(-one[0] / 0.35))
        broken = np.clip((float(np.exp(-one[0] / 0.55)) - g.grain) * 8, 0, 1)
        seen = broken * alive * k["lead"] * s.hero_light * float(hush)
        bar, core = bar * seen, core * seen
        silver += 1.2 * whole * core
        glass += (0.6 + 0.35 * whole) * bar
    rgb += paint.T @ palette
    f.light("crash", c["foam"], 0.2 + 0.8 * rear)
    f.light("swell", c["glass"], 0.2 + 0.8 * st["thump"])
