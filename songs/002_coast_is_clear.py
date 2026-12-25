"""A coastguard's lamp stands off-centre inside the cube and burns the fog away, until a gold headland shows.

Four ideas. FOG: cold slate haze lies on every light, thins where the lamp has passed and creeps back.
PANS: the eight corners are the dents of a steel drum. Each chopped note strikes one, chosen by its pitch,
and a mint ring runs out along the bars from it. THE BOAT: we're watching from a deck, so kicks roll the
horizon. THE COAST: a solid gold headland with a slanted cliff cuts one corner off the cube. It only blazes where
the lamp's hard-sided wedge crosses it. Red and green running lights sail the dark bars around it.

Intro: darkness, one thin hard beam, wisps where it passes. Verses take turns: the lamp boring holes in the fog,
the rolling horizon, a signal lamp whose slats snap open in harbour red and green, the big lens with its
beams turning against each other. Before the drop the fog closes in and the lamp goes out. Then the coast is
there at once: half the cube solid gold behind one slanted cliff, the other half black. It crumbles back a step
and the lamp deals out gold blades, two at a time, swapping on every beat. After it, every eight bars are their
own picture: the headland under the wedge; a sun climbing round the posts out of a blue sea, red where it is
still under water; harbour lights; two suns that are solid white only where they overlap. Becalmed, just swell and
pans are left. When the beat returns two shores land either side of a black channel, one gold, one lamplit, and
the two suns come straight after. At the very end one sun sinks into the sea.
"""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score, Walkers

API = 1
SONG = {"title": "Coast Is Clear (ft. Chance The Rapper/The Social Experiment)", "artist": "Skrillex",
        "bpm": 160, "seconds": 242}
SWATCHES = {"fog": "#48708f", "lamp": "#fff1c9", "gold": "#ff9d0a", "sea": "#005a9c", "pan": "#5cffd2",
            "port": "#ff1626", "starboard": "#00d95a"}
KNOBS = {"fog": Knob(1.0, 0, 1.6), "pans": Knob(1.0, 0, 1.5), "lamp": Knob(1.0, 0.2, 2.0)}
PADS = {"all clear": Pad("fire", "gold"), "fog bank": Pad("hold", "fog")}
TOWER = (-0.5, -0.5)  # where the lamp stands, so it's quick past the near posts and slow along the coast


def setup(cube):
    at = Place(cube)
    for name in ("x", "y", "z", "up", "around"):
        setattr(at, name, getattr(at, name).astype(np.float32))
    away = np.arctan2(at.z - TOWER[1], at.x - TOWER[0]) / TAU % 1.0
    x, y, z = at.x, at.y, at.z
    lean = 0.10 * y  # so every blade of the fan has a slanted side
    fan = (away - 0.125 + lean + 0.5) % 1 - 0.5
    far = (np.arctan2(z - 0.5, x - 0.5) / TAU - 0.625 + lean + 0.5) % 1 - 0.5
    return {
        "swell": [v.astype(np.float32) for v in (2.3 * x + 1.7 * y, 3.1 * z - 2.2 * y, 4.3 * y + 2.9 * x - 2.4 * z)],
        "boats": Walkers(cube, 4),
        # how far each light is inside the headlands: cliffs leaning out over the water
        "land": ((x + 0.6 * z - 0.5 * y) / 1.27).astype(np.float32),
        "land2": ((-x - 0.6 * z + 0.5 * y) / 1.27).astype(np.float32),
        "hero": Hero("lead", 330, 1300), "score": Score(), "at": at, "away": away.astype(np.float32),
        "fan": fan.astype(np.float32), "far": far.astype(np.float32),  # 0 straight out to sea, 0.5 behind the tower
        "gaps": at.gaps.T.astype(np.float32),
        # low notes in the low corners, high ones up top, never next to the last
        "order": np.argsort(cube.corner_xyz[:, 1] * 10 + cube.corner_xyz[:, 0] + 0.3 * cube.corner_xyz[:, 2]),
        "fog": np.ones(cube.n, np.float32), "turn": 0.0, "clock": 0.0, "roll": np.zeros(2), "spin": np.zeros(2),
        "thump": 0.0, "slats": 0.0, "clears": 0, "clear": 99.0, "slack": 0.0, "coast": 0.0, "pans": [], "last": -1,
        "mix": np.array([1.0, 0, 0, 0]), "look": np.zeros(4), "xyz": cube.xyz.astype(np.float32), "side": 1.0, "bank": False,
    }


def sun(xyz, angle, height, out, radius):
    """Metres from every light to a ball standing `out` from the middle."""
    off = xyz - np.array([out * np.cos(angle), height, out * np.sin(angle)], np.float32)
    return np.sqrt(np.square(off).sum(axis=1)) - radius


def render(f, rgb):
    m, h, g, k = f.state, f.state["hero"], f.state["at"], f.knob
    c = {name: np.asarray(f.colour[name], np.float32) for name in SWATCHES}
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        m["pans"].clear()
        m["fog"][:] = 1
        m.update(clears=0, clear=99.0, slack=0.0, coast=0.0)
    alive = float(min(1.0, 3 * f.energy))
    way = 0 if f.freeze else -1 if f.reverse else 1
    m["clock"] += beats * way
    m["clear"] += beats
    m["slack"] = max(m["slack"], s.calm)
    back = m["slack"] > 16 and m["clears"] and s.drive > 0.7 and ear.beat and m["clear"] > 24
    if s.drop or back or f.pad["all clear"].pressed:
        m["clears"] += 1
        m["clear"] = m["slack"] = 0.0
    m["thump"] = float(1.0 if ear.beat else m["thump"] * np.exp(-beats / 0.45))
    # Out at sea before the beat has settled in: no gold yet, only haze and a thin beam
    started = min(1.0, s.opened / 32) ** 2 if not m["clears"] else 1.0
    full = float(s.drive * alive * (0.15 + 0.85 * started))
    # The fog shuts in over the last bars before the coast clears, and the lamp goes out
    closing = float(np.clip(1 - s.togo / 8, 0, 1)) if m["clear"] > 8 else 0.0
    closing = max(closing, float(f.pad["fog bank"].held))
    # Eight bars each once the coast shows. The second time the two suns come straight away
    order = (0, 1, 2, 3) if m["clears"] < 2 else (0, 3, 2, 1)
    look = order[int(m["clear"] // 32) % 4]
    m["look"] += ((np.arange(4) == look) - m["look"]) * (1 - np.exp(-beats / 0.25))
    headland, sunrise, harbour, twins = (float(v) for v in m["look"])
    want = 0.0 if s.calm > 4 and m["clear"] > 16 else 1.0 if m["clears"] and (full > 0.45 or m["clear"] < 16) else 0.25 if m["clears"] else 0.0
    m["coast"] += (want - m["coast"]) * (1 - np.exp(-beats / (0.1 if m["clear"] < 2 else 6)))
    coast = m["coast"] = float(m["coast"])
    part = 0 if full <= 0.3 else s.scene % 4 if not m["clears"] else 2 * (look == 2)
    m["mix"] += ((np.arange(4) == part) - m["mix"]) * (1 - np.exp(-beats / 0.6))
    bore, boat, signal, lens = (float(v) for v in m["mix"])

    # --- the lamp: one beam, or a lens with beams turning against each other ---------
    m["turn"] = (m["turn"] + way * beats * k["lamp"] * (1 / 16 + full / 16)) % 1.0
    behind = (m["turn"] - m["away"]) % 1.0
    beam = np.clip((0.02 + 0.026 * full - np.minimum(behind, 1 - behind)) * 160, 0, 1)  # two hard sides
    if lens > 0.02:
        turn = np.where(g.y > 0, m["turn"], -m["turn"])
        four = np.abs((g.around - turn) * 3 % 1.0 - 0.5) * 2
        beam = beam * (1 - lens) + lens * np.clip((four - 0.87) * 40, 0, 1)
    if coast > 0.05:
        # Now the coast shows, the lamp is a wedge with two hard sides and nothing between them
        size = 0.5 if m["clears"] > 1 else 1.0
        off = np.abs((m["away"] - m["turn"] + size / 2) % size - size / 2)
        wedge = off < 0.085
        beam = beam * (1 - coast) + coast * np.clip(2 - np.abs(off - 0.085) * 160, 0, 1)
    beam *= 1 - coast * (1 - headland)
    beam *= 1 - 0.85 * max(boat, signal) * min(1.0, full * 2)

    # --- the fog: burnt off by the beam, creeping back after it -----------------------
    t = m["clock"] * 0.11
    a, b, d = m["swell"]
    puff = (np.sin(a + float(t * 2.1)) + np.sin(b - float(t * 1.7)) + np.sin(d + float(t * 2.9))) / 6 + 0.5
    fog = m["fog"]
    fog += (1 - fog) * (1 - np.exp(-beats / (3.0 if closing else 2.5)))
    fog *= np.exp(-beam * beats * 7 * alive)
    haze = fog * np.clip((puff - 0.8 + 0.2 * closing) * 45, 0, 1) * k["fog"]
    thick = alive * ((0.42 + 0.75 * full) * (1 - 0.85 * full * max(boat, signal, lens)) + 0.4 * closing)
    rgb += c["fog"] * (haze * thick * (1 - coast))[:, None]
    # What the lamp has cleared stays warm for a while
    rgb += c["gold"] * (np.clip((0.36 - fog) * 20, 0, 1) * full * 0.55 * bore * (1 - coast))[:, None]

    # --- the boat: kicks roll the horizon ------------------------------------------------
    if ear.beat and s.drive > 0.3:
        m["side"] = -m["side"]
        m["spin"] += np.array([1.0, 0.55 * (-1) ** (ear.beats // 2)]) * m["side"] * 1.15
    m["spin"] += (-2.2 * m["roll"] - 0.55 * m["spin"]) * min(beats, 0.2)
    m["roll"] += m["spin"] * min(beats, 0.2)
    calm = (1 - full) * bool(m["clears"]) * min(1.0, s.calm / 4)
    sailing = max(boat * full, 0.9 * calm * alive, sunrise * coast * full)
    under = 0.0
    if sailing > 0.02:
        tilt = m["roll"] if calm < 0.5 else 0.45 * np.array([np.sin(0.39 * m["clock"]), np.cos(0.27 * m["clock"])])
        depth = tilt[0] * g.x + tilt[1] * g.z - 0.1 - g.y
        under = np.clip(depth * 40, 0, 1)
        glint = np.clip(np.sin(14 * depth - 1.6 * m["clock"]) * 10 - 7.6, 0, 1)
        rgb += c["sea"] * (under * sailing * (1 - 0.7 * coast * full) * (1.9 * glint))[:, None]
        rgb += c["lamp"] * (np.clip(2.2 - np.abs(depth) * 22, 0, 1) * sailing * (0.8 + 0.4 * m["thump"]))[:, None]

    # --- the sun: a solid ball that climbs round the posts, red as long as it's under water. At the end it sinks ---
    setting = calm * alive * min(1.0, max(0.0, s.calm - 8) / 8) if m["clears"] > 1 else 0.0
    risen = m["clear"] % 32 / 32
    shine = max(sunrise * coast * full, 0.85 * setting)
    if shine > 0.03:
        height = 0.9 - 2.0 * min(1.0, s.calm / 110) if setting > sunrise * coast * full else 2.3 * risen - 1.3
        d = sun(m["xyz"], m["clock"] * TAU / 72, height + 0.1 * m["thump"] * full, 1.3, 1.4)
        disc = np.clip(0.5 - d * 40, 0, 1) * shine
        wet = under * np.ones_like(disc)
        rgb *= 1 - disc[:, None]
        rgb += c["gold"] * (disc * (1 - wet) * (0.65 + 0.45 * m["thump"]))[:, None] + c["port"] * (disc * wet * 0.9)[:, None]
        rgb += c["lamp"] * (np.clip(2 - np.abs(d + 0.05) * 40, 0, 1) * (1 - wet) * shine * 0.9)[:, None]
    both = twins * coast * full
    if both > 0.03:
        # They swing together and apart once every eight beats. Only where both are is there solid light
        apart = 0.5 + 0.32 * float(np.cos(m["clock"] * TAU / 8))
        mid = m["clock"] * TAU / 48
        one = sun(m["xyz"], mid + apart * np.pi / 1.6, 0.5 * np.sin(m["clock"] * TAU / 16), 1.3, 1.5)
        two = sun(m["xyz"], mid - apart * np.pi / 1.6, -0.5 * np.sin(m["clock"] * TAU / 16), 1.3, 1.5)
        shared = np.clip(0.5 - np.maximum(one, two) * 40, 0, 1)
        for d, name in ((one, "gold"), (two, "port")):
            rind = np.clip(0.5 - (np.abs(d + 0.14) - 0.14) * 40, 0, 1) * (1 - shared)
            rgb += c[name] * (rind * both * (0.75 + 0.45 * m["thump"]))[:, None]
        rgb += c["lamp"] * (shared * both * (0.4 + 0.6 * m["thump"]))[:, None]

    # --- the signal lamp: slats snap open, red to port and green to starboard ----------------
    # Once the coast shows they answer each other every second beat, past a headland that's only a black shape
    flick = ear.beat and ear.beats % 2 == 0 if harbour * coast > 0.5 else ear.snap
    m["slats"] = 1.0 if flick else m["slats"] * np.exp(-beats / (1.4 if harbour * coast > 0.5 else 0.8))
    m["bank"] ^= bool(flick)
    if signal > 0.02:
        gap = np.abs(g.up * 5 % 1.0 - 0.5) * 2
        slat = np.clip((0.05 + 0.6 * m["slats"] - gap) * 14, 0, 1) * signal * full * (0.3 + 0.7 * m["slats"])
        # Harbour lights face each other over the channel. Once there's land they only show over the water
        if coast > 0.05:
            sea = (m["land"] < 0.45) & ((m["land2"] < 0.45) | (m["clears"] < 2))
            slat = slat * (1 - coast * ~sea)
        rgb += (c["port"] * 1.3 if m["bank"] else c["starboard"]) * (slat * ((g.z < 0) == m["bank"]))[:, None]

    # --- the coast: a solid headland that blazes where the lamp's wedge cuts it --------------------
    if coast * max(headland, harbour) > 0.05 and m["clear"] > 6:
        deep = np.maximum(m["land"], m["land2"]) if m["clears"] > 1 else m["land"]
        inland = deep - (0.62 - 0.14 * m["thump"] * full)  # each kick pushes the cliff out over the water
        land = np.clip(inland * 40, 0, 1)
        strata = np.sin(inland * 30) > 0.6
        room = 1 - 0.45 * max(boat, signal)
        rgb += c["gold"] * (land * coast * headland * room * alive
                            * ((0.1 + 0.4 * full) * strata + (0.35 + 0.65 * full) * wedge))[:, None]
        rgb += c["lamp"] * (np.clip(1.5 - np.abs(inland) * 40, 0, 1) * coast * max(headland, harbour) * full * 0.8)[:, None]

    rgb += c["lamp"] * (beam * alive * (0.9 + 0.2 * full) * (1 - closing))[:, None]

    # The verse gives up light as the coast gets near, so the drop has room
    rgb *= 1 - 0.4 * float(np.clip(1.5 - s.togo / 16, 0, 1)) * (m["clear"] > 8)
    rgb *= s.light * (1 - 0.5 * h.shine) * (1 - 0.97 * float(np.clip(1.5 - s.togo, 0, 1)) * (m["clear"] > 8))

    # --- all clear: the fan is dealt out, one blade a beat -------------------------------------------
    if m["clear"] < 8:
        fan = m["fan"]
        if m["clears"] > 1:
            fan = np.where(np.abs(m["fan"]) < np.abs(m["far"]), m["fan"], m["far"])
        # Blade 0 points out to sea, 1 and 2 lie either side of it
        slot = np.round(fan / 0.155)
        turn = np.where(slot > 0, 2 * slot - 1, -2 * slot)
        beat = m["clear"]
        edge = 0.05 - np.abs(fan - slot * 0.155)
        fold = float(np.clip((beat - 6) / 2, 0, 1))
        # Only two are ever out: the one just dealt and the one before it
        newest = turn == (int(beat) + 1) % 3
        dealt = (newest | (turn == int(beat) % 3)) & (edge > 0.05 * fold)
        fog += (0.6 - fog) * dealt
        rgb *= fold
        if beat < 2:
            # Land: half the cube at once, then the cliff breaks off a step back
            step = 0.3 * int(beat)
            first, second = m["land"] - step, m["land2"] - step
            if m["clears"] > 1:  # two shores, a black channel between them
                first, second = first - 0.65, second - 0.65
            power = 0.95 + 0.45 * m["thump"]
            rgb += c["gold"] * (np.clip(first * 60, 0, 1) * power)[:, None]
            rgb += c["lamp"] * (np.clip(1.5 - np.abs(first - 0.04) * 30, 0, 1))[:, None]
            if m["clears"] > 1:
                rgb += c["lamp"] * (np.clip(second * 60, 0, 1) * power * 0.8)[:, None]
            dealt = dealt & False
        bright = np.where(newest | (beat < 1), 1.4, 0.6) * (0.55 + 0.45 * m["thump"])
        rgb += c["gold"] * (dealt * bright * (1 - fold * 0.5))[:, None]
        rgb += c["lamp"] * (dealt * newest * (edge < 0.012) * (1 - fold))[:, None]

    # --- running lights: red and green dots sailing the dark bars ------------------------------------
    sail = coast * headland * full * alive * s.light * (1 - closing) * (1 - 0.6 * h.shine)
    if sail > 0.05:
        boats = m["boats"]
        boats.move(beats * abs(way) * (0.25 + 0.25 * m["thump"]))
        dots = boats.light(0.2) * sail * 1.2
        rgb += dots[:, :2].max(axis=1)[:, None] * c["port"] + dots[:, 2:].max(axis=1)[:, None] * c["starboard"]

    # --- the pans, last and on top ------------------------------------------------------------------
    if h.note:
        pick = int(np.clip(h.pitch * 8, 0, 7))
        if pick == m["last"]:
            pick ^= 1
        m["last"] = pick
        m["pans"] = m["pans"][-4:] + [[0.0, int(m["order"][pick])]]
    lit = float(alive * k["pans"] * s.hero_light)
    ringing, struck = np.zeros(len(rgb), np.float32), np.zeros(len(rgb), np.float32)
    for pan in m["pans"]:
        pan[0] += float(0.35 * beats if h.on and pan is m["pans"][-1] else beats)
        age = pan[0]
        if age > 1.8:
            continue
        gap = m["gaps"][pan[1]]
        front = 0.2 + 0.62 * age
        dent = np.clip((0.27 - gap) * 14, 0, 1) * float(np.exp(-age / 0.35))
        ringing += dent + np.clip(2.2 - np.abs(gap - front) * 28, 0, 1) * float(1.1 * np.exp(-age / 0.7))
        struck += dent * dent
    rgb *= 1 - np.clip(ringing * lit * 1.6, 0, 0.95)[:, None]  # a note cuts through whatever is there
    rgb += c["pan"] * (ringing * lit)[:, None] + c["lamp"] * (struck * (0.6 * lit))[:, None]
    f.light("all clear", c["gold"], 0.3 + 0.7 * closing)
