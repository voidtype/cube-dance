"""A frozen lake at night, and someone heavy walking on it.

The cube is one block of black ice. The intro is only its floor: each hit starts a hairline crack that
jerks outward in jumps with a white point at its tip, and the cracks climb the posts as the song loads up.
The growling bass is the hero: every note loosens one plate of the ice, which flashes with hard broken
sides, rocks on its own axis and settles, a white glint sliding over it as it tips. Until the drop the
plates are deep blue; turquoise is kept for the open water.
On the drop the block calves: everything on one side of a slanted fault goes white, turns turquoise and
slides off in jumps. Every eight bars there is one black beat and the ice calves along another fault and
breaks another way: rough shards, thin stacked floes, two bergs that turn white where they grind together,
and heavy footsteps, balls of light that spread through splinters of ice. The second time round the block
stays split: only one side of a turning fault is ice, and the footsteps are answered from the far corner.
When the beat goes, air bubbles rise through dark water and stop under the ice.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball, box, inside, skin, turned

API = 1
SONG = {"title": "Ice", "artist": "I Am Legion/Noisia/Foreign Beggars", "bpm": 120, "seconds": 157}
SWATCHES = {"turquoise": "#00f0c8", "deep": "#0038d8", "frost": "#dcfaff", "abyss": "#04105a"}
KNOBS = {"cracks": Knob(1.0, 0, 1.5), "tilt": Knob(1.0, 0.2, 2.0), "plates": Knob(1.0, 0.3, 1.4)}
PADS = {"crack": Pad("fire", "frost"), "shatter": Pad("fire", "turquoise"), "freeze": Pad("hold", "deep")}
PLATES = 16
# How the ice breaks: the scale of space decides the shape of the pieces
BREAKS = ((1.0, 1.0, 1.0), (0.35, 2.6, 0.35), (1.0, 1.0, 1.0), (1.7, 0.4, 1.7))
# The slanted faults it calves along, one for each way of breaking
FAULTS = np.array(((0.75, 0.5, 0.43), (-0.35, 0.9, 0.25), (-0.7, -0.35, 0.62), (0.45, -0.75, -0.48)), np.float32)


def setup(cube):
    rng, xyz = cube.rng, cube.xyz.astype(np.float32)
    layouts = []
    for scale in BREAKS:
        # Seeds sit on the frame, spread out, so that every plate has some light in it
        pick = [int(rng.integers(cube.n))]
        far = np.full(cube.n, 9.0)
        p = xyz * np.array(scale, np.float32)
        while len(pick) < PLATES:
            far = np.minimum(far, np.linalg.norm(p - p[pick[-1]], axis=1))
            pick.append(int(np.argmax(far * rng.uniform(0.6, 1, cube.n))))
        d = np.linalg.norm(p[:, None] - p[pick][None], axis=2)
        two = np.partition(d, 1, axis=1)[:, :2]
        cell = d.argmin(axis=1)
        middle = np.stack([xyz[cell == j].mean(axis=0) for j in range(PLATES)])
        lean = rng.normal(size=(PLATES, 3))
        lean[:, 1] = 0
        lean /= np.linalg.norm(lean, axis=1)[:, None]
        away = xyz - middle[cell]
        layouts.append({"cell": cell, "seam": (two[:, 1] - two[:, 0]).astype(np.float32),
                        "y": away[:, 1], "side": (away * lean[cell]).sum(axis=1).astype(np.float32),
                        "middle": middle})
    # Places a foot can land: 12 on the floor of the block, 12 anywhere
    floor = np.flatnonzero(xyz[:, 1] < -1.2)
    foot = xyz[np.concatenate((rng.choice(floor, 12), rng.integers(0, cube.n, 12)))]
    at = Place(cube)
    flake = rng.random(4096)
    piece = ((xyz @ np.array([5.0, 7.0, 6.0])) * 1.6).astype(int)
    # Sixteen ways for a crack to run: which strips it follows, and where it breaks off
    strands = [((at.lane * 7 + i * 0.37) % 1 < 0.35) & (flake[(piece + 211 * i) % 4096] < 0.62) for i in range(16)]
    return {"hero": Hero("bass", 45, 260), "score": Score(), "at": at, "xyz": xyz, "layouts": layouts,
            "reach": np.abs(xyz[:, None] - foot[None]).sum(axis=2).T.astype(np.float32),
            "height": xyz[:, 1] + 1.3,
            "strands": strands, "lake": (xyz[:, 1] < -1.25) & (at.lane < 0.5),
            "rng": rng, "cracks": [], "angle": np.zeros(PLATES), "speed": np.zeros(PLATES),
            "flash": np.zeros(PLATES), "last": 0, "burst": 99.0, "turn": 0.0, "grind": 0.0,
            "bubbles": np.stack((np.arange(10) % 4, rng.random(10), rng.uniform(0.6, 1.4, 10)), 1), "water": 0.0,
            "faces": xyz @ FAULTS.T, "act": 0, "calve": 99.0, "fault": 0, "swing": 0.0,
            "steps": [], "left": 1.0, "held": np.array([0]), "struck": 99.0, "nick": 0.0}


def render(f, rgb):
    st, k, c = f.state, f.knob, f.colour
    h, g, rng = st["hero"], st["at"], st["rng"]
    s = st["score"].follow(f, h)
    ear = s.ear
    if f.discontinuity:
        st["cracks"].clear()
        st["flash"][:] = st["speed"][:] = st["angle"][:] = 0
        st["burst"] = st["calve"] = 99.0
        st["steps"].clear()
        st["act"] = s.scene
    frozen = f.pad["freeze"].held or f.freeze
    beats = 0.0 if frozen else f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    open_water = float(np.clip((s.storm - 0.45) / 0.2, 0, 1))  # turquoise belongs to the chorus
    acts = s.scene if s.drops or not f.track and s.opened > 64 else 0
    way, split_block = acts % 4, acts >= 4
    # One black beat before the ice breaks another way
    hush = 0.0 if open_water > 0.9 and s.since > 8 and acts == s.scene and (ear.beats - s._began) % 32 == 31 else 1.0
    ice = st["layouts"][way]
    cell, seam = ice["cell"], ice["seam"]

    # --- cracks: from each hit, in jumps, along a few strands only ------------
    climb = np.clip(s.opened / 40, 0, 1) if not s.drops else 1.0
    storm = s.storm if s.drops else 0.0
    if (ear.kick or ear.snap and storm < 0.5) and alive > 0.2 or f.pad["crack"].pressed:
        spot = int(rng.integers(12)) if climb < 0.6 else int(rng.integers(24))
        st["cracks"] = st["cracks"][-2:] + [[spot, 0.0, int(rng.integers(4096)),
                                               1.0 if ear.kick or f.pad["crack"].pressed else 0.6, f.pad["crack"].pressed]]
    white = np.zeros(g.n, np.float32)
    for crack in st["cracks"]:
        crack[1] += beats
        spot, age, seed, power, by_hand = crack
        jump = 3 * age
        out = (np.floor(jump) + min(1.0, (jump % 1) * 4)) * 0.42 * power
        d = st["reach"][spot] + (1 - climb) * 2.5 * st["height"]
        strand = st["strands"][seed % 16]
        tip = np.clip(1.6 - np.abs(d - out) / 0.07, 0, 1) * max(0.0, 1 - age / 3)
        line = (d < out) & strand
        white = np.maximum(white, tip + line * (1.0 if by_hand else 0.55 if storm < 0.5 else 0.0) * max(0.0, 1 - age / 4) ** 1.2)
    st["cracks"] = [x for x in st["cracks"] if x[1] < 4]
    rgb += (white * k["cracks"] * (1 - 0.25 * storm))[:, None] * c["frost"]

    # --- the skin of the lake: its floor line, barely there ---------------------
    rgb += (st["lake"] * 0.16 * alive * (1 - storm))[:, None] * c["deep"]

    # --- no beat: bubbles rise in the posts and gather under the ice -------------
    st["water"] += (((1 - s.drive) * alive * (s.calm > 3)) - st["water"]) * (1 - np.exp(-f.dt / 0.8))
    if st["water"] > 0.02:
        b = st["bubbles"]
        b[:, 1] = (b[:, 1] + beats * 0.09 * b[:, 2]) % 1.25
        for post, up, size in b:
            bubble = np.abs(g.up - min(up, 0.94)) < 0.025 * size
            rgb += (bubble & (g.quarter == int(post)))[:, None] * c["turquoise"] * (0.6 * st["water"])

    # --- the drop: the block bursts, seams first --------------------------------
    if s.drop or f.pad["shatter"].pressed:
        st["burst"] = st["calve"] = 0.0
        st["fault"] = way
        st["speed"] += rng.choice((-1, 1), PLATES) * 5.0
        st["flash"][:] = np.where(np.arange(PLATES) % 5 < 2, 1.0, 0.0)
    elif acts != st["act"] and open_water > 0.9:
        st["calve"], st["fault"] = 0.0, way
        st["steps"].clear()
    st["act"] = acts
    st["burst"] += beats
    burst = float(np.exp(-st["burst"] / 1.6))
    if burst > 0.03:
        split = (seam < 0.03 + 0.12 * burst) & (seam > 0.10 * (1 - burst))
        rgb += (split * burst)[:, None] * c["frost"]
    dark = s.light ** 2 * hush
    rgb *= dark

    # --- the hero: each bass note loosens a plate --------------------------------
    note = h.note or ear.snap and storm > 0.5
    if note and alive > 0.2:
        # The next plate is well away from the last, higher up for a more open sound
        want = 2.2 * h.pitch - 1.1
        away = np.linalg.norm(ice["middle"] - ice["middle"][st["last"]], axis=1)
        score = away - 0.5 * np.abs(ice["middle"][:, 1] - want) - 2 * st["flash"] + rng.random(PLATES)
        if split_block:  # only from the side that is still ice
            score -= 3.0 * (ice["middle"] @ (0.85 * np.cos(st["swing"]), 0.5, 0.85 * np.sin(st["swing"])) < 0.2)
        loose = np.argsort(-score)[: 2 if storm > 0.5 else 1]
        st["last"], st["held"] = int(loose[0]), loose
        st["flash"][loose] = (1.0, 0.7)[: len(loose)]
        st["speed"][loose] += rng.choice((-1, 1), len(loose)) * 4.5 * k["tilt"]
        if way == 3 and (not st["steps"] or st["steps"][-1][1] > 0.95):  # a footstep a beat at most, left then right, higher for a more open sound
            st["left"] = -st["left"]
            st["steps"] = st["steps"][-1:] + [[np.array([1.2 * st["left"], want, rng.choice((-1.2, 1.2))]), 0.0]]
    # Each plate rocks like a floe: a spring that settles in about two beats
    st["speed"] += (-9.0 * st["angle"] - 1.6 * st["speed"]) * min(beats, 0.1)
    st["angle"] += st["speed"] * min(beats, 0.1)
    st["flash"] *= np.exp(-beats / (0.6 + 0.6 * h.level))
    if storm > 0.45:  # on open water the last plates to move stay lit until others do
        st["flash"][st["held"]] = np.maximum(st["flash"][st["held"]], 0.55)
    flash, angle = st["flash"].astype(np.float32)[cell], st["angle"].astype(np.float32)[cell]
    show = (0.55 + 0.45 * h.level) * s.hero_light ** 2 * hush * k["plates"]
    solid = seam > 0.07 + 0.10 * np.abs(angle) + 0.15 * burst  # a tipped plate shows water at its sides
    tipped = ice["y"] * np.cos(angle) + ice["side"] * np.sin(angle)
    glint = np.clip(1.5 - np.abs(tipped - 0.25 * np.sin(2 * angle)) / 0.05, 0, 1)

    if way == 2:  # two bergs, bright only where they grind together
        st["turn"] += beats * 0.16
        # They only lurch once a beat, however fast the bass growls: the notes between scrape one
        # outline white. The ice where they meet never goes out, so it can't strobe.
        st["struck"] += beats
        st["grind"] *= np.exp(-beats / 0.8)
        st["nick"] = max(st["nick"] * np.exp(-beats / 0.3), float(note))
        if note and st["struck"] > 0.95:
            st["grind"], st["struck"] = 1.0, 0.0
        show = 0.9 * s.hero_light ** 2 * hush * k["plates"]
        t, thick = st["turn"], 0.5 + 0.35 * st["grind"]
        one = box(turned(st["xyz"], t, 0.5, 0.2, (0, 0.35, 0)), 2.4, thick, 2.4)
        two = box(turned(st["xyz"], -0.7 * t, -0.6, 0.2, (0, -0.35, 0)), 2.4, thick, 2.4)
        both = inside(np.maximum(one, two))
        rgb *= 0.6 - 0.5 * both[:, None]
        ground = 0.7 * np.clip(st["grind"], 0, 1)
        rgb += (both * show * (0.75 + 0.25 * st["grind"]))[:, None] * (
            c["turquoise"] * (1 - ground) + c["frost"] * ground)
        rgb += (skin(one, 0.07) * (1 - both) * show)[:, None] * c["deep"]
        rgb += (skin(two, 0.07) * (1 - both) * show)[:, None] * (
            c["turquoise"] * (1 - st["nick"]) + c["frost"] * st["nick"])
        flash = flash * 0.0
    elif way == 3:  # footsteps: balls that spread in jumps, seen in every other splinter
        heard = np.zeros(g.n, np.float32)
        ring = np.zeros(g.n, np.float32)
        for step in st["steps"]:
            step[1] += beats
            size = 0.45 + 0.3 * min(4, int(step[1] * 4))
            power = 1.0 if step[1] < 1 else max(0.0, 1 - (step[1] - 1) / 0.8)
            if storm > 0.45:  # the last two footprints, left and right, stay until the next
                power = max(power, 0.55)
            for middle in (step[0], -step[0])[: 2 if split_block else 1]:
                gap = ball(st["xyz"] - middle.astype(np.float32), size)
                heard += inside(gap) * (power if power > 0.25 else 0)
                ring = np.maximum(ring, skin(gap, 0.09) * power)
        st["steps"] = [x for x in st["steps"] if x[1] < 2 or storm > 0.45]
        heard *= (cell % 2 == 0) & (seam > 0.05)
        meet = np.clip(4 * heard - 5, 0, 1)[:, None]  # white where two steps meet
        rgb *= 1 - 0.8 * np.minimum(1, heard)[:, None]
        rgb += (np.minimum(1, heard) * show)[:, None] * (c["turquoise"] * (1 - meet) + c["frost"] * meet)
        rgb += (ring * show)[:, None] * c["frost"]
        flash = flash * 0.0
    elif split_block:  # the block stays split: one side of a fault that jerks round on each bar is ice
        goal = 0.7 * (ear.beats // 4)
        st["swing"] += (goal - st["swing"]) * (1 - np.exp(-beats / 0.12))
        a = st["swing"]
        rift = st["xyz"] @ np.array([0.85 * np.cos(a), 0.5, 0.85 * np.sin(a)], np.float32)
        solid = solid & (rift > 0.09)
        rgb *= (rift < 0.0)[:, None]
        rgb += (skin(rift, 0.07) * show)[:, None] * c["frost"]
    body = np.where(flash > 0.27, flash, 0) * solid * show * (0.6 + 0.4 * open_water)
    rgb *= 1 - 0.85 * np.minimum(1, 2 * body)[:, None]
    heat = np.clip(flash * 1.6 - 0.2, 0, 1)[:, None] * open_water  # turquoise as it goes, deep blue as it settles
    rgb += body[:, None] * (c["deep"] * (1 - heat) + c["turquoise"] * heat)
    rgb += (glint * solid * np.clip(3 * flash - 0.45, 0, 1) * show)[:, None] * c["frost"] * 0.9

    # --- the ice calves: one side of a fault, white, then turquoise, sliding off in jumps ---
    slid = st["calve"]
    st["calve"] += beats
    if slid < 3:
        edge = -0.15 + 0.4 * max(0, int(2 * slid) - 1)
        face = st["faces"][:, st["fault"]]
        berg = (face > edge) & (seam > 0.035)
        cold = 1.0 if slid < 0.5 else 0.0
        rgb *= 0.0 if slid < 1 else 0.35 + 0.65 * (slid - 1) / 2
        lit = berg[:, None] * (c["frost"] * cold + c["turquoise"] * (1 - cold))
        lit = lit + (np.abs(face - edge) < 0.05)[:, None] * c["frost"]
        np.maximum(rgb, lit * s.hero_light, out=rgb)
    np.clip(rgb, 0, 1, out=rgb)
