"""A gopher under the eighteenth green. Only the floor is lit, smug and mown in two greens, until a bump
of chocolate earth starts travelling beneath it. A buck-toothed cream face pops up a front post, looks
about, and is gone before the white torch beam swings over. The drop sends the hosepipe down the hole:
blue water spouts up one front post, then the other, sprays along the top and lifts the face with it.
Every eight bars the earth fights back, heaving in a brown swell right over the top of the frame, and
then both holes blow at once and juggle the gopher between them, unbothered.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Gopher", "artist": "Ivy Lab", "bpm": 140.0, "seconds": 169}
SWATCHES = {"fairway": "#0c8a20", "rough": "#7cd010", "earth": "#902e04", "water": "#0a5cff", "foam": "#c8ecff",
            "fur": "#ffcf8c", "torch": "#ffffff"}
KNOBS = {"hose": Knob(1.0, 0.6, 1.4)}
PADS = {"hose": Pad("fire", "water")}


def setup(cube):
    at = Place(cube)
    front = np.where(at.z > 0.6, 1.0, np.where(at.z < -0.6, 0.14, 0.55)).astype(np.float32)
    belt = np.full(cube.n, -9.0, np.float32)
    ring = [1, 5, 4, 0]  # along the front first, then round the back
    for i, a in enumerate(ring):
        px, p = cube.route(a, ring[(i + 1) % 4])
        belt[px] = i + p
    floor = np.flatnonzero((belt > -5) & (at.y < -0.72))
    face = [np.flatnonzero((at.z > 0.6) & (at.x * k > 0.7)) for k in (-1, 1)]
    roof = np.flatnonzero((at.z > 0.6) & (at.y > 0.7))
    beam = np.arctan2(at.x, 1.15 - at.y).astype(np.float32)  # as seen from a torch held at the top middle
    return {"hero": Hero("bass", 40, 200), "score": Score(), "at": at, "dim": front, "floor": floor, "belt": belt[floor],
            "post": face, "roof": roof, "beam": beam, "mown": (np.floor(belt[floor] * 5) % 2 == 0),
            "x": at.x.astype(np.float32), "y": at.y.astype(np.float32), "deep": (1 - at.z).astype(np.float32) * 0.5,
            "wild": (0.06 * np.sin(at.lane * 40)).astype(np.float32), "dug": 0.0, "step": 0, "pop": 20.0, "side": 0,
            "swing": 0.9, "jet": np.zeros(2), "want": 0, "flow": 0.0, "push": 0.0, "clock": 0.0, "wet": 0.0,
            "blow": 99.0, "ride": 0.0, "stare": 1}


def gopher(rgb, c, px, along, wide, look, bright):
    """The face: cream, two dark eyes that look to one side, and a pair of white front teeth."""
    head = np.abs(along) < 0.21
    eyes = np.abs(along - 0.06) < 0.035
    gap = np.abs(along + 0.075) < 0.02
    teeth = (along < -0.095) & (along > -0.21)
    show = head & ~(eyes & (wide * look > -0.2)) & ~gap
    px, teeth = px[head], teeth[head]
    rgb[px] = show[head][:, None] * np.where(teeth[:, None], c["torch"], c["fur"] * 0.85) * bright


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats, dim = s.ear, dt / s.span, st["dim"]
    x, y, floor = st["x"], st["y"], st["floor"]
    st["clock"] += beats
    st["pop"] += beats
    st["blow"] += beats
    if s.drop or f.pad["hose"].pressed:
        st["blow"], st["step"], st["want"] = 0.0, 0, 1
        st["jet"][:] = 0.0
    if ear.kick:
        st["push"] = 1.0
    st["push"] *= np.exp(-beats / 0.5)
    if f.discontinuity:
        st["blow"], st["wet"] = 99.0, 0.0
    heavy = (s.drops > 0 or s.opened > 40) and (s.storm > 0.45 or s.drive > 0.7) or st["blow"] < 12
    goal = 1.0 if heavy else 0.0
    st["wet"] += (goal - st["wet"]) * (1 - np.exp(-beats / (0.05 if heavy else 0.6)))
    wet, dry = st["wet"], 1 - st["wet"]
    hum = max(h.level, 0.7 * ear.rumble)
    if ear.beat:
        st["step"] += 1
        if st["step"] % 2 == 0:
            st["want"] = 1 - st["want"]
            st["stare"] = -st["stare"]
        if not heavy and st["step"] % 8 == 0:
            st["pop"], st["side"] = 0.0, 1 - st["side"]

    # --- the green, and the bumps going round beneath it, one of them always on its way across the front
    st["dug"] += beats * (0.16 + 0.10 * hum) * (1 + wet)
    belt = st["belt"]
    away = np.abs((belt - st["dug"] + 0.65) % 1.3 - 0.65)
    bump = away < 0.17 + 0.10 * hum + 0.2 * wet
    turf = np.where(st["mown"][:, None], c["fairway"], c["rough"])
    lift = 0.42 + 0.10 * ear.voice + 0.2 * st["push"]
    rgb[floor] += turf * ((~bump) * dim[floor] * lift * (1 - 0.35 * wet))[:, None]
    rgb[floor] += c["earth"] * (bump * dim[floor] * (0.6 + 0.4 * hum))[:, None]

    if dry > 0.03:
        # --- where a bump goes under a post it shoves a lump of earth up it
        for k, px in enumerate(st["post"]):
            near = abs((float(k) - st["dug"] + 0.65) % 1.3 - 0.65)
            tall = -1.0 + 0.95 * max(0.0, 1 - near / 0.34) * (0.7 + 0.3 * hum) + 0.16
            mud = y[px] + st["wild"][px] < tall
            rgb[px] = np.where(mud[:, None], c["earth"] * (0.55 + 0.45 * hum) * dry, rgb[px])
        # --- up pops the face, and the torch arrives too late
        pop = st["pop"]
        aim = 0.86 if st["side"] else -0.86
        if pop > 2.6:
            st["swing"] += (aim - st["swing"]) * (1 - np.exp(-beats / 0.5))
        sway = st["swing"] + 0.10 * np.sin(st["clock"] * 0.8)
        cut = (np.abs(st["beam"] - sway) < 0.17) & (y < 0.98)
        rgb += (cut * dim * dry * (0.38 + 0.4 * np.exp(-max(0.0, pop - 3) / 1.5)))[:, None] * c["torch"]
        up = np.clip(pop / 0.25, 0, 1) * np.clip((2.8 - pop) / 0.2, 0, 1)
        if up > 0:
            px = st["post"][st["side"]]
            where = -1.25 + 1.0 * up + 0.05 * np.sin(st["clock"] * 6)
            stem = y[px] < where - 0.2
            rgb[px] = np.where(stem[:, None], c["earth"] * 0.8, rgb[px])
            gopher(rgb, c, px, y[px] - where, x[px] * (1 if st["side"] else -1), 1 if pop < 1.4 else -1, dry)

    if wet > 0.03:
        st["flow"] += beats * (1.3 + 1.6 * hum)
        act = (s.scene + max(0, s.drops - 1)) % 3 if st["blow"] >= 8 else 0
        if act == 1:
            # --- the earth heaves: a swell of soil rolling through the front, right over the top
            swell = 0.05 + (0.55 + 0.5 * st["push"]) * np.sin(2.2 * x - st["clock"] * np.pi / 4 + 0.8 * st["deep"])
            mud = y + st["wild"] < swell + 0.35 * hum
            crust = mud & (y + st["wild"] > swell + 0.35 * hum - 0.16)
            rgb[mud] = c["earth"] * 0.8
            rgb[crust] = c["rough"]
            mud = mud & (y > -0.7)
            rgb *= np.where(y > -0.7, dim, 1.0)[:, None]
            place = 1.15 * np.sin(st["clock"] * np.pi / 8)
            roof = st["roof"]
            leap = -np.cos(st["clock"] * np.pi / 8)
            gopher(rgb, c, roof, (x[roof] - np.clip(place, -0.85, 0.85)) * np.sign(leap + 1e-6), g.z[roof] * 0, 1, 1.0)
            st["jet"][:] = 0
        else:
            # --- the hose: water up one front post, or both, spraying out along the top
            both = act == 2
            for k in range(2):
                on = both or k == st["want"]
                top = (1.0 if not both or k == st["want"] else 0.55) * f.knob["hose"]
                to = top * (0.86 + 0.14 * hum) if on else 0.0
                st["jet"][k] += (to - st["jet"][k]) * (1 - np.exp(-beats / (0.16 if on else 0.30)))
            for k, sign in enumerate((-1, 1)):
                jet = st["jet"][k]
                if jet < 0.03:
                    continue
                reach = jet * (3.9 if not both else 3.0)
                side = x * sign > 0.7
                # along the pipe: up the post, then away from it across the top, back and over
                path = np.where(side & (y < 0.8), y + 1, 2 + (1 - x * sign) + 0.9 * st["deep"] * 2)
                water = (path < reach) & (side | (y > 0.7))
                drop = (path * 1.6 - st["flow"]) % 1.0
                level = np.where(drop < 0.7, 0.55 + 0.45 * st["push"], 0.0)
                foam = water & (path > reach - 0.22)
                part = np.flatnonzero(water)
                rgb[part] = (level * dim)[part, None] * c["water"]
                rgb[part] += ((drop < 0.16) * 0.55 * dim)[part, None] * c["foam"]
                rgb[foam] = (dim[foam] * 0.9)[:, None] * c["foam"]
            # the face rides on top of the higher one
            k = st["want"]
            st["ride"] = -1.0 + 1.72 * float(np.clip(st["jet"][k], 0, 1.05)) + 0.04 * np.sin(st["clock"] * 5)
            px = st["post"][k]
            gopher(rgb, c, px, y[px] - st["ride"], x[px] * (1 if k else -1), st["stare"], 1.0)
    rgb *= s.light
    if s.light < 0.9:  # two teeth in the dark
        px = st["post"][1]
        px = px[np.abs(y[px] + 0.3) < 0.09]
        rgb[px] += c["torch"] * (1 - s.light) * s.hero_light
