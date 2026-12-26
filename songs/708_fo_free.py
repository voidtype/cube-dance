"""A street hydrant in the front bottom corner. While it holds, pressure rattles a stubby red cap and every bass note squirts a
leak out along the front kerb, then a second one squirts back from across the street. The drop blows the cap up the post to the ceiling, and a thick skin of white-blue water
curves out over the whole frame from that corner, reaching further the harder the bass pushes,
while each kick pumps a fat slug of it up the front post, over the top and down the other side. Kids are orange dots that hop
round the block on the beat. After that the jet sweeps like a hose, the street floods, and the kids jump the puddles.
In a breakdown somebody's shut it off: one drip falls down a front post at a time and rings on the wet floor."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Fo Free (Original Mix)", "artist": "OMNOM", "bpm": 124, "seconds": 313}
SWATCHES = {"water": "#1c6cff", "spray": "#d8f2ff", "cap": "#ff1608", "kid": "#ff5a00"}
KNOBS = {"pressure": Knob(1.0, 0.4, 1.6), "kids": Knob(1.0, 0.0, 1.5)}
PADS = {"burst": Pad("fire", "spray"), "shut": Pad("hold", "cap")}


def setup(cube):
    g = Place(cube)
    # Metres-like distances from the hydrant (a corner is 2 away from the next one)
    dx, dy, dz = 1 - g.x, g.y + 1, 1 - g.z
    face = g.z > 0.6  # what the crowd sees gets every strip, the rest only the outer ones
    low, front, side = (g.y < -0.84) | face & (g.y < -0.6), face, (g.x > 0.84) | face & (g.x > 0.6)
    # Where each light of the floor square is on a lap round the block, 0 to 1, for the kids
    a, b = np.abs(g.x), np.abs(g.z)
    lap = np.where(b >= a, np.where(g.z > 0, (g.x + 1) / 8, (1 - g.x) / 8 + 0.5),
                   np.where(g.x > 0, (1 - g.z) / 8 + 0.25, (g.z + 1) / 8 + 0.75))
    # The way round the front, from the hydrant: up its post (0-2), over the top, down the other post, back along the kerb (6-8)
    ax, ay = np.abs(g.x), np.abs(g.y)
    loop = np.where(ax > ay, np.where(g.x > 0, dy, 6 - dy), np.where(g.y > 0, 2 + dx, 8 - dx))
    return {
        "hero": Hero("bass", 45, 240), "score": Score(), "at": g, "up": dy, "out": np.hypot(dx, dz),
        "out2": np.hypot(2 - dx, dz), "loop": loop, "arch": front, "pumps": [], "walk2": 2 - dx + dy + dz,
        "walk": dx + dy + dz, "bearing": np.arctan2(dz, dx) / (np.pi / 2), "low": low, "lap": lap.astype(np.float32),
        "here": front & side, "ways": (low & front, low & side, front & side),
        "corners": [(g.x * x > 0.8) & (g.z * z > 0.8) for x, z in ((-1, 1), (-1, -1), (1, -1), (1, 1))],
        "n": 0, "since": 0.0, "slugs": [], "turn": 0, "cap": -0.62, "speed": 0.0, "blown": False, "reach": 0.0, "flow": 0.0,
        "sweep": 0.0, "flood": 0.0, "rings": [], "drip": 0.0, "where": 0, "weight": 0.0, "heavy": False, "calm": 0.0, "push": 0.0, "snap": 0.0,
        "kids": np.array([0.06, 0.32, 0.55, 0.83]), "was": np.array([0.06, 0.32, 0.55, 0.83]),
    }


def put(rgb, much, tint, other=None, mix=None):
    """Add light only where there is some, which is far quicker than touching the whole cube."""
    i = np.flatnonzero(much > 0.004)
    if other is not None:
        tint = tint + (other - tint) * (mix[i, None] if np.ndim(mix) else mix)
    rgb[i] += tint * much[i, None]


def render(f, rgb):
    s, c, k = f.state, f.colour, f.knob
    g, h = s["at"], s["hero"]
    m = s["score"].follow(f, h)
    ear, beats = m.ear, f.dt / m.span
    water, spray, red, orange = (c[v] for v in ("water", "spray", "cap", "kid"))
    if f.discontinuity:
        s["slugs"].clear(), s["rings"].clear(), s["pumps"].clear()
        s.update(n=0, blown=False, cap=-0.62, speed=0.0, reach=0.0, flood=0.0)
    alive = min(1.0, 4 * f.energy)
    s["since"] += beats
    if ear.beat:
        s["since"] = 0.0
        s["n"] += 1
    burst = m.drop or f.pad["burst"].pressed
    if burst:
        s["n"], s["blown"], s["speed"], s["reach"], s["flood"] = 0, True, 3.4, 0.0, 0.0
        s["slugs"].clear(), s["rings"].clear()
    n, phase = s["n"], min(1.0, s["since"])
    s["weight"] += (ear.drive - s["weight"]) * (1 - np.exp(-beats / 5))
    s["heavy"] = s["weight"] > (0.2 if s["heavy"] else 0.45)
    s["calm"] += ((not s["heavy"] and m.since > 16 and m.opened > 4) - s["calm"]) * (1 - np.exp(-beats / 1.5))
    calm = s["calm"]
    song = f.track if f.track and f.track.phrase else None
    raging = m.drops > 0 and m.since < 900 and calm < 0.5 and (m.since < 34 or not song or song.phrase.kind == "chorus" or s["heavy"] and m.togo > 16)
    if f.pad["shut"].held:
        raging = False
    if s["blown"] and not raging and m.since > 8:  # somebody's put the cap back on
        s["blown"], s["cap"], s["speed"] = False, -0.62, 0.0
    if raging and not s["blown"]:  # it goes again whenever the beat is back at full weight
        s["blown"], s["speed"], s["reach"] = True, 3.4, 0.0
    order = ((0, 3, 1, 2), (1, 2, 0, 3), (0, 3, 2, 1))[(m.drops - 1) % 3] if m.drops else (0,)
    scene = order[n // 32 % len(order)] if raging else -1
    big = not song or m.since < 34 or song.phrase.kind == "chorus"
    if scene == 2 and not big:  # the street only floods in a chorus
        scene = 3
    if raging and m.since < 8:  # it always bursts first
        scene = 0
    twice = m.drops > 1  # later drops have a second hydrant, across the street
    s["push"] = 1.0 if h.note else s["push"] * np.exp(-beats / 0.5)
    force = (0.45 * h.level + 0.55 * s["push"]) * k["pressure"]
    s["flow"] += beats * (1.1 + 0.9 * force) * (-1 if f.reverse else 1)
    up, out = s["up"], s["out"]
    runs = ((s["walk"] * 1.5 - 2.0 * s["flow"] + 0.35 * g.lane) % 1.0)  # lumps in the water, running away from the hydrant

    # Kids go one hop round the block each beat
    if ear.beat:
        s["was"] = s["kids"].copy()
        s["kids"] = s["kids"] + np.where((np.arange(4) + n) % 3 == 0, 0.0, 0.0625) * np.array([1, 1, -1, 1])
        if scene == 3:
            s["rings"] = s["rings"][-3:] + [[0.0, float(s["kids"][n % 4] % 1.0)]]
    hop = 1 - (1 - min(1.0, phase * 1.6)) ** 2
    spots = s["was"] + (s["kids"] - s["was"]) * hop

    # --- water ---
    if raging:
        s["reach"] += (1.0 - s["reach"]) * (1 - np.exp(-beats / 0.45))
        reach = s["reach"]
        s["sweep"] += beats / 8
        s["flood"] += ((scene == 2) * 0.62 - s["flood"]) * (1 - np.exp(-beats / 5))
        jet = s["here"] & (up < 2.2 * reach)
        body = 0.55 + 0.45 * (runs < 0.55)
        if scene != 3:
            put(rgb, jet * body * (0.7 + 0.4 * force) * alive, water, spray, 0.65 * (runs < 0.4))
        for far, flip in ((out, False), (s["out2"], True)):
            if flip and (not twice or scene != 0):
                continue
            if scene == 0:  # the arc: a skin that rises from the corner, turns over and lands across the street
                land = (1.75 + 1.05 * force) * reach + 0.05
                x = far / land
                top = 1.9 * reach * (1 - np.square(2 * x - 0.72) / 1.64) * 1.15
                d = up - top
                thick = 0.23 + 0.14 * force
                skin = (np.abs(d) < thick) & (x < 1.12)
                lit = skin * (0.60 + 0.45 * (runs < 0.5))
                put(rgb, lit * alive, water, spray, np.clip(0.35 + 0.65 * d / thick, 0, 1))
                # Where it lands
                splash = s["low"] & (np.abs(far - land * 1.02) < 0.16 + 0.15 * s["push"])
                put(rgb, splash * (0.5 + 0.5 * s["push"]) * alive, spray)
        if scene == 1:  # the hose: a flat fan that swings across the block and back
            aim = 0.5 - 0.62 * np.cos(6.2832 * s["sweep"] / 2)
            fans = [aim, 1 - aim] if twice else [aim]
            for one in fans:
                off = np.abs(s["bearing"] - one) * out
                fan = (off < 0.20 + 0.12 * force) & (up < 2.05 - 0.42 * np.square(out - 1.1)) & (out > 0.25)
                put(rgb, fan * (0.65 + 0.4 * force) * alive, spray)
                put(rgb, (((off < 0.62) & s["low"] | (off < 0.42) & (g.y > 0.84)) & ~fan & (runs < 0.5)) * (0.8 * alive), water)
        if (ear.kick or ear.beat and ear.beats % 2 == 0) and (not s["pumps"] or s["pumps"][-1] > 0.4):
            s["pumps"] = s["pumps"][-3:] + [0.0]
        for i, age in enumerate(s["pumps"]):  # each kick pumps a slug over the front, and it splashes down across the street
            s["pumps"][i] = age = age + beats
            back = 2.7 * age - s["loop"]
            slug = s["arch"] & (back > 0) & (back < 0.95) & (s["loop"] < 6.1)
            put(rgb, slug * alive, water, spray, np.clip(1.2 - 2.2 * back, 0, 1))
            if 2.2 < age < 3.4:
                put(rgb, (s["arch"] & (s["loop"] > 6) & (s["loop"] - 6 < 2.6 * (age - 2.2))) * ((s["loop"] * 3) % 1 < 0.6) * (3.4 - age) / 1.2 * alive, spray)
        s["pumps"] = [age for age in s["pumps"] if age < 3.4]
        s["snap"] = 1.0 if ear.snap else s["snap"] * np.exp(-beats / 0.35)
        if s["snap"] > 0.05:  # the snare bursts a sheet of spray off the front kerb
            put(rgb, s["ways"][0] * ((g.x * 4 + 2 * g.lane) % 1 < 0.35 + 0.5 * s["snap"]) * s["snap"] * alive, spray)
        if scene == 2 or s["flood"] > 0.08:  # the street floods, and the bass makes waves in it
            level = -1.0 + s["flood"] + 0.16 * force * np.sin(3.5 * out - 6.2832 * s["flow"] * 0.5)
            wet = g.y < level
            put(rgb, wet * (0.30 + 0.45 * (runs < 0.35)) * alive, water)
            put(rgb, (np.abs(g.y - level) < 0.055) * ~s["low"] * alive, spray)
        if scene == 3:  # puddles: each landing sends a ring out along the kerb and up the posts
            put(rgb, s["low"] * 0.16 * alive, water)
            for ring in s["rings"]:
                ring[0] += beats
                off = np.abs((s["lap"] - ring[1] + 0.5) % 1.0 - 0.5)
                go = 0.02 + 0.13 * ring[0]
                fade = np.clip(1 - ring[0] / 2.6, 0, 1) * alive
                put(rgb, (np.abs(off - go) < 0.022 + 0.012 * force) * s["low"] * fade, water, spray, fade)
                put(rgb, (np.abs(off - 0.0) < 0.055) * (np.abs(up - 1.1 * ring[0]) < 0.14) * g.post * fade, spray)
            tall = 0.35 + 1.45 * force
            put(rgb, s["here"] * (up < tall) * 0.95 * alive, water, spray, (up > tall - 0.25))
    # --- a hydrant that's holding ---
    if not raging:
        s["reach"] = 0.0
        s["pumps"].clear()
        press = m.togo < 16 and (1 - m.togo / 16) or 0.0
        tremble = 0.045 * np.sin(6.2832 * 6 * phase) * (force + press) * (1 - 0.8 * calm)
        if h.note and calm < 0.6:
            s["turn"] += 1
            s["slugs"] = s["slugs"][-5:] + [[0.0, s["turn"] % 2, 0.7 + 0.6 * h.pitch]]
        if m.opened >= 16 and calm < 0.9:  # by now the street in front is wet, and it runs faster and brighter with the bass
            flood = (s["ways"][0] | s["corners"][0] & (up < 0.5)) * (runs < 0.45 + 0.25 * s["push"])
            put(rgb, flood * (0.24 + 0.36 * s["push"]) * (1 - calm) * (1 - 0.8 * press) * alive, water)
        for slug in s["slugs"]:
            slug[0] += beats
            # every squirt runs along the front kerb. Once it's warmed up, every other one comes back from the far corner
            walk = s["walk2"] if slug[1] and m.opened >= 16 else s["walk"]
            way = s["ways"][0] | s["ways"][1] if slug[1] else s["ways"][0] | s["here"] & (up < 0.9)
            head = 2.0 * slug[2] * (1 - np.exp(-slug[0] * 2.4)) + 0.15
            tail = max(0.0, 2.1 * (slug[0] - 0.55))
            fade = np.clip(1.5 - slug[0], 0, 1) * alive * (1 - calm)
            wet = way & (walk < head) & (walk > tail)
            put(rgb, wet * fade, water, spray, np.clip(1 - (head - walk) * 1.4, 0.1, 1))
        s["slugs"] = [one for one in s["slugs"] if one[0] < 1.5]
        if m.opened >= 32 and calm < 0.5:  # the seams start to go: a leak high on the post on the backbeat
            leak = (s["here"] | s["corners"][0]) & (np.abs(up - 0.62) < 0.10 + 0.9 * ear.crack * (up > 0.62))
            put(rgb, leak * ear.crack * 0.8 * alive, spray)
        if press > 0:  # and just before it goes, pressure climbs the post in hard steps
            put(rgb, s["here"] * (up < np.ceil(press * 8) / 8 * 1.9) * (0.35 + 0.5 * (runs < 0.4)) * alive, water)
        s["cap"] = -0.62 + tremble + 0.10 * s["push"] * (1 - calm)
        if calm > 0.03:  # shut off: one drip at a time
            s["drip"] += beats / 3
            if s["drip"] >= 1:
                s["drip"] -= 1
                s["where"] = 3 - s["where"]  # the two front posts take turns
            t = s["drip"]
            fall = 1.0 - 2.0 * (t / 0.45) ** 2
            post = s["corners"][s["where"]]
            glow = calm * alive * m.hero_light
            put(rgb, post * (np.abs(g.y - max(fall, -1.2)) < 0.17) * (t < 0.46) * glow, spray)
            start = 0.25 if s["where"] else 0.0
            off = np.abs((s["lap"] - start + 0.5) % 1.0 - 0.5)
            ring = (t > 0.45) * np.clip(1 - (t - 0.45) / 0.55, 0, 1)
            put(rgb, (np.abs(off - (t - 0.45) * 0.42) < 0.032) * s["low"] * ring * 1.0 * glow, water)
            put(rgb, s["low"] * (g.grain > 0.8) * 0.35 * glow, water)

    if raging and not big:  # between choruses the water runs lower
        rgb *= 0.65
    # --- the kids, always hopping, bigger when there's water ---
    party = (0.9 if raging else 0.55 if m.opened >= 16 else 0.0) * (1 - 0.6 * calm) * k["kids"] * alive
    if party > 0.02:
        leap = np.sin(np.pi * min(1.0, phase * 1.6)) * (1.0 if raging else 0.35)
        size = 0.024 if raging else 0.017
        for j, spot in enumerate(spots):
            if not raging and j > 1:
                break
            off = np.abs((s["lap"] - spot + 0.5) % 1.0 - 0.5)
            jump = leap if (j + n) % 3 else 0.0
            kid = (off < size) & (np.abs(up - 0.10 - 0.95 * jump) < 0.20) | (off < size * (1 - 0.6 * jump)) & s["low"]
            rgb[(off < size + 0.012) & (up < 1.4)] *= 0.1
            put(rgb, kid * min(1.0, party * 1.2), orange)
    rgb *= m.light

    # --- the cap ---
    if s["blown"]:  # up the post, bang on the ceiling, down again and bouncing
        s["speed"] -= 1.15 * beats
        s["cap"] += s["speed"] * beats
        if s["cap"] > 0.90:
            s["cap"], s["speed"] = 0.90, -0.15 * abs(s["speed"])
        if s["cap"] < 0.35:  # the jet holds it up
            s["cap"], s["speed"] = 0.35, max(0.55, 0.9 * force + 0.5)
    glow = alive * (0.95 if s["blown"] else 0.55 + 0.45 * s["push"]) * max(m.hero_light, 0.0) * (1 - 0.5 * calm)
    near = np.abs(g.y - s["cap"])
    rgb[s["here"] & (near < 0.27)] *= 0.05
    put(rgb, s["here"] * (near < 0.19) * glow, red)
    if burst or s["blown"] and m.since < 1.5:
        put(rgb, (g.y > 0.86) * (out < 1.1) * max(0.0, 1 - m.since / 1.5) * (m.since > 0.45) * alive, red)
    f.light("burst", spray, 0.2 + 0.8 * s["push"])
