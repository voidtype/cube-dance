"""A wheelwright shrinks an iron tyre onto a wheel. A red-hot hoop bigger than the front of the cube clamps in
a notch every bar, squeezing the white posts down to a stub, and glows yellow whenever the voice aches.
The drop is the bucket of water: the hoop snaps black, pale mint steam bursts up both front posts and the
posts twang straight. Then cold rings ring outwards, the freed wheel turns a click per beat, and the tyre
is heated again and quenched again, twice every eight bars."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "I Need A Painkiller - Armand Van Helden Vs. Butter Rush / MK Extended Mix",
        "artist": "Armand Van Helden, Butter Rush, MK", "bpm": 125.0, "seconds": 357}
SWATCHES = {"iron": "#ff1c06", "heat": "#ff8a14", "wood": "#fff2e2", "mint": "#4dffbc"}


def setup(cube):
    at = Place(cube)
    x, y, z = (np.asarray(v, np.float32) for v in (at.x, at.y, at.z))
    front = np.where(z > 0.7, 1.0, np.where(z > -0.7, 0.2, 0.09)).astype(np.float32)
    post = ((np.abs(x) > 0.7) & (np.abs(z) > 0.7)).astype(np.float32)
    lump = 0.5 + 0.28 * np.sin(17 * y + 9 * at.lane) + 0.22 * np.sin(29 * x + 23 * y + 5 * z)
    return {
        "hero": Hero("voice", 350, 1300), "score": Score(), "x": x, "y": y, "z": z, "front": front,
        "rad": np.hypot(x, y), "ang": (np.arctan2(y, x) / (2 * np.pi)).astype(np.float32), "wood": post * front,
        "bow": np.cos(np.pi / 2 * y), "side": (np.abs(x) - 0.885) / 0.115, "lump": lump.astype(np.float32),
        "lintel": ((y > 0.7) & (z > 0.7)).astype(np.float32),
        "hoop": 1.42, "mix": 0.0, "puffs": [], "rings": [], "sparks": [], "twang": 9.0, "turn": 0.0, "goal": 0.0,
        "last": -1,
    }


def band(d, width):
    return np.clip(1.6 - np.abs(d) / width, 0, 1)


def render(f, rgb):
    m, c = f.state, f.colour
    h = m["hero"]
    s = m["score"].follow(f, h)
    ear, x, y, rad, front = s.ear, m["x"], m["y"], m["rad"], m["front"]
    beats = f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        for name in ("puffs", "rings", "sparks"):
            m[name].clear()
        m["mix"], m["twang"] = 0.0, 9.0
    want = float(np.clip((s.storm - 0.55) / 0.3, 0, 1))
    m["mix"] += (want - m["mix"]) * (1 - float(np.exp(-beats / 0.5)))
    if s.drop:
        m["mix"], m["hoop"] = 1.0, 1.42
        m["sparks"].clear()
    big = m["mix"]
    scene = s.scene % 4
    if s.drops >= 2:
        scene = (0, 2, 3, 1)[scene]
    iron, heat, wood, mint = light = np.zeros((4, len(y)), np.float32)
    count = ear.beats - s._began if s.drops else ear.beats
    m["twang"] += beats

    def burst(power, wide=False):
        """The water hits: steam up both front posts, and the wood springs back."""
        m["twang"] = 0.0
        spots = [(-1.0, 1.0), (1.0, 1.0)] + ([(0.0, 1.0), (-1.0, -1.0), (1.0, -1.0)] if wide else [])
        m["puffs"] += [[0.0, px, pz, power] for px, pz in spots]

    # --- the tyre: a hoop facing the crowd, lit where the frame cuts it -------------------
    shrinking = big < 0.5 or scene == 3
    if shrinking:
        if big < 0.5:  # a notch a bar, and all the way in as the drop comes
            tight, power = (count // 4 % 8) / 7, 1.0 if s.drive > 0.4 else 0.75
            tight = max(tight, ear.lift) if s.togo < 32 else tight
        else:
            tight, power = (count % 16) / 15, 1.0
        goal = 1.42 - 0.42 * tight
        m["hoop"] += (goal - m["hoop"]) * (1 - float(np.exp(-beats / 0.12)))
        r, ache = m["hoop"], h.level * h.shine
        strike = ear.thump * s.drive
        hoop = band(rad - r, 0.045 + 0.03 * ear.rumble)
        glow = np.exp(-np.abs(rad - r) / 0.07) * (rad > r - 0.3)
        shown = front * (power * alive)
        iron += (1.15 * hoop + 0.2 * glow * (0.3 + strike)) * shown
        heat += (hoop * (0.04 + 0.7 * ache + 0.12 * strike) + glow * 0.2 * ache) * shown
        # What's left of the white posts inside it jumps on each kick
        wood += m["wood"] * (rad < r - 0.09) * ((0.09 + 0.55 * strike) * alive)
        if ear.snap and s.drive > 0.4 and (not m["sparks"] or m["sparks"][-1][0] > 0.4):
            m["sparks"].append([0.0, r])
        if big > 0.5 and ear.beat and count % 16 == 0 and s.since > 4:
            burst(1.1, True)
            m["hoop"] = 1.42
    for spark in m["sparks"]:  # struck off the iron, both ways along the frame
        spark[0] += beats
        off = np.abs(rad - spark[1]) - 0.42 * spark[0]
        heat += band(off, 0.045) * front * (alive * float(np.exp(-spark[0] / 0.6)))
    m["sparks"] = [v for v in m["sparks"] if v[0] < 1.5]

    # --- the drop: cold water ------------------------------------------------------------
    if s.drop:
        burst(1.5, True)
    if big > 0.02:
        if ear.kick and s.since > 0.5:
            if scene == 0:
                burst(1.0)
            elif scene == 1:
                m["rings"].append([0.0, 0])
                m["twang"] = min(m["twang"], 0.6)
            elif scene == 2:
                m["goal"] += 0.1 * (-1 if s.drops >= 2 else 1)
                m["puffs"].append([0.0, 1.0 if ear.beats % 2 else -1.0, 1.0, 0.7])
        if ear.snap and scene == 1:
            m["rings"].append([0.0, 1])
        # The posts, bowing between their inner and outer lines until they settle
        bend = 1.3 * float(np.exp(-m["twang"] / 1.6) * np.cos(2 * np.pi * 1.5 * m["twang"]))
        if scene != 3:
            wood += m["wood"] * np.clip(1.4 - np.abs(m["side"] - bend * m["bow"]) / 0.9, 0, 1) * (
                (0.09 + 0.42 * float(np.exp(-m["twang"] / 0.35))) * big * alive)
        if scene == 2:  # the wheel is free: spokes click round
            m["turn"] += (m["goal"] - m["turn"]) * (1 - float(np.exp(-beats / 0.13)))
            at = (m["ang"] - m["turn"]) * 5 % 1.0
            mint += (at < 0.30) * front * ((0.65 + 0.5 * ear.thump) * big * alive)
            iron += band(at - 0.30, 0.05) * front * (0.9 * big * alive)
            heat += band(at - 0.30, 0.05) * front * ((0.2 + 0.8 * ear.crack) * big * alive)
        # The voice is still hot: it opens along the front of the roof
        reach = h.level * h.shine
        bar = m["lintel"] * (np.abs(x) < 0.95 * reach) * (big * alive * s.hero_light)
        heat += bar * 0.9
        iron += bar * 0.35
    for ring in m["rings"]:
        ring[0] += beats
        if ring[1]:  # the snare answers with a hot one coming back in
            iron += band(rad - (1.45 - 0.50 * ring[0]), 0.05) * front * (0.9 * alive * float(np.exp(-ring[0] / 1.4)))
        else:
            wave = band(rad - (0.75 + 0.55 * ring[0]), 0.075) * front * (alive * float(np.exp(-ring[0] / 1.8)))
            mint += wave
            wood += 0.35 * wave
    m["rings"] = [v for v in m["rings"] if v[0] < 1.5]
    for puff in m["puffs"]:
        puff[0] += beats
        age, px, pz, power = puff
        size = 0.32 + 0.20 * age
        off = np.sqrt(0.55 * np.square(x - px) + np.square(y + 1.05 - 0.95 * age) + np.square(m["z"] - pz)) - size
        cloud = np.clip((0.30 * m["lump"] - off) * 7, 0, 1) * (0.3 + 1.0 * m["lump"])
        cloud *= power * alive * float(np.exp(-age / 1.05)) * (1.0 if pz > 0 else 0.2)
        mint += cloud * 1.15
        wood += cloud * (0.2 * float(np.exp(-age / 0.5)))
    m["puffs"] = [v for v in m["puffs"] if v[0] < 2.8][-10:]

    light *= s.light
    tint = np.stack([c["iron"], c["heat"], c["wood"], c["mint"]])
    np.minimum(light.T @ tint, 1.5, out=rgb)
