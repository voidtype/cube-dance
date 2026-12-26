"""The ugliest building in town. A slab of plank-marked concrete squats along the front of the frame, and with every
few glitches something worse is bolted on: a stair tower, a blind box, an overhang with no business staying up, all in
dishwater grey and bile. In a breakdown one lamp climbs its stairs. The drop switches on the insides: long slots down every
post and gun-slits along every beam blaze aquamarine, each a pipe of an organ, and the lump plays the music."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Hideous (Haywyre remix)", "artist": "Black Sun Empire & Noisia", "bpm": 100, "seconds": 265}
SWATCHES = {"concrete": "#8c9a92", "bile": "#a6b000", "aqua": "#00ffb4", "deep": "#006a78", "glass": "#d0fff0"}
# Each lump: centre, half size, the way it lurches in, and how much bile is in the mix
LUMPS = [((0, -1.2, 1.2), (0.75, 0.4, 0.4), (0, -1, 0), 0.0), ((-1.2, -0.5, 1.2), (0.4, 0.95, 0.4), (-1, 0, 0), 0.2),
         ((1.2, 0.85, 1.2), (0.6, 0.55, 0.5), (1, 0, 0), 0.7), ((-0.45, 1.2, 1.2), (0.65, 0.4, 0.5), (0, 1, 0), 0.1),
         ((1.2, -0.75, 0.9), (0.4, 0.6, 0.8), (1, 0, 0), 0.4), ((-1.2, 1.2, 0.2), (0.4, 0.45, 0.8), (0, 1, 0), 0.9),
         ((0.5, 1.2, 0.9), (0.3, 0.5, 1.0), (0, 1, 0), 0.3), ((-1.2, -1.2, -0.4), (0.5, 0.5, 0.8), (-1, 0, 0), 0.6),
         ((1.2, 0.0, -1.2), (0.5, 1.0, 0.5), (0, 0, -1), 0.2), ((0, -1.2, -1.2), (1.0, 0.5, 0.5), (0, 0, -1), 0.8)]


def setup(cube):
    g, rng = Place(cube), cube.rng
    x, y, z = cube.xyz.T
    size = np.abs(cube.xyz)
    # Four long pipes in every beam: each chord is outer or inner in the two directions across it
    axis = size.argmin(axis=1)
    out = size > 1.15
    bit = np.select([axis == 0, axis == 1], [out[:, 1] * 2 + out[:, 2], out[:, 0] * 2 + out[:, 2]], out[:, 1] * 2 + out[:, 0])
    upright = axis == 1
    pipe = np.where(upright, bit + 4 * (x * z < 0), (bit * 2 + 1) % 8 ^ (axis == 2))
    along = np.select([axis == 0, upright], [np.abs(x), (y + 1.35) / 2], np.abs(z)) / 1.35  # posts from the floor, beams from the middle
    boards = rng.uniform(0.45, 1.0, 40)
    lie = (y + np.where(upright, 0, x) + 2.7) / 0.18
    plank = boards[lie.astype(int) % 40] * np.where(lie % 1 < 0.42, 0.0, 1.0)
    still = [np.flatnonzero((np.abs(cube.xyz - np.array(mid)) < np.array(half)).all(axis=1)) for mid, half, _, _ in LUMPS]
    grit = 0.8 + 0.2 * rng.random(cube.n)
    return {"still": still, "hero": Hero("stab", 280, 1800), "score": Score(), "at": g, "xyz": cube.xyz.astype(np.float32), "pipe": pipe,
            "along": np.clip(along, 0, 1), "plank": (plank * grit).astype(np.float32), "front": z > 0.9, "upright": upright,
            "rail": ~upright, "built": 1, "came": np.full(len(LUMPS), 9.0), "wait": 0.0, "play": np.zeros(8), "full": np.full(8, 0.2),
            "lamp": 0, "lamp_for": 9.0, "step": np.floor(np.clip((y + 1.35) / 2.7, 0, 0.999) * 9).astype(int), "thud": 0.0,
            "lean": 0, "crown": 0.0}


def render(f, rgb):
    m, c, h, g, a = f.state, f.colour, f.state["hero"], f.state["at"], f.audio
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        m["built"] = 1
        m["came"][:] = 9.0
        m["play"][:] = 0
    m["came"] += beats
    m["wait"] -= beats
    m["lamp_for"] += beats
    m["thud"] = 1.0 if ear.kick else m["thud"] * np.exp(-beats / 0.45)
    m["crown"] = 1.0 if ear.snap else m["crown"] * np.exp(-beats / 0.4)
    if s.drop:
        m["built"] = len(LUMPS)
    # Bolt on something worse. Once it's all there, tear one off and slam it back.
    if (h.note or ear.snap) and m["wait"] <= 0 and s.drive > 0.4 and alive > 0.4:
        if m["built"] < len(LUMPS):
            m["came"][m["built"]] = 0.0
            m["built"] += 1
            m["wait"] = 3.0
        else:
            m["lean"] = (m["lean"] + 3) % len(LUMPS)
            m["came"][m["lean"]] = 0.0
            m["wait"] = 1.0
    calm = 1 - s.drive
    hold = np.clip(s.togo / 8, 0.12, 1) if s.togo < 8 and s.since > 20 else 1.0

    # --- concrete ----------------------------------------------------------------------------
    mass = np.zeros(len(m["plank"]), np.float32)
    bile = np.zeros_like(mass)
    for i in range(m["built"]):
        mid, half, way, sick = LUMPS[i]
        late = m["came"][i]
        lump = m["still"][i]
        if late < 0.5:  # lurches in, in three jerks
            off = 0.9 * (1 - np.floor(late * 6) / 3)
            q = np.abs(m["xyz"] - (np.array(mid) + np.array(way) * off).astype(np.float32)) - np.array(half, np.float32)
            lump = np.flatnonzero(q.max(axis=1) < 0)
        new = np.exp(-late / 0.8)
        mass[lump] = np.maximum(mass[lump], 0.55 + 0.45 * new)
        bile[lump] = max(sick * 0.7, new)
    insides = float(np.clip(s.storm * 1.4 - 0.3, 0, 1)) * (1 if s.drops else 0.4)
    grey = (0.62 - 0.50 * insides) * (0.55 + 0.45 * s.drive) + 0.15 * m["thud"] * s.drive * (1 - insides)
    wall = c["concrete"] + (c["bile"] - c["concrete"]) * bile[:, None]
    rgb += wall * (mass * m["plank"] * grey * alive * hold)[:, None]

    # --- one lamp on the stairs, in the quiet ------------------------------------------------------
    if calm > 0.1:
        if (h.note or ear.beat) and m["lamp_for"] > 0.45:
            m["lamp"] = (m["lamp"] + 1) % 18
            m["lamp_for"] = 0.0
        up = m["lamp"] if m["lamp"] < 9 else 17 - m["lamp"]
        side = g.x < 0 if m["lamp"] < 9 else g.x > 0
        stair = np.clip(1 - np.maximum(0, up - m["step"]) * 0.22, 0, 1) * (m["step"] <= up)
        rgb += c["aqua"] * (stair * side * g.post * m["front"] * calm * alive * 0.55)[:, None]
        rgb += c["glass"] * ((m["step"] == up) * side * g.post * m["front"] * calm * alive * 0.8)[:, None]
        # its light along the overhang
        rgb += c["deep"] * ((g.y > 0.7) * m["front"] * (np.abs(g.x) < 0.25 + 0.7 * ear.voice) * calm * alive * 0.9)[:, None]
    rgb *= s.light

    # --- the organ ----------------------------------------------------------------------------------
    if a.buckets_l is not None and len(a.buckets_l) >= 8:
        now = 0.5 * (np.asarray(a.buckets_l)[:8] + np.asarray(a.buckets_r)[:8])
    else:
        now = np.array([a.bass, a.bass, a.mid, a.mid, a.mid, a.treble, a.treble, a.treble])
    m["full"] = np.maximum(np.maximum(m["full"] * np.exp(-f.dt / 12), now), 0.08)
    level = np.clip((now / m["full"] - 0.12) / 0.78, 0, 1)
    m["play"] += (level - m["play"]) * (1 - np.exp(-f.dt / np.where(level > m["play"], 0.02, 0.13)))
    if insides > 0.01:
        part = s.scene % 4
        order = (np.arange(8) * (1, 3, 5, 7)[part] + s.scene) % 8  # the stops change every eight bars
        tall = m["play"][order[m["pipe"]]] ** 1.15 * 0.86 + 0.14
        along = 1 - m["along"] if part % 2 and s.drops > 1 else m["along"]
        pipe = (along < tall) & (m["front"] | (m["pipe"] % 2 == 1))
        lip = np.clip(1 - np.abs(along - tall) / 0.07, 0, 1) * (m["front"] | pipe)
        blaze = pipe * (0.40 + 0.60 * tall) * np.where(m["front"], 1.0, 0.6)
        power = insides * alive * hold * s.hero_light
        rgb *= (1 - 0.8 * pipe * insides)[:, None]
        base = c["deep"] + (c["aqua"] - c["deep"]) * np.clip(1.25 - along, 0, 1)[:, None]
        rgb += base * (blaze * power)[:, None] + c["glass"] * (lip * power * 0.8)[:, None]
        # Kick: the foundation slot. Snare: the overhang, in bile.
        rgb += c["glass"] * ((g.y < -0.7) * m["front"] * m["rail"] * m["thud"] * power * 0.75)[:, None]
        rgb += c["bile"] * ((g.y > 0.7) * m["front"] * m["rail"] * m["crown"] * power * 0.9)[:, None]
