"""Footprints as big as bathtubs in wet brown mud, and nobody there. The front of the cube is the ground
seen from above: every heavy bass note sinks a round pit into it, black at first, then water seeps in from
the rim and shines pewter. They come nearer and wider. The drop is the other end of the animal: a thin
bone-white tail cracks round the frame on every snare, faster than its own bang, which bursts out of the
corner where the tip ended half a beat late. The mud heaves with the bass. In the breakdown the tail lies
still on the ground, only its tip curling. The second time there are two tails, and they lash together.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Diplodocus", "artist": "Noisia", "bpm": 172, "seconds": 181}
SWATCHES = {"mud": "#7a3f12", "wet": "#c9761f", "pewter": "#8fb0c6", "bone": "#fff2d2"}

# Corners are left/right, bottom/top, back/front: 1 and 5 are front bottom, 3 and 7 front top.
TAIL = (1, 5, 7, 3, 1, 0, 4, 5, 7)        # round the front, then along the ground behind, and back
OTHER = (5, 1, 3, 7, 5, 4, 0, 1, 3)
GAIT = (0, 3, 1, 2)                       # which foot comes down next, opposite corners like a real walk


def setup(cube):
    at = Place(cube)
    p = cube.xyz.astype(np.float32)
    h = float(np.abs(p).max())
    feet = np.array([(-h, -h, h), (h, -h, h), (-h, h, h), (h, h, h), (0, -h, h), (0, h, h),
                     (-h, -h, -h), (h, -h, -h), (-h, h, -h), (h, h, -h)], np.float32)
    far = np.linalg.norm(p[:, None] - feet[None], axis=2).astype(np.float32).T.copy()
    # Mud comes in clods about a hand wide, some wetter than others
    clod = np.floor(p / 0.17).astype(int) + 20
    lump = cube.rng.random((40, 40, 40)).astype(np.float32)[clod[:, 0], clod[:, 1], clod[:, 2]]
    # The outside strips of each beam, for the thin part of the tail
    thin = (np.sort(np.abs(p), axis=1)[:, 1] > 1.25).astype(np.float32) * ~cube.corners
    legs = [[cube.route(a, b) for a, b in zip(way, way[1:])] for way in (TAIL, OTHER)]
    return {"hero": Hero("bass", 45, 240), "score": Score(), "at": at, "far": far, "lump": lump, "legs": legs, "thin": thin.astype(np.float32),
            "prints": [], "cracks": [], "bangs": [], "steps": 0, "wait": 0.0, "lash": 0.0, "side": 0,
            "heave": 0.0, "curl": 0.0, "slam": 0.0}


def lay(out, legs, tip, length, thin):
    """A tail along the frame: one thin line on the outside of the beams, and a thick hard tip."""
    for i, (idx, along) in enumerate(legs):
        if tip < i or tip - length > i + 1:
            continue
        behind = tip - i - along
        v = np.clip(behind * 14, 0, 1) * np.where(behind < 0.38, 1, np.clip((length - behind) / (0.5 * length), 0, 1) * thin[idx])
        out[idx] = np.maximum(out[idx], v)


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, at, far, lump = st["hero"], st["at"], st["far"], st["lump"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["prints"], st["cracks"], st["bangs"] = [], [], []
        st["steps"] = 0
    alive = min(1.0, 3 * f.energy)
    busy = max(s.storm, s.drive)
    second = s.drops >= 3
    st["wait"] += beats
    st["lash"] += beats
    st["slam"] *= float(np.exp(-beats / 5))

    # --- what the animal does ---
    heavy = ear.kick or h.note
    if s.drop:
        st["prints"], st["cracks"], st["bangs"] = [[0.0, 4, 1.7]], [[0.0, 0], [0.0, 1]], []
        st["wait"] = st["lash"] = 0.0
        st["slam"] = 1.0
    elif heavy and st["wait"] > (0.85 if busy > 0.5 else 1.6) and alive > 0.2:
        n = st["steps"]
        near = min(1.0, 0.45 + n / 26)     # they come nearer
        foot = GAIT[n % 4]
        size = 0.95 if busy > 0.5 else 0.95 * near
        st["prints"] = st["prints"][-4:] + [[0.0, foot, size], [0.0, 9 - foot, size * 0.8]]
        st["steps"] += 1
        st["wait"] = 0.0
    if ear.snap and busy > 0.5 and s.drops and st["lash"] > 0.9 and not s.drop:
        st["side"] ^= 1
        st["cracks"] = st["cracks"][-3:] + [[0.0, st["side"]]] + ([[0.0, st["side"] ^ 1]] if second else [])
        st["lash"] = 0.0

    # --- the mud: on the ground, and heaving up the posts with the bass ---
    st["heave"] += ((0.25 + 0.75 * ear.rumble) * busy - st["heave"]) * (1 - float(np.exp(-dt / 0.07)))
    top = -0.86 + 0.95 * st["heave"] + 0.22 * np.sin(2.4 * at.x + 0.9 * at.z + 0.7 * f.t) * (0.3 + st["heave"])
    bed = np.clip((top - at.y) * 12, 0, 1) * (lump < 0.55) * (0.4 + 0.9 * lump)
    skin = np.clip(1 - np.abs(at.y - top) * 9, 0, 1) * busy

    # --- the prints ---
    top = top.astype(np.float32)
    hole = np.ones(at.n, np.float32)
    water = np.zeros(at.n, np.float32)
    rim = np.zeros(at.n, np.float32)
    splash = np.zeros(at.n, np.float32)
    keep = []
    last = 5.0 if busy > 0.5 else 9.0
    for one in st["prints"]:
        one[0] += beats
        age, foot, size = one
        if age > last:
            continue
        keep.append(one)
        d = far[foot]
        r = size * (1 - float(np.exp(-9 * age - 0.3)))
        gone = min(1.0, (last - age) / 2.0)
        within = np.clip((r - d) * 25, 0, 1)
        hole *= 1 - within
        rim = np.maximum(rim, np.clip(1.4 - np.abs(d - r) / 0.055, 0, 1) * float(np.exp(-age / 2.2)))
        # water comes in from the rim to the middle
        seep = r * np.clip(1 - (age - 0.12) / (0.8 if busy > 0.5 else 2.2), 0, 1)
        shine = 0.55 + 0.45 * np.sin(17 * d - 5.0 * f.t)
        water = np.maximum(water, within * np.clip((d - seep) * 14, 0, 1) * gone * shine)
        # and what was there gets shoved outwards
        if age < 1.6:
            out = r + 0.9 * age
            splash += np.clip(1.3 - np.abs(d - out) / 0.13, 0, 1) * (d > r) * float(np.exp(-age / 0.55))
    st["prints"] = keep
    bed = np.maximum(bed * hole, 0)
    rgb += c["mud"] * ((bed * (0.75 + 0.45 * ear.thump * busy)) * alive)[:, None]
    rgb += c["wet"] * ((0.8 * skin * hole + np.minimum(splash, 1) * (0.6 + 0.4 * lump)) * alive)[:, None]
    rgb += c["pewter"] * ((0.62 * water + 0.95 * rim) * alive)[:, None]

    # --- the bang, late, out of the corner where the tip was ---
    keep = []
    for one in st["bangs"]:
        one[0] += beats
        if one[0] < 1.6:
            keep.append(one)
            d = far[one[1]]
            wave = np.clip(1.4 - np.abs(d - 2.6 * one[0]) / 0.17, 0, 1) * (1 - one[0] / 1.6)
            rgb += c["wet"] * wave[:, None]
    st["bangs"] = keep
    # Everything else makes way for the tail
    line = np.zeros(at.n, np.float32)
    keep = []
    for one in st["cracks"]:
        was = one[0]
        one[0] += beats
        age, side = one
        if was < 0.5 <= age:
            st["bangs"].append([0.0, 3 if side else 2])
        if age < 2.3:
            keep.append(one)
            lay(line, st["legs"][side], 8.0 * (1 - float(np.exp(-2.1 * age))), 3.2 * float(np.exp(-age / 1.5)), st["thin"])
    st["cracks"] = keep

    # --- between the storms the tail lies on the ground, and only the tip curls ---
    still = np.clip(1 - 1.6 * busy, 0, 1) * (s.drops > 0) * alive
    st["curl"] += beats * (0.05 + 0.25 * h.level)
    if still > 0.01:
        rest = np.zeros(at.n, np.float32)
        lay(rest, st["legs"][0], 2.15 + 0.75 * np.sin(st["curl"]) + 0.25 * h.level, 2.7, st["thin"])
        line = np.maximum(line, rest * still * (0.6 + 0.4 * h.level))
    rgb *= (1 - 0.85 * line)[:, None]
    rgb *= s.light * (0.88 + 0.35 * st["slam"])
    rgb += c["bone"] * (1.15 * line * s.hero_light)[:, None]
    np.clip(rgb, 0, 1, out=rgb)
