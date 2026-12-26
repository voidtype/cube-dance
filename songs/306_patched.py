"""Leaking pipework. Pale blue jets hiss from pinholes in the pipes and spray right across the front, and on
every snare square copper patches slap over them, red hot, then cool. The kick is a surge of water in whatever
pipe is still bare. By the drop there's more patch than pipe, and they all blow off together and the water
bursts out behind them. Then it fills up again, faster. In the second drop whole pipes are plated at a time.
In a breakdown the patches drop off one by one and a couple of leaks are left hissing in the dark.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "01. Waeys - Patched", "artist": "", "bpm": 174.0, "seconds": 237}
SWATCHES = {"spray": "#a8e4ff", "water": "#1468ff", "copper": "#ff6a14", "hot": "#ffd9a0"}
SLOTS = 48


def setup(cube):
    at, xyz = Place(cube), cube.xyz
    axis = np.abs(xyz).argmin(axis=1)
    along = np.take_along_axis(xyz, axis[:, None], 1)[:, 0] / 1.35
    place = np.clip((along + 1) * 2, 0, 3.999)
    slot = at.edge * 4 + place.astype(int)
    middle = np.array([xyz[slot == k].mean(axis=0) for k in range(SLOTS)])
    front = middle[:, 2] > 0.95
    cone, far = np.zeros((SLOTS, cube.n), np.float32), np.zeros((SLOTS, cube.n), np.float32)
    for k, p in enumerate(middle):
        # every leak sprays across the cube and lands on the front
        aim = np.array([-p[0] + cube.rng.uniform(-.5, .5), -p[1] + cube.rng.uniform(-.5, .5), 1.15]) - p
        aim /= np.linalg.norm(aim)
        off = xyz - p
        t = off @ aim
        wide = np.sqrt(np.maximum(np.square(off).sum(axis=1) - t * t, 0))
        cone[k] = (t > 0.1) & (wide < 0.07 + 0.21 * t)
        far[k] = np.sqrt(np.square(off).sum(axis=1))
    order = np.concatenate([cube.rng.permutation(np.flatnonzero(front)), cube.rng.permutation(np.flatnonzero(~front))])
    return {"hiss": Hero("stab", 350, 2000), "score": Score(), "along": along.astype(np.float32),
            "edge": at.edge, "slot": slot, "off": (place % 1 - 0.5).astype(np.float32), "grain": at.grain,
            "front": front, "order": order, "cone": cone, "far": far, "near_side": (xyz[:, 2] > -0.95).astype(np.float32),
            "rng": cube.rng, "patch": np.zeros(SLOTS, bool), "heat": np.zeros(SLOTS), "jets": [], "blown": 9.0,
            "surge": 9.0, "clock": 0.0, "drip": 0.0, "scene": 0, "plate": 0}


def leak(q, most):
    """Open a new pinhole in bare pipe, the front first."""
    bare = [k for k in q["order"] if not q["patch"][k] and k not in q["jets"]]
    near = [k for k in bare if q["front"][k]]
    if bare and len(q["jets"]) < most:
        some = near if near and sum(q["front"][k] for k in q["jets"]) < most / 2 else bare
        q["jets"].append(some[int(q["rng"].integers(len(some)))])


def render(f, rgb):
    q, c = f.state, f.colour
    h = q["hiss"]
    s = q["score"].follow(f, h)
    e, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        q["patch"][:] = False
        q["heat"][:] = 0
        q["jets"].clear()
        q.update(blown=9.0, surge=9.0)
    loud = max(s.drive, s.storm)
    busy = loud > 0.4
    q["blown"] += beats
    q["surge"] = 0.0 if e.kick else q["surge"] + beats
    q["clock"] += beats
    q["heat"] *= np.exp(-beats / 0.7)
    patch, heat, jets = q["patch"], q["heat"], q["jets"]

    # --- the story of the patches
    full = patch.sum() >= 46
    turn = s.scene != q["scene"] and busy and s.drops > 0 and patch.sum() > 20
    q["scene"] = s.scene
    if s.drop or turn or full and s.drops > 0 and e.beat:
        q["blown"] = 0.0
        patch[:] = False
        jets.clear()
    most = 8 if busy and s.drops else 5 if busy else 2
    if h.note or e.kick or not jets:
        leak(q, most)
        if busy and s.drops:
            leak(q, most)
    if e.snap and q["blown"] > 0.6 and loud > 0.2:
        if s.drops and s.drops % 2 == 0 and busy:
            q["plate"] = (q["plate"] + 5) % 12          # a whole pipe, and the one after it
            hit = [4 * p + j for p in (q["plate"], (q["plate"] + 6) % 12) for j in range(4)]
        else:
            many = 3 if s.drops and busy else 2 if busy else 1
            hit = jets[:many]
            bare = [k for k in q["order"] if not patch[k] and k not in hit]
            if s.drops or patch.sum() < 38:
                hit = hit + bare[:many - len(hit)]
            else:
                hit = list(q["rng"].choice(q["order"][:16], 3))   # nowhere left: hammer the old ones
        for k in hit:
            patch[k], heat[k] = True, 1.0
        jets[:] = [k for k in jets if not patch[k]]
    if s.calm > 8 and patch.any():                       # cold and quiet: they let go one at a time
        q["drip"] += beats
        if q["drip"] > 1:
            q["drip"] = 0.0
            patch[q["rng"].choice(np.flatnonzero(patch))] = False

    slot, off, along = q["slot"], q["off"], q["along"]
    bare = ~patch[slot]
    # The kick: water shoved out from the middle of every bare pipe
    at = np.abs(along)
    head = q["surge"] * 1.7
    pulse = bare * (at < head + 0.12) * (at > head - 0.5) * np.exp(-q["surge"] * 1.1)
    rgb += (pulse * (0.25 + 0.75 * loud) * q["near_side"])[:, None] * c["water"]

    # The leaks: a hole, and spray that lands on the far side
    push = 0.30 + 0.45 * h.level + 0.25 * e.rumble
    spray, holes = np.zeros(len(slot), np.float32), np.zeros(len(slot), np.float32)
    for k in jets[-8:]:
        d = q["far"][k]
        rush = (q["grain"] * 3 + d * 1.5 - q["clock"] * 1.2) % 1 < 0.35 + 0.35 * push
        np.maximum(spray, q["cone"][k] * rush, out=spray)
        np.maximum(holes, (d < 0.13 + 0.10 * push).astype(np.float32), out=holes)
    spray *= push * bare
    rgb += spray[:, None] * c["spray"]
    np.maximum(rgb, holes[:, None], out=rgb)

    # The patches: hard squares with two rows of rivets
    size = 0.40 + 0.10 * heat[slot]
    gap = np.abs(off)
    plate = patch[slot] & (gap < size)
    rivet = np.abs(gap - 0.27) < 0.035
    warm = heat[slot]
    cool = 0.20 + 0.16 * e.thump * loud
    glow = (plate & ~rivet) * (cool + (1.1 - cool) * warm)
    rgb *= (~plate)[:, None]
    rgb += glow[:, None] * (c["copper"] + (warm * warm * 0.6)[:, None] * (c["hot"] - c["copper"]))

    # Blown off: squares fly out from the middle of each pipe with the water behind them
    b = q["blown"]
    if b < 3:
        gone = along * np.exp(-1.0 * b)
        cell = np.abs((gone + 1) * 2 % 1 - 0.5)
        fly = (cell < 0.40 * (1 - b / 3)) & (np.abs(along) > 0.25 * b)
        burst = (np.abs(along) < 0.3 + 1.6 * b) & (q["grain"] < 0.75 - 0.2 * b) & ~fly
        fade = max(0.0, 1 - b / 3)
        rgb += (burst * q["near_side"] * fade)[:, None] * c["spray"]
        rgb[fly] = c["copper"] * min(1.0, 1.4 * fade)
    rgb *= s.light
    if s.light < 0.9 and jets:                           # one leak hisses on until the last beat
        rgb += (holes * s.hero_light * (1 - s.light))[:, None] * c["spray"]
