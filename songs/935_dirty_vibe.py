"""A filthy rug hung over a line and beaten.

A brown slab of woven cloth hangs from the top of the frame and sags in the middle. Every stab
punches a dent in it: the hem jumps up, the hole glows, and grey dust bursts out and sinks to the
floor. The kick swings the hem, and the build beats it thinner until almost nothing hangs there.

The drop knocks one huge clean diamond through the dirt. Its white rim runs out along every edge
of the front, crimson inside and jade in the corners. The bass pumps it, every stab knocks it
round. Later there are two diamonds, one inside the other, then a solid one tumbling towards the
crowd, then the rug is back, crimson and jade now, and beaten twice as hard.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, turned

API = 1
SONG = {"title": "Dirty Vibe (with Diplo, G-Dragon, and CL) - Habstrakt Remix",
        "artist": "Skrillex, CL, Diplo, Habstrakt", "bpm": 126.0, "seconds": 312}
SWATCHES = {"rug": "#a8521c", "dust": "#b9b2a6", "crimson": "#ff0a34", "jade": "#00d67a", "clean": "#fff6ea"}
SPECKS = 28


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    # the weave: hard cross stripes, coarse enough to see from the back of the crowd
    weave = np.where((np.floor((x + z * 0.5) * 5.5) + np.floor(y * 5.5)) % 2 == 0, 1.0, 0.34).astype(np.float32)
    rng = cube.rng
    return {
        "hero": Hero("stab", 300, 2000), "score": Score(), "at": at, "x": x, "y": y, "z": z, "weave": weave,
        "near": np.where(z > -0.7, 1.0, 0.55).astype(np.float32), "front": np.flatnonzero(z > 0.7),
        "sag": (0.55 * (1 - x * x) * (0.6 + 0.4 * (z > -0.7))).astype(np.float32),
        "dents": [], "blow": 0, "swing": 0.0, "kick": 0.0, "snap": 0.0, "bump": 0.0, "sure": 0.0, "thin": 0.0,
        "speck": np.zeros((SPECKS, 4), np.float32), "next": 0, "roll": 0.0, "to": 0.0, "size": 0.6, "tumble": 0.0,
        "jolt": rng.random((SPECKS, 2)).astype(np.float32),
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["dents"].clear()
        st["speck"][:] = 0
    way = 0 if f.freeze else -1 if f.reverse else 1
    x, y, near = st["x"], st["y"], st["near"]
    alive = min(1.0, 3 * f.energy)
    song = f.track if f.track and f.track.phrase else None
    sure = bool(s.drops and song and song.phrase.kind == "chorus" and f.energy > 0.2)
    st["sure"] += (sure - st["sure"]) * (1 - float(np.exp(-beats / 0.3)))
    clean = max(float(np.clip((s.storm - 0.6) / 0.25, 0, 1)), min(1.0, 1.02 * st["sure"]))
    scene = s.scene % 4 if s.drops < 3 else (s.scene + 2) % 4
    rug = max(1 - clean, clean * (scene == 3))
    fell = float(np.exp(-beats / 0.4))
    st["kick"] = max(st["kick"] * fell, float(ear.kick or ear.beat) * s.drive)
    st["snap"] = max(st["snap"] * fell, float(ear.snap) * (0.4 + 0.6 * s.drive))
    st["bump"] = max(st["bump"] * float(np.exp(-beats / 0.3)), float(h.note))
    st["swing"] += way * beats * np.pi / 2

    blow = h.note or (rug > 0.5 and clean > 0.5 and ear.kick)
    if blow:   # here, then there, never twice in the same place
        st["blow"] += 1
        spot = float((-0.75, 0.55, -0.1, 0.85, -0.45, 0.2)[st["blow"] % 6])
        st["dents"] = st["dents"][-3:] + [[0.0, spot]]
        for _ in range(7):
            k = st["next"] = (st["next"] + 1) % SPECKS
            a, b = st["jolt"][k]
            st["speck"][k] = (spot + 0.5 * (a - 0.5), 0.15 + 0.7 * b, 0.0, 1.0)

    # --- the rug ------------------------------------------------------------------------------
    if rug > 0.01:
        thin = float(np.clip(1 - s.togo / 16, 0, 1)) if clean < 0.5 else 0.0
        hem = 0.38 + 0.75 * thin - st["sag"] * (1 - thin) + float(0.10 * np.sin(st["swing"]) + 0.12 * st["kick"]) * x
        for d in st["dents"]:
            d[0] += beats
            hem = hem + float(0.75 * np.exp(-d[0] / 0.35)) * np.exp(-np.square((x - d[1]) * 2.6))
        hang = np.clip((y - hem) * 20, 0, 1)
        edge = np.clip(1.5 - np.abs(y - hem) * 14, 0, 1) * (y < 0.8)
        power = float(rug * alive * (0.50 + 0.30 * st["kick"] + 0.15 * ear.rumble) * (1 - 0.6 * thin)) * near
        if clean > 0.5:   # beaten clean: its colours show
            tone = np.where((np.floor(x * 2 + st["blow"]) % 2 == 0)[:, None], c["crimson"], c["jade"])
        else:
            tone = c["rug"]
        rgb += tone * (hang * st["weave"] * power)[:, None]
        rgb += c["dust"] * (edge * float(0.30 + 0.45 * st["kick"]) * power)[:, None]
        if st["dents"]:   # the beater lands
            age, spot = st["dents"][-1]
            hit = (np.abs(x - spot) < 0.24) & (y > hem - 0.1) & (st["z"] > 0.7)
            rgb[hit] = rgb[hit] * 0.2 + c["clean"] * float(np.exp(-age / 0.25) * rug * alive)
        # the snare slaps the floor under it and lifts a line of dust
        slap = (y < -0.8 + 0.25 * st["snap"]) & (np.abs(x) < 0.25 + 0.75 * st["snap"])
        rgb += c["dust"] * (slap * float(0.55 * st["snap"] * rug * alive) * near)[:, None]

    # --- dust: thrown out by a blow, then sinking ------------------------------------------------
    p = st["speck"]
    p[:, 3] *= float(np.exp(-beats / 1.8))
    p[:, 2] += beats * 0.35
    p[:, 1] -= beats * p[:, 2] * 0.9
    p[:, 0] += np.sign(p[:, 0]) * beats * 0.12
    p[:, 1] = np.maximum(p[:, 1], -0.93)
    if rug > 0.01 and (p[:, 3] > 0.05).any():
        i = st["front"]
        live = p[p[:, 3] > 0.05]
        # a speck lights whatever piece of the front is nearest its height or its place along the floor
        fx, fy = x[i], y[i]
        side = np.abs(fx) > 0.7
        off = np.abs(fy[:, None] - live[None, :, 1]) + np.where(side[:, None], 1.2 * (fx[:, None] * live[None, :, 0] < 0),
                                                              np.abs(fx[:, None] - live[None, :, 0]))
        grit = np.clip((0.085 - off) * 30, 0, 1) * live[None, :, 3]
        rgb[i] += c["dust"] * (np.minimum(grit.max(axis=1), 1) * float(0.95 * rug * alive))[:, None]

    # --- the diamond ------------------------------------------------------------------------------
    bright = clean if scene != 3 else 0.0
    if bright > 0.01:
        if h.note or ear.snap:   # knocked round, and it swings back past straight
            st["to"] += way * 0.5 * (1 if st["blow"] % 2 else -1)
        st["to"] *= float(np.exp(-beats / 1.5))
        st["roll"] += (st["to"] - st["roll"]) * (1 - float(np.exp(-beats / 0.12)))
        st["tumble"] += way * beats * (0.25 + 0.35 * st["kick"])
        burst = max(0.0, 1 - s.since / 0.7)
        goal = (0.98 + 0.34 * ear.rumble + 0.22 * st["kick"]) * (1 - burst)
        st["size"] += (goal - st["size"]) * (1 - float(np.exp(-beats / 0.08)))
        r = st["size"]
        if scene == 2:   # solid, turning over in the air
            q = np.abs(turned(f.cube.xyz, yaw=float(st["tumble"]), pitch=0.5, roll=float(st["roll"]))) / 1.35
            d = q.sum(axis=1) - 0.50
        else:
            co, si = float(np.cos(st["roll"])), float(np.sin(st["roll"]))
            d = np.abs(x * co + y * si) + np.abs(y * co - x * si)
        rim = np.clip(1.5 - np.abs(d - r) * 11, 0, 1)
        within = d < r - 0.06
        if scene == 1:   # one inside the other, swapping colours on the beat
            ring = np.floor((d - r) * 3.2 + (ear.beats % 2)) % 2 == 0
            gap = ((d - r) * 3.2 % 1.0) > 0.22
            fill_a, fill_b = ring & gap & (d < r + 0.3), ~ring & gap & (d < r + 0.3)
        else:
            fill_a = within & (d > r - 0.45 - 0.2 * st["kick"])
            fill_b = (d > r + 0.12) & (d > 1.94 - 0.35 * st["snap"])
        power = float(bright * alive)
        rgb += c["crimson"] * (fill_a * near * float(power * (0.60 + 0.40 * st["kick"])))[:, None]
        rgb += c["jade"] * (fill_b * near * float(power * (0.60 + 0.40 * max(st["snap"], st["kick"] * (scene == 1)))))[:, None]
        rim *= near * power
        rgb *= (1 - 0.8 * rim)[:, None]
        rgb += c["clean"] * (rim * float(0.75 + 0.35 * st["bump"]))[:, None]
    rgb *= max(s.light, 0.7 * s.hero_light) if clean < 0.5 else 1.0
