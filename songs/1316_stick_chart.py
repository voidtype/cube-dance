"""A stick chart from the Marshall Islands: bent canes in straw yellow lie across the frame to show how
the swells run, and white shells mark islands nobody can see yet. Each note lights a shell and sends a
swell out from it that bends the canes. When the beat comes, green peaks push up out of the sea at the
shells, with surf round their feet on the kick and the ridges catching light on the snare.

Before a drop the land sinks and the canes lie down again. At the drop the canes lift off and fly up out
of the frame, and every island rises to its full height at once with the morning behind it.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Distant Shores", "artist": "Metrik", "bpm": 174, "seconds": 324}
SWATCHES = {"straw": "#ffb52e", "shell": "#fff4e0", "green": "#00b83c", "deep": "#006a38", "sea": "#0050b4",
            "foam": "#9ffff0", "dawn": "#ff6a3c"}
# where the islands are (x, z), how tall and how steep
ISLES = np.array([(-0.95, 1.0, 1.65, 3.2), (0.22, 1.0, 1.2, 3.4), (1.0, 0.9, 2.05, 3.0),
                  (-1.0, -0.8, 1.9, 3.4), (0.8, -1.0, 1.5, 3.2)], np.float32)
# the canes: height in the middle, slope along x, slope along z, bow
CANES = np.array([(-0.62, 0.30, 0.10, 0.22), (-0.20, -0.42, 0.15, -0.20), (0.18, 0.36, -0.20, 0.24),
                  (0.55, -0.26, -0.12, -0.22), (0.86, 0.12, 0.2, -0.16)], np.float32)


def setup(cube):
    at = Place(cube)
    off = np.hypot(at.x[:, None] - ISLES[:, 0], at.z[:, None] - ISLES[:, 1]).astype(np.float32)
    # ridges: slanting bands down each side of a peak
    side = np.where(at.x[:, None] + at.z[:, None] > ISLES[:, 0] + ISLES[:, 1], 1.0, 0.6)
    ridge = 0.5 + 0.5 * np.sign(0.45 + np.sin(TAU * (at.y[:, None] * 0.8 + off * 1.8)))
    front_post = at.post & (at.z > 0.5)  # long solid blocks with a narrow gap, the crowd's side first
    ridge[front_post] = 0.5 + 0.5 * np.sign(0.86 + np.sin(TAU * (at.y[front_post, None] * 0.8 + 0.1)))
    bow = 1 - np.square(at.x)[:, None]
    canes = CANES[:, 0] + CANES[:, 1] * at.x[:, None] + CANES[:, 2] * at.z[:, None] + CANES[:, 3] * bow
    # each shell sits on the front of the frame, or on the frame nearest to its island
    spots = np.array([(-1, -0.62, 1), (0.28, -1, 1), (1, 0.28, 1), (-0.42, 1, 1), (-1, 0.42, 1), (0.62, 1, 1)], np.float32)
    xyz = np.stack((at.x, at.y, at.z), 1).astype(np.float32)
    gaps = np.linalg.norm(xyz[:, None] - spots[None], axis=2).astype(np.float32)
    return {"hero": Hero("lead", 320, 1000), "score": Score(), "x": at.x.astype(np.float32), "y": at.y.astype(np.float32),
            "z": at.z.astype(np.float32), "off": (off * ISLES[:, 3]).astype(np.float32), "shore": off.min(axis=1), "sun": np.hypot(at.x + 0.15, at.y - 1).astype(np.float32), "side": side.astype(np.float32), "ridge": ridge.astype(np.float32),
            "canes": canes.astype(np.float32), "gaps": np.asfortranarray(gaps), "rail": ((at.z > 0.8) & (at.y > 0.85) & (np.abs(at.x) < 0.9)).astype(np.float32),
            "front": (0.4 + 0.6 * np.clip(at.z + 0.6, 0, 1)).astype(np.float32),
            "swells": [], "count": 0, "last": 0, "land": 0.0, "busy": 0.0, "tide": 0.0, "surf": 9.0, "ridges": 0.0,
            "fly": 9.0, "shells": np.zeros(len(spots), np.float32), "drift": 0.0, "jolt": np.zeros(len(ISLES), np.float32)}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, s = st["hero"], st["score"].follow(f, st["hero"])
    ear, beats, y = s.ear, dt / s.span, st["y"]
    if f.discontinuity:
        st["swells"].clear()
        st.update(land=0.0, busy=0.0, fly=9.0, surf=9.0)
        st["shells"][:] = 0
        st["jolt"][:] = 0
    alive = float(min(1.0, 3 * f.energy))
    # nobody can see the islands at first: they come up over four bars of beat
    seen = 1.0 if s.drops or s.storm > 0.5 else min(1.0, max(0.0, s.opened - 4) / 16)

    def ease(name, to, up, down):
        st[name] = float(st[name] + (to - st[name]) * (1 - np.exp(-beats / (up if to > st[name] else down))))

    sink = float(np.clip((s.togo - 0.5) / 8, 0, 1)) if s.togo < 8.5 else 1.0  # two bars before a drop
    if s.drop:
        st["fly"], st["busy"] = 0.0, 1.0
        st["jolt"][:] = 0.5
    st["fly"] = min(99.0, st["fly"] + beats)
    ease("busy", s.drive, 1.5, 4)
    busy = st["busy"]
    height = float(busy * (0.80 + 0.20 * s.storm) * sink * seen)
    ease("land", height, 0.5 if s.since < 4 else 3, 2)
    if s.drop:  # every island is there at once, up to its peak
        st["land"] = height
    land = st["land"]
    ease("tide", ear.rumble, 0.2, 0.8)
    st["surf"] += beats
    st["ridges"] = float(st["ridges"] * np.exp(-beats / 0.6))
    st["jolt"] *= np.exp(-beats / 0.7)
    st["shells"] *= np.exp(-beats / (1.2 if busy < 0.4 else 0.7))
    st["drift"] += beats * (0.03 + 0.05 * busy)
    if ear.kick and busy > 0.4:
        st["surf"] = 0.0
        st["jolt"][ear.beats % len(ISLES)] = 0.30  # one island jumps on each kick, front ones too
        st["jolt"][ear.beats % 3] = 0.30
    if ear.snap:
        st["ridges"] = 1.0

    # a note lights a shell and sends a swell out of it
    if h.note:
        st["count"] += 1
        pick = (int(h.pitch * 2.99) * 2 + st["count"]) % st["shells"].size
        if pick == st["last"]:
            pick = (pick + 1) % st["shells"].size
        st["last"], st["shells"][pick] = pick, 1.0
        st["swells"] = st["swells"][-2:] + [[0.0, pick]]
    bend = np.zeros_like(y)
    ring = np.zeros_like(y)
    for swell in st["swells"]:
        swell[0] += beats
        gap = st["gaps"][:, swell[1]] - float(0.55 * swell[0])
        wave = np.clip(1 - np.abs(gap) / 0.28, 0, 1) * float(np.exp(-swell[0] / 1.6))
        bend += wave * np.sign(gap)
        ring = np.maximum(ring, wave)

    # --- the sea ---
    level = -0.93 + 0.26 * st["tide"] * (0.4 + 0.6 * busy) + 0.05 * np.sin(5 * st["x"] + 3 * st["z"] - TAU * st["drift"] * 4)
    sea = np.clip((level - y) * 14, 0, 1) * (np.sin(4 * st["x"] - 3 * st["z"] + TAU * st["drift"] * 3) > 0.35)
    rgb += c["sea"] * (sea * alive * (0.25 + 0.55 * st["tide"] * busy) * (0.4 + 0.6 * sink))[:, None]

    # --- the islands ---
    if land > 0.02:
        tall = (ISLES[:, 2] * land * (1 + st["jolt"]))[None].astype(np.float32)
        top = tall - st["off"] * float(0.75 + 0.25 * land)  # above the sea floor
        under = top - (y[:, None] + 1)
        which = under.argmax(axis=1)
        rows = np.arange(len(y))
        above = under[rows, which]
        solid = np.clip(above * 14, 0, 1)
        shade = st["side"][rows, which]
        ridge = st["ridge"][rows, which]
        skyline = np.clip(1 - np.abs(above) / 0.10, 0, 1) * solid
        lit = shade * (0.13 + ridge * (0.72 + 0.50 * st["ridges"]) + 0.10 * st["ridges"])
        rgb *= (1 - 0.8 * solid)[:, None]
        rgb += (c["deep"] + (c["green"] - c["deep"]) * ridge[:, None]) * (solid * lit * alive * 1.2)[:, None]
        rgb += c["straw"] * (skyline * alive * (0.35 + 0.65 * st["ridges"]))[:, None]
        # surf runs up the beaches and out along the floor
        reach = st["surf"] * 0.75
        foam = np.clip(1 - np.abs(st["shore"] - reach) / 0.20, 0, 1) * (y < -0.55) * float(np.exp(-st["surf"] / 0.7))
        rgb += c["foam"] * (foam * alive * busy * sink)[:, None]
        if s.storm > 0.05:  # morning behind the peaks, wider in the second drop
            wide = float((0.42 + 0.25 * (s.drops > 1) + 0.10 * ear.thump) * s.storm)
            sky = np.clip((wide - st["sun"]) * 20, 0, 1) * (1 - solid)
            if s.since < 5:  # the first bar of it lights the whole of the front rail
                sky = np.maximum(sky, st["rail"] * min(1.0, 5 - s.since))
            rgb += c["dawn"] * (sky * float(s.storm * alive * (0.65 + 0.35 * ear.thump) * sink))[:, None]

    # --- the canes ---
    lift = 0.0
    if st["fly"] < 6:  # the drop: they lift off, quicker and quicker
        lift = 0.10 * st["fly"] + 0.16 * st["fly"] ** 2
    elif land > 0.3:  # then they keep passing overhead, a swell at a time
        lift = (st["fly"] / 8 % 1.0) * 2.6
    lines = st["canes"] + 0.05 * np.sin(TAU * (st["drift"] + np.arange(len(CANES)) * 0.27))
    if st["fly"] >= 6 and land > 0.3:
        lines = (lines + 1.3 + lift) % 2.6 - 1.3
    else:
        lines = lines + lift
    some = slice(None) if land < 0.3 or st["fly"] < 6 else slice(0, 4, 2)  # two at a time over the islands
    gap = np.abs(y[:, None] - lines[:, some].astype(np.float32) - 0.20 * bend[:, None])
    thick = 0.08
    cane = np.clip(1.5 - gap * (1.5 / thick), 0, 1).max(axis=1)
    rgb += c["straw"] * (cane * alive * (0.62 + 0.5 * ring) * (0.45 + 0.55 * sink))[:, None]
    rgb += c["sea"] * (ring * 0.35 * alive * (1 - busy))[:, None]

    # --- the shells: always there, faint, until a note finds one ---
    rgb *= float((1 - 0.35 * h.shine) * s.light)
    size = 0.11 + 0.17 * st["shells"] + 0.05 * h.level * (st["shells"] > 0.5)
    shell = np.clip((size - st["gaps"]) * 25, 0, 1) * (0.30 + 0.90 * st["shells"])
    glow = shell.max(axis=1)
    rgb *= (1 - 0.8 * np.clip(glow, 0, 1))[:, None]
    rgb += c["shell"] * (glow * alive * s.hero_light)[:, None]
    # and a note's swell shows as a pale ring while the beat is on
    rgb += c["foam"] * (np.clip(ring - 0.45, 0, 1) * st["front"] * float(land * alive * s.hero_light * 1.3))[:, None]
