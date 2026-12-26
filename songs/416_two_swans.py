"""Two swans on black water. A white neck climbs one post and bends along the top, its partner does the same
from the post across, and they reach for different corners: they miss, sink, glide a quarter turn, lean again.
Every sung syllable runs up both necks as a bead of light and opens the coral beaks. In the breakdown only
the slow necks and their moonlit wakes are left. At the drop the beaks meet at last: two curves close into one
outline, and each kick pushes a rose ripple out along the floor from under the kiss. The second drop opens the
wings, long quills that sweep down from each post across the frame."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Meant to Be (Insideinfo Remix)", "artist": "Hybrid Minds / Grimm / Insideinfo", "bpm": 175.0, "seconds": 318}
SWATCHES = {"feather": "#e6edff", "beak": "#ff5a1e", "water": "#0a2470", "rose": "#ff1f62", "blush": "#ff86a4"}
RING = (0, 1, 5, 4)  # the floor corners in the order you'd walk them, +2 is the one above


def setup(cube):
    g = Place(cube)
    foot, quill = [], []
    for c in RING:
        d = cube.xyz - cube.corner_xyz[c]
        flat = np.hypot(d[:, 0], d[:, 2])
        foot.append((flat / 2.6).astype(np.float32))
        quill.append(np.arctan2(flat, np.maximum(d[:, 1], 0)).astype(np.float32))  # 0 is straight up the post
    return {"hero": Hero("voice", 330, 1100), "score": Score(), "at": g, "foot": foot, "quill": quill,
            "floor": (g.y < -0.86) & ~g.post, "clock": 0.0, "turn": 0, "reach": [0.0, 0.0], "beads": [],
            "ripples": [], "kiss": 9.0, "wing": 0.0, "met": 0.0, "bite": 0.0, "slide": 0.0}


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, cube = s.ear, f.cube
    if f.discontinuity:
        st["beads"], st["ripples"], st["kiss"], st["met"] = [], [], 9.0, 0.0
    beats = f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    storm = s.storm > 0.6 and s.since < 400
    second = s.drops >= 2 and s.drops % 2 == 0
    if s.drop:
        st["clock"], st["kiss"], st["slide"] = 0.0, 0.0, 0.0
    old = st["clock"]
    st["clock"] += beats * (1.0 if storm else 0.5 + 0.5 * s.drive)
    t = st["clock"]
    st["met"] += (storm - st["met"]) * (1 - np.exp(-beats / (0.15 if storm else 2.0)))
    st["bite"] = max(float(ear.crack) * s.drive, h.shine * 0.7, st["bite"] * np.exp(-beats / 0.4))

    # --- where the swans are and how far each neck has got: 1 is the top of the post, 2 the next corner
    scene = s.scene % 3 if storm else -1
    slide = 0.0
    if scene < 0:                      # lean, miss, sink, glide
        k = t % 16
        a = 1.86 * smooth(k / 5) * (1 - smooth((k - 8) / 3))
        b = 1.86 * smooth((k - 1.5) / 5) * (1 - smooth((k - 8.5) / 2.5))
        slide = float(smooth((k - 11.5) / 4))
        if int(old // 16) != int(t // 16):
            st["turn"] += 1
            slide = 0.0
    elif scene == 0:                   # held together, with one small breath a bar
        a = b = 2.0 - 0.16 * np.clip(t % 4 - 3, 0, 1)
    elif scene == 1:                   # draw back and kiss again on every other bar
        k = t % 8
        a = b = 2.0 - 1.25 * smooth((k - 2) / 2.5) * (1 - smooth((k - 6) / 2))
        if int(old // 8) != int(t // 8):
            st["kiss"] = 0.0
    else:                              # circling: over, down, and round to the next corner
        k = t % 8
        a = b = 2.0 * (1 - smooth((k - 4) / 1.6))
        a = b = a if k < 5.6 else 0.0
        a = b = max(a, 2.0 * smooth(k / 1.2)) if k < 4 else a
        slide = float(smooth((k - 5.6) / 2.4))
        if int(old // 8) != int(t // 8):
            st["turn"] += 1
            st["kiss"], slide = 0.0, 0.0
    # The necks bend, they don't jump
    for i, goal in enumerate((a, b)):
        st["reach"][i] += (goal - st["reach"][i]) * (1 - np.exp(-beats / (0.12 if s.since < 1 else 0.3)))
    q = st["turn"]
    meet = RING[(q + 1) % 4]
    st["kiss"] += beats

    # --- black water: only its ripples show
    floor = st["floor"]
    if ear.beat and s.drive > 0.4:
        where = (q + 1) % 4 if storm else (q + 2 * (ear.beats % 2)) % 4
        st["ripples"] = st["ripples"][-4:] + [[0.0, where, storm]]
    water = np.zeros(g.n, np.float32)
    for r in st["ripples"]:
        r[0] += beats
        far = st["foot"][r[1]]
        line = np.clip(1 - np.abs(far - r[0] * 0.55) / (0.11 if r[2] else 0.06) + 0.5, 0, 1)
        water = np.maximum(water, line * max(0.0, 1 - r[0] / 3.2) * (1.0 if r[2] else 0.6))
    low = floor * 1.0 + ~floor * np.clip(0.5 - (g.y + 1) * 3, 0, 1) * st["met"]
    tint = c["water"] * 1.5 + (c["rose"] * 1.2 - c["water"] * 1.5) * st["met"]
    rgb += (water * low)[:, None] * tint
    moon = floor * np.clip(np.sin(9 * g.x + 7 * g.z + 0.6 * t) * 2 - 1.1, 0, 1) * (1 - s.drive) * 0.5 * alive
    rgb += moon[:, None] * c["water"]

    # --- wings, only once they've met for the second time
    want = (second and storm) * 1.0
    st["wing"] += (want - st["wing"]) * (1 - np.exp(-beats / 0.8))
    if st["wing"] > 0.02:
        beat_ = 0.5 - 0.5 * np.cos(np.pi * (t % 4) / 2)
        for side in (0, 2):
            ang = st["quill"][(q + side) % 4]
            for j in range(3):
                spread = (0.3 + 0.44 * j) * (0.35 + 0.75 * beat_)
                quill = np.clip(1.5 - np.abs(ang - spread) / 0.045, 0, 1) * (g.y > -0.8)
                rgb += (quill * st["wing"] * (1.0 - 0.12 * j))[:, None] * (c["blush"] if j % 2 else c["rose"])
    rgb *= s.light

    # --- the swans
    if h.note:
        st["beads"] = st["beads"][-5:] + [0.0]
    st["beads"] = [x + beats * 1.1 for x in st["beads"] if x < 2.3]
    neck, bead, beak, flush = (np.zeros(g.n, np.float32) for _ in range(4))
    for i in (0, 1):
        at, u = (q + 2 * i) % 4, st["reach"][i]
        way = 1 if i == 0 or scene < 0 else -1
        base, nxt = RING[at], RING[(at + way) % 4]
        # The body sits on the water and glides to the next corner
        idx, along = cube.route(base, RING[(at + 1) % 4])
        body = np.clip((0.17 - np.abs(along - slide)) * 25, 0, 1)
        neck[idx] = np.maximum(neck[idx], body * 0.75)
        for leg, (p, r) in enumerate(((base, base + 2), (base + 2, nxt + 2))):
            idx, along = cube.route(p, r)
            d = along + leg
            on = np.clip((u - d) * 22, 0, 1)
            neck[idx] = np.maximum(neck[idx], on * (0.08 + 0.62 * np.clip(1.25 - (u - d) * (1 - 0.6 * st["met"]), 0, 1) ** 1.5))
            tip = np.clip((0.17 - np.abs(d - u + 0.05)) * 25, 0, 1) * (u > 0.15)
            beak[idx] = np.maximum(beak[idx], tip)
            if storm:                  # each ripple also runs back down the necks from the kiss
                for w in st["ripples"]:
                    flush[idx] = np.maximum(flush[idx], on * np.clip((0.2 - np.abs(u - d - w[0] * 0.8)) * 20, 0, 1))
            for x in st["beads"]:
                bead[idx] = np.maximum(bead[idx], on * np.clip((0.11 - np.abs(d - x)) * 25, 0, 1))
        if storm and scene != 2 and not second:       # and along the water, so the outline closes
            idx, along = cube.route(base, RING[(at + way) % 4])
            neck[idx] = np.maximum(neck[idx], np.clip((min(1.0, s.since * 0.8) - along) * 20, 0, 1) * 0.34)
    show = alive * s.hero_light
    rgb *= (1 - np.clip(neck * 1.2, 0, 1) * 0.8)[:, None]
    rgb += (neck * (0.6 + 0.4 * h.level) * show * (1 - flush))[:, None] * c["feather"]
    rgb += (flush * show)[:, None] * c["rose"]
    rgb += (bead * show)[:, None] * c["feather"]
    rgb *= (1 - 0.9 * beak)[:, None]
    rgb += (beak * (0.55 + 0.6 * st["bite"]) * show)[:, None] * (c["beak"] * (1 - 0.3 * st["met"]) + c["rose"] * 0.3 * st["met"])
    # The kiss: a shell of rose opening from where the beaks touch
    if st["kiss"] < 2.5:
        gap = g.gaps[:, meet + 2]
        ring = np.clip(1.5 - np.abs(gap - 0.55 * st["kiss"]) / 0.07, 0, 1) * (1 - st["kiss"] / 2.5)
        rgb += (ring * show * 1.1)[:, None] * c["blush"]
