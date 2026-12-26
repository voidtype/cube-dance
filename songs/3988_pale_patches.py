"""The gallery after the paintings have been taken away. On walls the colour of weak tea there are clean pale
oblongs, all different sizes, where each picture used to hang. A caretaker's lamp crosses the front, and every
note of the lead makes one oblong remember its picture: a strip of sea, a cheek, a lemon. The kick knocks the
pictures sideways, posts then rails, and the snare drives a nail into the corners. The drop brings the
pictures home: big gilt rectangles glide in from the back wall and click on to the front, and the whole
collection hangs in full colour, rehung every bar. All but one. The smallest stays white to the end."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "In White Rooms (Neo Mix)", "artist": "Booka Shade", "bpm": 128, "seconds": 239}
SWATCHES = {"tea": "#8a5a28", "pale": "#ffe9cf", "lamp": "#ffc070", "gilt": "#ffa400"}
# What the pictures were: three bands of paint each
PAINT = [("#0018c0", "#0070ff", "#b0ecff"), ("#ff2848", "#ff5a5a", "#ffb09a"), ("#ffc400", "#ffe400", "#fff6a0"),
         ("#3a00b0", "#7a20ff", "#ff70d0"), ("#004c30", "#00b060", "#c8ff90"), ("#b00010", "#ff3000", "#ffb000"),
         ("#007080", "#00d0c0", "#d8fff0")]
# Where they hung: axis they lie along, the signs of the other two axes, from, to (metres)
HANG = [(1, -1, 1, -0.62, 0.60), (1, 1, 1, -0.10, 0.92), (0, 1, 1, -0.86, -0.12), (0, 1, 1, 0.22, 0.84),
        (0, -1, 1, -0.95, 0.02), (0, -1, 1, 0.34, 0.92), (1, 1, 1, -0.78, -0.42),  # this last one stays white
        (2, 1, 1, -0.70, 0.55), (2, -1, 1, -0.40, 0.80), (2, 1, -1, -0.55, 0.40), (2, -1, -1, -0.80, 0.50),
        (1, -1, -1, -0.30, 0.80), (1, 1, -1, -0.75, 0.35), (0, 1, -1, -0.60, 0.50)]
LOST = 6


def setup(cube):
    xyz = cube.xyz
    hung = []
    for axis, a, b, lo, hi in HANG:
        # (other axes in x, y, z order, except along z where it's x then y)
        others = [k for k in range(3) if k != axis]
        on = (np.abs(xyz[:, others[0]] - 1.15 * a) < 0.23) & (np.abs(xyz[:, others[1]] - 1.15 * b) < 0.23)
        on &= (xyz[:, axis] > lo - 0.16) & (xyz[:, axis] < hi + 0.16)
        idx = np.flatnonzero(on)
        hung.append((idx, xyz[idx, axis].astype(np.float32), lo, hi, axis))
    paint = np.array([[[int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)] for h in one] for one in PAINT], np.float32)
    n = len(HANG)
    return {"hero": Hero("lead", 280, 1100), "score": Score(), "hung": hung, "paint": paint,
            "x": xyz[:, 0] / 1.35, "z": xyz[:, 2].astype(np.float32), "at": Place(cube),
            "front": np.where(xyz[:, 2] > 0.9, 1.0, 0.4).astype(np.float32),
            "nails": [np.flatnonzero(cube.corners & (xyz[:, 2] > 0.9) & (xyz[:, 0] * xyz[:, 1] * d > 0)) for d in (1, -1)],
            "struck": 0, "rest": 0.0,
            "memory": np.zeros(n), "shown": np.arange(n) % len(PAINT), "wipe": np.full(n, 9.0), "next": 0,
            "knock": np.zeros(2), "way": 1, "nail": 0.0, "wait": 0.0, "click": 0.0, "gliding": [], "clock": 0.0,
            "home": 0.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["gliding"].clear()
        st["memory"][:] = 0
        st.update(home=0.0, click=0.0)
    alive = min(1.0, 0.15 + 3 * f.energy)
    going = float(np.clip((s.drive - 0.3) / 0.4, 0, 1))
    chorus = s.since < 20 or s.storm > 0.7
    st["home"] += (chorus - st["home"]) * (1 - np.exp(-beats / (0.1 if chorus else 4)))
    home = st["home"]
    scene = (ear.beats // 32 if s.since > 900 else s.scene) % 4
    st["clock"] += beats
    hush = float(np.clip((s.togo - 0.5) / 8, 0.15, 1)) if s.togo < 90 else 1.0  # the rooms empty before the drop
    memory, wipe, n = st["memory"], st["wipe"], len(HANG)

    # --- what each sound does
    st["knock"] *= np.exp(-beats / 0.45)
    st["click"] *= np.exp(-beats / 0.6)
    if ear.beat and going > 0.4:
        st["knock"][ear.beats % 2] = 1.0  # the posts, then the rails
        st["way"] = 1 if ear.beats // 2 % 2 else -1
        if ear.beats % (2 if chorus else 4) == 0:
            st["gliding"] = st["gliding"][-3:] + [0.0]
        if ear.beats % 4 == 0 and (chorus or scene == 3):  # rehang: every picture moves along one
            st["shown"] = (st["shown"] + 1) % len(PAINT)
            wipe[:] = 0.0
    if s.drop:
        st["gliding"] = [1.0]
        memory[:] = 1.0
        wipe[:] = 0.0
    st["rest"] -= beats
    if h.note and st["rest"] < 0:  # one at the front, and one somewhere behind it
        st["rest"] = 0.9
        k = st["next"] = (st["next"] + 1) % 12
        for i in ((k % 6), 7 + k % 7):
            memory[i] = 1.0
            wipe[i] = min(wipe[i], 0.4)
    memory *= np.exp(-beats / 2.2)
    wipe += beats
    st["wait"] -= beats
    if ear.snap and st["wait"] < 0 and going > 0.4:
        st["wait"], st["nail"], st["struck"] = 0.8, 1.0, 1 - st["struck"]
    st["nail"] *= np.exp(-beats / 0.4)

    # --- the walls, and the caretaker's lamp
    lit = 0.05 * st["front"] * hush
    sweep = np.abs((st["clock"] / 8) % 2.0 - 1) * 2.3 - 1.15  # across in two bars, and back
    lamp = np.clip((0.24 - np.abs(st["x"] - sweep)) * 12, 0, 1)
    if scene % 2:  # and his reflection
        lamp = np.maximum(lamp, np.clip((0.24 - np.abs(st["x"] + sweep)) * 12, 0, 1))
    lamp = lamp * st["front"] * (0.50 + 0.15 * (1 - going))

    # --- the gilt frames, gliding from the back wall to the front
    st["gliding"] = [g + beats / 2 for g in st["gliding"]]
    if any(g >= 1 for g in st["gliding"]):
        st["click"] = 1.0
        st["gliding"] = [g for g in st["gliding"] if g < 1]
    gilt = np.zeros(f.cube.n, np.float32)
    for g in st["gliding"]:
        gilt = np.maximum(gilt, np.clip((0.13 - np.abs(st["z"] - (-1.30 + 2.6 * g))) * 14, 0, 1) * (0.35 + 0.5 * g))
    ink = np.stack((lit, lamp * (1 - 0.35 * home), gilt * going * hush), 1).astype(np.float32)
    rgb += ink @ np.stack((c["tea"], c["lamp"], c["gilt"]))

    # --- the oblongs, and what they remember
    for i, (idx, along, lo, hi, axis) in enumerate(st["hung"]):
        near = 1.0 if i <= LOST else 0.22 + 0.2 * home
        if i > LOST and (i + ear.beats // 4) % 2:
            near *= 0.35  # behind, only every other picture is lit, and they swap each bar
        knock = st["knock"][0 if axis == 1 else 1] * going
        shift = 0.13 * st["way"] * knock * (i != LOST)
        p = (along - lo - shift) / (hi - lo)
        on = (p >= 0) & (p <= 1)
        inch = np.minimum(along - lo - shift, hi + shift - along)
        if i == LOST:
            rgb[idx] = rgb[idx] * ~on[:, None] + (on * (0.55 + 0.35 * ear.thump * going))[:, None] * c["pale"]
            continue
        recall = max(min(1.0, 1.4 * memory[i]), 0.85 * home) * (hush if not chorus else 1)
        empty = near * (0.24 + 0.36 * knock) * (1 - recall) * hush
        if recall < 0.05:  # nothing but the clean patch
            rgb[idx] = rgb[idx] * (1 - 0.8 * on[:, None]) + (on * empty)[:, None] * c["pale"]
            continue
        bands = st["paint"][st["shown"][i]]
        old = st["paint"][(st["shown"][i] - 1) % len(PAINT)]
        q = np.clip(p + 0.05 * np.sin(9 * p + st["clock"] * 0.7), 0, 0.999)
        k = (q * 3).astype(int)
        done = (p < wipe[i] / 0.9)[:, None]
        picture = np.where(done, bands[k], old[k])
        bright = near * (0.50 + 0.18 * home + 0.38 * knock)
        patch = picture * (recall * bright) + c["pale"] * empty
        # Its frame: gilt at both ends, bright when it clicks home
        edge = (inch < 0.075) & on
        shine = near * (0.25 * recall + 0.75 * st["click"] * going * hush)
        patch = np.where(edge[:, None], c["gilt"] * shine + patch * 0.3, patch)
        rgb[idx] = rgb[idx] * (1 - 0.8 * on[:, None]) + on[:, None] * patch

    # --- the nail
    rgb[st["nails"][st["struck"]]] += c["pale"] * (0.85 * st["nail"] * going * hush)
    rgb *= s.light * alive
    # The lost one goes on hanging there, even in the dark
    idx, along, lo, hi, _ = st["hung"][LOST]
    on = (along >= lo) & (along <= hi)
    rgb[idx] = np.maximum(rgb[idx], (on * 0.4 * alive)[:, None] * c["pale"])
