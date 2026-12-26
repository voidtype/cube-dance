"""A balloon rubbed on a jumper. A fat primrose balloon wobbles about inside the cube in short sulky circles, and
you see it wherever it bulges through the frame. Scraps of torn paper, mint, lilac and brick, lie along the
floor, stand on end as it comes by and lean whichever way it goes. Every sung note is a squeaky shove, and a
snare is a snap of static from the floor.

On the chorus the balloon swells into a front top corner, one solid yellow block over a post and the roof, and the
paper leaps off the floor in long strips and hits it on the beat. It hangs on in clumps of one colour while the balloon
drags it from corner to corner. Later choruses sort the coat into stripes. When the charge runs out the
scraps flutter down one by one, until a single mint one is still hanging on.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "A Thing For Me", "artist": "Metronomy", "bpm": 149.98, "seconds": 208}
SWATCHES = {"primrose": "#ffd83a", "mint": "#3dffa6", "lilac": "#a96bff", "brick": "#ff3b1e", "spark": "#f4f8ff"}
KNOBS = {"cling": Knob(1.0, 0.2, 1.5), "sulk": Knob(1.0, 0.2, 2.0)}
PADS = {"rub": Pad("fire", "primrose")}
SCRAPS = 5                                        # along each side of the floor
BIT = 26                                          # lights in a scrap that's clinging


def setup(cube):
    rng = cube.rng
    xyz = cube.xyz.astype(np.float32)
    # Loose paper on the floor: which scrap each light could belong to, and where in it
    floor = []
    for side, (a, b) in enumerate(((1, 5), (5, 4), (4, 0), (0, 1))):
        idx, along = cube.route(a, b)
        high = np.clip((xyz[idx, 1] + 1.33) / 0.36, 0, 1)
        which = np.clip((along * SCRAPS).astype(int), 0, SCRAPS - 1)
        spot = (which + 0.5 + 0.28 * (rng.random(SCRAPS)[which] - 0.5)) / SCRAPS
        way = cube.corner_xyz[b] - cube.corner_xyz[a]
        floor.append((idx, (along - spot).astype(np.float32), high.astype(np.float32), which + side * SCRAPS, way / 2.6))
    home = np.concatenate([[cube.corner_xyz[a] + (cube.corner_xyz[b] - cube.corner_xyz[a]) * (i + 0.5) / SCRAPS
                            for i in range(SCRAPS)] for a, b in ((1, 5), (5, 4), (4, 0), (0, 1))])
    # Paper anywhere on the frame, for the coat
    bit, torn, count = np.zeros(cube.n, int), np.zeros(cube.n, bool), 0
    for part in cube.runs:
        step = np.arange(part.stop - part.start)
        bit[part] = count + step // BIT
        torn[part] = step % BIT < BIT - 4
        count += int(step[-1]) // BIT + 1
    size = np.bincount(bit, minlength=count)
    middle = np.stack([np.bincount(bit, xyz[:, j], count) / size for j in range(3)], 1).astype(np.float32)
    # Neighbours share a colour, so the coat is made of clumps and not of confetti
    lump = np.floor((middle + 1.4) / 0.95).astype(int) @ np.array([1, 5, 11])
    posts = [r for r in cube.runs if cube.posts[r.start]]
    return {"hero": Hero("voice", 350, 1400), "score": Score(), "floor": floor, "home": home,
            "bit": bit, "torn": torn, "middle": middle, "luck": rng.random(count).astype(np.float32),
            "kind": rng.integers(0, 3, 64)[lump % 64], "sung": None, "since": 999.0, "drops": 0, "hand": -1.0, "beat": 0,
            "at": np.zeros(3), "tint": rng.integers(0, 3, 4 * SCRAPS), "stand": np.zeros(4 * SCRAPS),
            "posts": posts, "turn": 0.0, "shove": np.zeros(3), "speed": np.zeros(3), "charge": 0.0, "leap": 99.0,
            "falls": [], "last": 0, "spark": 0.0, "bolt": 0, "fat": 1.42, "squeak": 0.0}


def render(f, rgb):
    st, c, k, cube = f.state, f.colour, f.knob, f.cube
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt, rng = s.ear, f.dt, cube.rng
    beats = dt / s.span
    way = 0 if f.freeze else 1
    alive = min(1.0, 3 * f.energy)
    paper = np.stack((c["mint"], c["lilac"], c["brick"]))
    if f.discontinuity:
        st["falls"].clear()
        st["charge"], st["leap"] = 0.0, 99.0
        st["shove"][:] = st["speed"][:] = 0
    # With a deck the choruses are known, and only they count. Without one, whatever the ear calls a drop.
    song = f.track if f.track and f.track.phrase else None
    now = bool(song and song.phrase.kind == "chorus")
    if f.discontinuity:
        st.update(sung=None, since=999.0, drops=0, beat=0)
    st["since"] = min(999.0, st["since"] + beats)
    drop = now and st["sung"] is False if song else s.drop
    st["sung"] = now if song else None
    if drop:
        st["since"], st["beat"] = 0.0, 0
        st["drops"] += 1
        st["hand"] = -st["hand"]
    elif ear.beat:
        st["beat"] += 1
        if st["beat"] % 8 == 0:
            st["hand"] = -st["hand"]
    since = st["since"]
    chorus = since < 8 or (now if song else s.storm > 0.6)
    stripes = chorus and (st["drops"] + st["beat"] // 32) % 2 == 0 and since > 8
    coming = song and not now and song.next_phrase and song.next_phrase.kind == "chorus" and song.next_phrase_in is not None
    togo = song.next_phrase_in / s.span if coming else 99.0  # beats to the next chorus the deck has marked
    soon = togo < 6 and not chorus  # it holds its breath

    # --- where the balloon is, sulking in circles ------------------------------------
    st["turn"] += way * beats * 2 * np.pi / (16 if chorus else 12) * k["sulk"]
    if h.note or f.pad["rub"].pressed:
        push = rng.normal(size=3)
        st["speed"] += push / np.linalg.norm(push) * 0.55
        st["squeak"] = 1.0
    st["squeak"] *= np.exp(-dt / (0.5 * s.span))
    step = min(beats, 0.1)
    st["speed"] += (-9.0 * st["shove"] - 2.2 * st["speed"]) * step
    st["shove"] += st["speed"] * step
    turn = st["turn"]
    at = np.array([0.50 * np.sin(turn), 0.22 * np.sin(1.7 * turn) - 0.05, 0.55 + 0.30 * np.cos(turn)]) + 0.45 * st["shove"]
    if chorus:  # into a front corner, up on the roof, and over to the other one every two bars
        at = np.array([0.95 * st["hand"], 0.72 + 0.14 * np.sin(1.7 * turn), 1.0]) + 0.30 * st["shove"]
    st["at"] += (at - st["at"]) * (1 - np.exp(-beats / 0.25)) if not drop else at - st["at"]
    at = st["at"]
    goal = (1.62 if chorus else 1.12 if soon else 1.42) + 0.14 * ear.thump * s.drive
    goal += 0.30 * max(0.0, 1 - since / 2)
    st["fat"] += (goal - st["fat"]) * (1 - np.exp(-dt / 0.08))
    fat = st["fat"]
    from_it = cube.xyz - at.astype(np.float32)
    far = from_it * np.array([1.0, 0.92, 1.0], np.float32)
    far = np.sqrt(np.einsum("ij,ij->i", far, far))

    # --- charge: up in a leap, and away slowly -----------------------------------------
    # They leave the floor half a beat early if the deck says when, and hit it on the beat
    if drop:
        st["leap"] = 1.0 if song else 0.0
    elif not chorus and togo < 0.5:
        st["leap"] = 1 - 2 * togo
    else:
        st["leap"] += 2 * beats
    want = 1.0 if chorus else 0.0
    st["charge"] += (want - st["charge"]) * (1 - np.exp(-beats / (0.25 if chorus else 7.0)))
    charge = st["charge"]

    # --- the balloon ----------------------------------------------------------------------
    body = far < fat
    rim = body & (far > fat - 0.10)
    sung = h.level * h.shine
    base = (0.90 if since < 8 else 0.62) if chorus else 0.14 if soon else 0.34
    tone = body * (base + (0.12 if soon else 0.30) * sung + 0.12 * ear.thump) + rim * ((0.10 if soon else 0.35) + 0.5 * st["squeak"] * (not soon))
    some = np.flatnonzero(body)
    rgb[some] = np.outer(tone[some] * alive * s.hero_light, c["primrose"])
    # the window's reflection, which stays put on the rubber however it turns
    glint = some[from_it[some] @ np.array([0.35, 0.62, 0.70], np.float32) > 0.965 * far[some]]
    rgb[glint] += c["spark"] * (0.7 * alive * s.hero_light)

    # --- paper on the floor ------------------------------------------------------------------
    gone = np.clip(charge * 1.3, 0, 1)
    toward = at - st["home"]
    near = np.linalg.norm(toward, axis=1)
    lift = np.clip((2.05 - near) / 0.45, 0, 1) * (0.75 + 0.25 * ear.rumble)
    st["stand"] += (lift - st["stand"]) * (1 - np.exp(-dt / 0.12))
    for idx, off, high, which, along in st["floor"]:
        stand = st["stand"][which]
        lean = np.clip(toward @ along, -1.2, 1.2)[which] * 0.10
        there = (np.abs(off - lean * high * stand) < 0.075) & (high < 0.18 + 0.95 * stand)
        there &= st["luck"][which] > gone * 0.85 - 0.02
        some = np.flatnonzero(there)
        rgb[idx[some]] += paper[st["tint"][which[some]]] * (0.34 + 0.55 * stand[some, None]) * alive * s.light

    # --- the coat ---------------------------------------------------------------------------------
    middle = st["middle"]
    gap = np.linalg.norm((middle - at) * np.array([1.0, 0.92, 1.0]), axis=1) - fat
    share = 0.80 * charge * k["cling"]
    reach = 0.75 if chorus else 0.30  # the pile, thickest on the crowd's side
    on = (gap > -0.10) & (gap < np.where(middle[:, 2] > 0.9, reach, 0.10 if since < 8 else 0.30)) & (st["luck"] < share)
    kind = st["kind"]
    if stripes:                                     # sorted into stripes round the balloon
        kind = np.floor((middle[:, 1] - at[1]) * 2.4 + 0.25 * ear.beats).astype(int) % 3
    glow = on * (0.72 + 0.40 * ear.thump * (st["luck"] * 7 % 1.0 < 0.5))
    if st["leap"] < 1.6:                              # everything comes up off the floor at once
        height = -1.4 + 2.4 * st["leap"]
        leaping = (middle[:, 1] < height) & (middle[:, 1] > height - 1.1) & (st["luck"] < 0.75) & (middle[:, 2] > -0.9) & (gap > 0)
        glow = np.maximum(glow, leaping * 1.0)
    # The one that won't let go
    last = st["last"]
    if abs(gap[last]) > 0.30:
        miss = np.abs(gap) + 0.35 * np.linalg.norm(middle - middle[last], axis=1) - 0.10 * middle[:, 2]
        st["last"] = last = int(miss.argmin())
    tint = paper[kind] * glow[:, None]
    tint[last] = c["mint"] * (0.85 + 0.35 * sung)
    lit = np.flatnonzero(st["torn"] & (tint.max(1) > 0)[st["bit"]])
    rgb[lit] = 0.15 * rgb[lit] + tint[st["bit"][lit]] * alive * (1.0 if st["leap"] < 1.6 else s.light)      # paper hides the rubber

    # --- letting go, one by one --------------------------------------------------------------------
    if ear.beat and not chorus and 0.06 < charge < 0.93:
        st["falls"].append([int(rng.integers(len(st["posts"]))), 0.9, int(rng.integers(3)), float(rng.random())])
    for fall in st["falls"]:
        fall[1] -= way * beats * 0.42
        part = st["posts"][int(fall[0])]
        y = cube.xyz[part, 1]
        here = np.abs(y - fall[1]) < 0.05 + 0.05 * abs(np.sin(9 * fall[1] + 6 * fall[3]))     # it turns over
        rgb[part] += np.outer(here * 0.9 * alive, paper[fall[2]]).astype(np.float32)
    st["falls"] = [v for v in st["falls"] if v[1] > -1.3][-12:]

    # --- static --------------------------------------------------------------------------------------
    if ear.snap and st["spark"] < 0.1:
        st["spark"], st["bolt"] = 1.0, int(rng.integers(len(st["posts"])))
    st["spark"] *= np.exp(-dt / 0.09)
    if st["spark"] > 0.03:
        part = st["posts"][st["bolt"]]
        y = cube.xyz[part, 1]
        jag = np.sin(31 * y + 5 * st["bolt"]) > -0.3
        rgb[part] += np.outer((far[part] > fat) * (y < at[1]) * jag * st["spark"] * alive * s.light, c["spark"]).astype(np.float32)
    f.light("rub", c["primrose"], 0.3 + 0.7 * charge)
