"""Two overstuffed corduroy cushions, burnt orange and avocado, jammed side by side on a seat too small.
The whole front of the cube is the sofa. On every kick one cushion swells and shoves the other: the crease
between them lurches across, the ribs of the loser bunch up tight and the winner's spread wide. The snare
strains the buttons. Some phrases they sit one on top of the other and bump up and down instead.
In a breakdown they sag to thin piping. The drop is one almighty bump: a seam goes, and slow white
feathers fall down the posts and get bounced back up by the bass."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "02-hook_n_sling_feat_kid_kenobi-the_bump_(original_mix)-gti", "artist": "", "bpm": 128, "seconds": 391}
SWATCHES = {"orange": "#ff5200", "avocado": "#7fb800", "piping": "#ffd98a", "feather": "#f4f6ff"}
FEATHERS = 20


def setup(cube):
    at = Place(cube)
    x, y, z = cube.xyz.T
    rng = cube.rng
    # Feathers live on the frame: two in three on the front, falling down posts and drifting along rails
    home = []
    for i, path in enumerate(cube.paths):
        mid = cube.xyz[path].mean(axis=0)
        axis = int(np.ptp(cube.xyz[path], axis=0).argmax())
        # corners at both ends belong to the path too
        others = [k for k in range(3) if k != axis]
        near = np.flatnonzero((np.abs(cube.xyz[:, others] - mid[others]) < 0.24).all(axis=1))
        home.append((near, cube.xyz[near, axis].astype(np.float32), axis, mid))
    ahead = [i for i, h in enumerate(home) if h[3][2] > 0.8]
    rest = [i for i in range(12) if i not in ahead]
    edge = [ahead[k % len(ahead)] for k in range(12)] + [rest[k % len(rest)] for k in range(8)]
    return {"hero": Hero("bass", 45, 240), "score": Score(), "x": x / 1.35, "y": y / 1.35, "z": z,
            "front": np.where(z > 0.9, 1.0, np.where(z > -0.9, 0.5, 0.2)).astype(np.float32),
            "home": home, "edge": edge, "pos": rng.uniform(-1.3, 1.3, FEATHERS), "vel": np.zeros(FEATHERS),
            "pace": rng.uniform(0.7, 1.3, FEATHERS), "phase": rng.random(FEATHERS) * 6.28,
            "crease": 0.0, "speed": 0.0, "side": 1, "fluff": 0.0, "clock": 0.0, "strain": 0.0, "up": 0.0,
            "wait": 0.0, "burst": 9.0, "plump": 0.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st.update(crease=0.0, speed=0.0, fluff=0.0, burst=9.0)
        st["vel"][:] = 0
    alive = min(1.0, 0.15 + 3 * f.energy)
    going = float(np.clip((s.drive - 0.3) / 0.4, 0, 1))
    scene = (ear.beats // 32 if s.since > 900 else s.scene) % 4
    st["clock"] += beats
    st["burst"] += beats

    # --- the bump. A spring between the two of them, kicked from alternate sides
    push = 0.0
    if ear.beat and going > 0.4:
        st["side"] = 1 if ear.beats % 2 else -1
        if scene == 3 and ear.beats % 4 == 3:
            st["side"] = -st["side"]  # a cheeky double from the same side
        push = 1.0
    if s.drop:
        st["fluff"], st["burst"], push = 1.0, 0.0, 1.6
        st["speed"] = 0.0
    rest = st["side"] * going * (0.40 + 0.14 * h.level) + 0.22 * (1 - going) * np.sin(st["clock"] * np.pi / 8)
    st["speed"] += push * st["side"] * 1.6
    for _ in range(3):  # small steps, so it can't fly apart at a low frame rate
        k = min(beats, 0.5) / 3
        st["speed"] += (70 * (rest - st["crease"]) - 9 * st["speed"]) * k
        st["crease"] = float(np.clip(st["crease"] + st["speed"] * k, -0.72, 0.72))
    crease = st["crease"]
    st["up"] += ((scene == 2) * going - st["up"]) * (1 - np.exp(-beats / 0.5))
    stacked = st["up"] > 0.5
    st["wait"] -= beats
    if ear.snap and st["wait"] < 0:
        st["wait"], st["strain"] = 0.8, 1.0
    st["strain"] *= np.exp(-beats / 0.45)
    st["plump"] += (going - st["plump"]) * (1 - np.exp(-beats / 0.8))

    # --- where every light sits on its own cushion, squash and all
    a, b = (st["y"], st["x"]) if stacked else (st["x"], st["y"])
    left = a < crease
    size = np.where(left, 1 + crease, 1 - crease)  # 1 is a cushion at rest
    u = np.where(left, (a + 1) / (1 + crease), (1 - a) / (1 - crease)).astype(np.float32)  # 0 outside arm, 1 crease
    tight = np.where(left, crease < 0, crease > 0)
    squeeze = np.clip(1 - size, 0, 1)
    # Ribs stay the same in number, so they bunch when squashed. Across the other way they bulge out from the middle.
    bulge = 1 + 0.35 * (size - 1)
    rib = (u * 4.0) % 1.0
    cross = np.abs(b) / bulge * 3.5 % 1.0
    # The rails along the bump show ribs, the ones across it show the bulge of the stuffing
    lengthwise = np.abs(b) > 0.72
    cord = np.where(lengthwise, rib < 0.50, cross < 0.42)
    ink = np.zeros((f.cube.n, 4), np.float32)
    orange, green, piping, white = range(4)

    full = st["plump"]
    # The winner glows. The loser goes dark and dense, more so the harder it's squashed.
    glow = np.where(tight, 0.42 - 0.62 * squeeze, 0.50 + 0.22 * h.level + 0.35 * ear.thump) * full * st["front"]
    fabric = cord * glow
    # In a breakdown only the piping is left: the outline of each cushion, breathing
    ink[:, orange] = fabric * left
    ink[:, green] = fabric * ~left
    sag = 1 - full
    if sag > 0.02:
        breath = 0.5 + 0.5 * np.sin(st["clock"] * np.pi / 4)
        thin = np.where(lengthwise, rib < 0.16 + 0.12 * breath, cross < 0.14 + 0.10 * breath)
        level = sag * st["front"] * thin * min(0.85, 0.22 + 0.9 * f.energy)
        ink[:, orange] += level * left
        ink[:, green] += level * ~left

    # The crease between them: a dark pinch with hot piping on both lips
    gap = np.abs(a - crease)
    pinch = 0.05 + 0.05 * (1 - full)
    ink[gap < pinch] *= 0.0
    lip = ((gap > pinch) & (gap < pinch + 0.085)) * st["front"]
    ink[:, piping] += lip * (0.45 * full + 0.25 * sag + 0.55 * ear.thump * going)
    # Buttons: one on each cushion's middle and its outside arm, popping on the snare
    button = ((np.abs(u - 0.5) * size < 0.07) & lengthwise | (np.abs(b) < 0.10) & ~lengthwise) * st["front"]
    ink *= (1 - 0.8 * button * st["strain"])[:, None]
    ink[:, piping] += button * (0.25 * full + 1.0 * st["strain"] * going)

    # The drop: the crease splits open and the light runs out from it, ripping the cloth
    if st["burst"] < 3:
        rip = st["burst"] * 0.9
        ring = np.clip(1 - np.abs(gap - rip) / 0.14, 0, 1) * np.clip(3 - st["burst"], 0, 1)
        ink[:, white] += ring * 1.1

    # --- feathers. The bass throws them, the air holds them up
    st["fluff"] = max(0.0, st["fluff"] - beats / (72 if going > 0.5 else 24))
    many = min(1.0, st["fluff"] * 1.6, st["burst"] / 4)  # they come out over the first bar
    if many > 0.02:
        kicked = ear.beat and going > 0.4
        ink[:, :2] *= 1 - 0.35 * many
        for i, e in enumerate(st["edge"]):
            near, along, axis, _ = st["home"][e]
            if axis == 1:
                if kicked:
                    st["vel"][i] = 0.95 * st["pace"][i]  # edges a beat, upward
                st["vel"][i] += (-0.42 * st["pace"][i] - st["vel"][i]) * (1 - np.exp(-beats / 0.45))
            else:
                if kicked:
                    st["vel"][i] = 0.8 * st["side"] * st["pace"][i]
                st["vel"][i] += (0.18 * np.sin(st["clock"] * 0.8 + st["phase"][i]) - st["vel"][i]) * (1 - np.exp(-beats / 0.5))
            st["pos"][i] = (st["pos"][i] + st["vel"][i] * beats + 1.4) % 2.8 - 1.4
            if i * 7 % 20 >= many * 20:
                continue
            off = np.abs(along - st["pos"][i])
            ink[near, white] += np.clip((0.13 - off) * 16, 0, 1) * (0.95 if e in (3, 5, 7) else 0.7)

    ink *= s.light * alive
    rgb += ink @ np.stack((c["orange"], c["avocado"], c["piping"], c["feather"]))
