"""A pin-art toy. The frame is rows of steel pins, one dim tick each, and a hand nobody sees pushes them
out of line: the ticks stretch into long silver bars leaning away from it, with warm copper at the tips.
At first it's a bulge that glides about and jumps when the voice does. At the drop a full palm punches in at
one side and comes out of the other: four finger blocks on the top edge, the heel of the hand on the bottom
one, a thumb on the post. Then fingers drum, a fist rolls round, two hands clap. The second drop is the mould:
the pins stand out everywhere but the hand, so the hand is the dark part."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Sientelo - Sota & Circadian Remix", "artist": "Mefjus/Camo & Krooked/SOTA/Circadian", "bpm": 175, "seconds": 237}
SWATCHES = {"steel": "#3d5a78", "silver": "#e6eef6", "copper": "#ff5a10"}
LONG = 6  # lights in a pin's full stroke
FINGERS = (-0.63, -0.21, 0.21, 0.63)


def setup(cube):
    q = (cube.xyz / 1.3).astype(np.float32)
    rows = []
    for run in cube.runs:
        many = (run.stop - run.start) // LONG
        rows.append(run.start + np.arange(many * LONG).reshape(many, LONG))
    pins = np.concatenate(rows)
    mid = (q[pins[:, 2]] + q[pins[:, 3]]) / 2
    along = q[pins[:, -1]] - q[pins[:, 0]]
    faces = []
    for axis, side in ((2, 1), (0, 1), (2, -1), (0, -1)):  # the four walls, going round
        u, y, on = mid[:, 2 - axis] * side * (1 if axis == 2 else -1), mid[:, 1], mid[:, axis] * side > 0.70
        tips = [on & (np.abs(u - x) < 0.155) & (y > 0.70) for x in FINGERS]
        thumb = on & (u < -0.70) & (np.abs(y + 0.05) < 0.30)
        heel = on & (np.abs(u) < 0.56) & (y < -0.70)
        faces.append({"axis": axis, "side": side, "on": on, "parts": tips + [thumb, heel],
                      "hand": np.logical_or.reduce(tips + [thumb, heel])})
    # Where the hand can be while it only feels its way about: against the edges and the corners
    spots = np.array([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if abs(a) + abs(b) + abs(c) >= 2], np.float32)
    return {"hero": Hero("voice", 300, 1250), "score": Score(), "pins": pins, "mid": mid, "along": along, "faces": faces,
            "spots": spots, "rng": cube.rng, "shake": cube.rng.random(len(pins)).astype(np.float32), "steps": np.arange(LONG, dtype=np.float32),
            "out": np.zeros(len(pins), np.float32), "from": np.ones(len(pins), bool),
            "hand": np.array([1.0, 1.0, 1.0]), "goal": np.array([1.0, 1.0, 1.0]), "wait": 0.0, "push": 0.0,
            "punch": 99.0, "wall": 0, "press": np.zeros(6), "finger": 0, "roll": 0.0, "beat": 0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, mid = st["hero"], st["mid"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["out"][:], st["press"][:], st["punch"] = 0, 0, 99.0
    alive, storm = min(1.0, 3 * f.energy), s.storm
    raging, mould = storm > 0.55, s.drops >= 2
    act = (0, 1, 2, 3)[s.scene % 4] if not mould else (3, 2, 0, 1)[s.scene % 4]
    want = np.zeros(len(mid), np.float32)  # how far each pin is being pushed, 0 to 1
    centre = st["hand"]

    # --- the hand feels its way about, and jumps with the voice ------------------------------------
    st["wait"] += beats
    st["push"] += ((0.55 + 0.45 * h.level) - st["push"]) * (1 - np.exp(-beats / 0.25))
    if not raging:
        if h.note and st["wait"] > 1.8 or st["wait"] > 8:
            near = np.linalg.norm(st["spots"] - st["goal"], axis=1)
            pick = st["spots"][(near > 0.5) & (near < 1.6)]
            st["goal"], st["wait"] = pick[int(st["rng"].integers(len(pick)))].astype(float), 0.0
        st["hand"] += (st["goal"] - st["hand"]) * (1 - np.exp(-beats / 0.6))
        off = mid - st["hand"].astype(np.float32)
        d = np.sqrt(off[:, 0] ** 2 + off[:, 1] ** 2 + off[:, 2] ** 2)
        size = 0.55 + 0.40 * st["push"]
        want = np.clip((size - d) / size * 2.2, 0, 1) * st["push"]
        if s.togo < 16:  # something is coming: the pins rattle in their holes
            want = np.maximum(want, 0.34 * (1 - s.togo / 16) * (st["shake"] > 0.5) * (0.5 + 0.5 * ear.thump))

    # --- the punch: in at one wall, through, and out of the one opposite ----------------------------------
    if ear.beat:
        st["beat"] += 1
    if s.drop:
        st["beat"], st["wall"], st["punch"] = 0, 0, 0.0
    elif raging and ear.beat and st["beat"] % 4 == 0 and act in (0, 3):
        st["punch"], st["wall"] = 0.0, (st["wall"] + 1) % 4
    st["punch"] += beats
    st["press"] *= np.exp(-beats / 0.8)
    if raging:
        face, back = st["faces"][st["wall"]], st["faces"][(st["wall"] + 2) % 4]
        if act in (0, 3):
            t = st["punch"]
            depth = mid[:, face["axis"]] * face["side"]
            grip = np.clip((3.7 - t) * 3, 0, 1) * (0.80 + 0.20 * ear.thump)
            if act == 0:  # through and out
                at = -1.1 + 2.4 * min(t, 1.0)
                wave = np.clip(1 - np.abs(depth - at) / 0.45, 0, 1) * (t < 1.05) * (np.abs(depth) < 0.86)
                sleeve = 0.55 * (depth < at) * (depth > -0.70) * (depth < 0.70)  # what it went past stays bent, pointing the way
                want = np.maximum(want, np.maximum(1.0 * wave, sleeve * grip))
                if t < 0.5:
                    want = np.maximum(want, back["hand"] * 1.0)
                if t > 0.72:
                    want = np.maximum(want, face["hand"] * grip)
            else:  # two hands, one on each side, that meet in the middle
                at = 1.1 - 1.1 * min(t, 1.0)
                want = np.maximum(want, np.clip(1 - np.abs(np.abs(depth) - at) / 0.22, 0, 1) * (t < 1.1) * (np.abs(depth) < 0.86))
                for one in (face, back):
                    held = one["on"] & ~one["hand"] if mould else one["hand"]
                    want = np.maximum(want, held * grip)
            centre = np.zeros(3)
            centre[face["axis"]] = face["side"] * (1.0 if t > 0.72 else -1.1 + 2.4 * t)
        elif act == 1:  # fingers drumming, on every wall at once
            if h.note or ear.beat:
                st["finger"] = (st["finger"] + 1) % 5
                st["press"][st["finger"]] = 1.0
                if st["beat"] % 4 == 0 and ear.beat:
                    st["press"][5] = 1.0
            for k, one in enumerate(st["faces"]):
                if k % 2 and not mould:
                    continue
                for part, push in zip(one["parts"], st["press"]):
                    if push > 0.03:
                        want[part] = np.maximum(want[part], min(1.0, 1.3 * push))
            centre = np.zeros(3)
        else:  # a fist rolling round, high and low by turns
            st["roll"] += beats / 8
            a = 2 * np.pi * st["roll"]
            for way in (1, -1) if mould else (1,):
                fist = np.array([1.15 * np.cos(a), 0.95 * way * np.sign(np.sin(a / 2 + 0.01)) * min(1, 6 * abs(np.sin(a / 2))), 1.15 * np.sin(a)], np.float32) * (1, 1, way)
                off = mid - fist.astype(np.float32)
                d = np.sqrt(off[:, 0] ** 2 + off[:, 1] ** 2 + off[:, 2] ** 2)
                want = np.maximum(want, np.clip((0.78 + 0.18 * ear.thump - d) * 3.5, 0, 1))
                centre = fist
            st["hand"] = np.array(centre, float)

    # --- the pins: quick to go out, slower to slide home ----------------------------------------------------
    out = st["out"]
    up = want > out
    out += (want - out) * np.where(up, 1 - np.exp(-beats / 0.07), 1 - np.exp(-beats / (0.45 if raging else 1.1))).astype(np.float32)
    lean = ((mid - np.asarray(centre, np.float32)) * st["along"]).sum(1) >= 0
    st["from"] = np.where(up & (out < 0.3), lean, st["from"])  # a pin keeps its lean until it's home
    steps = np.where(st["from"][:, None], st["steps"], LONG - 1 - st["steps"])
    reach = (out * LONG)[:, None]
    body = np.clip(reach - steps, 0, 1)
    tip = body * np.clip(steps + 2.6 - reach, 0, 1) * (reach > 0.8)
    rest = (steps == 0) * (1 - np.clip(reach, 0, 1))
    quiet = s.light * alive
    silver = (body - tip) * ((0.50 + 0.40 * storm) * quiet)
    copper = tip * ((0.65 + 0.35 * max(h.level, ear.thump * storm)) * alive * s.hero_light)
    faint = rest * (0.42 * quiet * (1 - 0.4 * storm))
    rgb[st["pins"]] += (silver[:, :, None] * c["silver"] + copper[:, :, None] * c["copper"] + faint[:, :, None] * c["steel"]).astype(np.float32)
