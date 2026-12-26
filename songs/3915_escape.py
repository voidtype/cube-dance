"""A playing card with a way out hidden inside it, like the ones posted to prisoners of war.

One stiff white card stands upright in the front of the cube, a red diamond in each corner. It's soaked
from the bottom: a tideline creeps up, the white below it goes grey, and the face starts to lift
away from the back. The drop peels it in two like a skin. Between the layers is a silk map in luminous
teal, all contour lines, and a dashed gold route sprints off its border, along a rail and out through
the back. Claps light the diamonds in pairs and the singer keeps them glowing. The card then peels
corner to corner, is dealt from hand to hand, turns on its edge, and opens like two doors.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Escape", "artist": "Kx5", "bpm": 126, "seconds": 240}
SWATCHES = {"card": "#fff4e2", "wet": "#50627c", "diamond": "#ff0a24", "silk": "#00e0b4", "route": "#ffc21a"}
ROUTES = ((3, 7, 5, 4), (7, 3, 1, 0), (1, 3, 7, 6), (5, 7, 3, 2), (3, 1, 5, 4), (7, 5, 1, 0))


def setup(cube):
    at = Place(cube)
    x, y, z = (np.asarray(v, np.float32) for v in (at.x, at.y, at.z))
    front = z > 0.78
    # Contour lines round two hills that aren't quite in the middle of anything
    hill = np.minimum(np.linalg.norm(cube.xyz - np.array([-0.7, 0.5, 1.6]), axis=1),
                      0.25 + np.linalg.norm(cube.xyz - np.array([1.0, -0.9, 1.1]), axis=1))
    pip = np.zeros(cube.n, np.float32)
    pair = np.zeros(cube.n, int)
    for sx in (-1, 1):
        for sy in (-1, 1):
            d = np.abs(x - sx * 0.9) + np.abs(y - sy * 0.9)
            one = np.clip((0.24 - d) / 0.03 + 0.5, 0, 1) * (z > 0.7)
            pair[one > 0] = int(sx == sy)
            pip = np.maximum(pip, one)
    legs = [[(np.array(i), a.astype(np.float32)) for i, a in (cube.route(p, q) for p, q in zip(r, r[1:]))]
            for r in ROUTES]
    return {"hero": Hero("voice"), "score": Score(), "x": x, "y": y, "z": z, "front": front.astype(np.float32),
            "hill": hill.astype(np.float32), "pip": pip, "pair": pair, "legs": legs, "runs": [], "turn": 0,
            "live": False, "since": 99.0, "beats": 0.0, "times": 0, "tide": 0.05, "knock": 0.0, "clap": 0.0,
            "which": 0, "drift": 0.0, "fold": 1.5, "swap": 1.0, "yaw": 0.0, "yaw_to": 0.0, "count": 0,
            "heavy": 0.0, "most": 0.36, "sing": 0.0}


def weigh(f, st):
    """How heavy the low end is, against the heaviest heard."""
    wave = f.audio.wave
    if wave is None or len(wave) < 32:
        return st["score"].drive
    total = np.cumsum(np.asarray(wave).mean(axis=1), dtype=np.float64)
    n = len(total) // 16
    now = float(np.sqrt(np.square((total[n:] - total[:-n]) / n).mean()))
    st["heavy"] += (now - st["heavy"]) * (1 - np.exp(-f.dt / (0.25 if now > st["heavy"] else 0.9)))
    st["most"] = max(0.36, st["heavy"], st["most"] * np.exp(-f.dt / 300))
    return st["heavy"] / st["most"]


def hard(d, soft=0.03):
    """1 where d is positive, with a hard side."""
    return np.clip(d / soft + 0.5, 0, 1)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    if f.discontinuity:
        st["runs"].clear()
        st.update(live=False, since=99.0, beats=0.0, tide=0.05)
    alive = min(1.0, 5 * f.energy)
    x, y, z, front = st["x"], st["y"], st["z"], st["front"]

    weight = weigh(f, st)
    was = st["live"]
    st["live"] = weight > (0.45 if was else 0.74) or was and st["since"] < 6  # the bass may land late
    if s.drop or st["live"] and not was and st["since"] > 24:
        st["live"], st["since"], st["beats"] = True, 0.0, 0.0
        st["times"] += 1
        st["runs"].clear()
    elif was and not st["live"]:
        st["tide"] = 0.0
    live = st["live"]
    st["since"] += step
    st["beats"] += step
    late = st["times"] >= 2
    pushing = live or weight > 0.42

    st["knock"] = 1.0 if ear.kick else st["knock"] * np.exp(-step / 0.4)
    if ear.snap:
        st["which"] += st["clap"] < 0.3
        st["clap"] = 1.0
    else:
        st["clap"] *= np.exp(-step / 0.45)
    st["sing"] += (h.level * h.shine - st["sing"]) * (1 - np.exp(-step / 0.2))
    st["drift"] += step * (0.03 + 0.10 * ear.rumble)
    if ear.beat:
        st["count"] += 1
        # The map gets out: a new route each beat, or every other one while it's still being planned
        if pushing and (live or st["count"] % 2 == 0):
            for k in range(2 if late and live else 1):
                st["runs"].append([0.0, (st["turn"] + k) % len(ROUTES)])
            st["turn"] += 1
            st["runs"] = st["runs"][-6:]

    fresh = np.exp(-st["since"] / 5.0) if live else 0.0  # the map is boldest as it comes out
    lines = hard(0.20 + 0.14 * fresh - np.abs((st["hill"] * 3.1 - st["drift"]) % 1.0 - 0.5), 0.08)
    silk = np.zeros(len(x), np.float32)
    card = np.zeros(len(x), np.float32)

    if not live:
        # --- the card, soaking -------------------------------------------------------
        st["tide"] = min(0.92, st["tide"] + step / (40 if not st["times"] else 100))
        level = -1.05 + 2.1 * st["tide"] + 0.035 * np.sin(5 * x + 2 * st["beats"] * 0.3) + 0.06 * st["knock"] * ear.rumble
        under = hard(level - y)
        line = np.clip(1.5 - np.abs(y - level) / 0.05, 0, 1)
        card = front * (1 - under) * 0.62
        rgb += c["wet"] * (front * under * (0.34 + 0.2 * st["knock"]) * alive)[:, None]
        rgb += c["silk"] * (line * (0.25 + 0.75 * front) * 0.7 * alive)[:, None]
        # What's inside begins to show through the wet part
        silk = lines * under * front * (0.15 + 0.5 * np.clip((weight - 0.3) * 3, 0, 1) * (0.6 + 0.4 * st["knock"]))
        # The face lifts off the back, a little further with each kick
        gap = 0.25 + 0.9 * st["tide"] + 0.25 * st["knock"]
        card = np.maximum(card, 0.42 * np.clip(1.5 - np.abs(z - (1 - gap)) / 0.05, 0, 1) * (front == 0))
    else:
        # --- peeled --------------------------------------------------------------------
        part = int(st["beats"] // 32)
        scene = ((3, 1, 0, 2) if late else (0, 1, 2, 3))[part % 4]
        if st["since"] < 8:
            scene = 3  # whatever comes next, it peels in two first
        rip = np.zeros(len(x), np.float32)
        ease = 1 - np.exp(-step / 0.16)
        if scene == 0:  # corner to corner, the corner changing every eight beats
            way = 1 if int(st["beats"] // 8) % 2 == 0 else -1
            goal = 1.5 - 3.0 * (st["beats"] % 8) / 7
            st["fold"] += (goal - st["fold"]) * (1 - np.exp(-step / 0.25))
            p = (x * way + y) / 1.4 - st["fold"]
            white = hard(-p)
            rip = np.clip(1.5 - np.abs(p) / 0.07, 0, 1)
        elif scene == 1:  # dealt from hand to hand, a half at a time
            goal = 1.0 if st["count"] % 2 else -1.0
            st["swap"] += (goal - st["swap"]) * ease
            across = x if int(st["beats"] // 16) % 2 == 0 else y
            p = across - st["swap"]
            white = hard(0.95 - np.abs(p))
            rip = np.clip(1.5 - np.abs(np.abs(p) - 0.95) / 0.06, 0, 1)
        elif scene == 2:  # turned on its edge, an eighth of a turn each beat
            st["yaw_to"] += np.pi / 8 * ear.beat
            st["yaw"] += (st["yaw_to"] - st["yaw"]) * ease
            p = x * np.cos(st["yaw"]) + z * np.sin(st["yaw"])
            sheet = hard(0.17 - np.abs(p), 0.04)
            white = sheet * front
            card = np.maximum(card, 0.85 * sheet * (1 - front))
        else:  # two doors
            swing = (st["beats"] % 8) / 4
            wide = 1.15 * (1 - np.exp(-3.0 * st["since"])) if st["since"] < 8 else 1.15 * (0.5 - 0.5 * np.cos(np.pi * swing))
            p = np.abs(x) - wide
            white = hard(p)
            rip = np.clip(1.5 - np.abs(p) / 0.07, 0, 1)
            # and the doors fold back along the sides
            card = np.maximum(card, 0.6 * (1 - front) * hard(np.abs(x) - 0.75) * hard(wide * 0.7 - np.abs(z - 0.45)) * (st["since"] < 8))
        rip = rip * front
        card = np.maximum(card, white * front * (0.62 + 0.3 * st["knock"]))
        card = np.maximum(card, rip)
        surge = np.exp(-st["since"] / 3.0)
        silk = lines * (1 - white) * front * (0.8 + 0.25 * st["knock"] + 0.3 * surge)
        # The silk is bigger than the card, and spills round the sides with the bass
        spill = hard(z - (1.0 - 2.1 * np.clip(0.25 + 0.75 * ear.rumble + surge, 0, 1)), 0.1)
        silk += lines * spill * (1 - front) * ((0.45 if late else 0.32) + 0.5 * surge)
        silk = silk * (1 - np.minimum(1, card))

    rgb += c["card"] * (card * alive)[:, None]
    rgb += c["silk"] * (silk * alive)[:, None]

    # --- the way out ---------------------------------------------------------------------
    for run in st["runs"]:
        run[0] += step * (1.5 if live else 0.8)
    st["runs"] = [r for r in st["runs"] if r[0] < 4.1]
    gold = np.zeros(len(x), np.float32)
    for gone, k in st["runs"]:
        for i, (idx, along) in enumerate(st["legs"][k]):
            back = gone - i - along
            if back.max() < 0 or back.min() > 1.1:
                continue
            dash = hard(0.33 - np.abs((along * 5) % 1.0 - 0.5), 0.08)
            glow = hard(back) * np.clip(1.1 - back, 0, 1) * np.where(back < 0.16, 1.0, dash)
            gold[idx] = np.maximum(gold[idx], glow)
    gold *= alive * (1.0 if live else 0.65)
    rgb *= (1 - np.minimum(1, 1.4 * gold))[:, None]
    rgb += c["route"] * (gold * 1.05)[:, None]

    # --- the diamonds, always on top ---------------------------------------------------------
    pip = st["pip"]
    rgb *= s.light
    rgb *= (1 - pip)[:, None]
    hit = np.where(st["pair"] == st["which"] % 2, st["clap"], 0.0)
    red = 0.30 + 0.65 * np.maximum(hit * pushing, st["sing"])
    rgb += c["diamond"] * (pip * red * alive * s.hero_light)[:, None]
