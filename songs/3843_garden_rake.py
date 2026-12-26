"""Treading on a garden rake. It lies flat along one floor edge, a line of ash wood with rusty teeth up at its foot, and a
careful pair of teal boots tiptoes round the dark floor, one step for every stab of the tune. At the drop a toe comes down: the
handle sweeps up through the side of the cube and smacks the front post white. The post judders, a sore red nose throbs on it and
yellow stars go round the top. Then he creeps over it along the top rails. The second drop is the rake behind him, and after that
four of them slap up in turn, one from every side. In the breakdown the handle rises by itself, slowly, in the moonlight.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
CROWD_TURN = 1  # its best side faces the crowd
SONG = {"title": "Fool Me Twice", "artist": "BAKEY", "bpm": 143, "seconds": 236}
SWATCHES = {"ash": "#d98a3a", "rust": "#ff3a08", "boot": "#00d8b0", "smack": "#fff4e0", "nose": "#ff0a1e",
            "star": "#ffd000", "grass": "#0b8a1e", "moon": "#4a66ff"}
KNOBS = {"boots": Knob(1.0, 0, 1.4), "rake": Knob(1.0, 0.3, 1.4)}
PADS = {"tread": Pad("fire", "smack")}
FEET = ((-1, 1), (1, 1), (1, -1), (-1, -1))  # the posts going round, x and z. Rake j stands at post j and lies towards the next
UP = np.pi / 2


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    # How far round the square each light is, 0 to 4, a whole number in each corner
    walk = np.where((z >= np.abs(x)), (x / 1.35 + 1) / 2, np.where(x > np.abs(z), 1 + (1 - z / 1.35) / 2,
                    np.where(-z >= np.abs(x), 2 + (1 - x / 1.35) / 2, 3 + (z / 1.35 + 1) / 2))) % 4
    rakes = []
    for j, (px, pz) in enumerate(FEET):
        nx, nz = FEET[(j + 1) % 4]
        along, over = (z, x) if px == nx else (x, z)
        foot, side = (pz, px) if px == nx else (px, pz)
        u, v, w = 1.17 - along * foot, y + 1.17, np.abs(over - side * 1.17)
        idx = np.flatnonzero((w < 0.21) & ((v < 0.2) | (u < 0.2) | (u > 2.1) | (v > 2.1)))
        u, v = u[idx], v[idx]
        # The head lies the other way along the floor from the same post, with its teeth standing on it
        h, off = 1.35 - over * side, np.abs(along - foot * 1.17)
        head = np.flatnonzero((off < 0.21) & (h < 0.95) & (y < -0.9))
        teeth = ((h[head] * 6.2) % 1.0 < 0.45).astype(np.float32)
        post = np.flatnonzero((np.abs(x - 1.17 * px) < 0.21) & (np.abs(z - 1.17 * pz) < 0.21))
        rakes.append({"idx": idx, "r": np.hypot(u, v), "phi": np.arctan2(v, u), "head": head, "teeth": teeth,
                      "post": post, "h": y[post]})
    floor, top = np.flatnonzero(y < -0.93), np.flatnonzero(y > 0.93)
    return {"hero": Hero("stab", 320, 1400), "score": Score(), "at": Place(cube), "rakes": rakes,
            "floor": floor, "top": top, "fw": walk[floor].astype(np.float32), "tw": walk[top].astype(np.float32),
            "clock": 0.0, "tick": 0, "boot": np.array([2.6, 2.78]), "goal": np.array([2.6, 2.78]), "lift": np.zeros(2),
            "foot": 0, "high": 0.0, "twitch": 0.0, "sway": 0.0, "spin": 0.0, "stars": 0.0, "tread": 9.0}


def verse(f, s):
    """Which drop this is. The deck knows even if we were mixed in late."""
    song, n, was = f.track, 0, False
    if song and song.phrases and song.elapsed is not None:
        for p in song.phrases:
            if p.time > song.elapsed + 0.1:
                break
            now = p.kind == "chorus"
            n += now and not was
            was = now
    return max(n, s.drops)


def gap(a, b):
    return np.abs((a - b + 2) % 4 - 2)


def draw_rake(rgb, c, r, angle, bright, hit, before=0.0):
    """The handle at this angle, lit where it crosses the frame. ``before`` is how far it has just swept."""
    idx, d = r["idx"], r["phi"] - angle
    line = np.clip(1.5 - np.abs(r["r"] * np.sin(d)) / 0.15, 0, 1) * (np.cos(d) > 0)
    if before > 0.02:
        line = np.maximum(line, 0.75 * np.clip(1 + d / before, 0, 1) * (d < 0) * (r["phi"] > 0.12))
    rgb[idx] += (c["ash"] * (1 - hit) + c["smack"] * hit) * (line * bright)[:, None]
    flat = max(0.0, np.cos(angle))
    rgb[r["head"]] += c["rust"] * (r["teeth"] * (0.15 + 0.85 * flat) * bright)[:, None]


def swing(ph, period):
    """Where a rake is, this many beats after its smack: up, a pause, a slow fall, flat, then whipped up again."""
    left = period - ph
    if left < 0.42:
        a = (1 - left / 0.42) ** 1.7 * UP
        return a, min(a, 0.9)
    hold = min(1.0, period * 0.3)
    down = np.clip((ph - hold) / (period * 0.36), 0, 1)
    return UP * (1 - down * down) - 0.10 * np.exp(-ph * 3) * abs(np.sin(ph * 14)), 0.0


def render(f, rgb):
    st, c, k, a, dt = f.state, f.colour, f.knob, f.audio, f.dt
    h, s = st["hero"], st["score"].follow(f, st["hero"])
    ear, alive = s.ear, min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["stars"], st["tread"], st["high"] = 0.0, 9.0, 0.0
    # Beats, leaning gently on the real ones
    st["clock"] += dt / s.span
    st["clock"] += ((a.beat - st["clock"] + 0.5) % 1.0 - 0.5) * 0.12
    if s.drop:
        st["clock"] = a.beat if a.beat < 0.5 else a.beat - 1
        st["stars"] = 1.0
    clock = max(0.0, st["clock"])
    tick = int(clock)
    beat, st["tick"] = tick != st["tick"], tick
    storm, calm = s.storm > 0.6 and s.drops > 0, s.drive < 0.45 and s.since > 20
    act, scene = verse(f, s), s.scene % 3
    st["tread"] = 0.0 if f.pad["tread"].pressed else st["tread"] + dt / s.span

    # --- the boots: a step for each stab, or on the beat if there hasn't been one ---
    overhead = storm and act <= 1 and scene == 1
    st["high"] += (overhead - st["high"]) * (1 - np.exp(-dt / (0.5 * s.span)))
    if h.note or beat and h.since > 1.5 * s.span:
        i = st["foot"] = 1 - st["foot"]
        stride = 0.38 if storm and act >= 3 else 0.30 if overhead else 0.24
        ahead = st["goal"][1 - i] + (-stride if f.reverse else stride)
        if s.togo < 9 and calm:  # he has nearly reached it: small steps, and never past
            ahead = min(st["goal"][1 - i] + 0.10, np.floor(st["goal"].max() - 1.01) + 1.97)
            ahead = max(ahead, st["goal"][i])
        st["goal"][i] = ahead
        st["lift"][i] = 1.0
    if st["goal"].min() > 40:
        st["goal"] -= 40
        st["boot"] -= 40
    st["boot"] += (st["goal"] - st["boot"]) * (1 - np.exp(-dt / (0.13 * s.span)))
    st["lift"] *= np.exp(-dt / (0.5 * s.span))

    # --- the rakes ---
    hits = []  # which post, beats since it was hit
    if storm:
        if act <= 1:
            plan = [(1, 4 if scene != 2 else 2, 0)]
        elif act == 2:
            plan = [(3, 4 if scene == 0 else 2, 0)] if scene < 2 else [(3, 4, 0), (1, 4, 2)]
        elif scene == 0 or act % 2 == 0 and scene == 2:
            plan = [((j + 1) % 4, 4, j) for j in range(4)]
        elif scene == 1:
            plan = [(1, 4, 0), (3, 4, 0), (0, 4, 2), (2, 4, 2)]
        else:
            plan = [((1 - j) % 4, 4, j) for j in range(4)]
        for j, period, off in plan:
            ph = (clock - off) % period
            if clock < off:  # not trodden on yet
                ph = period - (off - clock) if off - clock < 0.42 else period * 0.7
            angle, swept = swing(ph, period)
            fresh = np.exp(-ph / 0.8) if clock >= off else 0.0
            tremble = 0.10 * ear.crack if angle < 0.05 else 0.0
            draw_rake(rgb, c, st["rakes"][j], angle + tremble, (0.55 + 0.45 * (angle > 0.1)) * k["rake"], fresh, swept)
            if clock >= off:
                hits.append((j, ph))
                if ph < 0.1:
                    st["stars"] = 1.0
    elif calm:
        # By itself, in the moonlight, as slow as breathing
        st["sway"] += dt / s.span
        angle = 0.62 * (1 - np.cos(st["sway"] * np.pi / 16)) * np.clip(s.togo / 8, 0, 1)
        draw_rake(rgb, {**c, "ash": c["moon"]}, st["rakes"][1 if act == 0 else 3], angle, 1.0 * alive * k["rake"], 0.0, 0.5 * min(1, angle))
    else:
        # Lying there. Every kick makes it stir a little more
        st["twitch"] = 1.0 if beat and s.drive > 0.5 else st["twitch"] * np.exp(-dt / (0.35 * s.span))
        stir = 0.05 + 0.035 * min(6, s.opened // 16)
        j = 1 if act == 0 else 3 if act == 1 else tick // 8 % 4
        draw_rake(rgb, c, st["rakes"][j], stir * st["twitch"], (0.6 + 0.4 * st["twitch"]) * alive * k["rake"], 0.0)
    # The bass in the grass: short blades that bend from side to side with the beat
    blades = np.sin(st["fw"] * 2 * np.pi * 7 + 0.9 * np.sin(np.pi * clock)) > 0.35
    rgb[st["floor"]] += c["grass"] * (blades * alive * (0.10 + (0.55 if storm else 0.30) * ear.rumble * s.drive))[:, None]
    rgb *= 1 - 0.2 * h.shine
    rgb *= s.light

    # The one that is coming whips up through the dark, so that it lands on the drop
    if 0 < s.togo < 0.45 and not storm:
        angle = (1 - s.togo / 0.45) ** 1.7 * UP
        draw_rake(rgb, c, st["rakes"][3 if act == 1 else 1], angle, 0.9 * k["rake"], 0.0, min(angle, 0.9))
    if st["tread"] < 3:
        draw_rake(rgb, c, st["rakes"][0], swing(st["tread"], 3.5)[0], 1.0, np.exp(-st["tread"]), 0.0)
        hits.append((0, st["tread"]))

    # --- being hit in the face ---
    for j, ph in hits:
        r = st["rakes"][j]
        if ph < 2.2:
            judder = 0.5 + 0.5 * np.sin(r["h"] * 13 + ph * 22)
            white = np.exp(-ph / 0.32) + 0.75 * np.exp(-ph / 0.8) * judder * (ph > 0.12)
            rgb[r["post"]] += c["smack"] * (white * 1.1)[:, None]
            nose = np.clip(1.6 - np.abs(r["h"] - 0.30) / 0.15, 0, 1)
            sore = np.clip((ph - 0.3) * 5, 0, 1) * np.clip(2.2 - ph, 0, 1) * (0.7 + 0.3 * np.cos(ph * 2 * np.pi))
            rgb[r["post"]] = rgb[r["post"]] * (1 - nose * min(1, sore * 1.3))[:, None] + c["nose"] * (nose * sore * 1.2)[:, None]
    st["stars"] *= np.exp(-dt / ((2.6 if storm else 0.8) * s.span))
    st["spin"] += dt / s.span * 0.5 * (-1 if f.reverse else 1)
    if st["stars"] > 0.04:
        near = np.abs((st["tw"] - st["spin"] + 0.4) % 0.8 - 0.4)
        rgb[st["top"]] += c["star"] * (np.clip(1.6 - near / 0.07, 0, 1) * min(1.0, 1.5 * st["stars"]))[:, None]

    # --- the hero: two teal boots, the one that moved the brightest ---
    glow = k["boots"] * s.hero_light * alive * (0.9 + 0.2 * h.level)
    for i in (0, 1):
        for ring, walk, much in (("floor", st["fw"], 1 - st["high"]), ("top", st["tw"], st["high"])):
            if much < 0.03:
                continue
            sole = np.clip(1.8 - gap(walk, st["boot"][i]) / (0.068 * f.size), 0, 1)
            tone = c["boot"] + (c["smack"] - c["boot"]) * (0.55 * st["lift"][i])
            idx = st[ring]
            rgb[idx] *= (1 - 0.9 * sole * min(1.0, glow * much))[:, None]
            rgb[idx] += tone * (sole * much * glow * (0.6 + 0.6 * st["lift"][i]))[:, None]
    f.light("tread", c["smack"], 0.3 + 0.7 * ear.thump)
