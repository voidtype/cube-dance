"""A stamping factory. A flat steel press drops through the frame once a bar and leaves an identical magenta
block on the floor (twice a bar when the line speeds up), which gets shunted off along a belt: over the floor, up the far posts and back along the roof.
The bass is the machine's current, so every growl flares the blocks. In a breakdown the belt stops dead and the
press creeps down over the last block. The drop jams it: crooked cyan-skinned blocks fall into a heap, the press
hammers them on every other beat so sparks shoot up the front posts and meet over the roof, and each growl knocks one askew. When the belt frees itself the blocks come out
bent and smoking, running the wrong way. The second jam has two bent presses clapping shut on what's left.
"""
import numpy as np
from cube_dance.songkit import Hero, Score, Place, turned, box, inside, skin

API = 1
SONG = {"title": "EDM Death Machine", "artist": "Knife Party", "bpm": 128, "seconds": 263}
SWATCHES = {"steel": "#e8f0ff", "block": "#ff0a8c", "bent": "#00e0ff", "smoke": "#2a6b8c"}
H = 1.3


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    # the belt: floor, far posts, roof, near posts, one unit each
    gaps = np.stack((y + H, H - x, H - y, x + H))
    side = gaps.argmin(axis=0)
    u = np.choose(side, ((x + H) / 2.6, 1 + (y + H) / 2.6, 2 + (H - x) / 2.6, 3 + (H - y) / 2.6))
    rng = cube.rng
    # the way sparks fly: up the front posts, then along the front of the roof to the middle
    climb = np.where(y > H - 0.35, 2 * H + (H - np.abs(x)), y + H)
    climb = np.where((z > 0.85) & ((np.abs(x) > 0.85) | (y > H - 0.35)), climb, 99.0).astype(np.float32)
    heap = np.array([[-1.2, -1.1, 1.2], [0.3, -1.2, 1.25], [1.2, -1.0, -1.2], [-0.4, -1.2, -1.25],
                     [1.25, -0.45, 1.2], [-1.2, -0.3, -1.25], [-1.25, -0.1, 1.2]], np.float32)
    # each heaped block can only touch the lights round where it lies
    close = [np.flatnonzero(np.hypot(x - q[0], z - q[2]) < 0.9) for q in heap]
    # blocks that lie still need only the lights beside them; the last ones fall the whole way down
    close = [i if j > 4 else i[np.abs(y[i] - heap[j, 1]) < 0.9] for j, i in enumerate(close)]
    return {"close": [(i, cube.xyz[i].astype(np.float32)) for i in close], "climb": climb,
            "wobble": np.sign(z) * (0.13 + 0.1 * np.sin(np.clip(u, 0, 3.999) * 5)),
            "hero": Hero("bass"), "score": Score(), "at": Place(cube), "u": np.clip(u, 0, 3.999).astype(np.float32),
            "xyz": cube.xyz.astype(np.float32), "heap": heap,
            "angle": rng.uniform(-0.6, 0.6, (7, 3)), "knock": np.zeros((7, 3)), "clock": 0.0, "jam": 0, "jams": 0,
            "flare": 0.0, "next": 0, "smoke": 0.0, "creep": 0.9, "hit": 0.0}


def press_height(p, bar, low):
    """Lands on 0, stays a moment, winds back up and lets go just before the bar is over."""
    rise = np.clip((p / bar - 0.12) / 0.42, 0, 1)
    fall = np.clip((p / bar - 0.86) / 0.14, 0, 1)
    return low + (0.95 - low) * rise * rise * (3 - 2 * rise) * (1 - fall**2)


def sheet(xyz, yaw, pitch, roll, high, half):
    """Metres to a flat sheet at this height, tilted. Only the one axis that matters is worked out."""
    cz, sz, cx, sx, cy, sy = (np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw))
    n = np.array([-sz * cy + cz * sx * sy, cz * cx, sz * sy + cz * sx * cy], np.float32)
    return np.abs(xyz @ n - np.float32(high * n[1])) - half


def render(f, rgb):
    m, c, a = f.state, f.colour, f.audio
    h, g = m["hero"], m["at"]
    before = m["score"].opened
    s = m["score"].follow(f, h)
    beats = f.dt / s.span
    if f.discontinuity:
        m.update(jam=0, jams=0, flare=0.0, hit=0.0)
        m["knock"][:] = 0
    m["clock"] += beats
    if a.bpm:
        m["clock"] += ((a.beat - m["clock"] + 0.5) % 1 - 0.5) * min(1, 8 * f.dt)
    if s.drop:
        m["clock"] = 0.0
        if before > 12:
            m["jam"], m["jams"] = 1, m["jams"] + 1
    if m["jam"] and s.storm < 0.4 and s.since > 20:
        m["jam"] = 0
    clock = max(0.0, m["clock"])
    alive = min(1.0, 3 * f.energy)
    m["flare"] = 1.0 if h.note else m["flare"] * np.exp(-beats / 0.3)
    m["smoke"] += beats * 0.16
    working = s.drive > 0.45 or s.storm > 0.5 or s.since < 8
    glow = (0.32 + 0.38 * h.level + 0.5 * m["flare"]) * alive * s.hero_light
    y = g.y

    def belt(way, shove, bent, many):
        shift = shove if way > 0 else -shove
        w = m["u"] - 0.5 - shift + bent * m["wobble"]
        k = np.floor(w + 0.5)
        far = np.abs(w - k)
        return k, (far < 0.18) & (k >= (0 if way > 0 else -1)) & (k < many)

    if not working:
        # --- the power is off: one block, and the press coming for it
        m["creep"] += (0.85 - 1.75 * min(1, s.calm / 40) - m["creep"]) * (1 - np.exp(-beats / 1.5))
        p = m["creep"] * H
        rgb += c["steel"] * (inside(np.abs(m["xyz"][:, 1] - p) - 0.05) * 0.75 * alive * s.light)[:, None]
        k, on = belt(1, 0.0, 0.0, 1)
        on = on & (k == 0)
        rgb += c["block"] * (on * (0.25 + 0.9 * h.level) * alive * s.hero_light)[:, None]
        dust = np.clip(1 - 9 * ((g.up * 1.6 - m["smoke"] * (0.6 + g.lane) + 7 * g.lane) % 1), 0, 1)
        rgb += c["smoke"] * (dust * g.post * (y * H < p) * 0.55 * alive * s.light)[:, None]
        return

    m["creep"] = 0.9
    if not m["jam"]:
        # --- everything as it should be
        bar = 2.0 if int(clock // 32) % 2 else 4.0  # every other eight bars the line runs double time
        p = clock % bar
        shove = sum(np.clip((p - b * bar / 4) / 0.22, 0, 1) for b in (1, 2, 3)) / 3
        k, on = belt(1, shove, 0.0, 3)
        fresh = np.exp(-p / 0.8) * (k == 0)
        rgb += c["block"] * (on * glow * (1 + 0.5 * fresh))[:, None]
        rgb += c["steel"] * (on * fresh * 0.7 * alive)[:, None]
        high = press_height(p, bar, -0.97) * H
        d = np.abs(m["xyz"][:, 1] - high) - 0.10
        rgb += c["steel"] * (inside(d) * (0.75 + 0.35 * np.exp(-p / 0.3)) * alive * s.light)[:, None]
        rgb += c["steel"] * ((m["xyz"][:, 1] > high) * g.post * (np.abs(g.x) + np.abs(g.z) > 1.93)
                             * 0.10 * alive * s.light)[:, None]
        return

    # --- jammed
    second = m["jams"] >= 2
    scene = (s.scene + m["jams"] - 1) % 3
    beat2 = clock % 2
    slam = np.exp(-beat2 / 0.25)
    if h.note:
        i = m["next"] = (m["next"] + 3) % 7
        m["knock"][i] = f.cube.rng.uniform(-0.55, 0.55, 3)
        m["angle"][i] += 0.35 * m["knock"][i]
    m["knock"] *= np.exp(-beats / 0.35)
    if scene in (0, 1) and not (second and scene == 1):
        # the heap, one more on every beat until it's full
        count = int(min(7, 5 + s.since)) if s.scene == 0 else 7
        fill = np.zeros(g.n, np.float32)
        rim = np.zeros(g.n, np.float32)
        for i in range(count):
            late = s.since - max(0, i - 4) if s.scene == 0 else 9.0
            drop = 1.8 * max(0.0, 1 - 2.2 * late) if i > 4 else 0.0
            yaw, pitch, roll = m["angle"][i] + m["knock"][i]
            there = m["heap"][i] + np.array([0, drop + 0.10 * slam * (i % 2), 0], np.float32)
            lights, places = m["close"][i]
            d = box(turned(places, yaw, pitch, roll, there), 0.44, 0.36, 0.44)
            rim[lights] = np.maximum(rim[lights], skin(d, 0.12))
            fill[lights] = np.maximum(fill[lights], (d < 0) * (1.0 if i == m["next"] else 0.55))
        rgb += c["block"] * (fill * (0.45 + 0.8 * m["flare"] + 0.3 * h.level + 0.35 * s.ear.thump + 0.6 * np.exp(-s.since / 1.5)) * alive)[:, None]
        rgb += c["bent"] * (rim * (0.85 + 0.4 * h.level) * alive)[:, None]
        low = -0.05
        high = press_height(beat2, 2.0, low) * H
        tilt = (0.16 if int(clock // 2) % 2 else -0.16) * slam
        d = sheet(m["xyz"], 0.6, tilt, tilt, high, 0.10)
        rgb += c["steel"] * (inside(d) * (0.6 + 0.6 * slam) * alive)[:, None]
    elif scene == 1:
        # two bent presses clap shut, and sparks run out along the frame from where they meet
        q = clock % 2
        gap = (np.clip((q - 0.15) / 0.9, 0, 1) - np.clip((q - 1.7) / 0.3, 0, 1) ** 2) * 0.95 * H
        for up in (1, -1):
            d = sheet(m["xyz"], 0.5, 0.22, 0.26, up * gap, 0.11)
            rgb += c["steel"] * (inside(d) * (0.5 + 0.7 * slam) * alive)[:, None]
            low = (up * (y * H - 0.45 * g.x - up * gap)) > 0.35
            rgb += c["bent"] * (low * g.corner * ((g.near % 2 == 0) == (int(clock // 2) % 2 == 0)) * glow)[:, None]
        rgb += c["block"] * ((np.abs(np.abs(y) - (0.1 + 0.85 * min(1, q * 1.6))) < 0.09) * g.post * glow * np.exp(-q / 1.2))[:, None]
    else:
        # the belt runs backwards, twice as fast, with bent blocks on it
        p = clock % 2
        shove = (np.clip(p / 0.3, 0, 1) + np.clip((p - 1) / 0.3, 0, 1)) / 2
        k, on = belt(-1, shove, 1.0, 3)
        odd = (k + clock // 2) % 2 == 0
        rgb += c["bent"] * (on * odd * glow * 1.1)[:, None]
        rgb += c["block"] * (on * ~odd * glow)[:, None]
        high = press_height(p, 2.0, 0.1) * H
        d = sheet(m["xyz"], 0.9, 0.2, 0.0, high, 0.08)
        rgb += c["steel"] * (inside(d) * (0.5 + 0.6 * slam) * alive)[:, None]
    # the sparks from each blow
    fly = H + beat2 * 1.9
    spark = (m["climb"] < fly) & (m["climb"] > fly - 0.25 - 0.7 * min(1, beat2))
    rgb += c["bent"] * (spark * (1.15 - 0.45 * beat2) * alive)[:, None]
    smoke = np.clip(1 - 5 * ((g.up * 1.3 - m["smoke"] * (0.8 + g.lane) + 7 * g.lane) % 1), 0, 1)
    rgb += c["smoke"] * (smoke * g.post * (y > 0.05) * (g.lane < 0.6) * 0.8 * alive)[:, None]
    rgb *= s.light
