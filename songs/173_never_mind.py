"""Fly agarics grow on the frame. A teal pulse creeps through the mycelium along the floor, climbs a
post and feeds the red, white-spotted cap on its corner, and each growl of the bass swells the next cap.

Four ideas: caps that swell with the growl; mycelium feeding them from underneath; spores, loose gold
dots that wander the frame; and a face that shows up in the pattern, two corners for eyes and a grin
along the floor that opens with the voice. The intro and quiet parts are one small mushroom, or only
threads, spores and the face. At a drop all four caps tear open, their rims race out along the rails and
down the posts, and the spores are thrown. Then a colony, one giant tilting mushroom, the face, and a
fairy ring take turns. The second drop hangs upside down from the ceiling in poison colours, and the
third has both worlds at once.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, Walkers, ball, donut, inside, skin, tube, turned

API = 1
SONG = {"title": "01 - Infected Mushroom - Never Mind", "artist": "", "bpm": 130, "seconds": 365}
SWATCHES = {"cap": "#ff1206", "wart": "#fff2dc", "thread": "#00d9a0", "gill": "#7a18ff",
            "spore": "#ffb020", "poison": "#e000c8"}
SIDE = 2.6
CAP, WART, THREAD, GILL, SPORE, POISON = range(6)


def setup(cube):
    x, y, z = cube.xyz.T
    half = float(np.abs(cube.corner_xyz).max())
    feet = [(-half, -half), (-half, half), (half, half), (half, -half)]
    worlds = []
    for way in (1, -1):  # growing up from the floor, and hanging from the ceiling
        high = way * y + half
        paths, caps = [], []
        for cx, cz in feet:
            flat = np.abs(x - cx) + np.abs(z - cz)
            # Metres along the thread: over the ground to the foot of this post, then up it
            path = np.where(high < 0.22, 2 * SIDE - flat, np.where(flat < 0.4, 2 * SIDE + high, -9.0))
            paths.append(path.astype(np.float32))
            gap = np.sqrt((x - cx) ** 2 + (z - cz) ** 2 + (SIDE - high) ** 2)
            caps.append(gap.astype(np.float32))
        worlds.append({"path": paths, "cap": caps, "under": high > SIDE - 0.62, "high": high.astype(np.float32),
                       "xyz": (cube.xyz * np.array([1, way, 1])).astype(np.float32)})
    faces = []
    for side in range(4):
        out, along = (x, z) if side % 2 == 0 else (z, x)
        out = out if side < 2 else -out
        on = out > half - 0.22
        eye = np.sqrt((np.abs(along) - half) ** 2 + (y - half) ** 2 + (out - half) ** 2)
        grin = np.where(y < -half + 0.2, np.abs(along), np.where(np.abs(along) > half - 0.2, half + y + half, 99))
        faces.append((np.where(on, eye, 9).astype(np.float32), np.where(on, grin, 99).astype(np.float32)))
    colours = [[int(SWATCHES[k][i:i + 2], 16) / 255 for i in (1, 3, 5)] for k in SWATCHES]
    return {"ink": np.zeros((6, cube.n), np.float32), "palette": np.array(colours, np.float32), "growl": Hero("bass", 60, 330), "voice": Hero("voice", 280, 1100), "score": Score(), "at": Place(cube),
            "worlds": worlds, "faces": faces, "spores": Walkers(cube, 9), "size": np.zeros(4), "speed": np.zeros(4),
            "glow": np.zeros(4), "now": 0, "pulses": [], "beats": 0, "wind": 0.0, "turn": 0.0, "grin": 0.0, "wait": 0.0}


def render(f, rgb):
    st, dt = f.state, f.dt
    growl = st["growl"]
    s = st["score"].follow(f, growl)
    ear, step = s.ear, dt / s.span
    voice = st["voice"].hear(f.audio, ear, dt, s.span)
    if f.discontinuity:
        st["pulses"].clear()
        st["size"][:] = st["speed"][:] = st["glow"][:] = 0
    alive = min(1.0, 3 * f.energy)
    way = 0 if f.freeze else -1 if f.reverse else 1
    act = (max(0, s.drops - 1) + max(0, s.scene) // 4) % 3  # a long song changes worlds without a drop too
    pick = [0, 0, 0, 0] if act == 0 else [1, 1, 1, 1] if act == 1 else [0, 1, 0, 1]
    red = CAP if act != 1 else POISON
    ink = st["ink"]  # one sheet of brightness for each colour
    ink[:] = 0
    hall = s.storm > 0.3 and s.drive > 0.4
    scene = (s.scene + act) % 4 if hall else -1
    quiet = s.drive < 0.4
    st["turn"] += way * step

    # --- the threads: a pulse each beat, two beats to reach the cap it feeds --------
    if ear.beat or quiet and st["turn"] // 4 != (st["turn"] - way * step) // 4:
        st["beats"] += 1
        st["pulses"] = st["pulses"][-3:] + [[0.0, (st["beats"] * (1 if quiet else 3)) % 4]]
    pace = 1.6 if quiet else 3.6  # metres a beat
    calm_threads = 1.0 if scene in (-1, 0) else 0.45
    for pulse in st["pulses"]:
        pulse[0] += step * pace
        behind = pulse[0] - st["worlds"][pick[pulse[1]]]["path"][pulse[1]]
        tail = 1.5 if quiet else 0.9
        body = (behind > 0) * np.clip(1 - behind / tail, 0, 1) ** 1.5
        knots = 0.25 + 0.75 * (behind % 0.3 < 0.17)
        ink[THREAD] += body * knots * 0.75 * calm_threads * alive
        ink[WART] += (np.abs(behind - 0.04) < 0.05) * 0.7 * calm_threads * alive
    st["pulses"] = [p for p in st["pulses"] if p[0] < 9.4]

    # --- the giant: a tilting dome with its gills, and a foot on the ground ----------
    if scene == 1:
        big = st["worlds"][act == 1]
        lean = 0.30
        p = turned(big["xyz"], yaw=st["turn"] * 0.2, pitch=lean, at=(0, -0.1, 0))
        swell = 1.90 + 0.36 * growl.level
        dome = np.maximum(ball(p, swell), 0.42 - p[:, 1])
        spots = np.sin(p[:, 0] * 7.5) * np.sin(p[:, 2] * 7.5 + 1) > 0.35
        lit = inside(dome) * (0.45 + 0.65 * growl.level)
        ink[red] += lit * ~spots
        ink[WART] += lit * spots
        ink[GILL] += skin(p[:, 1] - 0.30, 0.09) * 0.95
        foot = np.maximum(tube(big["xyz"], 1.36 + 0.10 * ear.thump), big["high"] - 0.3)
        ink[WART] += inside(foot) * 0.35

    # --- the fairy ring: rings of light that wheel through the frame ----------------
    if scene == 3:
        for k in range(1 + (act > 0)):
            p = turned(f.cube.xyz, yaw=st["turn"] * 0.196 * (1 - 2 * k), pitch=0.75 + 0.5 * k)
            d = donut(p, 1.72 + 0.12 * growl.level, 0.24 + 0.12 * growl.level)
            lit = inside(d)
            beads = (np.arctan2(p[:, 2], p[:, 0]) / (2 * np.pi) * 16 + st["turn"] / 4) % 1 < 0.3
            tone = red if k == 0 else GILL
            ink[tone] += lit * ~beads * (0.4 + 0.6 * growl.level)
            ink[WART] += lit * beads * 0.9

    # --- the caps ------------------------------------------------------------------
    st["wait"] -= step
    # A long growl hands over to the next cap on the beat
    if (growl.note or ear.beat and st["wait"] < -0.9 and growl.on) and st["wait"] <= 0 and not quiet:
        st["now"] = (st["now"] + (1 if act else 2 if st["now"] % 2 else 3)) % 4
        st["speed"][st["now"]] += 4.0
        st["glow"][st["now"]] = 1.0
        st["wait"] = 0.9
    share = {-1: 0.75, 0: 1.0, 1: 0.0, 2: 0.0, 3: 0.0}[scene]
    goal = np.full(4, 0.30 if hall else 0.0)
    goal[st["now"]] = 0.65 + 0.60 * growl.level
    if quiet:
        goal[:] = 0
        goal[st["now"]] = 0.32 + 0.10 * np.sin(st["turn"] * np.pi / 8)
    goal *= share
    hurry = min(step, 0.1)
    st["speed"] += ((goal - st["size"]) * 26 - st["speed"] * 6.5) * hurry
    st["size"] = np.clip(st["size"] + st["speed"] * hurry, 0, 1.28)
    st["glow"] *= np.exp(-step / 1.2)
    fresh = s.since < 5
    for k in range(4):
        r, w = st["size"][k], st["worlds"][pick[k]]
        if r < 0.06 or fresh and s.since < 2:
            continue
        d = w["cap"][k]
        lit = (d < r) & w["under"]
        q = d / r
        spots = (np.abs(q - 0.42) < 0.09) | (np.abs(q - 0.76) < 0.07)
        power = (0.45 + 0.35 * growl.level * (k == st["now"]) + 0.5 * st["glow"][k]) * alive
        ink[red] += lit * ~spots * power
        ink[WART] += lit * spots * min(1.0, power * 1.15)
        ink[GILL] += (np.abs(d - r) < 0.055) * power * 1.2

    # --- spores ----------------------------------------------------------------------
    st["wind"] += ((0.10 if quiet else 0.22) - st["wind"]) * (1 - np.exp(-step / 2))
    if s.drop:
        st["wind"] = 1.6
    st["spores"].move(step * st["wind"] * (way != 0))
    dots = st["spores"].light(0.13 * f.size)
    many = 9 if quiet or s.since < 12 else 4
    ink[SPORE] += dots[:, :many].max(axis=1) * (0.85 if quiet else 0.6) * alive

    # --- the face in the pattern -------------------------------------------------------
    shown = scene == 2 or quiet and voice.held > 0.15
    st["grin"] += (shown - st["grin"]) * (1 - np.exp(-step / 0.5))
    if st["grin"] > 0.02:
        side = int(st["turn"] // 8) % 4
        for one in ((side, (side + 2) % 4) if scene == 2 and act else (side,)):
            eye, grin = st["faces"][one]
            open_ = max(voice.level, growl.level * (scene == 2))
            blink = 0.12 if st["turn"] % 8 < 0.35 or st["turn"] % 8 > 7.65 else 1.0
            white = (eye < 0.52 * blink) & (eye > 0.2 * blink)
            ink *= 1 - 0.6 * st["grin"]
            ink[WART] += white * st["grin"]
            ink[GILL] += (eye <= 0.2 * blink) * st["grin"]
            wide = 0.35 + 1.9 * open_
            teeth = grin % 0.36 < 0.13
            mouth = (grin < wide) * st["grin"] * (0.55 + 0.45 * open_)
            ink[red] += mouth * ~teeth
            ink[WART] += mouth * teeth

    ink *= s.light
    # --- the drop: the caps tear open -------------------------------------------------
    if fresh:
        ink *= np.clip((s.since - 1.2) / 2.5, 0, 1)
        front = 1.42 * (1 - np.exp(-s.since / 0.35)) + 0.42 * s.since
        fade = np.clip((5 - s.since) / 2, 0, 1)
        for k in range(4):
            w = st["worlds"][pick[k]]
            d = w["cap"][k]
            on_post = w["path"][k] > 2 * SIDE - 0.4
            mine = (d < 1.32) & w["under"] | on_post
            back = front - max(0.5, 1.5 - 0.25 * s.since)
            flesh = mine & (d < front) & (d > back)
            spots = d % 0.42 < 0.14
            ink[red] += flesh * ~spots * fade
            ink[WART] += flesh * spots * fade
            ink[GILL] += mine * (np.abs(d - front) < 0.09) * fade
        ink[SPORE] += dots.max(axis=1) * fade
    rgb += ink.T @ st["palette"]
    np.clip(rgb, 0, 1, out=rgb)
