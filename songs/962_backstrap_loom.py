"""A backstrap loom tied to a dancer's waist. Ochre warp threads run from the back wall to one leaning point at
the front, tight and solid on the side the dancer pulls, slack and broken on the other, and every stomp tugs them.
On the drop a carved white beater swings through the cube and slams a row of zigzag home on each kick, so cloth
grows from the back wall to the front. Then it's cut off, the colours change, and the next one starts. Later
cloths are woven from both ends at once, or stood on end and woven from the floor up.
"""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "6418542_The_Tribe_Original_Mix", "artist": "", "bpm": 138.0, "seconds": 467}
SWATCHES = {"ochre": "#ff8a0a", "bone": "#fff1d6", "madder": "#d8140a", "indigo": "#1d2cff"}
ROWS = 8  # kicks to a cloth


def _zigzag(v, pitch):
    return np.abs((v / pitch) % 1.0 - 0.5) * 2


def setup(cube):
    x, y, z = (cube.xyz / 1.35).T.astype(np.float32)
    # Two ways to hold the loom: back to front, and floor to top. Along the cloth, then across it.
    ways = []
    for along, one, two in ((z, x, y), (y, x, z)):
        cross = one + two
        ways.append({"along": along, "zig": 0.20 * _zigzag(cross, 0.7), "cross": cross,
                     "thread": ((cross * 5.0) % 1.0 < 0.42)})
    return {"hero": Hero("drums"), "score": Score(), "at": Place(cube), "x": x, "y": y, "z": z, "ways": ways,
            "rows": 0, "cloth": 0, "hit": 0.0, "swing": 0.5, "cut": 9.0, "sway": 0.0, "tug": 0.0,
            "side": 1.0, "still": 0.0, "wove": 0.0, "last": 9.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    s = st["score"].follow(f, st["hero"])
    ear, x, y, z = s.ear, st["x"], st["y"], st["z"]
    if f.discontinuity:
        st.update(rows=0, cloth=0, hit=0.0, cut=9.0, tug=0.0, last=9.0)
    beats = dt / s.span
    alive = min(1.0, 8 * f.energy)
    st["last"] += beats
    st["cut"] += beats
    weaving = s.drive > 0.5 and (s.drops > 0 or s.opened >= 32)
    st["wove"] += (weaving - st["wove"]) * (1 - np.exp(-beats / (0.1 if weaving else 1.5)))
    wove = st["wove"]

    # A stomp tugs the warp and changes the side the dancer leans to
    st["hit"] *= np.exp(-beats / 0.3)
    st["tug"] *= np.exp(-beats / 0.5)
    stomp = ear.beat or ear.kick and st["last"] > 0.7
    if s.drop:
        st["rows"], st["cut"], st["cloth"], stomp = 0, 9.0, 0, True
    if stomp:
        st["last"], st["tug"] = 0.0, 1.0
        if ear.beats % 2 == 0:
            st["side"] = -st["side"]
        if weaving:
            st["hit"] = 1.0
            st["rows"] += 1
            if st["rows"] > ROWS:
                st["rows"], st["cut"] = 1, 0.0
                st["cloth"] += 1
    lean = st["side"] * (0.35 + 0.65 * s.drive)
    st["sway"] += (lean - st["sway"]) * (1 - np.exp(-beats / 0.35))
    st["sway"], st["tug"], st["hit"] = float(st["sway"]), float(st["tug"]), float(st["hit"])
    sway = st["sway"]
    kind = (0, 2, 1, 2)[(st["cloth"] + (s.drops >= 2)) % 4]
    way = st["ways"][1 if kind == 2 else 0]
    both = kind == 1
    along, zig = way["along"], way["zig"]
    if both:
        along = 1 - 2 * np.abs(along)      # both walls are the start, the middle is the end
        along = -along

    # --- the warp: threads from the back wall, narrowing to the waist -------------------------
    ahead = (z + 1) / 2
    slack = np.clip(0.5 - 0.62 * sway * np.sign(x), 0.04, 1)            # 0 is taut
    slack = slack * (1 - 0.7 * st["tug"])
    sag = (ahead * 6.0 + 0.6 * slack * np.sin(TAU * (ahead * 1.5 - 0.25 * f.t / s.span))) % 1.0
    long_way = (np.abs(x) > 0.70) & (np.abs(y) > 0.70) & (np.abs(z) < 0.70)
    line = long_way * (sag > 0.35 + 0.6 * slack) * (1.0 - 0.6 * slack)
    # The warp beam: threads standing on the back wall, the waist leaning at the front
    beam = (z < -0.70) * (np.abs(y) > 0.70) * ((x * 4.0 + 0.5) % 1.0 < 0.22)
    waist = (z > 0.70) * (y < -0.70) * (np.abs(x - 0.62 * sway) < 0.20 + 0.08 * st["tug"])
    # Seen from the front, the threads fan out from the waist and slide along the frame as it leans
    fan = np.arctan2(x - 0.62 * sway, y + 1.15) * 14 / TAU
    taut = np.clip(0.20 + 0.26 * sway * np.sign(x) + 0.10 * st["tug"], 0.06, 0.7)
    front = (z > 0.70) & (y > -0.70) & (fan % 1.0 < taut)
    quiet = 1 - 0.8 * wove
    rgb += c["ochre"] * (front * (0.26 + 0.6 * st["tug"]) * (1 - wove) * alive)[:, None]
    rgb += c["ochre"] * ((line * (0.24 + 0.55 * st["tug"]) + beam * 0.5) * quiet * alive)[:, None]
    rgb += c["madder"] * (waist * (0.6 + 0.5 * st["tug"]) * quiet * alive)[:, None]

    # --- the cloth ---------------------------------------------------------------------------------
    top = c["madder"] if st["cloth"] % 2 == 0 else c["indigo"]
    if wove > 0.02:
        step = 2.30 / ROWS
        fell = -1.05 + step * st["rows"]
        row = (along + 1.05 + zig) / step
        number = np.floor(row).astype(int)
        done = (row >= 0) & (number < st["rows"])
        fresh = done & (number == st["rows"] - 1)
        old = done & ~fresh
        white = old & (number % 4 == 1)
        dyed = old & (number % 4 == 3)
        gold = old & (number % 4 == 2) & way["thread"]
        rgb += c["bone"] * (white * 0.75 * wove * alive)[:, None]
        rgb += top * (dyed * 0.85 * wove * alive)[:, None]
        rgb += c["ochre"] * (gold * 0.6 * wove * alive)[:, None]
        # The finished one falls away as its last edge, once
        if st["cut"] < 2:
            edge = -1.0 + 1.1 * st["cut"]
            rgb += top * (((along > edge) & (number % 4 == 3)) * (1 - st["cut"] / 2) * 0.8 * wove)[:, None]
        rgb *= s.light
        # The beater: swings away and is back on the kick
        phase = min(1.0, st["last"])
        off = np.sin(np.pi * phase) ** 0.8
        room = max(0.30, 1.15 - fell)
        at = fell + room * off
        gap = along + zig - at
        blade = (gap > -0.03) & (gap < 0.11)
        rgb[blade] = c["bone"] * (wove * s.hero_light * alive * (0.75 + 0.4 * st["hit"]))
        rgb[fresh] = c["bone"] * (wove * s.hero_light * alive * (0.35 + 0.8 * st["hit"]))
    else:
        rgb *= s.light
