"""Splicing hemp to steel. Two things that shouldn't join, joined.

A hairy tan rope comes along the frame from the left and a hard blue-white cable from the right. Their ends
are unlaid into loose strands that feel for one another in the middle of the front. Each kick hauls a bulge
of light in from both sides, and each snare locks another tuck, over one and under one. At the drop the load
comes on: tan and steel spiral round each other along every edge, squeezed thin and humming with the bass,
sparks spitting off the metal. Then the two sides pull against each other, and then they weave. The second
time the lay runs backwards, with twice the steel.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Hybrid - Original Mix", "artist": "Mefjus", "bpm": 172, "seconds": 344}
SWATCHES = {"hemp": "#f08a28", "straw": "#ffc470", "steel": "#4fa4ff", "glint": "#e4f3ff"}
TUCKS = 8


def setup(cube):
    P = np.array(cube.xyz, np.float32)
    X, Y, Z = P.T
    axis = np.abs(P).argmin(axis=1)
    rows = np.arange(cube.n)
    a, b = (axis + 1) % 3, (axis + 2) % 3
    phi = np.arctan2(np.abs(P[rows, b]) - 1.18, np.abs(P[rows, a]) - 1.18) / (2 * np.pi)
    along = P[rows, axis]
    g = Place(cube)
    # metres along the frame from the middle of the front, less than 0 on the left
    far = np.abs(X) + np.maximum(0, 1.18 - Z) + np.maximum(0, 1.18 - np.abs(Y))
    middle = np.flatnonzero((Z > 0.95) & (np.abs(Y) > 0.95) & (np.abs(X) < 0.95))
    return {"hero": Hero("bass"), "score": Score(), "X": X, "Y": Y, "Z": Z,
            "lay": ((phi + 1.15 * along) % 1.0).astype(np.float32),
            "strand": np.sin(2 * np.pi * phi * 2 + 1.0).astype(np.float32),
            "half": (np.floor(phi * 4 + 0.01) % 2).astype(np.float32),
            "along": along, "far": far.astype(np.float32), "path": (np.where(X < 0, -far, far)).astype(np.float32),
            "left": (X < 0), "grain": g.grain, "hair": (g.grain > 0.94).astype(np.float32),
            "middle": middle, "haul": 0.0, "pull": 0.0, "twist": 0.0, "tucks": 0, "tucked": 9.0, "sway": 0.0,
            "wave": 9.0, "joint": 0.0, "slide": 0.0, "spark": 0.0, "in": 0.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    X, lay, path, far, left = st["X"], st["lay"], st["path"], st["far"], st["left"]
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["tucks"], st["wave"], st["in"], st["tucked"] = 0, 9.0, 0.0, 9.0
    if s.drop:
        st["wave"], st["tucks"], st["joint"] = 0.0, 0, 0.0
    st["wave"] += beats
    st["tucked"] += beats
    st["sway"] = (st["sway"] + beats * (0.10 + 0.12 * s.drive)) % 1.0
    if ear.kick and st["wave"] > 0.7:
        st["wave"] = 0.0
        st["pull"] += 0.25
        st["slide"] -= 0.55
    if ear.snap and s.drive > 0.4:
        st["spark"] = float(f.cube.rng.random()) * 0.94
        st["slide"] += 0.62
        if st["tucked"] > 0.8:
            st["tucks"], st["tucked"] = st["tucks"] % TUCKS + 1, 0.0
    st["haul"] += (st["pull"] - st["haul"]) * (1 - np.exp(-beats / 0.18))
    st["slide"] *= np.exp(-beats / 1.5)
    st["joint"] += (np.clip(st["slide"], -1.0, 1.0) - st["joint"]) * (1 - np.exp(-beats / 0.15))
    loud = s.storm > 0.62

    if not loud:
        # --- the splice ---
        # the two ends creep in from the back, a little with each beat, and slacken off before a drop
        came = 1.0 if s.drops else min(1.0, 0.62 + s.opened / 50)
        came = min(came, 0.30 + max(0.0, s.togo - 1) / 22)
        st["in"] += (came - st["in"]) * (1 - np.exp(-beats / 0.8))
        tip = -4.6 * (1 - st["in"]) + 0.30
        loose = 0.55 - 0.35 * min(1.0, st["tucks"] / TUCKS) * s.drive
        feel = loose * np.sin(2 * np.pi * st["sway"] + 3.0 * st["strand"])
        reach = tip + feel + 0.3 * st["strand"] * loose
        rope = path < reach
        cable = path > -reach
        near = np.clip(1.2 - far * 0.55, 0, 1)  # more open towards the loose end
        busy = 0.35 + 0.65 * s.drive
        turn = (lay - st["haul"]) % 1.0
        hemp = rope * (turn < 0.21 + 0.10 * near * s.drive) * (0.55 + 0.45 * st["grain"]) + rope * st["hair"] * 0.6
        turn = (lay + st["haul"] + 0.5) % 1.0
        wire = cable * (turn < 0.12 + 0.06 * near * s.drive)
        rgb += c["hemp"] * (hemp * busy * 0.85)[:, None]
        rgb += c["steel"] * (wire * busy * 0.95)[:, None]
        # each haul: a bulge from both ends to the middle
        bulge = np.clip(1.6 - np.abs(far - 3.6 * (1 - st["wave"] / 0.9)) / 0.26, 0, 1) if st["wave"] < 0.9 else 0.0
        if st["wave"] < 0.9:
            rgb += c["straw"] * (bulge * rope * left * s.drive * 0.95)[:, None]
            rgb += c["glint"] * (bulge * cable * ~left * s.drive * 0.85)[:, None]
        # a glint creeps along the metal
        shine = np.clip(1 - np.abs((far * 0.4 + 3 * st["sway"]) % 1.0 - 0.5) * 9, 0, 1) * cable * ~left
        rgb += c["glint"] * (shine * 0.7 * alive)[:, None]
        # the tucks so far, over one and under one
        i = st["middle"]
        x = X[i]
        n = st["tucks"] if s.drive > 0.4 else 0
        for j in range(n):
            at = (0.10 + 0.20 * (j // 2)) * (1 if j % 2 else -1)
            band = np.clip(1.6 - np.abs(x - at) / 0.055, 0, 1)
            over = np.abs(st["half"][i] - (j // 2) % 2) < 0.5
            new = np.exp(-st["tucked"] / 0.6) if j == n - 1 else 0.0
            tone = np.where(over[:, None], c["straw"], c["steel"])
            rgb[i] *= (1 - band)[:, None]
            rgb[i] += (tone * (0.8 + 0.2 * h.level) + new * c["glint"]) * band[:, None]
        rgb *= 0.35 + 0.65 * alive
    else:
        # --- under load ---
        again = s.drops >= 2
        scene = (s.scene + 2 * again) % 3 if s.since > 32 else 0
        way = -1.0 if again else 1.0
        st["twist"] = (st["twist"] + way * beats * (0.22 + 0.75 * h.level)) % 1.0
        squeeze = 0.24 * np.exp(-s.since / 1.0)
        hum = 0.11 + 0.07 * h.level + squeeze
        rough = 0.6 + 0.4 * st["grain"]
        if scene == 0:  # one lay, right round the frame
            turn = (lay * (2 if again else 1) - st["twist"]) % 1.0
            hemp = (turn < hum + 0.04) * rough
            wire = np.abs(turn - 0.62) < 0.5 * hum + 0.03 * again
        elif scene == 1:  # each side pulls, and the join slips
            rope = X < 1.3 * st["joint"]
            turn = (lay - st["haul"]) % 1.0
            hemp = rope * (turn < hum + 0.14) * rough
            wire = ~rope * (((lay + st["haul"]) * 2) % 1.0 < 2 * hum)
            line = np.clip(1.6 - np.abs(X - 1.3 * st["joint"]) / 0.07, 0, 1)
            rgb += c["glint"] * line[:, None]
        else:  # over and under
            cell = np.floor(st["along"] * 2.3 + (st["half"] - 0.5) * 8 * st["twist"]) + st["half"]
            part = (st["along"] * 2.3 + (st["half"] - 0.5) * 8 * st["twist"]) % 1.0
            over = cell % 2 < 0.5
            hemp = over * (part < 0.36 + hum) * rough * (0.5 + 0.5 * (st["strand"] > -0.2))
            wire = ~over * (part < 0.15 + hum)
        rgb += (c["hemp"] * 0.75 + c["straw"] * 0.25) * hemp[:, None]
        rgb += (c["steel"] * 0.8 + c["glint"] * 0.2) * wire[:, None]
        # a kick shudders out from the join to the far side
        if st["wave"] < 1.1:
            jolt = np.clip(1.6 - np.abs(far - 4.8 * st["wave"]) / 0.30, 0, 1) * (1 - 0.6 * st["wave"])
            rgb += np.where(left[:, None], c["straw"], c["glint"]) * (jolt * 0.9)[:, None]
        # sparks off the metal, hairs off the hemp
        if ear.crack > 0.05:
            off = st["grain"] - st["spark"]
            i = np.flatnonzero((off > 0) & (off < 0.06))
            rgb[i] += c["glint"] * (1.3 * ear.crack)
        rgb *= 0.35 + 0.65 * alive
    rgb *= s.light * 0.4 + s.hero_light * 0.6
