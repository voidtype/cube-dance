"""A state funeral for a dead program. A tall gate of black slabs, two legs and a lintel, shows only as thin
ice-blue seams on a cold haze, and it comes down through the cube slower than breathing. Small white squares lie
in rows on the floor. With each long string chord one lifts, crosses under the gate, climbs to the lintel and goes out.

The drop is its heart starting again. The seams flare hot amber, the two legs stamp one after the other so the
floor rings, and every square it took comes blazing back up the legs and out through the top. Later the lintel
falls like a press, and then the squares march in ranks. When the strings are alone again the gate comes back.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "04 - Adagio for TRON (Teddybears remix)", "artist": "", "bpm": 127.0, "seconds": 334}
SWATCHES = {"ice": "#6fc8ff", "haze": "#0a3a86", "amber": "#ff7a10", "ember": "#a82a00", "square": "#fff1dc"}
RANK = np.array([4, 1, 0, 2, 3])  # which floor square goes first: the middle, then outwards


def setup(cube):
    g = Place(cube)
    x, y, z = (np.asarray(v, np.float32) for v in (g.x, g.y, g.z))
    leg = (np.abs(x) > 0.68) & (np.abs(z) > 0.68)
    floor, top = (y < -0.68) & ~leg, (y > 0.68) & ~leg
    # How far along its own rail a light is, -1 to 1, whichever way the rail runs
    along = np.where(np.abs(z) > 0.68, x, z)
    k = np.clip(np.floor((along + 0.75) / 0.3), 0, 4).astype(int)
    tile = floor & ((along + 0.75) / 0.3 % 1 < 0.66)
    return {"hero": Hero("voice", 200, 1400), "score": Score(fade=False), "x": x, "y": y, "z": z, "leg": leg, "floor": floor,
            "top": top, "along": along, "tile": tile, "k": k, "outer": leg & (np.abs(x) > 0.86), "seam": leg & (z > 0.97) & (np.abs(x) > 0.86), "inner": leg & (np.abs(x) <= 0.86),
            "face": z > 0, "front": np.where(z > 0, 1.0, 0.7).astype(np.float32), "right": x > 0, "rail": np.abs(along),
            "rms": 0.0, "slow": 0.0, "peak": 0.36, "power": 0.0, "quiet": 9.0, "beats": 999.0, "drops": 0, "fall": 0.0, "laid": np.ones(5),
            "taken": 0, "movers": [], "last": 9.0, "stamp": np.array([9.0, 9.0]), "foot": 0, "stream": 0.0, "march": 0.0, "step": 0.0}


def render(f, rgb):
    q, c, h = f.state, f.colour, f.state["hero"]
    s = q["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    b = dt / s.span
    x, y = q["x"], q["y"]
    if f.discontinuity:
        q["movers"].clear()
        q.update(quiet=9.0, beats=999.0, fall=0.0, taken=0, power=0.0)
    # How much weight the music has, against the loudest it has been
    wave = f.audio.wave
    now = float(np.sqrt(np.square(wave).mean())) if wave is not None and len(wave) else 0.2 * f.energy
    q["rms"] += (now - q["rms"]) * (1 - np.exp(-dt / 0.35))
    q["peak"] = max(q["rms"], q["peak"] * np.exp(-dt / 400), 0.36)
    q["slow"] += (q["rms"] - q["slow"]) * (1 - np.exp(-dt / 6))
    want = float(np.clip((q["rms"] / q["peak"] - 0.58) / 0.2, 0, 1))
    q["power"] += (want - q["power"]) * (1 - np.exp(-dt / (0.12 if want > q["power"] else 0.8)))
    power, alive = q["power"], min(1.0, 4 * f.energy)
    q["beats"] = min(999.0, q["beats"] + b)
    if power > 0.6 and q["quiet"] > 6:  # the heart starts
        q["beats"], q["drops"] = 0.0, q["drops"] + 1
        q["movers"].clear()
        q["quiet"] = 0.0
    if power < 0.4:
        q["quiet"] += b
    elif power > 0.8:
        q["quiet"] = 0.0
    calm, since = 1 - power, q["beats"]
    surge = float(np.exp(-since / 5))
    ice, haze, amber, ember, white = (np.zeros(len(x), np.float32) for _ in range(5))

    # --- the funeral -----------------------------------------------------------------------------------
    q["fall"] = q["fall"] + b if power < 0.4 else 0.0
    gate = 0.98 - 1.25 * min(1.0, q["fall"] / 110) - 0.03 * np.sin(q["fall"] * np.pi / 8)  # it breathes as it comes
    q["last"] += b
    if power < 0.5 and alive > 0.2 and (h.note and q["last"] > 2 or h.level > 0.3 and q["last"] > 5):
        n = q["taken"] % 5
        cell = int(np.flatnonzero(RANK == n)[0])
        q["movers"] = q["movers"][-4:] + [[0.0, -0.65 + 0.3 * cell, 1 if q["taken"] % 2 else -1]]
        q["laid"][cell] = 0.0
        q["taken"] += 1
        q["last"] = 0.0
        if n == 4:
            q["laid"][:] = -0.4  # a new row is laid out slowly
    refill = q["taken"] % 5 == 0
    q["laid"] = np.minimum(1.0, q["laid"] + b / 5) if refill else q["laid"]
    if calm > 0.02:
        off = y - gate
        slab = np.abs(off) < 0.15
        seam = np.abs(np.abs(off) - 0.17) < 0.045
        below = off < -0.15
        held = float(np.clip((q["rms"] / max(q["slow"], 0.03) - 0.55) / 0.3, 0.15, 1))
        dim = calm * alive * q["front"] * held  # when the strings hold their breath it all but goes out
        breath = 0.75 + 0.25 * h.level
        # Above the lintel the cold has settled. Below, only the outside seams of the legs.
        haze += dim * (0.62 * (q["seam"] & (off > 0.2)) + 0.6 * (q["top"] & q["face"] & (y < 0.74))) * breath
        ice += dim * (q["seam"] & below) * (0.45 + 0.35 * h.level)
        ice += dim * (q["leg"] & seam) * 1.0
        ice[slab & q["leg"] & ~seam] = 0
        ice += dim * (q["top"] & q["face"] & (y > 0.93)) * 0.45
        white += dim * q["tile"] * np.clip(q["laid"], 0, 1)[q["k"]] * 0.55
        # A pulse not yet alive: the feet warm on each thump
        amber += calm * 0.55 * ear.thump * s.drive * held * (q["leg"] & q["face"] & (y < -0.7))

    # --- alive -------------------------------------------------------------------------------------------
    q["stamp"] += b
    if ear.beat and power > 0.4:
        q["foot"] += 1
        q["stamp"][q["foot"] % 2] = 0.0
        q["step"] = q["march"] + 0.5
    if q["step"] > q["march"]:
        q["march"] = min(q["step"], q["march"] + 1.6 * b)
    q["stream"] += b * (0.75 + 1.1 * surge) * (0.4 + 0.6 * power)
    if power > 0.02:
        scene = (int(since // 32) if since < 900 else 0) % 4
        if q["drops"] >= 2:
            scene = (2, 0, 1, 3)[scene]
        pw = power * q["front"]
        lead = np.where(q["face"], 1.0, 0.1)  # the gate faces the crowd
        side = q["right"].astype(int)
        t = q["stamp"]
        lift = 0.75 * np.clip((t - 0.95) / 0.75, 0, 1) ** 2 * (t < 3.5)
        flare = np.exp(-t / 0.45)
        if scene in (0, 3):  # it walks: a leg goes up on one beat and slams on the next
            up = (lift[side]).astype(np.float32)
            solid = y > -1.05 + 2 * up
            amber += pw * lead * (q["outer"] & solid) * (0.55 + 0.75 * flare[side])
            ember += pw * (q["inner"] & solid) * (0.9 * flare[side])
        else:  # both legs planted
            hit = float(flare.max())
            amber += pw * lead * q["outer"] * (0.45 + 0.4 * hit)
        # The floor rings away from the foot that came down
        for i, sign in enumerate((-1, 1)):
            if t[i] < 1.6:
                ring = np.abs((1 - sign * x) - 1.9 * t[i]) < 0.32
                amber += pw * (q["floor"] & ring) * (1.25 * (1 - t[i] / 1.7))
        # Every square it took, out through the top
        if scene == 2:  # in ranks: the floor one way, the lintel the other, a stride to a beat
            way = np.where(y > 0, 1, -1)
            rank = (q["along"] * 1.6 + way * q["march"]) % 1.0 < 0.4
            white += pw * (rank & (q["floor"] | q["top"])) * (0.55 + 0.45 * ear.thump)
            climb = (y * 1.6 - q["march"]) % 1.0 < 0.4
            white += pw * (climb & q["inner"]) * 0.75
        else:
            climb = (y * 1.5 - 2 * q["stream"]) % 1.0 < 0.34
            white += pw * (climb & q["inner"]) * (0.6 + 0.5 * surge)
            out = (q["rail"] * 1.5 + 2 * q["stream"]) % 1.0 < 0.36
            white += pw * (out & q["top"]) * (0.6 + 0.5 * surge)
        # The snare lights the lintel's own seams
        amber += pw * (q["top"] & (y > 0.93)) * (0.1 + 1.0 * ear.crack)
        if scene in (1, 3):  # the press: falls in a beat, hauled up over three
            bar = (q["foot"] % 4) + min(1.0, float(t.min()))
            press = 0.95 - 1.75 * min(1.0, bar) ** 2 if bar < 1 else -0.8 + 1.75 * (bar - 1) / 3
            d = np.abs(y - press)
            for part in (amber, ember, white):
                part[d < 0.2] *= 0.0
            ice += pw * ((np.abs(d - 0.2) < 0.06) & q["leg"]) * 1.2
            white += pw * ((d < 0.2) & q["floor"]) * (bar < 1.6) * 1.0
    # --- the squares being carried, last so they stay on top --------------------------------------------
    dark = 1 - 0.3 * h.shine * calm
    rgb += c["haze"] * (haze * dark)[:, None]
    rgb += c["ice"] * (ice * dark)[:, None]
    rgb += c["ember"] * ember[:, None]
    rgb += c["amber"] * amber[:, None]
    for m in q["movers"]:
        m[0] += b
        way, cross = 0.5 * m[0], abs(m[2] * 0.86 - m[1])
        height = max(0.0, way - cross)
        goal = max(0.05, gate - 0.2 + 0.84)
        px = m[1] + m[2] * min(way, cross)
        py = -0.84 + min(height, goal)
        gone = max(0.0, height - goal)
        glow = float(np.exp(-gone / 0.25)) if gone < 1.2 else 0.0
        at = np.abs(x) if q["fall"] > 48 or q["drops"] else x  # later they go in pairs
        size = 0.17
        block = (np.abs(at - (abs(px) if at is not x else px)) < size) & (np.abs(y - py) < size) & (np.abs(q["z"]) > 0.66)
        rgb[block] *= 0.2
        white += block * glow * 1.3 * max(calm, 0.0) * alive
    q["movers"] = [m for m in q["movers"] if m[0] < 9]
    rgb += c["square"] * white[:, None]
    rgb *= s.light
